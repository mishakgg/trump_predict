"""Search agent that gathers context for the frozen forecaster, trained with different credit rules.

Episode: one target post. Each step the agent runs a search over the event store (source x lookback x
newest / similar to what it already has) or stops. The gated encoder reads what was gathered. The
real post is used only to compute rewards; the agent and the critic never see it.

    group       every step gets the episode's gain minus the group mean (GRPO-style, no critic)
    turn_gain   each search gets the exact gain it added when it was run (IGPO-style), critic baseline
    gate_path   each search gets the gate-path credits of its items, critic baseline. Later searches
                change the credits of earlier ones, so this is biased; `mix` blends in the total return
    gate_sweep  turn_gain plus a control variate: one backward pass through the gates estimates the
                value of EVERY search available at a state, including those not run. The exact turn
                gain corrects the estimate for the search that was run, so the policy gradient stays
                unbiased however poor the estimates are
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from slf.bridge.credit import gate_path_credit
from slf.bridge.model import ContextBridge, FrozenForecaster
from slf.bridge.store import SOURCES, EventStore, Target
from slf.bridge.train import Memory, Prompter, token_batches

logger = logging.getLogger(__name__)
METHODS = ("group", "turn_gain", "gate_path", "gate_sweep")
SEARCHES: Tuple[Tuple[str, float, bool], ...] = tuple(product(SOURCES, (2.0, 30.0), (False, True)))
STOP = len(SEARCHES)
PER_SEARCH = 4


def run_search(store: EventStore, target: Target, items: Sequence[int], action: int) -> List[int]:
    source, days, similar = SEARCHES[action]
    query = store.emb[list(items)].mean(0) if similar and items else None
    return store.search(source, target.ts, days, PER_SEARCH, query, items)


@dataclass
class Episode:
    target: Target
    items: List[int] = field(default_factory=list)
    item_step: List[int] = field(default_factory=list)
    actions: List[int] = field(default_factory=list)
    done: bool = False

    def act(self, store: EventStore, action: int) -> None:
        self.actions.append(int(action))
        if action == STOP:
            self.done = True
            return
        found = run_search(store, self.target, self.items, action)
        self.items += found
        self.item_step += [len(self.actions) - 1] * len(found)

    def before(self, step: int) -> List[int]:
        """Items the agent had when it chose action `step`."""
        return [i for i, s in zip(self.items, self.item_step) if s < step]


class ActorCritic(nn.Module):
    """Small transformer over (query, gathered items) -> action logits and expected remaining return."""

    def __init__(self, text_dim: int, max_steps: int, dim: int = 128) -> None:
        super().__init__()
        self.query, self.item = nn.Linear(text_dim, dim), nn.Linear(text_dim, dim)
        self.source, self.step = nn.Embedding(len(SOURCES), dim), nn.Embedding(max_steps + 1, dim)
        self.age = nn.Linear(1, dim)
        layer = nn.TransformerEncoderLayer(dim, 4, 2 * dim, 0.0, "gelu", batch_first=True, norm_first=True)
        self.actor_body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.critic_body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.actor, self.critic = nn.Linear(dim, STOP + 1), nn.Linear(dim, 1)
        for head in (self.actor, self.critic):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, query: Tensor, emb: Tensor, source: Tensor, log_age: Tensor, mask: Tensor, step: Tensor) -> Tuple[Tensor, Tensor]:
        first = self.query(query) + self.step(step)
        rest = self.item(emb) + self.source(source) + self.age(log_age[..., None])
        x, pad = torch.cat([first[:, None], rest], 1), torch.cat([mask.new_zeros(len(mask), 1), ~mask], 1)
        return (self.actor(self.actor_body(x, src_key_padding_mask=pad)[:, 0]),
                self.critic(self.critic_body(x, src_key_padding_mask=pad)[:, 0])[:, 0])


def observe(store: EventStore, query: Dict[str, Tensor], views: Sequence[Tuple[Target, List[int], int]], device: Any) -> Tuple[Tensor, ...]:
    """Batch of (target metadata, items gathered so far, step). The target text is not included."""
    width = max(1, max(len(items) for _, items, _ in views))
    emb = np.zeros((len(views), width, store.emb.shape[1]), dtype=np.float32)
    source, age, mask = (np.zeros((len(views), width), dtype=d) for d in (np.int64, np.float32, bool))
    for r, (t, items, _) in enumerate(views):
        n = len(items)
        if n:
            emb[r, :n], source[r, :n], mask[r, :n] = store.emb[items], store.source[items], True
            age[r, :n] = np.log1p(store.age_hours(items, t.ts)) / 8.0
    q = torch.stack([query[t.target_id] for t, _, _ in views]).to(device).float()
    return (q, *(torch.from_numpy(a).to(device) for a in (emb, source, age, mask)),
            torch.tensor([s for _, _, s in views], device=device))


class SearchEnv:
    def __init__(self, lm: FrozenForecaster, bridge: ContextBridge, memory: Memory, prompter: Prompter,
                 max_steps: int = 6, step_cost: float = 0.0005, points: int = 6, max_tokens: int = 4096) -> None:
        self.lm, self.bridge, self.memory, self.prompter = lm, bridge.eval(), memory, prompter
        self.store, self.max_steps, self.step_cost = memory.store, max_steps, step_cost
        self.points, self.max_tokens = points, max_tokens
        self._empty: Dict[str, float] = {}
        self._query: Dict[str, Tensor] = {}
        self.passes = 0  # sequences sent through the LM; a backward pass counts as two more

    def queries(self, targets: Sequence[Target]) -> Dict[str, Tensor]:
        new = [t for t in targets if t.target_id not in self._query]
        if new:
            for t, q in zip(new, self.memory.enc.pooled([self.prompter.meta(t) for t in new])):
                self._query[t.target_id] = q
        return self._query

    @torch.no_grad()
    def rollout(self, policy: Optional[ActorCritic], targets: Sequence[Target], greedy: bool, rng: torch.Generator) -> List[Episode]:
        """`policy=None` searches uniformly at random and never stops early."""
        eps = [Episode(t) for t in targets]
        q = self.queries(targets)
        for step in range(self.max_steps):
            live = [e for e in eps if not e.done]
            if not live:
                break
            if policy is None:
                acts = torch.randint(0, STOP, (len(live),), generator=rng).tolist()
            else:
                dev = next(policy.parameters()).device
                logits = policy(*observe(self.store, q, [(e.target, e.items, step) for e in live], dev))[0].cpu()
                acts = (logits.argmax(-1) if greedy else torch.multinomial(logits.softmax(-1), 1, generator=rng)[:, 0]).tolist()
            for e, a in zip(live, acts):
                e.act(self.store, a)
        return eps

    def evaluate(self, contexts: Sequence[Tuple[Target, List[int]]], credits: bool) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Gain over no context and per-item credits, both in nats per target token."""
        built = [self.prompter.build(t) for t, _ in contexts]
        gain, credit = np.zeros(len(contexts)), [np.zeros(len(items)) for _, items in contexts]
        todo = {t.target_id: r for r, (t, _) in enumerate(contexts) if t.target_id not in self._empty}
        with torch.no_grad():
            rows = list(todo.values())
            for part in token_batches([len(built[r][0]) for r in rows], 2 * self.max_tokens):
                part = [rows[i] for i in part]
                nll = self.lm.nll([built[r][0] for r in part], [built[r][1] for r in part])
                self.passes += len(part)
                for r, x in zip(part, nll.tolist()):
                    self._empty[contexts[r][0].target_id] = x
        full = [r for r, (_, items) in enumerate(contexts) if items]
        for part in token_batches([len(built[r][0]) for r in full], self.max_tokens):
            part = [full[i] for i in part]
            ids, n = [built[r][0] for r in part], [built[r][1] for r in part]
            with torch.no_grad():
                mem, gates = self.memory(self.bridge, [contexts[r][0] for r in part], [(contexts[r][1], contexts[r][0].ts) for r in part])
                nll = self.lm.nll(ids, n, self.bridge, mem, gates).tolist()
            self.passes += len(part)
            for r, x, k in zip(part, nll, n):
                gain[r] = (self._empty[contexts[r][0].target_id] - x) / k
            if credits:
                c = gate_path_credit(self.lm, self.bridge, ids, n, mem, gates, self.points).cpu().numpy()
                self.passes += 3 * self.points * len(part)
                for j, r in enumerate(part):
                    credit[r] = c[j, : len(contexts[r][1])] / n[j]
        return gain, credit


    def turn_gains(self, eps: Sequence[Episode], final: np.ndarray) -> List[np.ndarray]:
        """Exact gain added by each action. Gates are recomputed for every prefix of the pool."""
        where, contexts = {}, []
        for e in eps:
            for s in range(1, len(e.actions)):
                key = (e.target.target_id, tuple(e.before(s)))
                if key[1] and key not in where:
                    where[key] = len(contexts)
                    contexts.append((e.target, list(key[1])))
        g = self.evaluate(contexts, credits=False)[0] if contexts else np.zeros(0)
        out = []
        for e, last in zip(eps, final):
            prefix = [0.0] + [g[where[k]] if (k := (e.target.target_id, tuple(e.before(s))))[1] else 0.0 for s in range(1, len(e.actions))]
            out.append(np.diff(np.append(prefix, last)))
        return out

    def sweep(self, states: Sequence[Tuple[Target, List[int]]]) -> np.ndarray:
        """First-order value of every search at each state: d log p / d gate of the items it would add.

        Candidate gates sit at 0, so the LM runs at the current state and one backward pass covers all
        searches. Nats per target token, before calibration.
        """
        found = [[run_search(self.store, t, items, a) for a in range(STOP)] for t, items in states]
        pools = [items + sorted({i for f in fs for i in f}) for (_, items), fs in zip(states, found)]
        built = [self.prompter.build(t) for t, _ in states]
        out = np.zeros((len(states), STOP + 1))
        for part in token_batches([len(b[0]) for b in built], self.max_tokens):
            with torch.no_grad():
                mem, gates = self.memory(self.bridge, [states[r][0] for r in part], [(pools[r], states[r][0].ts) for r in part])
            if not mem.shape[1]:
                continue
            have = torch.tensor([[j < len(states[r][1]) for j in range(mem.shape[1])] for r in part], device=gates.device)
            g = (gates * have).requires_grad_(True)
            nll = self.lm.nll([built[r][0] for r in part], [built[r][1] for r in part], self.bridge, mem, g).sum()
            slope = (-torch.autograd.grad(nll, g)[0] * gates).cpu().numpy()
            self.passes += 3 * len(part)
            for j, r in enumerate(part):
                at = {i: slope[j, c] / built[r][1] for c, i in enumerate(pools[r])}
                out[r, :STOP] = [sum(at[i] for i in f) for f in found[r]]
        return out


def step_returns(env: SearchEnv, e: Episode, credit: np.ndarray) -> np.ndarray:
    """Return-to-go of each action: credits of items found from that step on, minus search costs."""
    r = np.zeros(len(e.actions))
    np.add.at(r, np.asarray(e.item_step, dtype=int), credit)
    r -= env.step_cost * (np.asarray(e.actions) != STOP)
    return r[::-1].cumsum()[::-1]


def train_agent(env: SearchEnv, targets: Sequence[Target], method: str, *, updates: int = 150, batch: int = 8, group: int = 6,
                lr: float = 3e-4, on_update: Optional[Callable[[ActorCritic, int], None]] = None, entropy: float = 0.01, mix: float = 0.25, seed: int = 0, max_passes: Optional[int] = None,
                ) -> Tuple[ActorCritic, List[Dict[str, float]]]:
    """`max_passes` stops every method at the same amount of forecaster compute."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    torch.manual_seed(seed)
    rng, pick = torch.Generator().manual_seed(seed), np.random.default_rng(seed)
    policy = ActorCritic(env.store.emb.shape[1], env.max_steps).to(env.lm.device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    scale, slope_xy, slope_xx, log = None, 0.0, 1e-12, []
    env.passes, started = 0, time.time()
    for u in range(updates):
        if max_passes is not None and env.passes >= max_passes:
            break
        chosen = [targets[i] for i in pick.integers(0, len(targets), batch) for _ in range(group)]
        eps = env.rollout(policy, chosen, greedy=False, rng=rng)
        gain, credit = env.evaluate([(e.target, e.items) for e in eps], credits=method == "gate_path")
        cost = [env.step_cost * (np.array(e.actions) != STOP) for e in eps]
        total = gain - np.array([c.sum() for c in cost])
        by_group = total.reshape(batch, group)
        centred = (by_group - by_group.mean(1, keepdims=True)).reshape(-1) * group / (group - 1)
        added = env.turn_gains(eps, gain) if method in ("turn_gain", "gate_sweep") else None

        rows = [(i, s) for i, e in enumerate(eps) for s in range(len(e.actions))]
        views = [(eps[i].target, eps[i].before(s), s) for i, s in rows]
        acts = np.array([eps[i].actions[s] for i, s in rows])
        whole = np.array([centred[i] for i, _ in rows])
        logits, value = policy(*observe(env.store, env.queries(chosen), views, env.lm.device))
        logp = logits.log_softmax(-1)
        as_t = lambda x: torch.tensor(np.asarray(x), device=logp.device, dtype=torch.float32)
        # One running scale for all groups. Dividing by each group's own spread would blow up noise
        # on targets where context does not matter.
        spread = float(np.std(total)) + 1e-8
        scale = spread if scale is None else 0.95 * scale + 0.05 * spread

        if method == "group":
            adv, loss = whole / scale, 0.0
        else:
            if method == "gate_path":
                rtg = np.concatenate([step_returns(env, e, c) for e, c in zip(eps, credit)])
            else:
                rtg = np.concatenate([(a - c)[::-1].cumsum()[::-1] for a, c in zip(added, cost)])
            guess = np.zeros((len(rows), STOP + 1))
            if method == "gate_sweep":
                unique = {}
                for t, items, _ in views:
                    unique.setdefault((t.target_id, tuple(items)), (len(unique), t, items))
                sweep = env.sweep([(t, items) for _, t, items in unique.values()])
                raw = np.clip(sweep[[unique[(t.target_id, tuple(items))][0] for t, items, _ in views]], -10 * scale, 10 * scale)
                # Fitted on earlier updates only, so the coefficient does not depend on this batch.
                guess = max(0.0, slope_xy / slope_xx) * raw
                x, y = raw[np.arange(len(rows)), acts], np.concatenate(added)
                slope_xy, slope_xx = 0.9 * slope_xy + float(x @ y), 0.9 * slope_xx + float(x @ x)
                guess[:, :STOP] -= env.step_cost
            left = (rtg - guess[np.arange(len(rows)), acts]) / scale
            adv = left - value.detach().cpu().numpy()
            if method == "gate_path":
                adv = (1 - mix) * adv + mix * whole / scale
            loss = 0.5 * F.smooth_l1_loss(value, as_t(left)) - (logp.exp() * as_t(guess / scale)).sum() / len(eps)
        ent = -(logp.exp() * logp).sum(-1).mean()
        chosen_logp = logp[torch.arange(len(rows), device=logp.device), torch.tensor(acts, device=logp.device)]
        loss = loss - (as_t(np.clip(adv, -5, 5)) * chosen_logp).sum() / len(eps) - entropy * ent
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        log.append({"update": u + 1, "return": float(total.mean()), "gain": float(gain.mean()), "entropy": float(ent.detach()),
                    "searches": float(np.mean([sum(a != STOP for a in e.actions) for e in eps])),
                    "passes": env.passes, "minutes": round((time.time() - started) / 60, 2)})
        if on_update is not None:
            on_update(policy, env.passes)
        if (u + 1) % 10 == 0:
            logger.info("%s seed %d | %s", method, seed, {k: round(v, 5) for k, v in log[-1].items()})
    return policy, log


def describe(eps: Sequence[Episode]) -> Dict[str, Any]:
    counts = np.bincount([a for e in eps for a in e.actions], minlength=STOP + 1)
    names = [f"{s}/{int(d)}d/{'similar' if q else 'newest'}" for s, d, q in SEARCHES] + ["stop"]
    return {"items": float(np.mean([len(e.items) for e in eps])),
            "actions": {n: round(float(c) / max(1, counts.sum()), 3) for n, c in zip(names, counts) if c}}


