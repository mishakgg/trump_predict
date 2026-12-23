"""Train the gated context encoder on single posts, and score every arm on the same targets."""

from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import torch

from slf.bridge.model import BridgeConfig, ContextBridge, FrozenForecaster, load_bridge, save_bridge
from slf.bridge.store import EventStore, Target, assert_no_leak, wrong_time
from slf.data.build_corpus import format_context_header
from slf.header_budget import encode_speech_prefix

logger = logging.getLogger(__name__)
Pool = Tuple[List[int], float]  # item indices and the reference time their ages are measured from


class Batch(NamedTuple):
    ids: List[List[int]]
    n_target: List[int]
    n_bytes: List[int]


class Prompter:
    """Prompts in the SFT layout: event header, optional items as text, `[TRUMP]: `, the post."""

    def __init__(self, tokenizer: Any, store: EventStore, genre: str = "TRUTH_SOCIAL_DAILY", max_target: int = 256) -> None:
        self.tok, self.store, self.genre, self.max_target = tokenizer, store, genre, max_target

    def meta(self, t: Target) -> str:
        stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t.ts))
        return format_context_header(stamp[:10], stamp, self.genre, "Truth Social", "Truth Social Post", [])

    def build(self, t: Target, text_items: Sequence[int] = (), max_header: int = 640) -> Tuple[List[int], int, int]:
        header = self.meta(t)
        if text_items:
            header = header.replace("<NO_RECENT_POSTS>", "\n".join(self.store.lines(text_items)))
        prefix = encode_speech_prefix(self.tok, header, max_header)
        y = [int(i) for i in self.tok.encode(t.text, add_special_tokens=False)][: self.max_target]
        n_bytes = len(self.tok.decode(y).encode("utf-8"))
        return prefix + y, len(y), n_bytes


def recent_posts(store: EventStore, ts: float, k: int = 8) -> List[int]:
    return store.search("post", ts, 14.0, k)


class Memory:
    """Encodes pools for the bridge. The query is the event header, never the target."""

    def __init__(self, store: EventStore, text_encoder: Any, prompter: Prompter) -> None:
        self.store, self.enc, self.prompter = store, text_encoder, prompter

    def __call__(self, bridge: ContextBridge, targets: Sequence[Target], pools: Sequence[Pool]) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = next(bridge.parameters()).device
        for t, (idx, ref) in zip(targets, pools):
            assert_no_leak(self.store, idx, min(ref, t.ts))
        flat = [i for idx, _ in pools for i in idx]
        width = max((len(idx) for idx, _ in pools), default=0)
        if not flat:
            return torch.zeros(len(pools), 0, bridge.cfg.latents, bridge.cfg.dim, device=dev), torch.zeros(len(pools), 0, device=dev)
        tokens, mask = self.enc.tokens([self.store.text[i] for i in flat])
        ages = np.concatenate([self.store.age_hours(idx, ref) for idx, ref in pools])
        item_mask = torch.tensor([[j < len(idx) for j in range(width)] for idx, _ in pools], device=dev)
        query = self.enc.pooled([self.prompter.meta(t) for t in targets])
        return bridge.encode(
            tokens.to(dev), mask.to(dev), torch.tensor(self.store.source[flat], device=dev),
            torch.tensor(ages, device=dev, dtype=torch.float32), query.to(dev), item_mask,
        )


def token_batches(lengths: Sequence[int], max_tokens: int, order: Optional[Sequence[int]] = None) -> List[List[int]]:
    """Group indices of similar length so each padded batch holds at most `max_tokens`."""
    todo = sorted(order if order is not None else range(len(lengths)), key=lambda i: lengths[i])
    out: List[List[int]] = []
    for i in todo:
        if out and lengths[i] * (len(out[-1]) + 1) <= max_tokens and len(out[-1]) < 32:
            out[-1].append(i)
        else:
            out.append([i])
    return out


def cluster_ratio_ci(gain: np.ndarray, n_bytes: np.ndarray, clusters: Sequence[str], n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """Gain in bits per byte (total bits / total bytes) with a 95% CI that resamples whole days."""
    _, code = np.unique(np.asarray(clusters), return_inverse=True)
    g, b = np.bincount(code, gain), np.bincount(code, n_bytes)
    pick = np.random.default_rng(seed).integers(0, len(g), (n_boot, len(g)))
    boot = g[pick].sum(1) / b[pick].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"gain_bpb": float(g.sum() / b.sum()), "lo": float(lo), "hi": float(hi), "days": int(len(g)), "n": int(len(gain))}


@torch.no_grad()
def score_arm(
    lm: FrozenForecaster, prompter: Prompter, targets: Sequence[Target], *,
    text: Optional[Callable[[Target], Sequence[int]]] = None, max_header: int = 640,
    bridge: Optional[ContextBridge] = None, memory: Optional[Memory] = None,
    pool: Optional[Callable[[Target], Pool]] = None, max_tokens: int = 8192,
) -> Tuple[np.ndarray, np.ndarray]:
    """(bits, bytes) per target for one arm."""
    built = [prompter.build(t, text(t) if text else (), max_header) for t in targets]
    bits = np.zeros(len(targets))
    for part in token_batches([len(b[0]) for b in built], max_tokens):
        mem = gates = None
        if bridge is not None:
            mem, gates = memory(bridge, [targets[i] for i in part], [pool(targets[i]) for i in part])
        nll = lm.nll([built[i][0] for i in part], [built[i][1] for i in part], bridge, mem, gates)
        bits[part] = nll.double().cpu().numpy() / math.log(2)
    return bits, np.array([b[2] for b in built], dtype=np.float64)


def wrong_pool(store: EventStore, t: Target) -> Pool:
    """Fixed pool from an earlier, unrelated moment, with ages measured from that moment."""
    seed = int.from_bytes(t.target_id.encode()[-6:], "big")
    ref = wrong_time(t.ts, np.random.default_rng(seed))
    return store.fixed_pool(ref), ref


def train_bridge(
    lm: FrozenForecaster, prompter: Prompter, memory: Memory, train: Sequence[Target], val: Sequence[Target],
    out: Path, *, layers: Sequence[int], lm_dim: int, placebo: bool = False, epochs: int = 2, step_examples: int = 48,
    path_prob: float = 0.25, lr: float = 3e-4, gate_lr: float = 3e-3, max_tokens: int = 4096, eval_every: int = 50, text_prob: float = 0.5,
    seed: int = 0, dim: int = 512, latents: int = 8, heads: int = 8, dropout: float = 0.1,
) -> Dict[str, Any]:
    """`placebo` trains on contexts from unrelated moments: same parameters, no usable information.

    What the real encoder gains over the placebo is due to context, not to extra trainable weights.
    Resumes from `out/last.pt`; the best checkpoint on `val` is `out/best.pt`.
    """
    out.mkdir(parents=True, exist_ok=True)
    store = memory.store
    if (out / "summary.json").exists():
        return json.loads((out / "summary.json").read_text())
    torch.manual_seed(seed)
    cfg = BridgeConfig(lm_dim, memory.enc.dim, tuple(layers), dim, heads, latents, dropout)
    bridge = ContextBridge(cfg).to(lm.device)
    per_epoch = math.ceil(len(train) / step_examples)
    total = epochs * per_epoch
    warm = max(1, min(40, total // 10))
    step, best, history, spent, opt_state = 0, float("inf"), [], 0.0, None
    if (out / "last.pt").exists():
        bridge, blob = load_bridge(out / "last.pt", lm.device)
        step, best, history, spent, opt_state = (blob[k] for k in ("step", "best", "history", "spent", "opt"))
        logger.info("resumed at step %d of %d", step, total)
    is_gate = lambda name: name.endswith(".gate")
    opt = torch.optim.AdamW([
        {"params": [p for n, p in bridge.named_parameters() if not is_gate(n)], "lr": lr, "weight_decay": 0.01},
        {"params": [p for n, p in bridge.named_parameters() if is_gate(n)], "lr": gate_lr, "weight_decay": 0.0},
    ])
    if opt_state:
        opt.load_state_dict(opt_state)
    base_lrs = (lr, gate_lr)

    def set_lr(s: int) -> None:
        scale = min((s + 1) / warm, 0.1 + 0.45 * (1 + math.cos(math.pi * min(1.0, s / total))))
        for group, base in zip(opt.param_groups, base_lrs):
            group["lr"] = base * scale

    def draw(t: Target, rng: np.random.Generator) -> Pool:
        ref = wrong_time(t.ts, rng) if placebo else t.ts
        return store.random_pool(ref, rng), ref

    val_pool = (lambda t: wrong_pool(store, t)) if placebo else (lambda t: (store.fixed_pool(t.ts), t.ts))
    started = time.time()
    while step < total:
        epoch, k = divmod(step, per_epoch)
        order = np.random.default_rng([seed, epoch]).permutation(len(train))
        idx = order[k * step_examples : (k + 1) * step_examples]
        rng = np.random.default_rng([seed, 1, step])
        batch = [train[i] for i in idx]
        pools = [draw(t, rng) for t in batch]
        built = [prompter.build(t, recent_posts(store, t.ts) if rng.random() < text_prob else ()) for t in batch]
        n_tok = sum(b[1] for b in built)
        bridge.train()
        loss = 0.0
        for part in token_batches([len(b[0]) for b in built], max_tokens):
            mem, gates = memory(bridge, [batch[i] for i in part], [pools[i] for i in part])
            # Sometimes scale all gates down, so the credit path runs through states seen in training.
            u = torch.tensor(rng.random((len(part), 2)), device=gates.device, dtype=gates.dtype)
            gates = gates * torch.where(u[:, :1] < path_prob, torch.expm1(6 * u[:, 1:]) / math.expm1(6), 1.0)
            nll = lm.nll([built[i][0] for i in part], [built[i][1] for i in part], bridge, mem, gates).sum() / n_tok
            if nll.requires_grad:
                nll.backward()
            loss += float(nll.detach())
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        set_lr(step)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 10 == 0:
            logger.info("step %d/%d | loss %.4f | %.1f min", step, total, loss, (time.time() - started) / 60)
        if step % eval_every == 0 or step == total:
            bridge.eval()
            bits, nb = score_arm(lm, prompter, val, bridge=bridge, memory=memory, pool=val_pool, max_tokens=2 * max_tokens)
            bpb = float(bits.sum() / nb.sum())
            layer_gates = {i: round(float(torch.tanh(c.gate)), 4) for i, c in bridge.cross.items()}
            history.append({"step": step, "train_loss": loss, "val_bpb": bpb, "layer_gates": layer_gates})
            logger.info("VAL step %d | bpb %.5f | layer gates %s", step, bpb, layer_gates)
            if bpb < best:
                best = bpb
                save_bridge(out / "best.pt", bridge, step=step, val_bpb=bpb)
            save_bridge(out / "last.pt", bridge, opt=opt.state_dict(), step=step, best=best, history=history,
                        spent=spent + time.time() - started)
    summary = {"placebo": placebo, "steps": total, "best_val_bpb": best, "history": history, "layers": list(layers),
               "n_train": len(train), "n_params": sum(p.numel() for p in bridge.parameters()),
               "minutes": round((spent + time.time() - started) / 60, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary
