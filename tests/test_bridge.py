import json

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen3_5")

from bridge_toy import tiny_lm, toy_world  # noqa: E402
from slf.bridge.agent import METHODS, ActorCritic, Episode, SearchEnv, STOP, observe, run_search, step_returns, train_agent  # noqa: E402
from slf.bridge.credit import gate_path_credit, path_points, removal_credit, shapley_credit  # noqa: E402
from slf.bridge.model import BridgeConfig, ContextBridge, default_layers  # noqa: E402
from slf.bridge.store import (  # noqa: E402
    DAY, EventStore, assert_no_leak, build_store, build_targets, end_of_eastern_day, split_of, utc_seconds,
)
from slf.bridge.train import cluster_ratio_ci, score_arm, train_bridge  # noqa: E402


@pytest.fixture(scope="module")
def world():
    return toy_world(days=100)


@pytest.fixture(scope="module")
def lm():
    return tiny_lm()


def open_bridge(gate=1.0):
    torch.manual_seed(1)
    bridge = ContextBridge(BridgeConfig(64, 32, (1, 2), dim=32, heads=4, latents=2, dropout=0.0)).eval()
    for c in bridge.cross.values():
        c.gate.data.fill_(gate)
        c.out.weight.data.mul_(5)
    return bridge


def example(world, n=3):
    store, prompter, memory, train, _ = world
    ts = train[:n]
    built = [prompter.build(t) for t in ts]
    return ts, [b[0] for b in built], [b[1] for b in built], [(store.fixed_pool(t.ts)[: 6 + j], t.ts) for j, t in enumerate(ts)]


# --- leakage -------------------------------------------------------------------------------------
def test_dated_items_wait_for_the_end_of_the_eastern_day():
    # 9:30 pm ET on Jan 5 is Jan 6 in UTC; news dated Jan 5 must still be hidden, Jan 4 visible.
    ts = utc_seconds("2026-01-06T02:30:00Z")
    assert end_of_eastern_day("2026-01-05") > ts >= end_of_eastern_day("2026-01-04")
    assert end_of_eastern_day("2026-07-04") == utc_seconds("2026-07-05T04:00:00Z")  # daylight time


def test_store_hides_future_items_and_fresh_posts():
    social = pd.DataFrame({
        "post_id": ["ts_1", "ts_2", "ts_3", "ts_4"], "platform": "TRUTH_SOCIAL",
        "created_at_utc": ["2026-01-05T10:00:00Z", "2026-01-05T14:30:00Z", "2026-01-05T16:00:00Z", "2026-01-05T09:00:00Z"],
        "text": ["old post", "posted half an hour ago", "future post", '"@someone: not his words'],
    })
    news = pd.DataFrame({"headline_id": ["a", "b"], "date_iso": ["2026-01-04", "2026-01-05"], "text": ["yesterday", "today"]})
    store = build_store(social, news, None, [])
    ts = utc_seconds("2026-01-05T15:00:00Z")
    assert {store.item_id[i] for i in store.fixed_pool(ts)} == {"ts_1", "a"}
    with pytest.raises(AssertionError):
        assert_no_leak(store, range(len(store)), ts)


def test_targets_drop_repeats_short_posts_and_the_release_buffer():
    long = "we are going to put very large tariffs on foreign steel starting next monday"
    social = pd.DataFrame({
        "post_id": list("abcde"), "platform": "TRUTH_SOCIAL",
        "created_at_utc": ["2025-01-01T10:00:00Z", "2025-01-02T10:00:00Z", "2025-01-03T10:00:00Z", "2026-02-20T10:00:00Z", "2025-08-01T00:00:00Z"],
        "text": [long, long + " believe me", "thank you", "the buffer around the model release is never used here", "a completely different message about energy prices and gasoline"],
    })
    targets, stats = build_targets(social)
    assert [(t.target_id, t.split) for t in targets] == [("a", "encoder"), ("e", "agent")]
    assert (stats["near_duplicate"], stats["short"], stats["outside_splits"]) == (1, 1, 1)
    assert split_of(utc_seconds("2026-03-03T00:00:00Z")) == "test"


def test_agent_observation_never_contains_the_post(world):
    store, _, _, train, _ = world
    t = train[0]
    q = {t.target_id: torch.zeros(32)}
    a = observe(store, q, [(t, [1, 2], 0)], "cpu")
    b = observe(store, q, [(type(t)(t.target_id, t.ts, "something else", t.split), [1, 2], 0)], "cpu")
    assert all(torch.equal(x, y) for x, y in zip(a, b))


# --- model ---------------------------------------------------------------------------------------
def test_new_bridge_and_zero_gates_leave_the_lm_unchanged(world, lm):
    ts, ids, n, pools = example(world)
    base = lm.nll(ids, n)
    fresh = ContextBridge(BridgeConfig(64, 32, (1, 2), dim=32, heads=4, latents=2)).eval()
    mem, gates = world[2](fresh, ts, pools)
    assert torch.allclose(gates[gates > 0], torch.tensor(0.5))
    assert torch.equal(lm.nll(ids, n, fresh, mem, gates), base)
    opened = open_bridge()
    mem, gates = world[2](opened, ts, pools)
    assert not torch.allclose(lm.nll(ids, n, opened, mem, gates), base, atol=1e-3)
    assert torch.equal(lm.nll(ids, n, opened, mem, torch.zeros_like(gates)), base)


def test_scores_do_not_depend_on_batching(world, lm):
    ts, ids, n, pools = example(world)
    bridge, memory = open_bridge(), world[2]
    together = lm.nll(ids, n, bridge, *memory(bridge, ts, pools))
    alone = torch.cat([lm.nll([i], [k], bridge, *memory(bridge, [t], [p])) for t, i, k, p in zip(ts, ids, n, pools)])
    assert torch.allclose(together, alone, atol=1e-3)


def test_recomputing_layers_saves_memory_and_keeps_gradients(world, lm, monkeypatch):
    ts, ids, n, pools = example(world)

    def run(forecaster):
        bridge, held = open_bridge(), [0]
        mem, gates = world[2](bridge, ts, pools)

        def pack(x):
            held[0] += x.numel()
            return x

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            nll = forecaster.nll(ids, n, bridge, mem, gates).sum()
        nll.backward()
        return nll.item(), torch.cat([p.grad.flatten() for p in bridge.parameters() if p.grad is not None]), held[0]

    from slf.bridge import model
    value, grad, small = run(lm)
    monkeypatch.setattr(model, "_recompute_in_backward", lambda f: f)
    plain_value, plain_grad, big = run(tiny_lm())
    assert value == pytest.approx(plain_value, abs=1e-4)
    assert torch.allclose(grad, plain_grad, atol=1e-4, rtol=1e-3)
    assert small < 0.7 * big


def test_default_layers_skip_the_last_one():
    types = (["linear_attention"] * 3 + ["full_attention"]) * 8
    assert default_layers(types) == (7, 15, 19, 27)


# --- credit --------------------------------------------------------------------------------------
def test_path_credits_sum_to_the_gain(world, lm):
    ts, ids, n, pools = example(world)
    bridge = open_bridge()
    mem, gates = world[2](bridge, ts, pools)
    gain = lm.nll(ids, n) - lm.nll(ids, n, bridge, mem, gates)
    credit = gate_path_credit(lm, bridge, ids, n, mem, gates, points=12)
    assert gain.abs().min() > 0.01
    assert torch.allclose(credit.sum(1), gain.detach(), atol=0.02 * float(gain.detach().abs().max()))
    assert torch.all(credit[gates == 0] == 0)
    a, w = path_points(8)
    assert abs(w.sum() - 1) < 1e-3 and abs((a * w).sum() - 0.5) < 1e-3


def test_removal_credit_matches_dropping_one_gate(world, lm):
    ts, ids, n, pools = example(world, 1)
    bridge = open_bridge()
    mem, gates = world[2](bridge, ts, pools)
    got = removal_credit(lm, bridge, ids[0], n[0], mem, gates)
    g = gates.clone()
    g[0, 2] = 0
    want = lm.nll(ids, n, bridge, mem, g) - lm.nll(ids, n, bridge, mem, gates)
    assert torch.allclose(got[2], want[0], atol=1e-3)


def test_shapley_credit_sums_to_the_gain_and_splits_copies(world, lm):
    ts, ids, n, _ = example(world, 1)
    bridge = open_bridge()
    mem, gates = world[2](bridge, ts, [(world[0].fixed_pool(ts[0].ts)[:4], ts[0].ts)])
    mem[:, 1], gates[:, 1] = mem[:, 0], gates[:, 0]  # item 1 becomes an exact copy of item 0
    c = shapley_credit(lm, bridge, ids[0], n[0], mem, gates, orders=24)
    gain = lm.nll(ids, n) - lm.nll(ids, n, bridge, mem, gates)
    assert torch.allclose(c.sum(), gain[0], atol=1e-2)
    path = gate_path_credit(lm, bridge, ids, n, mem, gates, points=12)[0]
    assert path[0] == pytest.approx(float(path[1]), abs=1e-3)


def test_turn_gains_are_exact_and_add_up(world, lm):
    env = SearchEnv(lm, open_bridge(), world[2], world[1], max_steps=3)
    eps = env.rollout(None, world[3][:3], greedy=False, rng=torch.Generator().manual_seed(3))
    final, _ = env.evaluate([(e.target, e.items) for e in eps], credits=False)
    added = env.turn_gains(eps, final)
    assert np.allclose([a.sum() for a in added], final)
    first, _ = env.evaluate([(eps[0].target, eps[0].before(1))], credits=False)
    assert added[0][0] == pytest.approx(first[0], abs=1e-5)


def test_sweep_matches_a_tiny_step_on_the_gates(world, lm):
    bridge, (store, prompter, memory, train, _) = open_bridge(), world
    env = SearchEnv(lm, bridge, memory, prompter, max_steps=3)
    t = train[0]
    have = run_search(store, t, [], 0)
    values = env.sweep([(t, have)])[0]
    found = [run_search(store, t, have, a) for a in range(STOP)]
    pool = have + sorted({i for f in found for i in f})
    mem, gates = memory(bridge, [t], [(pool, t.ts)])
    ids, n, _ = prompter.build(t)
    base = gates * torch.tensor([[i in have for i in pool]])
    a = max(range(STOP), key=lambda k: abs(values[k]))
    step = 1e-2 * gates * torch.tensor([[i in found[a] for i in pool]])
    slope = float(lm.nll([ids], [n], bridge, mem, base) - lm.nll([ids], [n], bridge, mem, base + step)) / 1e-2 / n
    assert values[a] == pytest.approx(slope, rel=0.1) and values[STOP] == 0


def test_step_returns_credit_only_the_search_and_what_follows(world):
    env = SearchEnv.__new__(SearchEnv)
    env.step_cost = 0.1
    e = Episode(world[3][0], items=[5, 6, 7], item_step=[0, 0, 1], actions=[3, 4, STOP])
    assert np.allclose(step_returns(env, e, np.array([1.0, 2.0, 4.0])), [6.8, 3.9, 0.0])


# --- training ------------------------------------------------------------------------------------
def test_cluster_ci_is_a_ratio_of_totals():
    ci = cluster_ratio_ci(np.array([1.0, 3.0]), np.array([10.0, 10.0]), ["a", "b"])
    assert ci["gain_bpb"] == pytest.approx(0.2) and ci["lo"] <= 0.2 <= ci["hi"] and ci["days"] == 2


def test_training_resumes_and_agents_run(world, lm, tmp_path):
    store, prompter, memory, train, val = world
    kw = dict(layers=(1, 2), lm_dim=64, dim=32, heads=4, latents=2, step_examples=16, eval_every=2)
    torch.manual_seed(0)
    train_bridge(lm, prompter, memory, train[:64], val[:8], tmp_path / "full", epochs=2, **kw)
    done = json.loads((tmp_path / "full/summary.json").read_text())
    assert done["steps"] == 8 and [h["step"] for h in done["history"]] == [2, 4, 6, 8]
    (tmp_path / "full/summary.json").unlink()
    again = train_bridge(lm, prompter, memory, train[:64], val[:8], tmp_path / "full", epochs=2, **kw)
    assert again["best_val_bpb"] == done["best_val_bpb"]  # nothing left to do after a resume
    bridge = open_bridge()
    bits, nb = score_arm(lm, prompter, val[:5], bridge=bridge, memory=memory, pool=lambda t: (store.fixed_pool(t.ts), t.ts))
    assert bits.shape == nb.shape == (5,) and (bits > 0).all()
    env = SearchEnv(lm, bridge, memory, prompter, max_steps=3)
    for method in METHODS:
        policy, log = train_agent(env, train, method, updates=2, batch=2, group=3)
        assert isinstance(policy, ActorCritic) and np.isfinite(log[-1]["return"]) and log[-1]["passes"] > 0
    eps = env.rollout(policy, val[:3], greedy=True, rng=torch.Generator())
    for e in eps:
        assert_no_leak(store, e.items, e.target.ts)
        assert len(e.items) == len(set(e.items))
    assert DAY == 86400.0
