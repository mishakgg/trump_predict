"""Phrase memory counts against a brute-force count, and mixtures fitted on validation speeches only."""

from __future__ import annotations

import numpy as np
import pytest

from slf.eval.token_mix import ORDERS, PhraseMemory, combine, em_weights, fit_mixture, memory_probability


def brute(streams, ctx, tok):
    c = f = 0
    for ids, turn in streams:
        for i in range(len(ids) - len(ctx)):
            if turn[i] == turn[i + len(ctx)] and list(ids[i : i + len(ctx)]) == list(ctx):
                c += 1
                f += ids[i + len(ctx)] == tok
    return c, f


def test_counts_match_brute_force():
    rng = np.random.default_rng(0)
    make = lambda n: (rng.integers(0, 3, n), np.sort(rng.integers(0, 4, n)))
    streams = [make(80), make(60)]
    ids, turn = make(50)
    c, f = PhraseMemory(streams).counts(ids, turn)
    for k, n in enumerate(ORDERS):
        for i in range(len(ids)):
            want = brute(streams, ids[i - n : i], ids[i]) if i >= n and turn[i - n] == turn[i] else (0, 0)
            assert (c[k, i], f[k, i]) == want


def test_empty_memory_gives_the_uniform_probability():
    c, f = PhraseMemory([]).counts(np.arange(5), np.zeros(5, int))
    p, longest = memory_probability(c, f, vocab=10)
    assert np.allclose(p, 0.1) and (longest == 0).all()


def test_memory_probabilities_sum_to_one_over_the_vocabulary():
    rng = np.random.default_rng(1)
    mem = PhraseMemory([(rng.integers(0, 6, 300), np.zeros(300, int))])
    ctx = rng.integers(0, 6, 5)
    total = 0.0
    for t in range(6):
        c, f = mem.counts(np.r_[ctx, t], np.zeros(6, int))
        total += memory_probability(c, f, vocab=6)[0][-1]
    assert total == pytest.approx(1.0)


def test_repeated_phrase_is_recognised():
    phrase = np.arange(100, 120)
    c, f = PhraseMemory([(phrase, np.zeros(20, int))] * 3).counts(phrase, np.zeros(20, int))
    p, longest = memory_probability(c, f)
    assert p[-1] > 0.99 and longest[-1] == len(ORDERS) and longest[0] == 0


def test_em_finds_the_best_weight():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 1, (5000, 2))
    w = em_weights(p, n_iter=2000)
    grid = np.linspace(0, 1, 1001)
    best = grid[np.argmax([np.log(p @ [g, 1 - g]).mean() for g in grid])]
    assert w[0] == pytest.approx(best, abs=0.01) and w.sum() == pytest.approx(1)


def test_small_buckets_use_the_shared_weights():
    p = np.random.default_rng(0).uniform(0.01, 1, (3000, 2))
    w = fit_mixture(p, np.r_[np.zeros(2990, int), np.ones(10, int)], 3)
    assert np.allclose(w[1], em_weights(p)) and np.allclose(w[2], w[1]) and not np.allclose(w[0], w[1])


def fake(seed, docs, good):
    rng = np.random.default_rng(seed)
    return {d: {"ids": np.arange(400), "turn": np.zeros(400, int), "p": np.where(np.arange(400) % 2 == good, 0.8, 0.05) * rng.uniform(0.9, 1, 400), "bytes": 1600.0,
                "day": "2026-01-01", "genre": "RALLY"} for d in docs}


def test_combine_uses_validation_speeches_for_weights_and_others_for_scores():
    docs = [f"v{i}" for i in range(6)] + [f"t{i}" for i in range(8)]
    m = {"a": fake(0, docs, 0), "b": fake(1, docs, 1)}
    r = combine(m, {d for d in docs if d[0] == "v"}, {})
    assert (r["validation_speeches"], r["test_speeches"]) == (6, 8)
    assert r["arms"]["all models"]["gain_over_best_model"][1] > 0
    broken = {k: {d: ({**x, "p": x["p"] * 0.5} if d[0] == "t" else x) for d, x in v.items()} for k, v in m.items()}
    r2 = combine(broken, {d for d in docs if d[0] == "v"}, {})
    assert r2["arms"]["all models"]["weights"] == r["arms"]["all models"]["weights"]
    assert r2["arms"]["a"]["bits_per_byte"][0] == pytest.approx(r["arms"]["a"]["bits_per_byte"][0] + 400 / 1600, abs=1e-4)


def test_late_transcripts_leave_out_recent_speeches(monkeypatch, tmp_path):
    from slf.eval import token_losses, token_mix

    phrase = list(range(100, 130))
    rows = [{"doc_id": "train", "speech_date": "2025-01-01", "ids": [1, 2, 3]}, {"doc_id": "recent", "speech_date": "2026-05-30", "ids": phrase}]
    monkeypatch.setattr(token_losses, "load_speeches", lambda path: [r for r in rows if (r["doc_id"] == "train") == (path == "a")])
    monkeypatch.setattr(token_losses, "trump_tokens", lambda tok, r: {"ids": r["ids"], "at": np.arange(len(r["ids"])), "turn": np.zeros(len(r["ids"]), int)})
    docs = {"t": {"ids": np.array(phrase), "turn": np.zeros(30, int), "day": "2026-06-01"}}
    m = token_mix.build_memories(None, ["a", "b"], 1, docs, late=[2, 7])
    assert set(m) == {"frozen memory", "live memory", "live memory, 2 days late", "live memory, 7 days late"}
    last = {k: v["t"][0][-1] for k, v in m.items()}
    assert last["live memory"] == last["live memory, 2 days late"] > 0.4 and last["live memory, 7 days late"] == last["frozen memory"] < 0.01
