"""The sharper checks must find an effect that was planted, and only on the side where it was planted."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slf.markets.controls import in_sample, listed_before, others_in_room, room_table, time_on_list, within_speech
from slf.markets.words import make_term

WORDS = [f"w{chr(97 + i)}{chr(97 + j)}" for i in range(12) for j in range(12)]


def corpus(boost_trump, boost_others, n_events=60, seed=0):
    """Every word has the same usual rate on both sides; in events from 30 on, words listed there are said more often."""
    rng = np.random.default_rng(seed)
    listed = {e: rng.choice(len(WORDS), 12, replace=False) for e in range(30, n_events)}
    rows = []
    for e in range(n_events):
        turns = []
        for i in range(24):
            his = i % 2 == 0
            p = np.full(len(WORDS), 0.012)
            if e in listed:
                p[listed[e]] *= boost_trump if his else boost_others
            said = [w for w, x in zip(WORDS, p) if rng.random() < x * 4]
            turns.append((his, " ".join(["filler"] * 50 + said)))
        rows.append({"doc_id": f"src_{e}", "day": str(np.datetime64("2025-03-01") + np.timedelta64(e, "D")), "genre": "REMARKS", "turns": turns, "trump": " ".join(t for h, t in turns if h), "n_words": 600})
    ev = pd.DataFrame(rows)
    d = []
    for e, ks in listed.items():
        rest = np.setdiff1d(np.arange(len(WORDS)), ks)
        for k in ks:
            near = rng.choice(rest, 10, replace=False)
            has = lambda j: float(WORDS[j] in rows[e]["trump"].split())
            d.append({"event": e, "key": WORDS[k], "near": [WORDS[j] for j in near], "listed": has(k), "unlisted": np.mean([has(j) for j in near]), "forecast": 0.4})
    return ev, pd.DataFrame(d)


def run(a, b):
    ev, d = corpus(a, b)
    return others_in_room(ev, d, {w: make_term(w) for w in WORDS})["said"]


def test_sample_chance_matches_simulation():
    rng = np.random.default_rng(0)
    text = np.zeros(2000, bool)
    text[[5, 900, 1500]] = True
    sim = np.mean([text[rng.choice(2000, 300, replace=False)].any() for _ in range(4000)])
    assert in_sample(np.array([3]), 2000)[0] == pytest.approx(sim, abs=0.03) and in_sample(np.array([2]), 100)[0] == 1.0


def test_effect_on_his_side_only():
    r = run(4, 1)
    assert r["trump"]["excess"][1] > 5 and r["others"]["excess"][1] < 0 < r["others"]["excess"][2] and r["trump minus others"][1] > 5


def test_effect_on_both_sides():
    r = run(4, 4)
    assert r["trump"]["excess"][1] > 5 and r["others"]["excess"][1] > 5 and r["trump minus others"][1] < 0 < r["trump minus others"][2]


def test_echoes_do_not_count_as_leading():
    ev = pd.DataFrame([{"turns": [(True, "alpha " + "x " * 320), (False, "alpha beta " + "y " * 320), (True, "beta")]}])
    t = room_table(ev, [0], {w: make_term(w) for w in ("alpha", "beta")})
    his, theirs = t["lead"][0, 0], t["lead"][1, 0]
    assert (his[0] > 0.9, his[1], theirs[0]) == (True, 0.0, 0.0) and theirs[1] > 0.9
    assert (t["said"][:2, 0] > 0.9).all()


def pairs(effect, n_events=60, per=20, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"event": np.repeat(np.arange(n_events), per), "forecast": rng.uniform(0, 1, n_events * per)})
    d["x"] = rng.integers(0, 2, len(d))
    d["listed"] = (rng.random(len(d)) < np.clip(0.5 + effect * d["x"] + 0.2 * (d["event"] % 2), 0, 1)).astype(float)
    d["unlisted"], d["key"] = 0.4, [f"k{i}" for i in range(len(d))]
    return d


def test_within_speech_recovers_the_planted_change():
    m, lo, hi = within_speech(pairs(0.2), pairs(0.2)["x"].to_numpy())
    assert lo < 20 < hi and lo > 10
    m, lo, hi = within_speech(pairs(0.0), pairs(0.0)["x"].to_numpy())
    assert lo < 0 < hi


def test_late_words_are_compared_with_the_first_words_of_the_same_speech():
    d = pairs(-0.2)
    ev = pd.DataFrame({"day": [str(np.datetime64("2026-01-10") + np.timedelta64(i, "D")) for i in range(60)], "genre": "REMARKS"})
    opened = pd.Timestamp("2026-01-05", tz="UTC") + pd.to_timedelta(24 * (d["event"] + d["x"]), unit="h")
    good = pd.DataFrame({"event": d["event"], "key": d["key"], "opened_at": opened})
    r = time_on_list(d, good, ev)
    assert r["late_words"] == d["x"].sum() and r["late_minus_first_same_speech"][2] < -10
    assert list(r["excess_by_time_before_the_day"]) == ["3-7 days"]


def test_earlier_listings_ignore_thresholds_and_later_speeches():
    d = pd.DataFrame({"event": [5] * 50, "key": ["iran (5+)"] * 50, "listed": 1.0, "unlisted": 0.5, "forecast": 0.5})
    good = pd.DataFrame({"event": [1, 2, 5, 9], "key": ["iran", "iran (3+)", "iran (5+)", "iran"]})
    ev = pd.DataFrame({"genre": ["RALLY"] * 10, "day": ["2026-01-01"] * 10})
    assert listed_before(d, good, ev)["all"] == {"1-4": {"words": 50, "excess": [50.0, 50.0, 50.0]}}


def test_rallies_are_compared_with_words_of_the_same_past_use():
    from slf.markets.controls import rally_rematch

    rng = np.random.default_rng(0)
    use = rng.choice([0.2, 0.5, 0.8], len(WORDS))
    listed = {e: rng.choice(len(WORDS), 12, replace=False) for e in range(20, 60)}
    text, day = [], []
    for e in range(60):
        p = use.copy()
        if e >= 40:  # the effect starts with the presidency
            p[listed[e]] = np.minimum(1, p[listed[e]] + 0.2)
        text.append(" ".join(w for w, x in zip(WORDS, p) if rng.random() < x))
        day.append(str(np.datetime64("2024-08-01" if e < 40 else "2025-02-01") + np.timedelta64(e, "D")))
    ev = pd.DataFrame({"trump": text, "day": day, "genre": "RALLY"})
    d = pd.DataFrame([{"event": e, "key": WORDS[k]} for e, ks in listed.items() for k in ks])
    r = rally_rematch(ev, d, d, {w: make_term(w) for w in WORDS}, k=5)
    assert r["campaign"]["excess"][1] < 0 < r["campaign"]["excess"][2] and r["presidency"]["excess"][1] > 5
