import numpy as np
import pandas as pd

from slf.markets.actions import Talk, interval, moments, topic, walk_forward


def test_topic_keeps_only_subject_words():
    assert topic("Will Trump pardon Ghislaine Maxwell by March 31, 2026?") == ["pardon", "ghislaine", "maxwell"]


def test_talk_never_looks_ahead():
    day = 86400
    texts = ["tariffs are great"] * 3 + ["greenland greenland greenland"]
    t = Talk(texts, [100 * day, 200 * day, 395 * day, 401 * day], ["greenland", "tariffs"])
    assert t.features(["greenland"], 400 * day)[1] < 0.5 < t.features(["greenland"], 402 * day)[1]


def test_walk_forward_uses_only_closed_markets():
    rng = np.random.default_rng(0)
    n = 1200
    t = np.sort(rng.uniform(0, 1000, n))
    x = rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-2 * x))).astype(float)
    d = pd.DataFrame({"t": t, "closed": t + 20, "deadline": t + 50, "x": x, "outcome": y})
    a = walk_forward(d, ["x"])
    d2 = d.copy()
    late = d2["deadline"] >= d2["t"].quantile(0.65)
    d2.loc[late, "outcome"] = 1 - d2.loc[late, "outcome"]
    b = walk_forward(d2, ["x"])
    early = (t < d["t"].quantile(0.6)) & ~np.isnan(a)
    assert early.any() and np.allclose(a[early], b[early])


def test_interval_and_moments():
    m, lo, hi = interval(np.r_[np.ones(50), np.zeros(50)], np.arange(100))
    assert lo < m == 0.5 < hi
    assert moments(0, 20 * 86400) == {"day2": 2 * 86400, "half": 10 * 86400, "week_left": 13 * 86400}
