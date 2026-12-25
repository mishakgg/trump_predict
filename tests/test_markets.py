"""Word markets: parsing, no leakage of later information, matching, price timing and the comparison itself."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from slf.markets import pull
from slf.markets.benchmark import price_at, walk_forward
from slf.markets.listing import cluster_mean, did_rows, draw_listing
from slf.markets.match import attach, event_day, match_events
from slf.markets.words import FEATURES, Counts, History, Term, make_term, parse_word, surface_forms


@pytest.mark.parametrize("word, aliases, n", [
    ("Oil / Gas / Gasoline", ["oil", "gas", "gasoline"], 1),
    ("Iran (5+ times)", ["iran"], 5),
    ("Biden 10+ times", ["biden"], 10),
    ("Crypto or Bitcoin", ["crypto", "bitcoin"], 1),
    ("Drill, Baby, Drill", ["drill baby drill"], 1),
    ("Radical Left", ["radical left"], 1),
])
def test_parse_word(word, aliases, n):
    assert parse_word(word) == (aliases, n)


def test_surface_forms_cover_plural_and_possessive_only():
    assert surface_forms("tariff") == ["tariff", "tariffs", "tariff's", "tariffs'"]
    assert surface_forms("country")[1] == "countries"
    assert "tariffed" not in surface_forms("tariff")


def test_counts_are_whole_words():
    c = Counts(["Oil and oils, not boiling. The Radical Left!", "nothing"], ["oil", "oils", "radical left"])
    assert c.of(["oil"]).tolist() == [1, 0]
    assert c.of(["oil", "oils"]).tolist() == [2, 0]
    assert c.of(["radical left"]).tolist() == [1, 0]


def make_events(n: int = 40) -> pd.DataFrame:
    day = pd.date_range("2025-03-01", periods=n // 2).repeat(2)
    text = ["tariff tariff wall" if i % 3 == 0 else "wall other words here" for i in range(n)]
    return pd.DataFrame({"doc_id": [f"d{i}" for i in range(n)], "day": day.strftime("%Y-%m-%d"), "ts": day.tz_localize("UTC") + pd.to_timedelta(np.arange(n) % 2 * 5 + 15, unit="h"),
                         "exact": True, "genre": ["RALLY", "GAGGLE"] * (n // 2), "title": "Remarks", "trump": text, "other": "", "n_words": 5})


def make_history(ev: pd.DataFrame) -> History:
    days = sorted(set(ev["day"]))
    news = pd.DataFrame({"date_iso": days, "text": ["tariff news"] * len(days)})
    posts = pd.DataFrame({"created_at_utc": [d + "T12:00:00Z" for d in days], "text": ["tariff post"] * len(days)})
    return History(ev, news, posts, [Term("tariff", ["tariff"]), Term("wall", ["wall"])])


def test_features_ignore_the_same_day_and_later():
    ev = make_events()
    at = np.array([20, 21])
    x = make_history(ev).features(Term("tariff", ["tariff"]), at)
    later = ev.copy()
    later.loc[20:, "trump"] = "tariff " * 50  # change this day and every later one
    assert np.allclose(x, make_history(later).features(Term("tariff", ["tariff"]), at))
    earlier = ev.copy()
    earlier.loc[:19, "trump"] = "tariff " * 50
    assert not np.allclose(x, make_history(earlier).features(Term("tariff", ["tariff"]), at))


def test_news_and_posts_of_the_day_itself_are_not_used():
    ev = make_events()
    h = make_history(ev)
    first_day = h.features(Term("tariff", ["tariff"]), np.array([0]))[0]
    for name in ("news1", "news7", "news60", "posts1", "posts7", "posts60"):
        assert first_day[FEATURES.index(name)] == 0.0


def market_rows(title: str, eid: str, words: dict, close: str = "2025-03-05T23:00:00Z") -> pd.DataFrame:
    return pd.DataFrame([{"market_uid": f"{eid}{i}", "platform": "polymarket", "event_id": eid, "event_title": title, "word": w, "outcome": y,
                          "opened_at": pd.Timestamp("2025-03-03", tz="UTC"), "closes_at": pd.Timestamp(close)} for i, (w, y) in enumerate(words.items())])


def test_match_uses_event_type_and_reports_agreement():
    ev = make_events()
    m = market_rows("What will Trump say during his rally on March 5?", "e1", {"Wall": 1, "Greenland": 0})
    got = match_events(m, ev)
    assert ev.loc[got["event"].iat[0], ["day", "genre"]].tolist() == ["2025-03-05", "RALLY"]
    d, _ = attach(m, got, ev)
    assert d["agree"].tolist() == [1.0, 1.0]


@pytest.mark.parametrize("title", ["What will Trump say this week?", "How many times will Trump say X in July?", "What will Trump post on Truth Social?"])
def test_period_and_post_markets_are_skipped(title):
    assert match_events(market_rows(title, "e2", {"Wall": 1}), make_events()).empty


def test_event_day_from_kalshi_ticker():
    row = pd.Series({"event_id": "KXTRUMPMENTION-25JUL04", "event_title": "x", "closes_at": pd.Timestamp("2025-07-09", tz="UTC")})
    assert event_day(row) == "2025-07-04"


def test_price_at_never_reads_past_the_cut_off():
    start = pd.Series({"m": 100 * 3600})
    p = pd.DataFrame({"market_uid": "m", "ts": [90 * 3600, 97 * 3600, 98 * 3600, 101 * 3600], "price": [0.2, 0.3, 0.8, 1.0], "bid": np.nan, "ask": np.nan})
    assert price_at(p, start, 3)["m"] == 0.3
    assert price_at(p, start, 1)["m"] == 0.8
    p["bid"], p["ask"] = [0.1, 0.2, 0.5, 0.9], [0.2, 0.3, 0.99, 1.0]
    assert price_at(p, start, 3)["m"] == pytest.approx(0.25)  # midpoint
    assert price_at(p, start, 1)["m"] == 0.8  # spread too wide: last trade


def test_walk_forward_does_not_learn_from_its_own_month():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"month": np.repeat(["2025-01", "2025-02", "2025-03"], 200), "event": np.arange(600) // 4, "p": rng.uniform(0.1, 0.9, 600)})
    d["outcome"] = (rng.random(600) < d["p"]).astype(int)
    a = walk_forward(d, ["p"])
    flipped = d.assign(outcome=np.where(d["month"] == "2025-03", 1 - d["outcome"], d["outcome"]))
    assert np.isnan(a[:200]).all() and np.allclose(a[200:], walk_forward(flipped, ["p"])[200:])


def test_did_recovers_a_planted_jump():
    ev = make_events(200)
    ev["trump"] = "nothing"
    h0 = make_history(ev)
    target = np.arange(60, 200, 2)
    ev.loc[target, "trump"] = "tariff"
    ev.loc[target[: len(target) // 2], "trump"] = "tariff wall"
    h = make_history(ev)
    listed = pd.DataFrame({"event": target, "term": 0})
    d = did_rows(h, listed, [h.terms[1]] * len(target), {})
    assert d["window"].mean() == 1.0 and d["window_c"].mean() == 0.5
    assert d["did"].mean() == pytest.approx((1 - d["pre"].mean()) - (0.5 - d["pre_c"].mean()))
    assert h0.said(h0.terms[0]).sum() == 0


def test_cluster_interval_is_wider_than_for_independent_rows():
    rng = np.random.default_rng(0)
    e = np.repeat(np.arange(50), 20)
    x = rng.normal(size=50)[e] + 0.1 * rng.normal(size=1000)
    m, lo, hi = cluster_mean(x, e)
    _, lo1, hi1 = cluster_mean(x, np.arange(1000))
    assert m == pytest.approx(x.mean()) and hi - lo > 3 * (hi1 - lo1)


def test_draw_listing_has_no_repeats_and_follows_the_rule():
    class Rule:
        def predict_proba(self, x):
            p = np.where(x[:, 0] > 0, 0.5, 0.001)
            return np.column_stack([1 - p, p])

    c = pd.DataFrame(np.zeros((2000, len(FEATURES))), columns=FEATURES).assign(event=np.repeat(np.arange(10), 200), term=np.tile(np.arange(200), 10))
    c.loc[c["term"] < 20, FEATURES[0]] = 1.0
    got = draw_listing(c, Rule(), [10], np.random.default_rng(0))
    assert (got.groupby("event").size() == 10).all() and not got.duplicated(["event", "term"]).any()
    assert (got["term"] < 20).mean() > 0.9


def test_polymarket_prices_are_stamped_at_the_end_of_the_step(monkeypatch):
    pages = [{"data": [{"timestamp": 0, "price": 0.4, "resolution_seconds": 10800}], "pagination": {"next_cursor": "c"}},
             {"data": [{"timestamp": 10800, "price": 0.6, "resolution_seconds": 10800}, {"timestamp": 99, "price": 0.0, "resolution_seconds": 0},
                       {"timestamp": 10800 * 9, "price": 1.0, "resolution_seconds": 10800}], "pagination": {"next_cursor": None}}]
    monkeypatch.setattr(pull, "get_json", lambda url, params=None, tries=6: pages.pop(0))
    assert pull.polymarket_prices("t", 0, 30000) == [{"ts": 10800, "price": 0.4, "bid": None, "ask": None}, {"ts": 21600, "price": 0.6, "bid": None, "ask": None}]


def test_polymarket_rows_read_settlement():
    e = {"id": 1, "title": "What will Trump say at the rally?", "endDate": "2025-03-05T00:00:00Z", "markets": [
        {"id": 7, "question": "Will Trump say Wall?", "groupItemTitle": "Wall", "outcomes": '["Yes", "No"]', "outcomePrices": '["1", "0"]', "clobTokenIds": '["a", "b"]', "closed": True},
        {"id": 8, "question": "q", "groupItemTitle": "Refunded", "outcomes": '["Yes", "No"]', "outcomePrices": '["0.5", "0.5"]', "clobTokenIds": '["c", "d"]', "closed": True}]}
    rows = pull.polymarket_rows([e, {**e, "title": "Who will win the race?"}])
    assert [(r["word"], r["outcome"], r["token_id"]) for r in rows] == [("Wall", 1, "a"), ("Refunded", None, "c")]


def test_make_term_key_ignores_order():
    assert make_term("Gas / Oil").key == make_term("oil / gas").key
    assert make_term("Iran (5+ times)").key == "iran (5+)"


def test_simulations_become_contract_probabilities():
    from slf.markets.from_sims import convert

    m = pd.DataFrame({"event": [0, 0, 1], "key": "", "word": ["Wall", "Iran (2+ times)", "Wall"]})
    got = convert(m, ["d0", "d1"], {"d0": ["the wall. Iran", "Iran and Iran's wall", "nothing"]}).set_index("key")
    assert got["p_sims"].to_dict() == {"wall": pytest.approx(2.5 / 4), "iran (2+)": pytest.approx(1.5 / 4)}


def test_settled_rate_uses_only_contracts_closed_earlier():
    from slf.markets.benchmark import settled_rate

    t0 = pd.Timestamp("2025-06-01", tz="UTC")
    m = pd.DataFrame({"key": ["wall"] * 4 + ["iran"] * 4, "outcome": [1, 1, 1, 0, 0, 0, 0, 1], "closes_at": [t0 + pd.Timedelta(days=d) for d in (0, 1, 2, 9, 0, 1, 2, 9)]})
    when = np.array([(t0 + pd.Timedelta(days=5)).timestamp()] * 3)
    got = settled_rate(m, ["wall", "iran", "new"], when)
    assert got[0] > got[2] > got[1] and got[2] == pytest.approx((3 + 2) / (6 + 4))
    assert np.allclose(got, settled_rate(m.assign(outcome=[1, 1, 1, 1, 0, 0, 0, 0]), ["wall", "iran", "new"], when))  # later outcomes change nothing


def test_similar_events_come_from_earlier_days_only():
    ev = make_events()
    embed = lambda texts: np.random.default_rng(0).normal(size=(len(texts), 8))
    news, posts = pd.DataFrame({"date_iso": ["2025-03-01"], "text": ["x"]}), pd.DataFrame({"created_at_utc": ["2025-03-01T00:00:00Z"], "text": ["x"]})
    h = History(ev, news, posts, [Term("wall", ["wall"])], embed=embed)
    for e in range(len(ev)):
        assert (h.similar[e] == -1).all() if h.start[e] < 20 else (h.similar[e] < h.start[e]).all()
    assert h.features(h.terms[0], np.array([30])).shape == (1, len(FEATURES))


def test_bunching_sees_steered_counts_and_not_smooth_ones():
    from slf.markets.mechanism import bunching

    rng = np.random.default_rng(0)
    t, e = np.full(4000, 6), np.arange(4000) // 5
    c = rng.poisson(6, 4000)
    smooth = bunching(c, t, e, shifts=(-1, 1))
    steered = bunching(np.where((c >= 4) & (c < 6) & (rng.random(4000) < 0.4), 6, c), t, e, shifts=(-2, 3))
    assert abs(smooth["difference_points"][0]) < 6 and steered["difference_points"][1] > 10


def test_who_said_it_first():
    from slf.markets.mechanism import who_first

    ev = make_events(4)
    ev["turns"] = [[(True, "wall"), (False, "tariff " * 120), (True, "tariff")]] * 4
    h = make_history(ev)
    d = pd.DataFrame({"event": np.repeat([0, 1, 2, 3], 20), "term": 0, "near": [np.array([1])] * 80, "listed": 1.0, "unlisted": 1.0, "forecast": 0.5})
    got = who_first(h, ev, d)["all speeches"]
    assert got["he said it first"][0] == -100.0 and got["somebody else said it first"][0] == 100.0


def test_simulations_explain_the_part_of_the_excess_that_fits_the_event():
    from slf.markets.from_sims import explain

    pairs = pd.DataFrame({"doc_id": ["a", "b"], "key": ["wall", "gas / oil (2+)"], "near": [["x1", "x2"], ["x1", "x2"]], "listed": [1.0, 1.0], "unlisted": [0.0, 0.0]})
    r = explain(pairs, {"a": ["the wall", "nothing"], "b": ["oil and gas", "x1", "oil", "x2"]})
    assert r["simulated_listed"] == pytest.approx((0.5 + 0.25) / 2, abs=1e-3) and r["simulated_unlisted"] == pytest.approx((0 + 0.25) / 2, abs=1e-3)
    assert r["excess_left_over"][0] == pytest.approx(100 - 100 * (0.375 - 0.125))


def test_a_key_reads_back_as_the_same_term():
    for w in ("Gas / Oil", "Iran (5+ times)", "Radical Left"):
        t = make_term(w)
        again = make_term(t.key)
        assert (again.key, sorted(again.aliases), again.min_count) == (t.key, sorted(t.aliases), t.min_count)


def test_same_word_elsewhere_ignores_covered_and_unlike_speeches():
    from slf.markets.mechanism import same_word_elsewhere

    ev = pd.DataFrame({"day": ["2025-03-01"] * 5, "genre": ["RALLY"] * 4 + ["GAGGLE"], "n_words": [1000, 1100, 1000, 9000, 1000]})
    cnt = {"wall": np.array([4, 1, 9, 9, 9])}
    r = same_word_elsewhere(ev, cnt, pd.DataFrame({"event": [0], "key": ["wall"]}), {(0, "wall"), (2, "wall")})
    assert r["words"] == 1 and r["exactly_once_covered"][0] == 0 and r["exactly_once_elsewhere"][0] == 100 and r["log_ratio_of_mentions"][0] == pytest.approx(np.log(4), abs=1e-3)


def test_money_slope_is_measured_within_speeches():
    from slf.markets.mechanism import money_within_speech

    rng = np.random.default_rng(0)
    e = np.repeat(np.arange(100), 20)
    money = rng.uniform(2, 5, 2000)
    speech = rng.normal(size=100)[e]  # some speeches have more money and more excess: must not count
    d = pd.DataFrame({"event": e, "volume": 10 ** (money + speech), "forecast": rng.random(2000), "unlisted": 0.0, "listed": 0.05 * money + 0.5 * speech + rng.normal(0, 0.1, 2000)})
    lo, hi = money_within_speech(d, 300)["points_per_tenfold_money"][1:]
    assert 4 < lo < 5 < hi < 6


@pytest.mark.parametrize("quote, want", [({"close_dollars": "0.4200", "close": 42}, 0.42), ({"close": 42}, 0.42), ({"close": 1}, 0.01), ({"close": "0.4200"}, 0.42), ({"close": "1.0000"}, 1.0),
                                         ({"close": None}, None), (None, None)])
def test_kalshi_quotes_are_dollars_from_either_address(quote, want):
    assert pull._dollars(quote) == (None if want is None else pytest.approx(want))


def test_mentions_elsewhere_are_unbiased_when_nothing_differs():
    from slf.markets.mechanism import same_word_elsewhere

    rng = np.random.default_rng(0)
    n = 600
    ev = pd.DataFrame({"day": ["2025-03-01"] * n, "genre": ["RALLY"] * n, "n_words": [1000] * n})
    cnt = {"wall": rng.geometric(0.3, n)}
    r = same_word_elsewhere(ev, cnt, pd.DataFrame({"event": np.arange(200), "key": "wall"}), {(e, "wall") for e in range(200)})
    assert abs(r["log_ratio_of_mentions"][0]) < 0.12 and r["log_ratio_of_mentions"][1] < 0 < r["log_ratio_of_mentions"][2]


def test_public_titles_keep_the_event_and_drop_the_question():
    from slf.markets.match import public_titles

    d = pd.DataFrame({"event": [0, 0, 1, 2, 3], "volume": [1.0, 9.0, 1.0, 1.0, 1.0],
                      "event_title": ["What will Trump say?", "What will Trump say during rally in Rocky Mount, North Carolina?", "What will Donald Trump say during Netanyahu  press conference?",
                                      "Will Trump say \"Wall\" at the UN?", "What will Trump say?"]})
    assert public_titles(d) == {0: "Remarks during rally in Rocky Mount, North Carolina", 1: "Remarks during Netanyahu press conference", 2: "Remarks at the UN", 3: "Remarks"}


def test_cross_fit_never_uses_the_speech_it_predicts():
    from slf.markets.benchmark import cross_fit

    rng = np.random.default_rng(0)
    d = pd.DataFrame({"event": np.arange(400) // 10, "p": rng.uniform(0.1, 0.9, 400)})
    d["outcome"] = (rng.random(400) < d["p"]).astype(int)
    a = cross_fit(d, ["p"])
    flipped = d.assign(outcome=np.where(d["event"] == 7, 1 - d["outcome"], d["outcome"]))
    b = cross_fit(flipped, ["p"])
    assert np.isfinite(a).all() and np.allclose(a[d["event"] == 7], b[d["event"] == 7]) and not np.allclose(a, b)


def test_same_mix_reweights_to_the_other_period():
    from slf.markets.mechanism import same_mix

    f = np.r_[np.full(100, 0.1), np.full(100, 0.9)]
    diff = np.r_[np.full(100, 0.2), np.zeros(100)]  # all of the jump is among words he rarely says
    e = np.arange(200) % 20
    assert same_mix(diff, e, f, f)[0] == 10.0
    assert same_mix(diff, e, f, np.r_[np.full(10, 0.1), np.full(90, 0.9)])[0] == 2.0
