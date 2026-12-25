from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from slf.markets import pull
from slf.markets.live import apply, current_price, fit, read_sealed, score, seal, sealed_rows

NOW = pd.Timestamp("2026-12-25T12:00:00Z")
CONFIG = {"models": {"3h": {"price_fixed": {"intercept": 0.0, "price": 1.0}, "forecast": {"intercept": 0.0, "price": 1.0, "settled": 0.0}},
                     "24h": {"price_fixed": {"intercept": -0.5, "price": 1.0}, "forecast": {"intercept": -0.5, "price": 0.8, "settled": 0.3}}}}


def market(uid, word, outcome, price, close, title="What will Trump say at the rally?"):
    return {"market_uid": uid, "event_id": "E" + uid[0], "event_title": title, "word": word, "key": word.lower(), "outcome": outcome, "price": price, "closes_at": NOW + pd.Timedelta(hours=close),
            "event_start": pd.NaT, "platform": "kalshi"}


def frame():
    return pd.DataFrame([market("a1", "Wall", 1.0, None, -48), market("a2", "Wall", 1.0, None, -72), market("b1", "Wall", None, 0.4, 2), market("b2", "Iran", None, 0.4, 30),
                         market("b3", "Late", None, 0.4, 24 * 30), market("b4", "NoQuote", None, None, 5), market("c1", "Wall", None, 0.4, 5, "What will Trump say this week?")])


def test_only_open_quoted_event_contracts_are_sealed_with_the_nearest_model():
    rows = {r["market_uid"]: r for r in sealed_rows(frame(), CONFIG, NOW)}
    assert set(rows) == {"b1", "b2"}
    assert (rows["b1"]["model"], rows["b2"]["model"]) == ("3h", "24h")
    assert rows["b1"]["forecast"] == pytest.approx(0.4, abs=1e-3) and rows["b1"]["settled"] > rows["b2"]["settled"]


def test_chain_detects_a_changed_file(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text(json.dumps(CONFIG))
    rows = sealed_rows(frame(), CONFIG, NOW)
    first = seal(tmp_path / "live", rows, cfg, NOW)
    seal(tmp_path / "live", rows, cfg, NOW + pd.Timedelta(days=1))
    assert len(read_sealed(tmp_path / "live")) == 4
    with pytest.raises(SystemExit):
        seal(tmp_path / "live", rows, cfg, NOW)
    first.write_text(first.read_text().replace('"price": 0.4', '"price": 0.1'))
    with pytest.raises(SystemExit, match="broken chain"):
        read_sealed(tmp_path / "live")


def test_score_counts_each_contract_once_with_its_first_forecast():
    s = pd.DataFrame([{"market_uid": "b1", "event_id": "E", "sealed_at": t, "price": 0.5, "price_fixed": 0.5, "forecast": f} for t, f in (("2026-12-25", 0.9), ("2026-12-26", 0.1))]
                     + [{"market_uid": "b2", "event_id": "E", "sealed_at": "2026-12-25", "price": 0.5, "price_fixed": 0.5, "forecast": 0.5}])
    r = score(s, {"b1": 1.0})
    assert (r["settled"], r["waiting"]) == (1, 1) and r["brier"]["forecast"] == pytest.approx(0.01) and r["gain_vs_price"][0] == pytest.approx(0.24)


def test_fit_recovers_a_useful_second_source():
    rng = np.random.default_rng(0)
    d = pd.DataFrame({"price": rng.uniform(0.1, 0.9, 4000), "settled": rng.uniform(0.1, 0.9, 4000), "event": np.arange(4000) // 10, "month": "2026-01"})
    truth = apply({"intercept": -0.3, "price": 0.8, "settled": 0.6}, d)
    d["outcome"] = (rng.random(4000) < truth).astype(int)
    m = fit({"3h": d})["models"]["3h"]["forecast"]
    assert m["price"] == pytest.approx(0.8, abs=0.15) and m["settled"] == pytest.approx(0.6, abs=0.15)


@pytest.mark.parametrize("m, want", [({"outcomePrices": "x", "bestBid": 0.3, "bestAsk": 0.4}, 0.35), ({"yes_bid": 30, "yes_ask": 40}, 0.35), ({"yes_bid_dollars": "0.30", "yes_ask_dollars": "0.40"}, 0.35),
                                     ({"yes_bid": 5, "yes_ask": 90}, None), ({"outcomePrices": "x"}, None)])
def test_current_price(m, want):
    assert current_price(m) == want


def test_nothing_sealed_yet(tmp_path):
    assert score(read_sealed(tmp_path), {})["settled"] == 0


def test_a_name_that_contains_say_is_not_a_word_series(monkeypatch):
    series = [{"ticker": "KXTRUMPELSAYEDMEET", "title": "Trump El-Sayed meeting"}, {"ticker": "KXTRUMPSAY", "title": "Trump"}, {"ticker": "KXTRUMPMENTION", "title": "Trump"}]
    monkeypatch.setattr(pull, "get_json", lambda *a, **k: {"series": series})
    assert [s["ticker"] for s in pull.kalshi_series()] == ["KXTRUMPSAY", "KXTRUMPMENTION"]


def test_scoring_before_the_first_forecast_does_nothing(monkeypatch, tmp_path, capsys):
    from slf.markets import live

    monkeypatch.setattr(live, "snapshot", lambda: pytest.fail("no need to ask the markets"))
    monkeypatch.setattr("sys.argv", ["live", "score", "--dir", str(tmp_path / "live")])
    live.main()
    assert "nothing sealed yet" in capsys.readouterr().out and not (tmp_path / "live").exists()
