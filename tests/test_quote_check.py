from __future__ import annotations

import json

import numpy as np
import pytest

from slf.data.other_speakers import same_events
from slf.eval.quote_check import auc, auc_ci, passages, saved


def doc(name, gain, n=300, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.uniform(2, 4, n)
    return {"doc_id": name, "turn": np.repeat([0, 1, 2], n // 3), "start": np.arange(n) * 2, "end": np.arange(n) * 2 + 2, "bytes": 2.0 * n, "text": "ab" * n, "base": base,
            "tuned": base - gain + rng.normal(0, 0.1, n)}


def test_auc_matches_all_pairs_with_ties_and_weights():
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 6, 40).astype(float), rng.integers(0, 6, 30).astype(float)
    wx, wy = rng.integers(0, 3, 40).astype(float), rng.integers(1, 3, 30).astype(float)
    pair = (x[:, None] > y).astype(float) + 0.5 * (x[:, None] == y)
    assert auc(x, y) == pytest.approx(pair.mean())
    assert auc(x, y, wx, wy) == pytest.approx((wx[:, None] * wy * pair).sum() / (wx.sum() * wy.sum()))


def test_passages_stay_inside_a_turn_and_do_not_overlap():
    d = doc("a", 0.5)
    got = passages(d, 30, 99, np.random.default_rng(0))
    assert len(got) == 9 and all(len(p["text"]) == 60 for p in got)
    assert passages(d, 101, 99, np.random.default_rng(0)) == []


def test_tuning_gain_separates_speakers():
    rng = np.random.default_rng(0)
    a = [p for i in range(8) for p in passages(doc(f"t{i}", 0.5, seed=i), 30, 5, rng)]
    b = [p for i in range(8) for p in passages(doc(f"o{i}", 0.1, seed=50 + i), 30, 5, rng)]
    assert auc_ci(a, b, "saved", 100)[0] == 1.0
    assert saved([doc("a", 0.5), doc("b", 0.5, seed=1)])[0] == pytest.approx(0.25, abs=0.01)  # 0.5 bits per token of 2 bytes


def test_same_events_swaps_roles_and_keeps_short_turns_as_context(tmp_path):
    long = " ".join(["word"] * 50)
    r = {"doc_id": "d1", "source": "s", "genre": "REMARKS", "title": "T", "location": "", "speech_date": "2026-03-01", "speech_timestamp_utc": "2026-03-01T15:00:00Z", "has_exact_time": True,
         "turns": [{"speaker": "TRUMP", "text": "Hello."}, {"speaker": "OTHER", "text": long}, {"speaker": "OTHER", "text": "Sir?"}]}
    f = tmp_path / "x.jsonl"
    f.write_text(json.dumps(r) + "\n" + json.dumps({**r, "doc_id": "d2", "turns": r["turns"][:1]}) + "\n")
    (got,) = same_events(f)
    assert [t["speaker"] for t in got["turns"]] == ["OTHER", "TRUMP", "OTHER"] and got["trump_text"] == long
    assert "<NO_RECENT_POSTS>" in got["context_header"]


def test_another_presidents_transcript_is_read_like_trumps(tmp_path):
    import pandas as pd

    from slf.data.clean_dedup import load_govinfo_dcpd
    from slf.data.download import parse_dcpd_html
    from slf.data.other_speakers import record

    body = "We are going to finish the job for working families. " * 60
    lines = ["Administration of Joseph R. Biden, Jr., 2023", "Remarks on the Economy in Milwaukee, Wisconsin", "February 8, 2023", f"<em>The President.</em> Hello, Milwaukee! {body}",
             "<em>Audience members.</em> Four more years!", f"<em>The President.</em> Thank you. {body}", "NOTE: The President spoke at 1:15 p.m. at the plant.", "Categories: Addresses and Remarks : Economy.",
             "Locations: Milwaukee, WI.", "DCPD Number: DCPD202300123."]
    page = ("<html><body>" + "".join(f"<p>{x}</p>" for x in lines) + "</body></html>").encode()
    assert parse_dcpd_html("DCPD-202300123", page, "u") is None  # the Trump corpus must not pick it up
    doc = parse_dcpd_html("DCPD-202300123", page, "u", "Joseph R. Biden")
    pd.DataFrame([doc]).to_parquet(tmp_path / "b.parquet")
    (row,), _ = load_govinfo_dcpd(tmp_path / "b.parquet", min_trump_words=300)
    r = record(row, "biden")
    assert [t["speaker"] for t in r["turns"]] == ["TRUMP", "OTHER", "TRUMP"] and r["speech_date"] == "2023-02-08"
    assert "Biden" not in r["context_header"] and "Trump" not in r["context_header"].replace("TRUMP", "")
