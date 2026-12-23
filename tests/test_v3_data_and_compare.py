from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from slf.data.build_v3_corpus import build_v3, in_pilot, is_daily_bundle, is_other_voice
from slf.eval.compare_arms import choose_train_set, compare


def test_other_voice_detection() -> None:
    for t in ['"@joe: Trump is great!"', '\u201c@ann: vote', ' RT @x hi', '"@realDonaldTrump: ..."']:
        assert is_other_voice(t)
    for t in ['Thank you "@joe" for', "We will win", "@CNN is fake news", '"Fake news" said']:
        assert not is_other_voice(t)
    assert is_daily_bundle("TRUTH_SOCIAL_DAILY") and is_daily_bundle("twitter_daily") and not is_daily_bundle("RALLY")


def _speech(i: int, day: str) -> dict:
    return {"doc_id": f"sp{i}", "genre": "RALLY", "speech_date": day, "speech_timestamp_utc": f"{day}T20:00:00Z",
            "trump_text": "words " * 50, "turns": [{"speaker": "TRUMP", "text": "words " * 50}]}


def test_v3_keeps_speeches_drops_quotes_adds_truth_social(tmp_path: Path) -> None:
    long = " ".join(["word"] * 25)
    posts = [
        ("1", "TWITTER", "2015-07-01T10:00:00Z", '"@fan: you are the best!" ' + long, False),
        ("2", "TWITTER", "2015-07-01T11:00:00Z", "My own words " + long, False),
        ("3", "TWITTER", "2015-07-02T11:00:00Z", '"@fan: only a quote ' + long, False),
        ("4", "TRUTH_SOCIAL", "2023-03-01T11:00:00Z", "Truth post " + long, False),
        ("5", "TRUTH_SOCIAL", "2023-03-01T12:00:00Z", "Reposted " + long, True),
        ("6", "TRUTH_SOCIAL", "2025-11-05T12:00:00Z", "After the cutoff " + long, False),
    ]
    pd.DataFrame(posts, columns=["post_id", "platform", "created_at_utc", "text", "is_repost"]).to_parquet(
        tmp_path / "social_clean.parquet")
    old_day = {"doc_id": "twitter_daily_2015-07-01", "genre": "TWITTER_DAILY", "speech_date": "2015-07-01",
               "speech_timestamp_utc": "2015-07-01T00:00:00Z", "trump_text": "old"}
    speeches = [_speech(i, f"2020-01-{i + 1:02d}") for i in range(30)]
    (tmp_path / "sft_train_v2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in speeches + [old_day]))

    rep = build_v3(tmp_path, tmp_path / "pilot", pilot_fraction=0.5)
    clean = [json.loads(l) for l in open(tmp_path / "sft_train_v3_clean.jsonl")]
    full = [json.loads(l) for l in open(tmp_path / "sft_train_v3.jsonl")]
    days = {r["doc_id"]: r for r in clean if is_daily_bundle(r["genre"])}
    assert list(days) == ["twitter_daily_2015-07-01"]  # the quote-only day is gone
    assert "@fan" not in days["twitter_daily_2015-07-01"]["trump_text"]
    assert "My own words" in days["twitter_daily_2015-07-01"]["trump_text"]
    ts = [r for r in full if r["genre"] == "TRUTH_SOCIAL_DAILY"]
    assert [r["doc_id"] for r in ts] == ["truth_social_daily_2023-03-01"]
    assert "Reposted" not in ts[0]["trump_text"] and "<NO_RECENT_POSTS>" in ts[0]["context_header"]
    assert 0 < ts[0]["recency_weight"] <= 1
    assert rep["twitter_days"]["posts_dropped_as_other_voice"] == 2
    assert {r["doc_id"] for r in speeches} <= {r["doc_id"] for r in full}

    pilot = {n: [json.loads(l) for l in open(tmp_path / "pilot" / f"{n}_train.jsonl")] for n in ("v2", "v3_clean", "v3_full")}
    sp = lambda rows: {r["doc_id"] for r in rows if not is_daily_bundle(r["genre"])}
    assert sp(pilot["v2"]) == sp(pilot["v3_clean"]) == sp(pilot["v3_full"]) == {
        r["doc_id"] for r in speeches if in_pilot(r["doc_id"], 0.5)}
    assert 5 < len(sp(pilot["v2"])) < 25


def _report(gains: dict) -> dict:
    """Per-document BPB for each arm; `gains[arm] = (val_gain, prosp_gain)` against v2, with doc noise."""
    arms = {}
    for arm, (gv, gp) in {"v2": (0, 0), **gains}.items():
        arms[arm] = {"per_doc": {
            "val_with_header": [[f"v{i}", "RALLY", 0.8 + 0.01 * (i % 5) - gv + 0.0005 * ((i * 7) % 3 - 1), 1000] for i in range(40)],
            "prospective_with_header": [[f"p{i}", "RALLY", 0.8 + 0.01 * (i % 7) - gp + 0.0005 * ((i * 5) % 3 - 1), 1000] for i in range(60)],
        }}
    return {"arms": arms}


def test_compare_is_paired_and_choice_follows_the_rule() -> None:
    res = compare(_report({"v3_clean": (0.002, 0.003)}), "v2")
    g = res["sets"]["prospective_with_header"]["v3_clean"]["gain_vs_ref"]
    assert g["mean"] == pytest.approx(0.003, abs=1e-4) and g["ci_lo"] > 0
    assert res["sets"]["val_with_header"]["v2"]["n_docs"] == 40

    assert choose_train_set(_report({"v3_clean": (0.0, 0.0), "v3_full": (0.001, -0.002)}))["choice"] == "v3_clean"
    assert choose_train_set(_report({"v3_clean": (0.0, 0.0), "v3_full": (0.002, 0.003)}))["choice"] == "v3_full"
    assert choose_train_set(_report({"v3_clean": (-0.01, -0.01), "v3_full": (0.0, 0.0)}))["choice"] == "v2"


def test_eval_trims_headers_like_training_and_keeps_per_doc() -> None:
    from slf.eval.eval_v2_protocol import _fit_headers, _per_doc

    class Tok:
        def encode(self, s, add_special_tokens=False):
            return s.split()

    posts = "\n".join(f"<TWITTER> [2025-01-0{i}T00:00:00Z] post{i} a b c d e" for i in range(1, 8))
    rec = {"context_header": f"[EVENT_META]\nDATE: x\n[/EVENT_META]\n[RECENT_POSTS]\n{posts}\n[/RECENT_POSTS]"}
    got = _fit_headers([rec], Tok(), 30)[0]["context_header"]
    assert "post7" in got and "post1 " not in got and got.endswith("[/RECENT_POSTS]")
    assert _fit_headers([rec], Tok(), None)[0] == rec

    class Res:
        doc_id, genre, bpb, scored_utf8_bytes = "d", "RALLY", 0.71234567, 99

    assert _per_doc([Res()]) == [["d", "RALLY", 0.712346, 99]]
