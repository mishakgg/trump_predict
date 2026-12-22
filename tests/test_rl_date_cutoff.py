"""Late-evening US speeches must not see news or documents from their own evening."""

from __future__ import annotations

import pandas as pd
import pytest

from slf.data.clean_dedup import parse_dcpd_timestamp
from slf.rl.candidates import CandidatePoolBuilder, audit_pools_strict, day_level_cutoff
from slf.rl.candidates_v2 import CandidatePoolBuilderV2
from slf.rl.dynamic_retrieval import build_dynamic_pool_for_state


def _late_speech() -> dict:
    date, ts, exact = parse_dcpd_timestamp(
        "2020-02-04", "Washington, DC", "The President spoke at 9:06 p.m. at the U.S. Capitol."
    )
    assert (date, exact) == ("2020-02-05", True)  # the UTC roll-over that caused the leak
    return {
        "doc_id": "sotu", "state_id": "sotu__s00", "speech_date": date, "speech_timestamp_utc": ts,
        "has_exact_time": exact, "genre": "SPEECH", "location": "Washington, DC",
        "title": "State of the Union", "prefix_text": "the economy and the union",
    }


def _v2_builder() -> CandidatePoolBuilderV2:
    social = pd.DataFrame(
        [
            {"post_id": "same_evening_post", "platform": "TWITTER", "created_at_utc": "2020-02-04T22:00:00Z",
             "text": "Big speech on the economy later tonight"},
        ]
    )
    news = pd.DataFrame(
        [
            {"headline_id": f"n{d}", "date_iso": f"2020-02-{d:02d}", "is_us_priority": True,
             "text": f"Headline {d} about the union and the economy number {d * 7}"}
            for d in (3, 4, 5)
        ]
    )
    docs = pd.DataFrame(
        [
            {"doc_id": f"o{d}", "date_iso": f"2020-02-{d:02d}", "doc_type": "statement", "title": f"Doc {d}",
             "locations": "DC", "text": f"Official statement {d} about economy union policy item {d * 11}"}
            for d in (3, 4, 5)
        ]
    )
    prior = [
        {"doc_id": f"p{d}", "speech_date": f"2020-02-{d:02d}", "genre": "REMARKS", "location": "Reno, Nevada",
         "trump_text": " ".join(f"economy union word{d}{i}" for i in range(60))}
        for d in (3, 4, 5)
    ]
    return CandidatePoolBuilderV2(social_df=social, speech_records=prior, dcpd_written_df=docs, news_df=news)


@pytest.mark.parametrize("build", ["static", "dynamic"])
def test_same_evening_day_level_items_are_excluded(build: str) -> None:
    builder, sp = _v2_builder(), _late_speech()
    pool = builder.build_pool_for_speech(sp) if build == "static" else build_dynamic_pool_for_state(builder, sp)
    dates = {it["source"]: set() for it in pool}
    for it in pool:
        dates[it["source"]].add(it["timestamp"][:10])
    assert dates["news_headline"] == {"2020-02-03"}
    assert dates["dcpd_official"] == {"2020-02-03"}
    assert dates["prior_speech_excerpt"] == {"2020-02-03"}
    # Posts have exact times, so one from 5 pm ET, four hours before the speech, is still allowed
    assert dates["twitter"] == {"2020-02-04"}


def test_v1_builder_excludes_same_evening_speeches() -> None:
    sp = _late_speech()
    prior = [
        {"doc_id": f"p{d}", "speech_date": f"2020-02-{d:02d}", "genre": "RALLY", "location": "Reno, Nevada",
         "trump_text": " ".join(f"word{d}{i}" for i in range(80))}
        for d in (3, 4)
    ]
    social = pd.DataFrame([{"post_id": "a", "platform": "TWITTER", "created_at_utc": "2020-02-03T10:00:00Z", "text": "hello there"}])
    ids = {it["item_id"] for it in CandidatePoolBuilder(social, prior).build_pool_for_speech(sp)}
    assert "sp_p3" in ids and "sp_p4" not in ids


def test_audit_catches_the_old_leak() -> None:
    sp = _late_speech()
    leaked = {"item_id": "n4", "source": "news_headline", "timestamp": "2020-02-04T00:00:00Z", "text": "x"}
    with pytest.raises(AssertionError, match="news_headline"):
        audit_pools_strict({"sotu": {**sp, "candidates": [leaked]}})


@pytest.mark.parametrize(
    "ts, exact, expected",
    [
        ("2020-02-05T02:06:00Z", True, "2020-02-04"),  # 9:06 pm ET on the 4th
        ("2020-02-05T00:00:00Z", True, "2020-02-04"),  # exactly 7 pm ET on the 4th
        ("2020-02-05T00:00:00Z", False, "2020-02-05"),  # start time unknown: already a local date
        ("2020-02-05T17:00:00Z", True, "2020-02-05"),  # noon ET on the 5th
        ("2020-02-05T00:00:00Z", None, "2020-02-04"),  # exactness unknown: conservative
        ("", None, "2020-02-05"),
    ],
)
def test_cutoff_rule(ts: str, exact, expected: str) -> None:
    rec = {"speech_date": "2020-02-05", "speech_timestamp_utc": ts}
    if exact is not None:
        rec["has_exact_time"] = exact
    assert day_level_cutoff(rec) == expected
