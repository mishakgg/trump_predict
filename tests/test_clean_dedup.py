"""Unit tests for cleaning, speaker-turn parsing, deduplication, and UTC causal pairing."""

from __future__ import annotations

import json
import pandas as pd
import pytest

from slf.data.build_corpus import (
    SocialIndex,
    compute_context_window,
    compute_recency_weight,
    format_context_header,
    is_in_social_dark_gap,
)
from slf.data.clean_dedup import (
    assign_split,
    clean_social_text,
    classify_speaker_label,
    deduplicate_speeches,
    is_dcpd_spoken,
    is_repost_text,
    normalize_genre,
    parse_dcpd_timestamp,
    parse_dcpd_turns,
    parse_speaker_turns,
    strip_html,
)
from slf.data.keyword_tasks import build_train_only_keyword_bank


def test_strip_html_and_clean_social_text() -> None:
    raw = '<p>Big tariff announcement today! Check https://t.co/abc123 &amp; www.example.com <br/>MAKE AMERICA GREAT!</p>'
    cleaned = clean_social_text(raw)
    assert "<" not in cleaned and ">" not in cleaned
    assert "t.co" not in cleaned and "www.example.com" not in cleaned
    assert "&amp;" not in cleaned
    assert "Big tariff announcement today! & MAKE AMERICA GREAT!" in cleaned.replace("  ", " ") or (
        "Big tariff announcement today!" in cleaned and "&" in cleaned
    )


def test_repost_detection() -> None:
    assert is_repost_text("RT @realDonaldTrump Great speech tonight!")
    assert is_repost_text("RT: https://truthsocial.com/users/realDonaldTrump/statuses/123")
    assert is_repost_text(' "RT @FoxNews Breaking news"')
    assert is_repost_text("ReTruth @someone check this out")
    assert not is_repost_text("Returning to Washington after a terrific rally in Ohio!")
    assert not is_repost_text("The border is more secure than ever before.")


def test_parse_speaker_turns_plain_text() -> None:
    transcript = """
    Moderator: Welcome back, Mr. President. Let's talk about tariffs.
    Donald Trump: Thank you very much. Tariffs are the most beautiful word in the dictionary.
    We are going to bring manufacturing back to America.
    Reporter: Will that apply to Europe as well?
    THE PRESIDENT: It applies to everybody who treats us unfairly.
    Q: What about China?
    TRUMP: China has been ripping us off for decades.
    """
    turns = parse_speaker_turns(transcript)
    assert len(turns) == 6
    assert [t["speaker"] for t in turns] == [
        "OTHER", "TRUMP", "OTHER", "TRUMP", "OTHER", "TRUMP"
    ]
    assert "bring manufacturing back" in turns[1]["text"]
    assert "ripping us off" in turns[5]["text"]
    assert all("Moderator" not in t["text"] for t in turns)


def test_parse_speaker_turns_monologue() -> None:
    rally = "Thank you Ohio! It is great to be back in this tremendous state.\nWe are winning."
    turns = parse_speaker_turns(rally)
    assert len(turns) == 1
    assert turns[0]["speaker"] == "TRUMP"
    assert "Thank you Ohio!" in turns[0]["text"]


def test_parse_dcpd_turns_inline_switches() -> None:
    body_paras = [
        {
            "text": "The President. So what would you like us to do? Speaker Johnson. Sign your orders here— The President. Thank you, Mike.",
            "runs": [
                (True, "The President."),
                (False, "So what would you like us to do?"),
                (True, "Speaker Johnson."),
                (False, "Sign your orders here—"),
                (True, "The President."),
                (False, "Thank you, Mike."),
            ],
        },
        {
            "text": "Q. Are tariffs starting tomorrow?",
            "runs": [(True, "Q."), (False, "Are tariffs starting tomorrow?")],
        },
        {
            "text": "President Trump. Yes, twenty-five percent.",
            "runs": [(True, "President Trump."), (False, "Yes, twenty-five percent.")],
        },
    ]
    turns = parse_dcpd_turns(body_paras)
    assert [t["speaker"] for t in turns] == ["TRUMP", "OTHER", "TRUMP", "OTHER", "TRUMP"]
    assert "twenty-five percent" in turns[-1]["text"]


def test_classify_speaker_label() -> None:
    assert classify_speaker_label("The President.") == "TRUMP"
    assert classify_speaker_label("President Donald J. Trump:") == "TRUMP"
    assert classify_speaker_label("TRUMP") == "TRUMP"
    assert classify_speaker_label("Q.") == "OTHER"
    assert classify_speaker_label("Vice President Pence.") == "OTHER"
    assert classify_speaker_label("Audience members.") == "OTHER"


def test_dcpd_spoken_filter_and_genre() -> None:
    assert not is_dcpd_spoken("Executive Order 14150—Tariffs", "Executive Orders : Trade", "")
    assert not is_dcpd_spoken("Message on the Observance of Holi", "Letters and Messages : Holi", "")
    assert is_dcpd_spoken(
        "Remarks Prior to a Meeting With Chancellor Merz and an Exchange With Reporters",
        "Addresses and Remarks : Germany; Interviews With the News Media : Exchanges with reporters",
        "NOTE: The President spoke at 2:14 p.m. in the Oval Office.",
    )
    assert normalize_genre("", title="The President's News Conference in Miami, Florida") == "PRESS_CONF"
    assert (
        normalize_genre("", title="Remarks in an Exchange With Reporters Aboard Air Force One")
        == "GAGGLE"
    )
    assert normalize_genre("", title="Remarks During a Telerally for Nevada Candidates") == "RALLY"
    assert normalize_genre("", title="Inaugural Address") == "SPEECH"


def test_parse_dcpd_timestamp_dst_and_conservative_fallback() -> None:
    # Summer EDT (UTC-4): 2:15 p.m. EDT -> 18:15:00Z
    d, ts, exact = parse_dcpd_timestamp(
        "2026-07-15",
        "Washington, DC",
        "NOTE: The President spoke at 2:15 p.m. in the Oval Office at the White House.",
    )
    assert exact is True
    assert d == "2026-07-15"
    assert ts == "2026-07-15T18:15:00Z"

    # Winter EST (UTC-5): 9:30 p.m. EST -> next UTC day 02:30:00Z!
    d2, ts2, exact2 = parse_dcpd_timestamp(
        "2026-01-15",
        "Palm Beach, FL",
        "NOTE: The President spoke at approximately 9:30 p.m. at the Mar-a-Lago Club.",
    )
    assert exact2 is True
    assert d2 == "2026-01-16"
    assert ts2 == "2026-01-16T02:30:00Z"

    # In-flight Air Force One -> conservative fallback has_exact_time=False
    d3, ts3, exact3 = parse_dcpd_timestamp(
        "2026-04-10",
        "",
        "NOTE: The President spoke at 6:15 p.m. in the press cabin.",
        title="Remarks in an Exchange With Reporters Aboard Air Force One",
    )
    assert exact3 is False
    assert d3 == "2026-04-10"
    assert ts3 == "2026-04-10T00:00:00Z"


def test_deduplicate_speeches_plus_minus_2_days_and_metadata_transfer() -> None:
    base_text = (
        "Thank you very much everybody we are thrilled to be here in Pennsylvania "
        "talking about manufacturing tariffs energy jobs and securing our southern border "
        "for all hardworking American families across this great nation tonight."
    )
    variant_text = (
        "Thank you very much everybody we are thrilled to be here in Pennsylvania "
        "talking about manufacturing tariffs energy jobs and securing our southern border "
        "for all hardworking American families across this great nation tonight! Thank you!"
    )
    different_text = (
        "Today we signed a major healthcare and pharmaceutical pricing executive order "
        "lowering prescription medicine costs for seniors across Medicare and Medicaid."
    )

    def _rec(doc_id: str, source: str, date: str, text: str, loc: str = "") -> dict:
        turns = [{"speaker": "TRUMP", "text": text}]
        return {
            "doc_id": doc_id,
            "source": source,
            "genre": "RALLY",
            "title": "Test",
            "location": loc,
            "speech_date": date,
            "speech_timestamp_utc": f"{date}T00:00:00Z",
            "has_exact_time": False,
            "text": text,
            "turns_json": json.dumps(turns),
            "trump_word_count": len(text.split()),
        }

    records = [
        _rec("fb_1", "factbase", "2024-10-10", base_text, loc=""),
        # Duplicate 1 day shifted in TRUMP-CHRONOS with richer location metadata
        _rec("chronos_1", "trump_chronos", "2024-10-11", variant_text, loc="Butler, PA"),
        # Unrelated speech on same day -> must be kept
        _rec("dcpd_2", "govinfo_dcpd", "2024-10-10", different_text, loc="Washington, DC"),
        # Identical speech 5 days later (outside +/-2 day window) -> must be kept
        _rec("chronos_3", "trump_chronos", "2024-10-16", base_text, loc="Erie, PA"),
    ]
    kept, stats = deduplicate_speeches(records, day_window=2)
    kept_ids = {r["doc_id"] for r in kept}
    assert kept_ids == {"fb_1", "dcpd_2", "chronos_3"}
    assert stats["dropped_count"] == 1
    # Verify metadata transfer from dropped chronos_1 -> kept fb_1
    fb_kept = next(r for r in kept if r["doc_id"] == "fb_1")
    assert fb_kept["location"] == "Butler, PA"


def test_strict_utc_context_causality_and_dark_gap() -> None:
    social_df = pd.DataFrame(
        [
            {"post_id": "p1", "platform": "TRUTH_SOCIAL", "created_at_utc": "2026-05-01T12:00:00Z", "text": "Before noon", "gdelt_avg_tone": -1.5},
            {"post_id": "p2", "platform": "TRUTH_SOCIAL", "created_at_utc": "2026-05-02T00:00:00Z", "text": "Exact midnight", "gdelt_avg_tone": -1.2},
            {"post_id": "p3", "platform": "TRUTH_SOCIAL", "created_at_utc": "2026-05-02T14:59:59Z", "text": "1 sec before speech", "gdelt_avg_tone": -1.0},
            {"post_id": "p4", "platform": "TRUTH_SOCIAL", "created_at_utc": "2026-05-02T15:00:00Z", "text": "Exact speech start (MUST EXCLUDE)", "gdelt_avg_tone": -0.5},
            {"post_id": "p5", "platform": "TRUTH_SOCIAL", "created_at_utc": "2026-05-02T16:00:00Z", "text": "Post-speech reaction (MUST EXCLUDE)", "gdelt_avg_tone": 0.0},
            {"post_id": "p_old", "platform": "TRUTH_SOCIAL", "created_at_utc": "2026-04-28T10:00:00Z", "text": "Outside 72h lookback", "gdelt_avg_tone": 0.0},
        ]
    )
    idx = SocialIndex(social_df)

    # Case 1: has_exact_time=True at 2026-05-02T15:00:00Z -> includes p1, p2, p3 ONLY (never p4, p5, p_old)
    matched_exact = idx.query_strictly_preceding(
        speech_date="2026-05-02",
        speech_timestamp_utc="2026-05-02T15:00:00Z",
        has_exact_time=True,
    )
    assert [p["post_id"] for p in matched_exact] == ["p1", "p2", "p3"]

    # Case 2: has_exact_time=False on 2026-05-02 -> capped at 2026-05-01T23:59:59Z -> includes ONLY p1 (never p2/p3/p4/p5!)
    matched_no_time = idx.query_strictly_preceding(
        speech_date="2026-05-02",
        speech_timestamp_utc="2026-05-02T00:00:00Z",
        has_exact_time=False,
    )
    assert [p["post_id"] for p in matched_no_time] == ["p1"]

    # Case 3: Dark gap (2021-01-09..2022-02-20) -> explicit <NO_RECENT_POSTS>
    assert is_in_social_dark_gap("2021-07-04T18:00:00Z")
    hdr = format_context_header(
        "2021-07-04", "2021-07-04T18:00:00Z", "RALLY", "Sarasota, FL", "Rally", []
    )
    assert "<NO_RECENT_POSTS>" in hdr


def test_split_boundaries_and_recency_weights() -> None:
    assert assign_split("2015-05-31T23:59:59Z") is None
    assert assign_split("2015-06-01T00:00:00Z") == "train"
    assert assign_split("2025-10-31T23:59:59Z") == "train"
    assert assign_split("2025-11-01T00:00:00Z") == "val"
    assert assign_split("2026-02-09T23:59:59Z") == "val"
    assert assign_split("2026-02-10T00:00:00Z") == "excluded_buffer"
    assert assign_split("2026-03-02T23:59:59Z") == "excluded_buffer"
    assert assign_split("2026-03-03T00:00:00Z") == "test_prospective"

    w_old = compute_recency_weight("2015-06-16T00:00:00Z", "train")
    w_new = compute_recency_weight("2025-10-31T12:00:00Z", "train")
    assert 0.15 <= w_old < w_new <= 1.0
    assert compute_recency_weight("2026-05-01T12:00:00Z", "test_prospective") == 1.0


def test_train_only_keyword_bank_derivation() -> None:
    samples = [
        {"trump_text": "China tariffs border fentanyl inflation jobs", "recency_weight": 0.9},
        {"trump_text": "Tariff on Chinese imports and border security", "recency_weight": 0.8},
        {"trump_text": "Ukraine Russia NATO sanctions nuclear peace", "recency_weight": 0.7},
        {"trump_text": "Iran Israel Gaza hostages ceasefire military", "recency_weight": 0.95},
        {"trump_text": "Inflation mortgage economy manufacturing jobs", "recency_weight": 0.85},
    ]
    bank = build_train_only_keyword_bank(samples, bank_size=15, min_df=0.1, max_df=0.9)
    kws = {e["keyword"] for e in bank}
    assert "tariffs" in kws or "china" in kws
    for e in bank:
        assert 0.0 < e["historical_base_rate"] <= 1.0
        assert len(e["aliases"]) >= 1
