"""Automated data leakage and schema integrity audit on generated `data/processed/*` files."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List, Set

import pandas as pd
import pytest

from slf.config import CUTOFFS, ProjectPaths, REPLAY_FRACTIONS
from slf.data.build_corpus import is_in_social_dark_gap, parse_utc
from slf.data.clean_dedup import is_repost_text, ngram_similarity, word_ngrams

PATHS = ProjectPaths()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    assert path.exists(), f"Missing canonical output file: {path}"
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


@pytest.fixture(scope="module")
def corpus_data() -> Dict[str, Any]:
    if not PATHS.speeches_clean_path.exists() or not PATHS.sft_train_path.exists():
        pytest.skip("Local processed corpus files not materialized (run `python -m slf.data.build_corpus` first).")
    return {
        "speeches_df": pd.read_parquet(PATHS.speeches_clean_path),
        "social_df": pd.read_parquet(PATHS.social_clean_path),
        "train": _load_jsonl(PATHS.sft_train_path),
        "val": _load_jsonl(PATHS.sft_val_path),
        "test": _load_jsonl(PATHS.eval_prospective_path),
        "kw_train": _load_jsonl(PATHS.keyword_tasks_train_path),
        "kw_val": _load_jsonl(PATHS.keyword_tasks_val_path),
        "kw_test": _load_jsonl(PATHS.keyword_tasks_test_path),
        "kw_bank": json.loads((PATHS.processed_dir / "keyword_bank.json").read_text(encoding="utf-8")),
        "report": json.loads(PATHS.data_report_path.read_text(encoding="utf-8")),
    }


def test_canonical_files_and_schemas(corpus_data: Dict[str, Any]) -> None:
    speeches_df = corpus_data["speeches_df"]
    social_df = corpus_data["social_df"]

    expected_speech_cols = {
        "doc_id", "source", "genre", "title", "location", "speech_date",
        "speech_timestamp_utc", "has_exact_time", "split", "text",
        "turns_json", "trump_word_count",
    }
    assert expected_speech_cols.issubset(set(speeches_df.columns))
    assert len(speeches_df) > 1000
    assert speeches_df["doc_id"].is_unique

    expected_social_cols = {
        "post_id", "platform", "created_at_utc", "text",
        "is_repost", "engagement", "gdelt_avg_tone", "gdelt_total_events",
    }
    assert expected_social_cols.issubset(set(social_df.columns))
    assert len(social_df) > 10000
    assert social_df["post_id"].is_unique

    expected_sft_keys = {
        "sample_id", "doc_id", "split", "genre", "speech_date",
        "speech_timestamp_utc", "location", "title", "recency_weight",
        "context_header", "turns", "trump_text", "context_post_ids",
        "max_context_timestamp_utc",
    }
    for split_key in ("train", "val", "test"):
        rows = corpus_data[split_key]
        assert len(rows) > 0, f"Split {split_key} should be non-empty"
        assert expected_sft_keys.issubset(set(rows[0].keys()))

    expected_kw_keys = {
        "task_id", "doc_id", "split", "genre", "speech_date",
        "speech_timestamp_utc", "progress_frac", "context_header",
        "prefix_text", "keyword", "aliases", "mentioned_in_prefix",
        "mentioned_in_recent_posts", "historical_base_rate", "label",
    }
    for kw_key in ("kw_train", "kw_val", "kw_test"):
        rows = corpus_data[kw_key]
        assert len(rows) > 0, f"Keyword split {kw_key} should be non-empty"
        assert expected_kw_keys.issubset(set(rows[0].keys()))


def test_zero_doc_id_overlap_across_splits(corpus_data: Dict[str, Any]) -> None:
    speeches_df = corpus_data["speeches_df"]
    train_ids = {r["doc_id"] for r in corpus_data["train"]}
    val_ids = {r["doc_id"] for r in corpus_data["val"]}
    test_ids = {r["doc_id"] for r in corpus_data["test"]}
    buffer_ids = set(speeches_df[speeches_df["split"] == "excluded_buffer"]["doc_id"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert buffer_ids.isdisjoint(train_ids)
    assert buffer_ids.isdisjoint(val_ids)
    assert buffer_ids.isdisjoint(test_ids)


def test_zero_near_duplicate_text_across_splits(corpus_data: Dict[str, Any]) -> None:
    """Assert zero exact or near-duplicate speeches leak across train/val/test boundaries."""
    train = corpus_data["train"]
    val = corpus_data["val"]
    test = corpus_data["test"]

    # 1. Exact normalized text disjointness across all splits
    norm_train = {r["trump_text"].strip().lower() for r in train}
    norm_val = {r["trump_text"].strip().lower() for r in val}
    norm_test = {r["trump_text"].strip().lower() for r in test}
    assert norm_train.isdisjoint(norm_val)
    assert norm_train.isdisjoint(norm_test)
    assert norm_val.isdisjoint(norm_test)

    # 2. Boundary +/-2 day 5-gram Jaccard / containment check across splits
    all_rows = train + val + test
    by_day = {}
    for r in all_rows:
        d_ord = dt.date.fromisoformat(r["speech_date"]).toordinal()
        by_day.setdefault(d_ord, []).append(r)

    shingle_cache: Dict[str, Set[str]] = {}
    for r in all_rows:
        d_ord = dt.date.fromisoformat(r["speech_date"]).toordinal()
        for off in range(-2, 3):
            for other in by_day.get(d_ord + off, ()):
                if other["split"] == r["split"]:
                    continue
                if r["doc_id"] >= other["doc_id"]:
                    continue
                sa = shingle_cache.setdefault(r["doc_id"], word_ngrams(r["trump_text"], 5))
                sb = shingle_cache.setdefault(other["doc_id"], word_ngrams(other["trump_text"], 5))
                jacc, cont = ngram_similarity(sa, sb)
                assert jacc < 0.35 and cont < 0.60, (
                    f"Cross-split near-duplicate leaked: {r['doc_id']} ({r['split']}) vs "
                    f"{other['doc_id']} ({other['split']}), jacc={jacc:.3f}, cont={cont:.3f}"
                )


def test_strict_chronological_boundaries(corpus_data: Dict[str, Any]) -> None:
    for r in corpus_data["train"]:
        assert r["split"] == "train"
        assert "2015-06-01" <= r["speech_date"] <= "2025-10-31"
        assert CUTOFFS.data_start_utc <= r["speech_timestamp_utc"] <= CUTOFFS.train_end_utc
        assert 0.15 <= r["recency_weight"] <= 1.0

    for r in corpus_data["val"]:
        assert r["split"] == "val"
        assert "2025-11-01" <= r["speech_date"] <= "2026-02-09"
        assert CUTOFFS.val_start_utc <= r["speech_timestamp_utc"] <= CUTOFFS.val_end_utc
        assert r["recency_weight"] == 1.0

    for r in corpus_data["test"]:
        assert r["split"] == "test_prospective"
        assert r["speech_date"] >= "2026-03-03"
        assert r["speech_timestamp_utc"] >= CUTOFFS.prospective_test_start_utc
        assert r["recency_weight"] == 1.0


def test_strict_utc_context_causality_every_sample(corpus_data: Dict[str, Any]) -> None:
    speeches_df = corpus_data["speeches_df"]
    exact_time_map = dict(zip(speeches_df["doc_id"], speeches_df["has_exact_time"]))

    social_df = corpus_data["social_df"]
    post_ts_map = dict(zip(social_df["post_id"], social_df["created_at_utc"]))

    dark_gap_checked = 0
    for split_key in ("train", "val", "test"):
        for r in corpus_data[split_key]:
            doc_id = r["doc_id"]
            speech_date = r["speech_date"]
            speech_ts = r["speech_timestamp_utc"]
            speech_dt = parse_utc(speech_ts)
            has_exact = bool(exact_time_map[doc_id])
            post_ids = r["context_post_ids"]
            max_ctx = r["max_context_timestamp_utc"]

            # Dark gap invariant
            if is_in_social_dark_gap(speech_ts):
                dark_gap_checked += 1
                assert post_ids == [], f"Dark gap speech {doc_id} unexpectedly paired posts"
                assert max_ctx is None
                assert "<NO_RECENT_POSTS>" in r["context_header"]
                continue

            if not post_ids:
                assert max_ctx is None
                assert "<NO_RECENT_POSTS>" in r["context_header"]
                continue

            assert max_ctx is not None
            max_ctx_dt = parse_utc(max_ctx)
            # Strict UTC causality: max_context_timestamp_utc < speech_timestamp_utc
            assert max_ctx_dt < speech_dt, (
                f"Causality breach on {doc_id}: max_ctx={max_ctx} >= speech={speech_ts}"
            )
            # When speech lacks exact clock timestamp, cap strictly < speech_date 00:00:00Z!
            if not has_exact:
                day_start_dt = parse_utc(f"{speech_date}T00:00:00Z")
                assert max_ctx_dt < day_start_dt, (
                    f"Same-day leakage on undated-time speech {doc_id}: "
                    f"max_ctx={max_ctx} >= {speech_date}T00:00:00Z"
                )

            # Verify every single paired post timestamp individually
            for pid in post_ids:
                assert pid in post_ts_map, f"Unknown paired post_id {pid}"
                p_dt = parse_utc(post_ts_map[pid])
                assert p_dt <= max_ctx_dt
                assert p_dt < speech_dt
                if not has_exact:
                    assert p_dt < parse_utc(f"{speech_date}T00:00:00Z")

    assert dark_gap_checked > 0, "Expected at least one speech inside 2021-2022 social dark gap"


def test_social_clean_hygiene(corpus_data: Dict[str, Any]) -> None:
    social_df = corpus_data["social_df"]
    assert not social_df["is_repost"].any(), "is_repost must always be False in social_clean"
    assert (social_df["created_at_utc"] >= CUTOFFS.data_start_utc).all()
    assert (social_df["text"].str.len() >= 15).all()
    assert not social_df["text"].str.contains(r"https?://|t\.co/", case=False, regex=True).any()
    assert not social_df["text"].apply(is_repost_text).any()
    assert set(social_df["platform"].unique()) == {"TWITTER", "TRUTH_SOCIAL"}


def test_keyword_tasks_hindsight_free_and_consistent(corpus_data: Dict[str, Any]) -> None:
    bank = corpus_data["kw_bank"]
    assert bank["derived_strictly_from"] == "sft_train.jsonl"
    assert 100 <= bank["bank_size"] <= 250

    bank_map = {e["keyword"]: e for e in bank["keywords"]}
    for entry in bank["keywords"]:
        assert entry["train_doc_hits"] > 0
        assert 0.0 < entry["historical_base_rate"] <= 1.0

    train_doc_ids = {r["doc_id"] for r in corpus_data["train"]}
    val_doc_ids = {r["doc_id"] for r in corpus_data["val"]}
    test_doc_ids = {r["doc_id"] for r in corpus_data["test"]}

    split_checks = [
        ("kw_train", "train", train_doc_ids, "2015-06-01", "2025-10-31"),
        ("kw_val", "val", val_doc_ids, "2025-11-01", "2026-02-09"),
        ("kw_test", "test_prospective", test_doc_ids, "2026-03-03", "2099-12-31"),
    ]
    for key, split_name, valid_docs, lo_date, hi_date in split_checks:
        rows = corpus_data[key]
        for r in rows:
            assert r["split"] == split_name
            assert r["doc_id"] in valid_docs
            assert lo_date <= r["speech_date"] <= hi_date
            assert r["progress_frac"] in REPLAY_FRACTIONS
            assert r["label"] in (0, 1)
            assert r["keyword"] in bank_map
            assert abs(r["historical_base_rate"] - bank_map[r["keyword"]]["historical_base_rate"]) < 1e-6
