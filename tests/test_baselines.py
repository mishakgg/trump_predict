"""Unit tests for statistical, strict-temporal retrieval, and frontier baselines."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np
import pytest

from slf.baselines.frontier import (
    FrontierEvaluator,
    FrontierRequest,
    build_keyword_prompt,
    build_next_word_prompt,
    build_topic_prompt,
    parse_keyword_response,
    parse_next_word_response,
    parse_topic_response,
)
from slf.baselines.retrieval import (
    RetrievalDocument,
    TemporalRetriever,
    parse_utc_timestamp,
)
from slf.baselines.statistical import (
    BOS_TOKEN,
    UNK_TOKEN,
    InterpolatedNgramLM,
    KeywordFrequencyBaseline,
    run_statistical_baselines,
)
from slf.config import ProjectPaths


@pytest.fixture
def scratch_dir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="slf_base_test_") as tmp:
        yield Path(tmp)


# ---------------------------------------------------------------------------
# InterpolatedNgramLM Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("smoothing", ["interpolated", "kneser_ney"])
def test_ngram_lm_probability_normalization_and_accuracy(smoothing: str) -> None:
    train_texts = [
        "we are going to make america great again and again",
        "we are going to bring back jobs and make america great again",
        "we are going to win big on trade and tariffs",
        "thank you very much we are going to win big",
    ]
    lm = InterpolatedNgramLM(smoothing=smoothing, min_count=1)
    lm.fit(train_texts)

    # Check strict probability normalization over vocab ∪ {<UNK>}
    for h2, h1 in [(BOS_TOKEN, BOS_TOKEN), ("we", "are"), ("make", "america"), ("unseen", "ctx")]:
        total_p = sum(lm.prob(w, h2, h1) for w in lm.vocab) + lm.prob(UNK_TOKEN, h2, h1)
        assert math.isclose(total_p, 1.0, rel_tol=1e-6)

    # Seen trigram strictly outranks unrelated word
    assert lm.prob("going", "we", "are") > lm.prob("tariffs", "we", "are")
    top5 = lm.predict_topk("we", "are", k=5)
    assert top5[0] == "going"
    assert len(top5) == 5

    # Score held-out speech containing both in-vocab phrases and OOV words
    stats = lm.score_text("we are going to make america great again xyzzyfoobar")
    assert stats["n_words"] == 9
    assert stats["oov_count"] == 1
    assert stats["top1"] > 0.4
    assert stats["top5"] >= stats["top1"]
    assert stats["approx_bpb"] > 0.0 and math.isfinite(stats["approx_bpb"])
    assert stats["word_perplexity"] > 1.0 and math.isfinite(stats["word_perplexity"])


def test_ngram_lm_recency_weighting_and_canonical_records() -> None:
    records = [
        {
            "doc_id": "old_1",
            "genre": "Political Rally",
            "recency_weight": 0.1,
            "trump_text": "we will talk about coal every day",
        },
        {
            "doc_id": "new_1",
            "genre": "Press Conference",
            "recency_weight": 5.0,
            "trump_text": "we will talk about tariffs every day",
        },
    ]
    lm = InterpolatedNgramLM(min_count=1).fit_records(records, use_recency_weights=True)
    assert lm.predict_topk("talk", "about", k=2)[0] == "tariffs"

    eval_res = lm.evaluate_records(records, stratify=True)
    assert eval_res["OVERALL"]["n_speeches"] == 2
    assert eval_res["RALLY"]["n_speeches"] == 1
    assert eval_res["NON_RALLY_SPOKEN"]["n_speeches"] == 1


# ---------------------------------------------------------------------------
# KeywordFrequencyBaseline Tests
# ---------------------------------------------------------------------------


def test_keyword_frequency_baselines_recency_and_logistic() -> None:
    train_tasks: List[Dict[str, Any]] = []
    # Keyword "tariffs": 0% positive in 2018, 100% positive in late 2025 -> recency > historical!
    for i in range(20):
        train_tasks.append(
            {
                "task_id": f"old_t_{i}",
                "doc_id": f"d_old_{i}",
                "genre": "Political Rally",
                "speech_timestamp_utc": f"2018-06-{1 + (i % 20):02d}T18:00:00Z",
                "progress_frac": 0.25,
                "keyword": "tariffs",
                "mentioned_in_prefix": False,
                "mentioned_in_recent_posts": False,
                "historical_base_rate": 0.5,
                "label": 0,
            }
        )
    for i in range(20):
        train_tasks.append(
            {
                "task_id": f"new_t_{i}",
                "doc_id": f"d_new_{i}",
                "genre": "Press Conference",
                "speech_timestamp_utc": f"2025-10-{1 + (i % 20):02d}T18:00:00Z",
                "progress_frac": 0.25,
                "keyword": "tariffs",
                "mentioned_in_prefix": True,
                "mentioned_in_recent_posts": True,
                "historical_base_rate": 0.5,
                "label": 1,
            }
        )
    # Keyword "nafta": 100% positive in 2018, 0% in late 2025 -> recency < historical!
    for i in range(20):
        train_tasks.append(
            {
                "task_id": f"old_n_{i}",
                "doc_id": f"d_oldn_{i}",
                "genre": "Political Rally",
                "speech_timestamp_utc": f"2018-06-{1 + (i % 20):02d}T18:00:00Z",
                "progress_frac": 0.0,
                "keyword": "nafta",
                "mentioned_in_prefix": False,
                "mentioned_in_recent_posts": True,
                "historical_base_rate": 0.5,
                "label": 1,
            }
        )
    for i in range(20):
        train_tasks.append(
            {
                "task_id": f"new_n_{i}",
                "doc_id": f"d_newn_{i}",
                "genre": "Remarks",
                "speech_timestamp_utc": f"2025-10-{1 + (i % 20):02d}T18:00:00Z",
                "progress_frac": 0.75,
                "keyword": "nafta",
                "mentioned_in_prefix": False,
                "mentioned_in_recent_posts": False,
                "historical_base_rate": 0.5,
                "label": 0,
            }
        )

    model = KeywordFrequencyBaseline(half_life_days=180.0).fit(train_tasks)

    probe_tariffs = [
        {
            "keyword": "tariffs",
            "genre": "Political Rally",
            "progress_frac": 0.25,
            "mentioned_in_prefix": True,
            "mentioned_in_recent_posts": True,
            "historical_base_rate": 0.5,
            "label": 1,
        },
        {
            "keyword": "nafta",
            "genre": "Remarks",
            "progress_frac": 0.75,
            "mentioned_in_prefix": False,
            "mentioned_in_recent_posts": False,
            "historical_base_rate": 0.5,
            "label": 0,
        },
    ]

    preds = model.predict_all(probe_tariffs)
    # Recency-weighted rate strictly exceeds uniform historical rate for surging "tariffs"
    assert preds["recency_weighted"][0] > preds["historical_base_rate"][0] + 0.2
    # Recency-weighted rate is strictly lower than uniform historical rate for decaying "nafta"
    assert preds["recency_weighted"][1] < preds["historical_base_rate"][1] - 0.2

    # Logistic calibrated model leverages recent posts & prefix cleanly
    weights = model.get_logistic_weights()
    assert weights is not None
    assert weights["mentioned_in_recent_posts"] > 0.0
    assert preds["logistic_calibrated"][0] > 0.8
    assert preds["logistic_calibrated"][1] < 0.2

    report = model.evaluate(probe_tariffs)
    bs_hist = report["variants"]["historical_base_rate"]["by_genre"]["OVERALL"]["brier_score"]
    bs_log = report["variants"]["logistic_calibrated"]["by_genre"]["OVERALL"]["brier_score"]
    assert bs_log < bs_hist


def test_keyword_baseline_single_class_safe_fallback() -> None:
    single_class = [
        {
            "keyword": "border",
            "speech_timestamp_utc": "2025-05-01T12:00:00Z",
            "progress_frac": 0.0,
            "mentioned_in_prefix": False,
            "mentioned_in_recent_posts": False,
            "historical_base_rate": 0.1,
            "label": 0,
        }
        for _ in range(5)
    ]
    model = KeywordFrequencyBaseline().fit(single_class)
    probs = model.predict_proba(single_class, variant="logistic_calibrated")
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_statistical_baselines_cli_runner(scratch_dir: Path) -> None:
    paths = ProjectPaths(root=scratch_dir)
    paths.ensure_dirs()

    sft_rows = [
        {
            "sample_id": "s1",
            "doc_id": "d1",
            "split": "train",
            "genre": "Political Rally",
            "speech_date": "2025-09-01",
            "speech_timestamp_utc": "2025-09-01T19:00:00Z",
            "recency_weight": 1.0,
            "context_header": "[CTX]",
            "turns": [{"speaker": "TRUMP", "text": "we are going to win big with tariffs"}],
            "trump_text": "we are going to win big with tariffs",
        },
        {
            "sample_id": "s2",
            "doc_id": "d2",
            "split": "val",
            "genre": "Press Conference",
            "speech_date": "2025-12-01",
            "speech_timestamp_utc": "2025-12-01T15:00:00Z",
            "recency_weight": 1.0,
            "context_header": "[CTX]",
            "turns": [{"speaker": "TRUMP", "text": "we are going to win big today"}],
            "trump_text": "we are going to win big today",
        },
    ]
    paths.sft_train_path.write_text(json.dumps(sft_rows[0]) + "\n", encoding="utf-8")
    paths.sft_val_path.write_text(json.dumps(sft_rows[1]) + "\n", encoding="utf-8")

    kw_rows = [
        {
            "task_id": f"k{i}",
            "doc_id": "d1",
            "split": "train",
            "genre": "Political Rally",
            "speech_date": "2025-09-01",
            "speech_timestamp_utc": "2025-09-01T19:00:00Z",
            "progress_frac": 0.25,
            "context_header": "[CTX]",
            "prefix_text": "hello",
            "keyword": "tariffs",
            "aliases": [],
            "mentioned_in_prefix": i % 2 == 0,
            "mentioned_in_recent_posts": i % 2 == 0,
            "historical_base_rate": 0.5,
            "label": 1 if i % 2 == 0 else 0,
        }
        for i in range(6)
    ]
    paths.keyword_tasks_train_path.write_text(
        "\n".join(json.dumps(r) for r in kw_rows) + "\n", encoding="utf-8"
    )
    paths.keyword_tasks_val_path.write_text(
        "\n".join(json.dumps(r) for r in kw_rows[:4]) + "\n", encoding="utf-8"
    )

    out_json = paths.eval_dir / "statistical_baselines.json"
    res = run_statistical_baselines(paths=paths, output_path=out_json, min_count=1)
    assert out_json.exists()
    assert res["ngram_lm"]["val"]["OVERALL"]["n_speeches"] == 1
    assert res["ngram_lm"]["test_prospective"]["status"] == "skipped_empty"
    assert "logistic_calibrated" in res["keyword_baselines"]["val"]["variants"]


# ---------------------------------------------------------------------------
# TemporalRetriever (Arm 3) STRICT ANTI-LEAKAGE Tests
# ---------------------------------------------------------------------------


def test_temporal_retriever_strict_anti_leakage() -> None:
    """ZERO future or simultaneous documents may EVER be returned, even with 100% BM25 match."""
    target_ts = "2026-03-10T18:00:00Z"
    target_dt = parse_utc_timestamp(target_ts)

    docs = [
        # Legitimate past docs
        RetrievalDocument.from_raw(
            doc_id="past_relevant_old",
            timestamp_utc="2025-12-01T12:00:00Z",
            text="Major speech on aluminum tariffs and steel manufacturing in Pennsylvania.",
            source_type="speech",
            genre="Political Rally",
            title="Pennsylvania Rally",
        ),
        RetrievalDocument.from_raw(
            doc_id="past_relevant_recent",
            timestamp_utc="2026-03-09T10:00:00Z",
            text="Truth Social post announcing reciprocal tariffs on steel and aluminum!",
            source_type="truth_social",
        ),
        RetrievalDocument.from_raw(
            doc_id="past_prev_day_undated",
            timestamp_utc="2026-03-09",  # conservatively 2026-03-09T23:59:59Z < 2026-03-10T18:00:00Z
            text="Yesterday remarks about tariffs and trade deficit.",
            source_type="speech",
        ),
        # FORBIDDEN: same-day undated doc (conservatively 2026-03-10T23:59:59Z > target)
        RetrievalDocument.from_raw(
            doc_id="LEAK_same_day_undated",
            timestamp_utc="2026-03-10",
            text="EXACT QUERY MATCH reciprocal tariffs steel aluminum semiconductors border!",
            source_type="speech",
        ),
        # FORBIDDEN: exact same timestamp (t == target_ts)
        RetrievalDocument.from_raw(
            doc_id="LEAK_exact_same_ts",
            timestamp_utc="2026-03-10T18:00:00Z",
            text="EXACT QUERY MATCH reciprocal tariffs steel aluminum semiconductors border!",
            source_type="truth_social",
        ),
        # FORBIDDEN: 1 second in the future
        RetrievalDocument.from_raw(
            doc_id="LEAK_plus_1sec",
            timestamp_utc="2026-03-10T18:00:01Z",
            text="EXACT QUERY MATCH reciprocal tariffs steel aluminum semiconductors border!",
            source_type="truth_social",
        ),
        # FORBIDDEN: next day future
        RetrievalDocument.from_raw(
            doc_id="LEAK_next_day",
            timestamp_utc="2026-03-11T08:00:00Z",
            text="EXACT QUERY MATCH reciprocal tariffs steel aluminum semiconductors border!",
            source_type="speech",
        ),
    ]

    retriever = TemporalRetriever(tau_days=60.0, bm25_weight=0.7, recency_weight=0.3)
    retriever.add_documents(docs).build_index()

    query = "EXACT QUERY MATCH reciprocal tariffs steel aluminum semiconductors border"
    results = retriever.retrieve(query=query, target_timestamp_utc=target_ts, top_k=10)

    returned_ids = {r.document.doc_id for r in results}
    assert len(results) == 3
    assert returned_ids == {"past_relevant_old", "past_relevant_recent", "past_prev_day_undated"}
    for r in results:
        assert not r.document.doc_id.startswith("LEAK_")
        assert r.document.timestamp_utc < target_dt
        assert r.age_days > 0.0

    # Recent matching past post should outrank older past speech
    assert results[0].document.doc_id == "past_relevant_recent"

    # When target is date-only "2026-03-10" (00:00:00Z), even 2026-03-10T00:00:01Z is blocked
    retriever_extra = TemporalRetriever().add_documents(
        [
            RetrievalDocument.from_raw(
                doc_id="same_day_morning",
                timestamp_utc="2026-03-10T01:00:00Z",
                text="tariffs announcement",
            ),
            RetrievalDocument.from_raw(
                doc_id="day_before",
                timestamp_utc="2026-03-09T20:00:00Z",
                text="tariffs preview",
            ),
        ]
    )
    res_date_only = retriever_extra.retrieve("tariffs", target_timestamp_utc="2026-03-10", top_k=5)
    assert [r.document.doc_id for r in res_date_only] == ["day_before"]

    # Exclude doc_id & min_gap_seconds
    res_excl = retriever.retrieve(
        query="tariffs",
        target_timestamp_utc=target_ts,
        top_k=5,
        exclude_doc_ids={"past_relevant_recent"},
    )
    assert "past_relevant_recent" not in {r.document.doc_id for r in res_excl}

    # Formatted block & RL candidate pool metadata
    formatted = retriever.format_retrieved_context(results, max_chars=500, snippet_chars=120)
    assert formatted.startswith("[RETRIEVED_HISTORICAL_CONTEXT]")
    assert formatted.endswith("[/RETRIEVED_HISTORICAL_CONTEXT]")
    assert len(formatted) <= 500

    pool = retriever.get_candidate_pool(query=query, target_timestamp_utc=target_ts, pool_size=5)
    assert len(pool) == 3
    for item in pool:
        assert {"doc_id", "bm25_score", "recency_score", "combined_score", "age_days", "token_estimate"}.issubset(
            item.keys()
        )

    # Invalid timestamp raises ValueError
    with pytest.raises(ValueError):
        retriever.retrieve("tariffs", target_timestamp_utc="not-a-date")


def test_temporal_retriever_dense_graceful_fallback() -> None:
    """use_dense=True without sentence_transformers locally falls back cleanly when strict_dense=False."""
    retriever = TemporalRetriever(use_dense=True, strict_dense=False)
    retriever.add_documents(
        [
            RetrievalDocument.from_raw(
                doc_id="d1",
                timestamp_utc="2026-01-01T00:00:00Z",
                text="energy independence drill baby drill",
            )
        ]
    )
    res = retriever.retrieve("energy independence", target_timestamp_utc="2026-02-01T00:00:00Z", top_k=3)
    assert len(res) == 1
    assert res[0].document.doc_id == "d1"


# ---------------------------------------------------------------------------
# FrontierEvaluator (Parsing, Disk Cache, Dry-Run Costing, Retries) Tests
# ---------------------------------------------------------------------------


def test_frontier_parsers_handle_fences_and_edge_cases() -> None:
    raw_nw = 'Sure! Here is the JSON:\n```json\n{"top5": ["America!", "the", "great", "AMERICA", "again", "extra"]}\n```'
    assert parse_next_word_response(raw_nw, k=5) == ["america", "the", "great", "again", "extra"]

    p1, r1 = parse_keyword_response('{"probability": 0.78, "brief_rationale": "Posted about tariffs."} ')
    assert math.isclose(p1, 0.78)
    assert "tariffs" in r1

    # Percentage auto-scaling & clamping
    p2, _ = parse_keyword_response('{"probability": 85}')
    assert math.isclose(p2, 0.85)
    p3, _ = parse_keyword_response('{"probability": -0.5}')
    assert p3 == 0.0

    pred_t, dist, _ = parse_topic_response(
        '{"predicted_topic": "Trade", "topic_probabilities": {"Trade": 0.6, "Border": 0.2}}',
        candidate_topics=["Trade", "Border", "Energy"],
    )
    assert pred_t == "Trade"
    assert math.isclose(sum(dist.values()), 1.0)
    assert math.isclose(dist["Trade"], 0.75)

    # Prompt builders smoke test
    assert "tariffs" in build_keyword_prompt("[CTX]", "hello", "tariffs", aliases=["tariff"], progress_frac=0.5)
    assert "top5" in build_next_word_prompt("[CTX]", "we are going to")
    assert "Trade" in build_topic_prompt("[CTX]", "we are going to", ["Trade", "Border"])


def test_frontier_disk_cache_dry_run_and_retry(scratch_dir: Path) -> None:
    cache_file = scratch_dir / "frontier_cache.jsonl"
    call_counter = {"n": 0, "transient_left": 2}
    sleep_calls: List[float] = []

    def _mock_provider(req: FrontierRequest) -> Tuple[str, int, int]:
        call_counter["n"] += 1
        if call_counter["transient_left"] > 0:
            call_counter["transient_left"] -= 1
            raise RuntimeError("HTTP 429 rate limit exceeded")
        prob = 0.85 if "tariffs" in req.user_prompt.lower() else 0.15
        return json.dumps({"probability": prob, "brief_rationale": "mock"}), 100, 20

    tasks = [
        {
            "task_id": "kw_1",
            "genre": "Political Rally",
            "progress_frac": 0.0,
            "context_header": "[CTX] recent post on tariffs",
            "prefix_text": "",
            "keyword": "tariffs",
            "aliases": [],
            "label": 1,
        },
        {
            "task_id": "kw_2",
            "genre": "Press Conference",
            "progress_frac": 0.25,
            "context_header": "[CTX] economy remarks",
            "prefix_text": "thank you everyone",
            "keyword": "healthcare",
            "aliases": [],
            "label": 0,
        },
    ]

    ev1 = FrontierEvaluator(
        provider="openai",
        model="gpt-4o",
        cache_path=cache_file,
        provider_fn=_mock_provider,
        sleep_fn=lambda d: sleep_calls.append(d),
    )

    # Dry-run before any live call -> 0 cached, 2 uncached, 0 provider calls
    dry_before = ev1.evaluate_keyword_tasks(tasks, dry_run=True)
    assert dry_before["mode"] == "dry_run"
    assert dry_before["cost_estimate"]["cached_requests"] == 0
    assert dry_before["cost_estimate"]["uncached_requests"] == 2
    assert dry_before["cost_estimate"]["estimated_total_usd"] > 0.0
    assert call_counter["n"] == 0

    # Live call triggers 2 transient retries on first request + 2 successful calls = 4 invocations
    live1 = ev1.evaluate_keyword_tasks(tasks, dry_run=False)
    assert live1["mode"] == "live"
    assert live1["usage"]["cache_hits"] == 0
    assert live1["usage"]["live_calls"] == 2
    assert len(sleep_calls) == 2
    assert call_counter["n"] == 4
    assert cache_file.exists()

    # Reload a brand-new evaluator from the same cache file -> ZERO live API calls!
    ev2 = FrontierEvaluator(
        provider="openai",
        model="gpt-4o",
        cache_path=cache_file,
        provider_fn=_mock_provider,
        sleep_fn=lambda d: sleep_calls.append(d),
    )
    dry_after = ev2.evaluate_keyword_tasks(tasks, dry_run=True)
    assert dry_after["cost_estimate"]["cached_requests"] == 2
    assert dry_after["cost_estimate"]["uncached_requests"] == 0
    assert dry_after["cost_estimate"]["estimated_total_usd"] == 0.0

    live2 = ev2.evaluate_keyword_tasks(tasks, dry_run=False)
    assert live2["usage"]["cache_hits"] == 2
    assert live2["usage"]["live_calls"] == 0
    assert call_counter["n"] == 4  # Strictly unchanged!

    # Next-word and topic task-parity evaluation with mock provider
    def _task_provider(req: FrontierRequest) -> Tuple[str, int, int]:
        if req.task_type == "next_word":
            return json.dumps({"top5": ["win", "make", "bring", "have", "do"]}), 50, 12
        return json.dumps(
            {
                "predicted_topic": "Trade",
                "topic_probabilities": {"Trade": 0.8, "Border": 0.2},
                "brief_rationale": "Tariffs mentioned",
            }
        ), 60, 25

    ev_multi = FrontierEvaluator(
        provider="anthropic",
        model="claude-sonnet-4-20250514",
        cache_path=scratch_dir / "multi_cache.jsonl",
        provider_fn=_task_provider,
    )
    nw_res = ev_multi.evaluate_next_word_probes(
        [{"genre": "Political Rally", "context_header": "[CTX]", "prefix_text": "we will", "target_word": "win"}]
    )
    assert nw_res["by_genre"]["OVERALL"]["top1"] == 1.0

    topic_res = ev_multi.evaluate_topic_tasks(
        [
            {
                "genre": "Press Conference",
                "context_header": "[CTX]",
                "prefix_text": "tariffs on steel",
                "progress_frac": 0.25,
                "topic_label": "Trade",
            }
        ],
        candidate_topics=["Trade", "Border"],
    )
    assert topic_res["by_genre"]["OVERALL"]["accuracy"] == 1.0

    # Non-retryable error fails immediately without sleeping
    non_retry_sleeps: List[float] = []

    def _bad_provider(req: FrontierRequest) -> Tuple[str, int, int]:
        raise ValueError("invalid model parameter")

    ev_fail = FrontierEvaluator(
        provider="gemini",
        cache_path=scratch_dir / "fail_cache.jsonl",
        provider_fn=_bad_provider,
        sleep_fn=lambda d: non_retry_sleeps.append(d),
    )
    with pytest.raises(ValueError):
        ev_fail.evaluate_keyword_tasks(tasks[:1], dry_run=False)
    assert len(non_retry_sleeps) == 0
