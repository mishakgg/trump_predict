"""Unit tests for SLF evaluation metrics, replay masking, and diagnostic gate."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import pytest

from slf.config import REPLAY_FRACTIONS
from slf.eval.diagnostic import (
    format_decision_table,
    run_diagnostic_with_scorers,
    select_stratified_speeches,
)
from slf.eval.metrics import (
    binary_log_loss,
    bits_per_byte,
    brier_score,
    brier_skill_score,
    classify_genre_bucket,
    evaluate_keyword_predictions,
    expected_calibration_error,
    macro_f1,
    next_word_topk_accuracy,
    normalize_word,
    perplexity_from_nll,
    pr_auc,
    precision_at_k,
    sanitize_for_json,
    stratify_by_genre,
    stratify_by_progress,
)
from slf.eval.replay import (
    IncrementalReplayHarness,
    ReplayScorer,
    SpeechScoreResult,
    align_tokens_to_segments,
    build_speech_segments,
    format_keyword_yesno_prompt,
    log_odds_to_prob,
    slice_speech_prefix,
)


# ---------------------------------------------------------------------------
# Metric Unit Tests
# ---------------------------------------------------------------------------


def test_normalize_word_and_next_word_topk_accuracy() -> None:
    assert normalize_word("  America! ") == "america"
    assert normalize_word('"Don\'t,"') == "don't"

    preds = [
        ["America", "the", "great", "again", "people"],
        ["very", "big", "tremendous", "deal", "win"],
        ["wrong1", "wrong2", "wrong3", "wrong4", "wrong5"],
    ]
    targets = ["america!", "Deal.", "tariffs"]
    res = next_word_topk_accuracy(preds, targets, normalize=True, ks=(1, 5))
    assert res["n"] == 3
    assert math.isclose(res["top1"], 1 / 3, rel_tol=1e-9)
    assert math.isclose(res["top5"], 2 / 3, rel_tol=1e-9)

    raw = next_word_topk_accuracy(preds, targets, normalize=False, ks=(1, 5))
    assert raw["top1"] == 0.0
    assert raw["top5"] == 0.0

    with pytest.raises(ValueError):
        next_word_topk_accuracy(preds[:2], targets)
    with pytest.raises(ValueError):
        next_word_topk_accuracy([], [])


def test_bits_per_byte_and_perplexity_exact() -> None:
    # 10 bytes with 10 * ln(2) nats = exactly 1.0 bit per byte
    text = "tariff—2026"  # em-dash is 3 bytes in UTF-8
    utf8_bytes = len(text.encode("utf-8"))
    assert utf8_bytes == len(text) + 2  # verifies multi-byte char length

    nll = utf8_bytes * math.log(2.0) * 1.25
    assert math.isclose(bits_per_byte(nll, utf8_bytes), 1.25, rel_tol=1e-12)
    assert math.isclose(perplexity_from_nll(10.0 * math.log(5.0), 10), 5.0, rel_tol=1e-12)

    with pytest.raises(ValueError):
        bits_per_byte(10.0, 0)
    with pytest.raises(ValueError):
        bits_per_byte(-1.0, 10)
    with pytest.raises(ValueError):
        perplexity_from_nll(1.0, 0)


def test_brier_and_binary_log_loss() -> None:
    assert brier_score([0.0, 1.0, 1.0, 0.0], [0, 1, 1, 0]) == 0.0
    assert brier_score([1.0, 0.0], [0, 1]) == 1.0
    assert math.isclose(brier_score([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]), 0.25)
    assert math.isclose(brier_skill_score([0.0, 1.0], [0, 1]), 1.0)
    assert math.isclose(brier_skill_score([0.5, 0.5], [0, 1]), 0.0)

    # Exact log loss at p = 0.8 for y = 1 and p = 0.2 for y = 0
    expected_ll = -math.log(0.8)
    assert math.isclose(binary_log_loss([0.8, 0.2], [1, 0]), expected_ll, rel_tol=1e-9)

    # Clipping safety at 0.0 and 1.0 must never return inf or nan
    extreme_ll = binary_log_loss([0.0, 1.0], [1, 0], eps=1e-6)
    assert math.isfinite(extreme_ll)
    assert math.isclose(extreme_ll, -math.log(1e-6), rel_tol=1e-9)


def test_expected_calibration_error_perfect_and_overconfident() -> None:
    # Perfect calibration at endpoints 0.0 and 1.0 (verifies both boundary bins!)
    ece_ext, bins_ext = expected_calibration_error([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1], n_bins=10)
    assert math.isclose(ece_ext, 0.0, abs_tol=1e-12)
    assert sum(b["count"] for b in bins_ext) == 4
    assert bins_ext[0]["count"] == 2
    assert bins_ext[-1]["count"] == 2

    # Perfect interior calibration: p=0.5 with 50% positive rate
    ece_mid, bins_mid = expected_calibration_error([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1], n_bins=10)
    assert math.isclose(ece_mid, 0.0, abs_tol=1e-12)
    assert sum(b["count"] for b in bins_mid) == 4

    # Overconfident: always predicts 0.9, true accuracy is 0.5 -> ECE = |0.9 - 0.5| = 0.4
    ece_over, bins_over = expected_calibration_error(
        [0.9] * 10, [1, 1, 1, 1, 1, 0, 0, 0, 0, 0], n_bins=10
    )
    assert math.isclose(ece_over, 0.4, abs_tol=1e-12)
    assert ece_over > 0.0
    # Ensure reliability bin stats serialize cleanly to strict JSON
    json.dumps(sanitize_for_json(bins_over))


def test_precision_at_k_and_tie_invariance() -> None:
    probs = [0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10]
    labels = [1, 1, 0, 1, 0, 0, 0, 0, 0, 0]
    pak = precision_at_k(probs, labels, k_fracs=(0.1, 0.2, 0.5), k_counts=(4,))
    assert math.isclose(pak["p@10%"], 1.0)
    assert math.isclose(pak["p@20%"], 1.0)
    assert math.isclose(pak["p@50%"], 3 / 5)
    assert math.isclose(pak["p@4"], 3 / 4)

    # All-tied scores must yield exact positive rate regardless of ordering
    tied_a = precision_at_k([0.5] * 6, [1, 1, 0, 0, 0, 0], k_fracs=(0.5,))
    tied_b = precision_at_k([0.5] * 6, [0, 0, 0, 0, 1, 1], k_fracs=(0.5,))
    assert math.isclose(tied_a["p@50%"], 1 / 3, rel_tol=1e-12)
    assert math.isclose(tied_b["p@50%"], 1 / 3, rel_tol=1e-12)


def test_pr_auc_and_macro_f1() -> None:
    assert math.isclose(pr_auc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]), 1.0)
    assert pr_auc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]) < 0.5
    # Degenerate all-zero and all-one label sets handled without error
    assert pr_auc([0.2, 0.8], [0, 0]) == 0.0
    assert pr_auc([0.2, 0.8], [1, 1]) == 1.0

    assert math.isclose(macro_f1([1, 0, 1, 0], [1, 0, 1, 0]), 1.0)
    assert math.isclose(macro_f1(["a", "b", "c"], ["a", "b", "a"]), (2 / 3 + 1.0 + 0.0) / 3)


def test_genre_and_progress_stratification() -> None:
    assert classify_genre_bucket("Political Rally") == "RALLY"
    assert classify_genre_bucket("CPAC Speech") == "RALLY"
    assert classify_genre_bucket("Republican National Convention") == "RALLY"
    assert classify_genre_bucket("Press Conference") == "NON_RALLY_SPOKEN"
    assert classify_genre_bucket("Press Gaggle") == "NON_RALLY_SPOKEN"
    assert classify_genre_bucket("Interview") == "NON_RALLY_SPOKEN"
    assert classify_genre_bucket("Remarks") == "NON_RALLY_SPOKEN"

    records = [
        {"genre": "Political Rally", "progress_frac": 0.0, "prob": 0.9, "label": 1},
        {"genre": "CPAC", "progress_frac": 0.25, "prob": 0.1, "label": 0},
        {"genre": "Press Conference", "progress_frac": 0.50, "prob": 0.8, "label": 1},
        {"genre": "Press Gaggle", "progress_frac": 0.75, "prob": 0.8, "label": 0},
    ]

    def _m(sub: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        return evaluate_keyword_predictions(
            [r["prob"] for r in sub], [r["label"] for r in sub], include_bins=False
        )

    by_genre = stratify_by_genre(records, _m, include_fine_grained=True)
    assert set(by_genre.keys()) >= {"OVERALL", "RALLY", "NON_RALLY_SPOKEN", "BY_FINE_GENRE"}
    assert by_genre["OVERALL"]["n"] == 4
    assert by_genre["RALLY"]["n"] == 2
    assert by_genre["NON_RALLY_SPOKEN"]["n"] == 2
    # Rally predictions are much sharper (Brier = 0.01) than non-rally
    assert math.isclose(by_genre["RALLY"]["brier_score"], 0.01, rel_tol=1e-9)
    assert by_genre["NON_RALLY_SPOKEN"]["brier_score"] > by_genre["RALLY"]["brier_score"]

    # Empty stratum handled gracefully
    rally_only = stratify_by_genre(records[:2], _m)
    assert rally_only["NON_RALLY_SPOKEN"] == {"n": 0}

    by_prog = stratify_by_progress(records, _m)
    assert sorted(by_prog.keys()) == ["0.00", "0.25", "0.50", "0.75"]


# ---------------------------------------------------------------------------
# Replay Masking & Diagnostic Gate Tests (pure Python, no torch/vllm)
# ---------------------------------------------------------------------------


@pytest.fixture
def scratch_dir() -> Iterator[Path]:
    with tempfile.TemporaryDirectory(prefix="slf_test_") as tmp:
        yield Path(tmp)


class _FakeFastTokenizer:
    """Minimal fast-tokenizer stub supporting offset_mapping for alignment tests."""

    is_fast = True

    def __call__(self, text: str, add_special_tokens: bool = False, return_offsets_mapping: bool = True):
        ids: List[int] = []
        offsets: List[Tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            j = i + 1
            if not text[i].isspace():
                while j < n and not text[j].isspace():
                    j += 1
            else:
                while j < n and text[j].isspace():
                    j += 1
            ids.append(abs(hash(text[i:j])) % 10000)
            offsets.append((i, j))
            i = j
        return {"input_ids": ids, "offset_mapping": offsets}


class _FakeSlowTokenizer:
    """Minimal slow-tokenizer stub exercising the segment-by-segment alignment fallback."""

    is_fast = False

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return [abs(hash(tok)) % 10000 for tok in text.split()]


class _MockReplayScorer(ReplayScorer):
    """Deterministic CPU mock scorer simulating scaling across 4B -> 9B -> 27B."""

    def __init__(self, model_name: str, uncond_bpb: float, ctx_gain: float, kw_acc_boost: float) -> None:
        self.model_name = model_name
        self.uncond_bpb = uncond_bpb
        self.ctx_gain = ctx_gain
        self.kw_acc_boost = kw_acc_boost
        self.closed = False

    def score_speech(
        self,
        record: Mapping[str, Any],
        *,
        include_context: bool = True,
        retrieved_context: Optional[str] = None,
    ) -> SpeechScoreResult:
        segs = build_speech_segments(record, include_context=include_context, retrieved_context=retrieved_context)
        scored_text = "".join(s.text for s in segs if s.is_scored)
        utf8_bytes = max(1, len(scored_text.encode("utf-8")))
        n_tok = max(4, len(scored_text.split()))
        target_bpb = self.uncond_bpb - (self.ctx_gain if include_context else 0.0)
        total_nll = target_bpb * utf8_bytes * math.log(2.0)
        t1 = int(round(n_tok * (0.25 + self.kw_acc_boost * 0.2)))
        t5 = int(round(n_tok * (0.50 + self.kw_acc_boost * 0.2)))
        return SpeechScoreResult(
            doc_id=str(record.get("doc_id", "")),
            genre=str(record.get("genre", "")),
            n_scored_tokens=n_tok,
            n_total_tokens=n_tok + (20 if include_context else 0),
            scored_utf8_bytes=utf8_bytes,
            total_nll_nats=total_nll,
            top1_hits=t1,
            top5_hits=t5,
            n_word_positions=n_tok,
            word_top1_hits=t1,
            word_top5_hits=t5,
            latency_ms=12.5,
        )

    def score_keywords_batch(
        self,
        prompts: Sequence[str],
        *,
        scoring_mode: str = "yes_no_logodds",
    ) -> Tuple[List[float], List[float], int]:
        probs: List[float] = []
        for p in prompts:
            # Stronger mock model reacts better to "tariffs" signal in prompt
            has_signal = "tariffs" in p.lower()
            base = 0.5 + (self.kw_acc_boost if has_signal else -self.kw_acc_boost)
            probs.append(float(max(0.05, min(0.95, base))))
        return probs, [5.0] * len(prompts), sum(len(p.split()) for p in prompts)

    def close(self) -> None:
        self.closed = True


def test_speech_segment_loss_masking_and_replay_helpers() -> None:
    record = {
        "doc_id": "sp_001",
        "genre": "Press Conference",
        "context_header": "[CONTEXT] 2026-03-10 | White House | Recent post about tariffs.",
        "turns": [
            {"speaker": "OTHER", "text": "Mr. President, what about tariffs on imports?"},
            {"speaker": "TRUMP", "text": "We are going to have tremendous tariffs."},
            {"speaker": "OTHER", "text": "Follow up question?"},
            {"speaker": "TRUMP", "text": "America will win big."},
        ],
        "trump_text": "We are going to have tremendous tariffs.\nAmerica will win big.",
    }

    segs = build_speech_segments(record, include_context=True, retrieved_context="[RETRIEVED_HISTORICAL_CONTEXT]\nPast rally")
    scored_roles = {s.role for s in segs if s.is_scored}
    masked_roles = {s.role for s in segs if not s.is_scored}
    assert scored_roles == {"TRUMP"}
    assert {"CONTEXT", "RETRIEVED", "SPEAKER_TAG", "OTHER"}.issubset(masked_roles)

    tok = _FakeFastTokenizer()
    ids, mask, n_bytes, scored_text = align_tokens_to_segments(tok, segs)
    assert len(ids) == len(mask)
    assert any(mask) and not all(mask)
    assert "Mr. President" not in scored_text
    assert "tremendous tariffs" in scored_text
    assert n_bytes == len(scored_text.encode("utf-8"))

    # Also verify slow-tokenizer fallback path masks strictly identically
    slow_ids, slow_mask, slow_bytes, slow_scored = align_tokens_to_segments(_FakeSlowTokenizer(), segs)
    assert len(slow_ids) == len(slow_mask)
    assert any(slow_mask) and not all(slow_mask)
    assert slow_bytes == n_bytes
    assert slow_scored == scored_text

    # Slice speech prefix across REPLAY_FRACTIONS
    speech_text = "one two three four five six seven eight"
    for frac in REPLAY_FRACTIONS:
        pref, rem = slice_speech_prefix(speech_text, frac)
        recombined = " ".join(p for p in (pref, rem) if p)
        assert recombined == speech_text

    # Log-odds numerical stability
    assert math.isclose(log_odds_to_prob(-1.0, -1.0), 0.5)
    assert math.isclose(log_odds_to_prob(1000.0, -1000.0), 1.0, abs_tol=1e-12)
    assert math.isclose(log_odds_to_prob(-1000.0, 1000.0), 0.0, abs_tol=1e-12)
    assert "Will Donald Trump mention" in format_keyword_yesno_prompt(
        "[CTX]", "we are here", "tariffs", aliases=["tariff"], progress_frac=0.25
    )


def test_incremental_replay_and_diagnostic_gate_end_to_end(scratch_dir: Path) -> None:
    speeches = [
        {
            "doc_id": f"doc_{i}",
            "genre": "Political Rally" if i % 2 == 0 else "Press Conference",
            "speech_timestamp_utc": f"2026-01-{10 + i:02d}T18:00:00Z",
            "context_header": f"[CTX] speech {i} tariffs border",
            "turns": [{"speaker": "TRUMP", "text": "We will bring back American jobs and tariffs."}],
            "trump_text": "We will bring back American jobs and tariffs.",
        }
        for i in range(6)
    ]
    kw_tasks = [
        {
            "task_id": f"t_{i}_{frac}",
            "doc_id": f"doc_{i}",
            "genre": "Political Rally" if i % 2 == 0 else "Press Conference",
            "progress_frac": frac,
            "context_header": f"[CTX] speech {i}",
            "prefix_text": "We talked about tariffs." if i % 2 == 0 else "Thank you very much.",
            "keyword": "tariffs" if i % 2 == 0 else "healthcare",
            "aliases": [],
            "historical_base_rate": 0.5,
            "label": 1 if i % 2 == 0 else 0,
        }
        for i in range(6)
        for frac in REPLAY_FRACTIONS
    ]

    # Select genre-stratified subset of 4 speeches (2 rally, 2 non-rally)
    selected = select_stratified_speeches(speeches, num_speeches=4, seed=42)
    assert len(selected) == 4
    assert sum(1 for s in selected if classify_genre_bucket(s["genre"]) == "RALLY") == 2

    # Full replay harness
    scorer9 = _MockReplayScorer("Qwen/Qwen3.5-9B", uncond_bpb=1.05, ctx_gain=0.08, kw_acc_boost=0.30)
    harness = IncrementalReplayHarness(scorer9)
    replay_out = harness.run_full_replay(
        speeches[:4], kw_tasks, run_name="mock_9b_replay", output_dir=scratch_dir
    )
    assert (scratch_dir / "mock_9b_replay.json").exists()
    assert replay_out["speech_eval"]["by_genre"]["OVERALL"]["n"] == 4
    assert set(replay_out["keyword_eval"]["by_progress"].keys()) == {"0.00", "0.25", "0.50", "0.75"}
    assert replay_out["speech_eval"]["performance"]["tokens_per_sec"] > 0.0

    # Diagnostic pre-screen gate across 4b -> 9b -> 27b
    created_scorers: List[_MockReplayScorer] = []

    def _factory(name: str, bpb: float, gain: float, boost: float):
        def _build() -> ReplayScorer:
            sc = _MockReplayScorer(name, bpb, gain, boost)
            created_scorers.append(sc)
            return sc
        return _build

    diag_path = scratch_dir / "diagnostic_prescreen.json"
    diag = run_diagnostic_with_scorers(
        model_scorers={
            "4b": _factory("Qwen/Qwen3.5-4B", 1.15, 0.05, 0.15),
            "9b": _factory("Qwen/Qwen3.5-9B", 1.05, 0.08, 0.30),
            "27b": _factory("Qwen/Qwen3.5-27B", 0.96, 0.11, 0.40),
        },
        speeches=speeches,
        keyword_tasks=kw_tasks,
        num_speeches=4,
        output_path=diag_path,
    )
    assert diag_path.exists()
    assert all(sc.closed for sc in created_scorers)
    assert diag["models"]["27b"]["summary"]["cond_bpb_delta"] < 0.0
    assert diag["models"]["27b"]["summary"]["keyword_brier"] < diag["models"]["4b"]["summary"]["keyword_brier"]
    table = format_decision_table(diag["models"])
    assert "Qwen3.5-4B" in table and "Qwen3.5-9B" in table and "Qwen3.5-27B" in table
