"""Evaluation metrics, incremental speech replay, and diagnostic gate."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "binary_log_loss": ("slf.eval.metrics", "binary_log_loss"),
    "bits_per_byte": ("slf.eval.metrics", "bits_per_byte"),
    "brier_score": ("slf.eval.metrics", "brier_score"),
    "brier_skill_score": ("slf.eval.metrics", "brier_skill_score"),
    "classify_genre_bucket": ("slf.eval.metrics", "classify_genre_bucket"),
    "evaluate_keyword_predictions": ("slf.eval.metrics", "evaluate_keyword_predictions"),
    "expected_calibration_error": ("slf.eval.metrics", "expected_calibration_error"),
    "macro_f1": ("slf.eval.metrics", "macro_f1"),
    "next_word_topk_accuracy": ("slf.eval.metrics", "next_word_topk_accuracy"),
    "normalize_word": ("slf.eval.metrics", "normalize_word"),
    "perplexity_from_nll": ("slf.eval.metrics", "perplexity_from_nll"),
    "pr_auc": ("slf.eval.metrics", "pr_auc"),
    "precision_at_k": ("slf.eval.metrics", "precision_at_k"),
    "sanitize_for_json": ("slf.eval.metrics", "sanitize_for_json"),
    "stratify_by_genre": ("slf.eval.metrics", "stratify_by_genre"),
    "stratify_by_progress": ("slf.eval.metrics", "stratify_by_progress"),
    "IncrementalReplayHarness": ("slf.eval.replay", "IncrementalReplayHarness"),
    "LatencyTracker": ("slf.eval.replay", "LatencyTracker"),
    "ReplayScorer": ("slf.eval.replay", "ReplayScorer"),
    "SpeechScoreResult": ("slf.eval.replay", "SpeechScoreResult"),
    "TextSegment": ("slf.eval.replay", "TextSegment"),
    "TorchReplayScorer": ("slf.eval.replay", "TorchReplayScorer"),
    "VLLMReplayScorer": ("slf.eval.replay", "VLLMReplayScorer"),
    "aggregate_speech_scores": ("slf.eval.replay", "aggregate_speech_scores"),
    "align_tokens_to_segments": ("slf.eval.replay", "align_tokens_to_segments"),
    "build_speech_segments": ("slf.eval.replay", "build_speech_segments"),
    "format_keyword_yesno_prompt": ("slf.eval.replay", "format_keyword_yesno_prompt"),
    "log_odds_to_prob": ("slf.eval.replay", "log_odds_to_prob"),
    "slice_speech_prefix": ("slf.eval.replay", "slice_speech_prefix"),
    "evaluate_model_diagnostic": ("slf.eval.diagnostic", "evaluate_model_diagnostic"),
    "filter_keyword_tasks_for_speeches": ("slf.eval.diagnostic", "filter_keyword_tasks_for_speeches"),
    "format_decision_table": ("slf.eval.diagnostic", "format_decision_table"),
    "run_diagnostic_with_scorers": ("slf.eval.diagnostic", "run_diagnostic_with_scorers"),
    "select_stratified_speeches": ("slf.eval.diagnostic", "select_stratified_speeches"),
    "summarize_scale_decision": ("slf.eval.diagnostic", "summarize_scale_decision"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
