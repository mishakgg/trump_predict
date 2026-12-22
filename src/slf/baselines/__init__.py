"""Statistical, retrieval, and frontier LLM baselines for SLF."""

from __future__ import annotations

import importlib
from typing import Any, Dict, Tuple

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "InterpolatedNgramLM": ("slf.baselines.statistical", "InterpolatedNgramLM"),
    "KeywordFrequencyBaseline": ("slf.baselines.statistical", "KeywordFrequencyBaseline"),
    "extract_trump_text": ("slf.baselines.statistical", "extract_trump_text"),
    "tokenize_words": ("slf.baselines.statistical", "tokenize_words"),
    "PurePythonBM25": ("slf.baselines.retrieval", "PurePythonBM25"),
    "RetrievalDocument": ("slf.baselines.retrieval", "RetrievalDocument"),
    "RetrievalResult": ("slf.baselines.retrieval", "RetrievalResult"),
    "TemporalLeakageError": ("slf.baselines.retrieval", "TemporalLeakageError"),
    "TemporalRetriever": ("slf.baselines.retrieval", "TemporalRetriever"),
    "parse_utc_timestamp": ("slf.baselines.retrieval", "parse_utc_timestamp"),
    "DiskResponseCache": ("slf.baselines.frontier", "DiskResponseCache"),
    "FrontierEvaluator": ("slf.baselines.frontier", "FrontierEvaluator"),
    "FrontierRequest": ("slf.baselines.frontier", "FrontierRequest"),
    "FrontierResponse": ("slf.baselines.frontier", "FrontierResponse"),
    "LOGPROB_PARITY_NOTE": ("slf.baselines.frontier", "LOGPROB_PARITY_NOTE"),
    "build_keyword_prompt": ("slf.baselines.frontier", "build_keyword_prompt"),
    "build_next_word_prompt": ("slf.baselines.frontier", "build_next_word_prompt"),
    "build_topic_prompt": ("slf.baselines.frontier", "build_topic_prompt"),
    "parse_keyword_response": ("slf.baselines.frontier", "parse_keyword_response"),
    "parse_next_word_response": ("slf.baselines.frontier", "parse_next_word_response"),
    "parse_topic_response": ("slf.baselines.frontier", "parse_topic_response"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(mod_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
