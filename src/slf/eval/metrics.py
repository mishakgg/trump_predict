"""Core forecasting evaluation metrics and genre/progress stratification.

Implements tokenizer-agnostic and task-parity metrics for Speaker-Specific
Language Forecasting (SLF):
  - Next-word Top-1 and Top-5 accuracy (with optional case/punctuation normalization)
  - Tokenizer-agnostic Bits-per-Byte (BPB) and token perplexity
  - Brier score & Brier Skill Score
  - Numerically stable binary Log Loss
  - Expected Calibration Error (ECE) + reliability diagram bin statistics
  - Tie-aware Precision@K and PR-AUC (Average Precision)
  - Macro F1
  - Genre-stratified reporting (OVERALL, RALLY, NON_RALLY_SPOKEN)
"""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, f1_score

_OUTER_PUNCT_RE = re.compile(r"^[\W_]+|[\W_]+$", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_RALLY_GENRE_TOKENS = ("rally", "rallies", "cpac", "convention")


def normalize_word(word: str) -> str:
    """Lowercase and strip surrounding punctuation/whitespace for word parity."""
    if not isinstance(word, str):
        word = str(word)
    cleaned = _WHITESPACE_RE.sub(" ", word).strip().lower()
    cleaned = _OUTER_PUNCT_RE.sub("", cleaned)
    return cleaned


def _validate_equal_length(a: Sequence[Any], b: Sequence[Any], names: Tuple[str, str]) -> int:
    n_a, n_b = len(a), len(b)
    if n_a != n_b:
        raise ValueError(f"Length mismatch: len({names[0]})={n_a} != len({names[1]})={n_b}")
    if n_a == 0:
        raise ValueError(f"Empty inputs provided for {names[0]} and {names[1]}")
    return n_a


def _to_prob_and_label_arrays(
    probs: Sequence[float], labels: Sequence[int]
) -> Tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if p.ndim != 1 or y.ndim != 1:
        raise ValueError(f"Expected 1D arrays, got shapes {p.shape} and {y.shape}")
    if p.shape[0] != y.shape[0]:
        raise ValueError(f"Length mismatch: len(probs)={p.shape[0]} != len(labels)={y.shape[0]}")
    if p.shape[0] == 0:
        raise ValueError("Empty inputs provided for probs and labels")
    if not np.all(np.isfinite(p)):
        raise ValueError("Non-finite values found in probs")
    if not np.all(np.isfinite(y)):
        raise ValueError("Non-finite values found in labels")
    if np.any((y != 0.0) & (y != 1.0)):
        raise ValueError("Binary labels must be strictly in {0, 1}")
    p = np.clip(p, 0.0, 1.0)
    return p, y


def next_word_topk_accuracy(
    preds_topk: Sequence[Sequence[str]],
    targets: Sequence[str],
    normalize: bool = True,
    ks: Sequence[int] = (1, 5),
) -> Dict[str, Any]:
    """Compute Next-Word Top-K accuracy (default Top-1 and Top-5).

    Args:
        preds_topk: Sequence of ranked candidate lists per position.
        targets: Sequence of ground-truth target words.
        normalize: If True, compare after lowercase + outer-punctuation stripping.
        ks: Cutoffs K to evaluate (must be >= 1).

    Returns:
        Dictionary with keys ``top{k}`` for each k in ``ks`` plus ``n``.
    """
    n = _validate_equal_length(preds_topk, targets, ("preds_topk", "targets"))
    ks_sorted = sorted({int(k) for k in ks})
    if any(k < 1 for k in ks_sorted):
        raise ValueError(f"All k values must be >= 1, got {ks}")

    hits = {k: 0 for k in ks_sorted}
    norm_fn = normalize_word if normalize else (lambda s: str(s).strip())

    for candidates, target in zip(preds_topk, targets):
        t_norm = norm_fn(target)
        cand_norm = [norm_fn(c) for c in candidates]
        for k in ks_sorted:
            if t_norm in cand_norm[:k]:
                hits[k] += 1

    result: Dict[str, Any] = {f"top{k}": float(hits[k] / n) for k in ks_sorted}
    result["n"] = int(n)
    return result


def bits_per_byte(total_nll_nats: float, total_utf8_bytes: int) -> float:
    """Tokenizer-agnostic Bits-per-Byte: ``total_nll_nats / (utf8_bytes * ln(2))``."""
    if not math.isfinite(total_nll_nats):
        raise ValueError(f"total_nll_nats must be finite, got {total_nll_nats}")
    if total_nll_nats < -1e-12:
        raise ValueError(f"total_nll_nats must be >= 0, got {total_nll_nats}")
    if total_utf8_bytes <= 0:
        raise ValueError(f"total_utf8_bytes must be > 0, got {total_utf8_bytes}")
    clamped_nll = max(0.0, float(total_nll_nats))
    return float(clamped_nll / (float(total_utf8_bytes) * math.log(2.0)))


def perplexity_from_nll(total_nll_nats: float, total_tokens: int) -> float:
    """Compute perplexity ``exp(total_nll_nats / total_tokens)`` with overflow guard."""
    if not math.isfinite(total_nll_nats) or total_nll_nats < -1e-12:
        raise ValueError(f"total_nll_nats must be finite and >= 0, got {total_nll_nats}")
    if total_tokens <= 0:
        raise ValueError(f"total_tokens must be > 0, got {total_tokens}")
    mean_nll = max(0.0, float(total_nll_nats)) / float(total_tokens)
    return float(math.exp(min(mean_nll, 700.0)))


def brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared error between predicted probabilities and binary outcomes."""
    p, y = _to_prob_and_label_arrays(probs, labels)
    return float(np.mean((p - y) ** 2))


def brier_skill_score(
    probs: Sequence[float],
    labels: Sequence[int],
    reference_prob: Optional[float] = None,
) -> float:
    """Brier Skill Score ``1 - BS / BS_ref`` (positive = better than climatology)."""
    p, y = _to_prob_and_label_arrays(probs, labels)
    bs = float(np.mean((p - y) ** 2))
    ref_p = float(np.mean(y)) if reference_prob is None else float(np.clip(reference_prob, 0.0, 1.0))
    bs_ref = float(np.mean((ref_p - y) ** 2))
    if bs_ref <= 1e-15:
        return 0.0 if bs <= 1e-15 else -float("inf")
    return float(1.0 - bs / bs_ref)


def binary_log_loss(
    probs: Sequence[float], labels: Sequence[int], eps: float = 1e-6
) -> float:
    """Binary cross-entropy (natural log / nats) with probability clipping."""
    if not (0.0 < eps < 0.5):
        raise ValueError(f"eps must be in (0, 0.5), got {eps}")
    p, y = _to_prob_and_label_arrays(probs, labels)
    p_clipped = np.clip(p, eps, 1.0 - eps)
    loss = -(y * np.log(p_clipped) + (1.0 - y) * np.log(1.0 - p_clipped))
    return float(np.mean(loss))


def expected_calibration_error(
    probs: Sequence[float], labels: Sequence[int], n_bins: int = 10
) -> Tuple[float, List[Dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bin stats.

    Uses ``n_bins`` equal-width bins spanning ``[0.0, 1.0]``:
      - bins ``0 .. n_bins - 2`` cover ``[lower, upper)``
      - bin ``n_bins - 1`` covers ``[lower, upper]`` so ``p = 1.0`` is always included.

    Returns:
        ``(ece, bin_stats)`` where ``bin_stats`` is a JSON-serializable list of dicts.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    p, y = _to_prob_and_label_arrays(probs, labels)
    n = len(p)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_stats: List[Dict[str, Any]] = []
    ece = 0.0

    for b in range(n_bins):
        lower = float(edges[b])
        upper = float(edges[b + 1])
        if b < n_bins - 1:
            mask = (p >= lower) & (p < upper)
        else:
            mask = (p >= lower) & (p <= upper)

        count = int(np.sum(mask))
        frac = float(count / n)
        if count > 0:
            avg_conf = float(np.mean(p[mask]))
            emp_acc = float(np.mean(y[mask]))
            abs_gap = abs(avg_conf - emp_acc)
            ece += frac * abs_gap
        else:
            avg_conf = None
            emp_acc = None
            abs_gap = None

        bin_stats.append(
            {
                "bin_index": b,
                "bin_lower": lower,
                "bin_upper": upper,
                "count": count,
                "fraction": frac,
                "avg_confidence": avg_conf,
                "empirical_accuracy": emp_acc,
                "abs_gap": abs_gap,
            }
        )

    return float(ece), bin_stats


def _precision_at_exact_k(p: np.ndarray, y: np.ndarray, k: int) -> float:
    """Exact tie-aware Precision@k (permutation-invariant across tied scores)."""
    n = len(p)
    k = max(1, min(n, int(k)))

    # Sort descending by score; group identical probabilities so tie-breaking is exact.
    order = np.argsort(-p, kind="mergesort")
    p_sorted = p[order]
    y_sorted = y[order]

    remaining = k
    positives = 0.0
    idx = 0
    while remaining > 0 and idx < n:
        val = p_sorted[idx]
        end = idx + 1
        while end < n and p_sorted[end] == val:
            end += 1
        group_size = end - idx
        group_pos = float(np.sum(y_sorted[idx:end]))
        if group_size <= remaining:
            positives += group_pos
            remaining -= group_size
        else:
            positives += remaining * (group_pos / group_size)
            remaining = 0
        idx = end

    return float(positives / k)


def _format_pct_key(frac: float) -> str:
    pct = frac * 100.0
    if abs(pct - round(pct)) < 1e-6:
        return f"p@{int(round(pct))}%"
    return f"p@{pct:.1f}%"


def precision_at_k(
    probs: Sequence[float],
    labels: Sequence[int],
    k_fracs: Sequence[float] = (0.1, 0.2, 0.5),
    k_counts: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Compute tie-aware Precision@K across fractional cutoffs (and optional integer K).

    Args:
        probs: Predicted probabilities or scores.
        labels: Binary ground-truth labels in {0, 1}.
        k_fracs: Top fractions in ``(0, 1]`` (e.g. ``(0.1, 0.2, 0.5)`` -> ``p@10%``, ``p@20%``, ``p@50%``).
        k_counts: Optional explicit integer K cutoffs (returned as ``p@{k}``).
    """
    p, y = _to_prob_and_label_arrays(probs, labels)
    n = len(p)
    results: Dict[str, float] = {}

    for frac in k_fracs:
        if not (0.0 < frac <= 1.0):
            raise ValueError(f"k_frac must be in (0, 1], got {frac}")
        k = max(1, min(n, int(math.floor(frac * n + 1e-12))))
        results[_format_pct_key(frac)] = _precision_at_exact_k(p, y, k)

    if k_counts is not None:
        for k_val in k_counts:
            if k_val < 1:
                raise ValueError(f"k_count must be >= 1, got {k_val}")
            k = min(n, int(k_val))
            results[f"p@{int(k_val)}"] = _precision_at_exact_k(p, y, k)

    return results


def pr_auc(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Precision-Recall AUC (Average Precision) with clean handling of degenerate labels."""
    p, y = _to_prob_and_label_arrays(probs, labels)
    pos_count = int(np.sum(y == 1.0))
    if pos_count == 0:
        return 0.0
    if pos_count == len(y):
        return 1.0
    return float(average_precision_score(y.astype(int), p))


def macro_f1(preds: Sequence[Any], labels: Sequence[Any]) -> float:
    """Macro-averaged F1 score across all classes present in predictions/labels."""
    _validate_equal_length(preds, labels, ("preds", "labels"))
    return float(f1_score(labels, preds, average="macro", zero_division=0))


def evaluate_keyword_predictions(
    probs: Sequence[float],
    labels: Sequence[int],
    threshold: float = 0.5,
    n_bins: int = 10,
    k_fracs: Sequence[float] = (0.1, 0.2, 0.5),
    eps: float = 1e-6,
    include_bins: bool = True,
) -> Dict[str, Any]:
    """Compute the full keyword-mention metric bundle for a set of predictions."""
    p, y = _to_prob_and_label_arrays(probs, labels)
    y_int = y.astype(int)
    hard_preds = (p >= threshold).astype(int)
    ece, bin_stats = expected_calibration_error(p, y_int, n_bins=n_bins)
    pak = precision_at_k(p, y_int, k_fracs=k_fracs)

    out: Dict[str, Any] = {
        "n": int(len(y)),
        "pos_rate": float(np.mean(y)),
        "brier_score": brier_score(p, y_int),
        "brier_skill_score": brier_skill_score(p, y_int),
        "log_loss": binary_log_loss(p, y_int, eps=eps),
        "ece": ece,
        "pr_auc": pr_auc(p, y_int),
        "macro_f1": macro_f1(hard_preds, y_int),
        "precision_at_k": pak,
    }
    if include_bins:
        out["reliability_bins"] = bin_stats
    return out


def classify_genre_bucket(genre: Optional[str]) -> str:
    """Map fine-grained corpus genre labels into canonical macro strata.

    Returns:
        ``"RALLY"`` for rallies / CPAC / political conventions, and
        ``"NON_RALLY_SPOKEN"`` for press conferences, gaggles, interviews,
        remarks, speeches, debates, and other spoken formats.
    """
    if not genre:
        return "NON_RALLY_SPOKEN"
    norm = str(genre).strip().lower()
    if any(tok in norm for tok in _RALLY_GENRE_TOKENS):
        return "RALLY"
    return "NON_RALLY_SPOKEN"


def stratify_by_genre(
    records: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[List[Mapping[str, Any]]], Dict[str, Any]],
    genre_key: str = "genre",
    include_fine_grained: bool = False,
) -> Dict[str, Any]:
    """Evaluate ``metric_fn`` overall and stratified by RALLY vs NON_RALLY_SPOKEN.

    Always returns keys ``OVERALL``, ``RALLY``, and ``NON_RALLY_SPOKEN``.
    Empty strata return ``{"n": 0}``.
    """
    all_records = list(records)
    buckets: Dict[str, List[Mapping[str, Any]]] = {
        "OVERALL": all_records,
        "RALLY": [],
        "NON_RALLY_SPOKEN": [],
    }
    fine: Dict[str, List[Mapping[str, Any]]] = {}

    for rec in all_records:
        raw_genre = rec.get(genre_key, "")
        bucket = classify_genre_bucket(raw_genre)
        buckets[bucket].append(rec)
        if include_fine_grained:
            fine_label = str(raw_genre).strip() or "UNKNOWN"
            fine.setdefault(fine_label, []).append(rec)

    report: Dict[str, Any] = {}
    for stratum in ("OVERALL", "RALLY", "NON_RALLY_SPOKEN"):
        subset = buckets[stratum]
        if not subset:
            report[stratum] = {"n": 0}
        else:
            res = dict(metric_fn(subset))
            res.setdefault("n", len(subset))
            report[stratum] = res

    if include_fine_grained:
        report["BY_FINE_GENRE"] = {}
        for g_label, subset in sorted(fine.items()):
            res = dict(metric_fn(subset))
            res.setdefault("n", len(subset))
            report["BY_FINE_GENRE"][g_label] = res

    return report


def stratify_by_progress(
    records: Sequence[Mapping[str, Any]],
    metric_fn: Callable[[List[Mapping[str, Any]]], Dict[str, Any]],
    progress_key: str = "progress_frac",
) -> Dict[str, Any]:
    """Evaluate ``metric_fn`` stratified by speech replay progress fraction."""
    grouped: Dict[float, List[Mapping[str, Any]]] = {}
    for rec in records:
        frac = float(rec.get(progress_key, 0.0))
        grouped.setdefault(frac, []).append(rec)

    report: Dict[str, Any] = {}
    for frac in sorted(grouped):
        subset = grouped[frac]
        key = f"{frac:.2f}"
        res = dict(metric_fn(subset))
        res.setdefault("n", len(subset))
        report[key] = res
    return report


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy types and non-finite floats into strict JSON values."""
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    return obj
