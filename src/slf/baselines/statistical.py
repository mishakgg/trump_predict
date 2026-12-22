"""Statistical baselines for Speaker-Specific Language Forecasting (SLF).

Implements:
  1. ``InterpolatedNgramLM``: Fast interpolated unigram/bigram/trigram language model
     over word tokens with add-k or interpolated Kneser-Ney smoothing for Next-Word
     Top-1 / Top-5 accuracy and word-level cross-entropy / approximate BPB.
  2. ``KeywordFrequencyBaseline``: Three transparent keyword-mention baselines:
       (a) ``historical_base_rate`` — smoothed empirical per-keyword base rate,
       (b) ``recency_weighted`` — exponentially recency-weighted keyword frequency,
       (c) ``logistic_calibrated`` — L2-regularized logistic regression over
           ``[mentioned_in_prefix, mentioned_in_recent_posts, progress_frac,
              historical_base_rate]``.
  3. CLI entry point: ``python -m slf.baselines.statistical``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from slf.config import ProjectPaths, RECENCY_HALF_LIFE_DAYS
from slf.eval.metrics import (
    bits_per_byte,
    evaluate_keyword_predictions,
    next_word_topk_accuracy,
    perplexity_from_nll,
    sanitize_for_json,
    stratify_by_genre,
    stratify_by_progress,
)

BOS_TOKEN = "<BOS>"
UNK_TOKEN = "<UNK>"
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")

KEYWORD_FEATURE_NAMES: Tuple[str, ...] = (
    "mentioned_in_prefix",
    "mentioned_in_recent_posts",
    "progress_frac",
    "historical_base_rate",
)


def tokenize_words(text: str) -> List[str]:
    """Extract lowercase word tokens (preserving internal apostrophes)."""
    if not text:
        return []
    return _WORD_RE.findall(text.lower())


def extract_trump_text(record: Mapping[str, Any]) -> str:
    """Extract strictly Trump-spoken text from a canonical SFT/eval JSONL record."""
    direct = record.get("trump_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    turns = record.get("turns") or []
    parts = [
        str(turn.get("text", "")).strip()
        for turn in turns
        if str(turn.get("speaker", "")).strip().upper() == "TRUMP"
        and str(turn.get("text", "")).strip()
    ]
    return "\n".join(parts)


def load_jsonl(path: Path, max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load a JSONL file into a list of dicts; returns empty list if missing."""
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_rows is not None and len(rows) >= max_rows:
                break
    return rows


def _parse_timestamp_utc(record: Mapping[str, Any]) -> Optional[datetime]:
    """Parse UTC timestamp from ``speech_timestamp_utc`` or fallback ``speech_date``."""
    raw = record.get("speech_timestamp_utc") or record.get("speech_date")
    if not raw:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        try:
            dt = datetime.strptime(s[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class InterpolatedNgramLM:
    """Fast interpolated unigram/bigram/trigram language model over word tokens.

    Supports two properly normalized smoothing modes over ``vocab ∪ {<UNK>}``:
      - ``"interpolated"``: Jelinek-Mercer interpolation of trigram, bigram, and
        add-``alpha`` smoothed unigram probabilities.
      - ``"kneser_ney"``: Interpolated absolute-discount Kneser-Ney smoothing
        with fixed discount ``discount``.
    """

    def __init__(
        self,
        lambdas: Tuple[float, float, float] = (0.10, 0.30, 0.60),
        alpha: float = 0.5,
        min_count: int = 1,
        smoothing: str = "interpolated",
        discount: float = 0.75,
        max_bigram_candidates: int = 64,
        oov_char_bits: float = 4.7,
    ) -> None:
        if len(lambdas) != 3 or any(x < 0 for x in lambdas) or sum(lambdas) <= 0:
            raise ValueError(f"lambdas must be 3 non-negative floats summing > 0, got {lambdas}")
        total_l = float(sum(lambdas))
        self.lambdas: Tuple[float, float, float] = (
            lambdas[0] / total_l,
            lambdas[1] / total_l,
            lambdas[2] / total_l,
        )
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if smoothing not in ("interpolated", "kneser_ney"):
            raise ValueError(f"smoothing must be 'interpolated' or 'kneser_ney', got {smoothing}")
        if not (0.0 < discount < 1.0):
            raise ValueError(f"discount must be in (0, 1), got {discount}")

        self.alpha = float(alpha)
        self.min_count = int(min_count)
        self.smoothing = smoothing
        self.discount = float(discount)
        self.max_bigram_candidates = int(max_bigram_candidates)
        self.oov_char_bits = float(oov_char_bits)

        self.vocab: set[str] = set()
        self.unigram_counts: Dict[str, float] = {}
        self.total_unigrams: float = 0.0
        self.bigram_counts: Dict[str, Dict[str, float]] = {}
        self.bigram_totals: Dict[str, float] = {}
        self.trigram_counts: Dict[Tuple[str, str], Dict[str, float]] = {}
        self.trigram_totals: Dict[Tuple[str, str], float] = {}

        # Kneser-Ney continuation counts
        self._kn_cont_prob: Dict[str, float] = {}
        self._kn_unk_prob: float = 1e-6

        # Fast Top-K caches
        self._top_unigrams: List[str] = []
        self._bigram_top: Dict[str, List[str]] = {}
        self._topk_cache: Dict[Tuple[str, str, int], List[str]] = {}
        self.is_fitted: bool = False

    def fit(
        self,
        texts: Sequence[str],
        weights: Optional[Sequence[float]] = None,
    ) -> "InterpolatedNgramLM":
        """Train n-gram counts from a corpus of speech texts."""
        if weights is not None and len(weights) != len(texts):
            raise ValueError(
                f"weights length ({len(weights)}) must match texts length ({len(texts)})"
            )

        tokenized: List[List[str]] = [tokenize_words(t) for t in texts]
        raw_freq: Counter[str] = Counter()
        for toks in tokenized:
            raw_freq.update(toks)

        self.vocab = {w for w, c in raw_freq.items() if c >= self.min_count}

        uni: Dict[str, float] = defaultdict(float)
        bi: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        tri: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(lambda: defaultdict(float))
        preceding_types: Dict[str, set[str]] = defaultdict(set)

        for idx, toks in enumerate(tokenized):
            if not toks:
                continue
            w = float(weights[idx]) if weights is not None else 1.0
            if w <= 0.0:
                continue
            mapped = [tok if tok in self.vocab else UNK_TOKEN for tok in toks]
            prev2, prev1 = BOS_TOKEN, BOS_TOKEN
            for tok in mapped:
                uni[tok] += w
                bi[prev1][tok] += w
                tri[(prev2, prev1)][tok] += w
                if self.smoothing == "kneser_ney":
                    preceding_types[tok].add(prev1)
                prev2, prev1 = prev1, tok

        self.unigram_counts = dict(uni)
        self.total_unigrams = float(sum(self.unigram_counts.values()))
        self.bigram_counts = {k: dict(v) for k, v in bi.items()}
        self.bigram_totals = {k: float(sum(v.values())) for k, v in self.bigram_counts.items()}
        self.trigram_counts = {k: dict(v) for k, v in tri.items()}
        self.trigram_totals = {k: float(sum(v.values())) for k, v in self.trigram_counts.items()}

        if self.smoothing == "kneser_ney":
            total_bigram_types = sum(len(s) for s in preceding_types.values())
            denom = float(total_bigram_types) + self.alpha * (len(self.vocab) + 1)
            self._kn_cont_prob = {
                word: (len(preceding_types.get(word, ())) + self.alpha) / max(denom, 1.0)
                for word in self.vocab
            }
            self._kn_unk_prob = (
                len(preceding_types.get(UNK_TOKEN, ())) + self.alpha
            ) / max(denom, 1.0)

        # Precompute top unigrams and top bigram continuations (excluding special tokens).
        ranked_uni = sorted(
            ((w, c) for w, c in self.unigram_counts.items() if w in self.vocab),
            key=lambda kv: (-kv[1], kv[0]),
        )
        self._top_unigrams = [w for w, _ in ranked_uni[: max(64, self.max_bigram_candidates)]]

        self._bigram_top = {}
        for prev1, next_map in self.bigram_counts.items():
            ranked_next = sorted(
                ((w, c) for w, c in next_map.items() if w in self.vocab),
                key=lambda kv: (-kv[1], kv[0]),
            )
            self._bigram_top[prev1] = [w for w, _ in ranked_next[: self.max_bigram_candidates]]

        self._topk_cache.clear()
        self.is_fitted = True
        return self

    def fit_records(
        self,
        records: Sequence[Mapping[str, Any]],
        use_recency_weights: bool = False,
    ) -> "InterpolatedNgramLM":
        """Fit directly on canonical ``sft_train.jsonl`` records."""
        texts = [extract_trump_text(r) for r in records]
        weights = (
            [float(r.get("recency_weight", 1.0)) for r in records]
            if use_recency_weights
            else None
        )
        return self.fit(texts, weights=weights)

    def _p_unigram(self, tok: str) -> float:
        vocab_plus_unk = len(self.vocab) + 1
        denom = self.total_unigrams + self.alpha * vocab_plus_unk
        if denom <= 0.0:
            return 1.0 / max(vocab_plus_unk, 1)
        return (self.unigram_counts.get(tok, 0.0) + self.alpha) / denom

    def prob(self, word: str, prev2: str = BOS_TOKEN, prev1: str = BOS_TOKEN) -> float:
        """Return properly normalized ``P(word | prev2, prev1)`` over ``vocab ∪ {<UNK>}``."""
        if not self.is_fitted:
            raise RuntimeError("InterpolatedNgramLM must be fitted before calling prob()")

        tok = word if word in self.vocab else UNK_TOKEN
        h2 = prev2 if (prev2 == BOS_TOKEN or prev2 in self.vocab) else UNK_TOKEN
        h1 = prev1 if (prev1 == BOS_TOKEN or prev1 in self.vocab) else UNK_TOKEN

        if self.smoothing == "kneser_ney":
            return self._prob_kneser_ney(tok, h2, h1)

        p1 = self._p_unigram(tok)
        bi_tot = self.bigram_totals.get(h1, 0.0)
        p2 = (self.bigram_counts[h1].get(tok, 0.0) / bi_tot) if bi_tot > 0.0 else p1

        tri_key = (h2, h1)
        tri_tot = self.trigram_totals.get(tri_key, 0.0)
        p3 = (self.trigram_counts[tri_key].get(tok, 0.0) / tri_tot) if tri_tot > 0.0 else p2

        l1, l2, l3 = self.lambdas
        return max(1e-15, l1 * p1 + l2 * p2 + l3 * p3)

    def _prob_kneser_ney(self, tok: str, h2: str, h1: str) -> float:
        d = self.discount
        p_cont = self._kn_cont_prob.get(tok, self._kn_unk_prob)

        bi_tot = self.bigram_totals.get(h1, 0.0)
        if bi_tot > 0.0:
            bi_map = self.bigram_counts[h1]
            c_bi = bi_map.get(tok, 0.0)
            discounted_mass = sum(min(d, v) for v in bi_map.values())
            p2 = max(c_bi - d, 0.0) / bi_tot + (discounted_mass / bi_tot) * p_cont
        else:
            p2 = p_cont

        tri_key = (h2, h1)
        tri_tot = self.trigram_totals.get(tri_key, 0.0)
        if tri_tot > 0.0:
            tri_map = self.trigram_counts[tri_key]
            c_tri = tri_map.get(tok, 0.0)
            discounted_mass_tri = sum(min(d, v) for v in tri_map.values())
            p3 = max(c_tri - d, 0.0) / tri_tot + (discounted_mass_tri / tri_tot) * p2
        else:
            p3 = p2

        return max(1e-15, p3)

    def predict_topk(
        self,
        prev2: str = BOS_TOKEN,
        prev1: str = BOS_TOKEN,
        k: int = 5,
    ) -> List[str]:
        """Return top-``k`` most probable next vocabulary words given bigram history."""
        if not self.is_fitted:
            raise RuntimeError("InterpolatedNgramLM must be fitted before calling predict_topk()")
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")

        h2 = prev2 if (prev2 == BOS_TOKEN or prev2 in self.vocab) else UNK_TOKEN
        h1 = prev1 if (prev1 == BOS_TOKEN or prev1 in self.vocab) else UNK_TOKEN
        cache_key = (h2, h1, k)
        cached = self._topk_cache.get(cache_key)
        if cached is not None:
            return list(cached)

        candidates: set[str] = set(self._top_unigrams[: max(k, 10)])
        if h1 in self._bigram_top:
            candidates.update(self._bigram_top[h1])
        tri_map = self.trigram_counts.get((h2, h1))
        if tri_map:
            for w in tri_map:
                if w in self.vocab:
                    candidates.add(w)

        scored = sorted(
            ((self.prob(w, h2, h1), w) for w in candidates),
            key=lambda item: (-item[0], item[1]),
        )
        top_words = [w for _, w in scored[:k]]
        if len(self._topk_cache) < 200_000:
            self._topk_cache[cache_key] = top_words
        return list(top_words)

    def score_text(self, text: str, max_k: int = 5) -> Dict[str, Any]:
        """Evaluate next-word Top-1/Top-5 and word-level NLL/BPB on a single text."""
        if not self.is_fitted:
            raise RuntimeError("InterpolatedNgramLM must be fitted before scoring")

        tokens = tokenize_words(text)
        utf8_bytes = len(text.encode("utf-8"))
        if not tokens or utf8_bytes == 0:
            return {
                "n_words": 0,
                "n_utf8_bytes": utf8_bytes,
                "oov_count": 0,
                "oov_rate": 0.0,
                "total_nll_nats": 0.0,
                "word_nll_per_word": None,
                "word_perplexity": None,
                "approx_bpb": None,
                "top1": None,
                "top5": None,
                "top1_hits": 0,
                "top5_hits": 0,
            }

        prev2, prev1 = BOS_TOKEN, BOS_TOKEN
        total_nll = 0.0
        oov_count = 0
        top1_hits = 0
        top5_hits = 0
        ln2 = math.log(2.0)

        for tok in tokens:
            is_oov = tok not in self.vocab
            p = self.prob(tok, prev2, prev1)
            nll = -math.log(p)
            if is_oov:
                oov_count += 1
                # Character-level fallback penalty so OOV words cannot game BPB.
                nll += len(tok.encode("utf-8")) * self.oov_char_bits * ln2
            total_nll += nll

            preds = self.predict_topk(prev2, prev1, k=max_k)
            if preds:
                if tok == preds[0]:
                    top1_hits += 1
                    top5_hits += 1
                elif tok in preds[:5]:
                    top5_hits += 1

            prev2, prev1 = prev1, (tok if not is_oov else UNK_TOKEN)

        n_words = len(tokens)
        return {
            "n_words": n_words,
            "n_utf8_bytes": utf8_bytes,
            "oov_count": oov_count,
            "oov_rate": float(oov_count / n_words),
            "total_nll_nats": float(total_nll),
            "word_nll_per_word": float(total_nll / n_words),
            "word_perplexity": perplexity_from_nll(total_nll, n_words),
            "approx_bpb": bits_per_byte(total_nll, utf8_bytes),
            "top1": float(top1_hits / n_words),
            "top5": float(top5_hits / n_words),
            "top1_hits": top1_hits,
            "top5_hits": top5_hits,
        }

    def evaluate_records(
        self,
        records: Sequence[Mapping[str, Any]],
        stratify: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate on canonical SFT/prospective JSONL records (optionally genre-stratified)."""
        scored_rows: List[Dict[str, Any]] = []
        for rec in records:
            text = extract_trump_text(rec)
            stats = self.score_text(text)
            if stats["n_words"] == 0:
                continue
            scored_rows.append(
                {
                    "doc_id": rec.get("doc_id", ""),
                    "genre": rec.get("genre", ""),
                    **stats,
                }
            )

        def _aggregate(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            n_words = sum(int(r["n_words"]) for r in subset)
            n_bytes = sum(int(r["n_utf8_bytes"]) for r in subset)
            oov = sum(int(r["oov_count"]) for r in subset)
            nll = sum(float(r["total_nll_nats"]) for r in subset)
            t1 = sum(int(r["top1_hits"]) for r in subset)
            t5 = sum(int(r["top5_hits"]) for r in subset)
            return {
                "n": len(subset),
                "n_speeches": len(subset),
                "n_words": n_words,
                "n_utf8_bytes": n_bytes,
                "oov_rate": float(oov / n_words) if n_words > 0 else 0.0,
                "word_nll_per_word": float(nll / n_words) if n_words > 0 else None,
                "word_perplexity": perplexity_from_nll(nll, n_words) if n_words > 0 else None,
                "approx_bpb": bits_per_byte(nll, n_bytes) if n_bytes > 0 else None,
                "next_word_top1": float(t1 / n_words) if n_words > 0 else None,
                "next_word_top5": float(t5 / n_words) if n_words > 0 else None,
            }

        if not scored_rows:
            return {"OVERALL": {"n": 0}, "RALLY": {"n": 0}, "NON_RALLY_SPOKEN": {"n": 0}}
        if stratify:
            return stratify_by_genre(scored_rows, _aggregate, genre_key="genre")
        return _aggregate(scored_rows)


class KeywordFrequencyBaseline:
    """Historical, recency-weighted, and logistic baselines for keyword forecasting.

    Trained strictly on ``keyword_tasks_train.jsonl`` records with schema:
      ``{"task_id", "doc_id", "split", "genre", "speech_date", "speech_timestamp_utc",
         "progress_frac", "context_header", "prefix_text", "keyword", "aliases",
         "mentioned_in_prefix", "mentioned_in_recent_posts", "historical_base_rate",
         "label"}``
    """

    def __init__(
        self,
        half_life_days: float = RECENCY_HALF_LIFE_DAYS,
        laplace_alpha: float = 1.0,
        recency_prior_strength: float = 2.0,
        logistic_c: float = 1.0,
    ) -> None:
        if half_life_days <= 0:
            raise ValueError(f"half_life_days must be > 0, got {half_life_days}")
        if laplace_alpha < 0:
            raise ValueError(f"laplace_alpha must be >= 0, got {laplace_alpha}")
        if recency_prior_strength < 0:
            raise ValueError(f"recency_prior_strength must be >= 0, got {recency_prior_strength}")

        self.half_life_days = float(half_life_days)
        self.laplace_alpha = float(laplace_alpha)
        self.recency_prior_strength = float(recency_prior_strength)
        self.logistic_c = float(logistic_c)

        self.global_base_rate: float = 0.5
        self.global_recency_rate: float = 0.5
        self.keyword_base_rates: Dict[str, float] = {}
        self.keyword_recency_rates: Dict[str, float] = {}
        self.reference_timestamp_utc: Optional[datetime] = None

        self._logistic_pipeline: Optional[Pipeline] = None
        self._logistic_constant_prob: Optional[float] = None
        self.is_fitted: bool = False

    @staticmethod
    def _norm_keyword(kw: Any) -> str:
        return str(kw).strip().lower()

    def _extract_features(self, tasks: Sequence[Mapping[str, Any]]) -> np.ndarray:
        rows = np.zeros((len(tasks), len(KEYWORD_FEATURE_NAMES)), dtype=np.float64)
        for i, task in enumerate(tasks):
            kw = self._norm_keyword(task.get("keyword", ""))
            hist = task.get("historical_base_rate")
            if hist is None or (isinstance(hist, float) and not math.isfinite(hist)):
                hist_val = self.keyword_base_rates.get(kw, self.global_base_rate)
            else:
                hist_val = float(hist)

            rows[i, 0] = 1.0 if bool(task.get("mentioned_in_prefix", False)) else 0.0
            rows[i, 1] = 1.0 if bool(task.get("mentioned_in_recent_posts", False)) else 0.0
            rows[i, 2] = float(task.get("progress_frac", 0.0))
            rows[i, 3] = float(np.clip(hist_val, 0.0, 1.0))
        return rows

    def fit(self, train_tasks: Sequence[Mapping[str, Any]]) -> "KeywordFrequencyBaseline":
        """Fit all three baseline variants on training keyword tasks."""
        if not train_tasks:
            raise ValueError("train_tasks must be non-empty")

        labels = np.array([int(t["label"]) for t in train_tasks], dtype=np.float64)
        self.global_base_rate = float(
            (np.sum(labels) + self.laplace_alpha)
            / (len(labels) + 2.0 * self.laplace_alpha)
        )

        # (a) Empirical historical base rate per keyword
        kw_pos: Dict[str, float] = defaultdict(float)
        kw_cnt: Dict[str, float] = defaultdict(float)
        timestamps: List[Optional[datetime]] = [_parse_timestamp_utc(t) for t in train_tasks]
        valid_ts = [dt for dt in timestamps if dt is not None]
        self.reference_timestamp_utc = max(valid_ts) if valid_ts else None

        for task, y in zip(train_tasks, labels):
            kw = self._norm_keyword(task.get("keyword", ""))
            kw_pos[kw] += float(y)
            kw_cnt[kw] += 1.0

        self.keyword_base_rates = {
            kw: float(
                (kw_pos[kw] + self.laplace_alpha * self.global_base_rate * 2.0)
                / (kw_cnt[kw] + 2.0 * self.laplace_alpha)
            )
            if self.laplace_alpha > 0
            else float(kw_pos[kw] / kw_cnt[kw])
            for kw in kw_cnt
        }

        # (b) Exponentially recency-weighted frequency per keyword
        decay_rate = math.log(2.0) / self.half_life_days
        weights = np.ones(len(train_tasks), dtype=np.float64)
        if self.reference_timestamp_utc is not None:
            for i, dt in enumerate(timestamps):
                if dt is not None:
                    age_days = max(
                        0.0, (self.reference_timestamp_utc - dt).total_seconds() / 86400.0
                    )
                    weights[i] = math.exp(-decay_rate * age_days)

        total_w = float(np.sum(weights))
        self.global_recency_rate = float(
            (float(np.dot(weights, labels)) + self.laplace_alpha)
            / (total_w + 2.0 * self.laplace_alpha)
        )

        kw_w_pos: Dict[str, float] = defaultdict(float)
        kw_w_tot: Dict[str, float] = defaultdict(float)
        for task, y, w in zip(train_tasks, labels, weights):
            kw = self._norm_keyword(task.get("keyword", ""))
            kw_w_pos[kw] += float(w * y)
            kw_w_tot[kw] += float(w)

        prior_s = self.recency_prior_strength
        self.keyword_recency_rates = {
            kw: float(
                (kw_w_pos[kw] + prior_s * self.global_recency_rate)
                / (kw_w_tot[kw] + prior_s)
            )
            for kw in kw_w_tot
        }

        # (c) Feature-calibrated logistic regression over the 4 canonical features
        X = self._extract_features(train_tasks)
        y_int = labels.astype(int)
        unique_classes = np.unique(y_int)
        if len(unique_classes) < 2:
            self._logistic_pipeline = None
            self._logistic_constant_prob = self.global_base_rate
        else:
            pipe = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            C=self.logistic_c,
                            max_iter=1000,
                            random_state=42,
                        ),
                    ),
                ]
            )
            pipe.fit(X, y_int)
            self._logistic_pipeline = pipe
            self._logistic_constant_prob = None

        self.is_fitted = True
        return self

    def predict_proba(
        self,
        tasks: Sequence[Mapping[str, Any]],
        variant: str = "logistic_calibrated",
    ) -> np.ndarray:
        """Predict calibrated mention probabilities for a specific baseline variant."""
        if not self.is_fitted:
            raise RuntimeError("KeywordFrequencyBaseline must be fitted before predicting")
        if not tasks:
            return np.zeros(0, dtype=np.float64)

        if variant == "historical_base_rate":
            out = np.empty(len(tasks), dtype=np.float64)
            for i, t in enumerate(tasks):
                kw = self._norm_keyword(t.get("keyword", ""))
                if kw in self.keyword_base_rates:
                    out[i] = self.keyword_base_rates[kw]
                elif t.get("historical_base_rate") is not None:
                    out[i] = float(np.clip(float(t["historical_base_rate"]), 0.0, 1.0))
                else:
                    out[i] = self.global_base_rate
            return out

        if variant == "recency_weighted":
            out = np.empty(len(tasks), dtype=np.float64)
            for i, t in enumerate(tasks):
                kw = self._norm_keyword(t.get("keyword", ""))
                if kw in self.keyword_recency_rates:
                    out[i] = self.keyword_recency_rates[kw]
                elif t.get("historical_base_rate") is not None:
                    out[i] = float(np.clip(float(t["historical_base_rate"]), 0.0, 1.0))
                else:
                    out[i] = self.global_recency_rate
            return out

        if variant == "logistic_calibrated":
            if self._logistic_pipeline is None:
                return np.full(len(tasks), float(self._logistic_constant_prob), dtype=np.float64)
            X = self._extract_features(tasks)
            probs = self._logistic_pipeline.predict_proba(X)[:, 1]
            return np.clip(probs.astype(np.float64), 0.0, 1.0)

        raise ValueError(
            f"Unknown variant {variant!r}; expected one of "
            "'historical_base_rate', 'recency_weighted', 'logistic_calibrated'"
        )

    def predict_all(self, tasks: Sequence[Mapping[str, Any]]) -> Dict[str, np.ndarray]:
        """Return probability arrays for all three baseline variants."""
        return {
            "historical_base_rate": self.predict_proba(tasks, variant="historical_base_rate"),
            "recency_weighted": self.predict_proba(tasks, variant="recency_weighted"),
            "logistic_calibrated": self.predict_proba(tasks, variant="logistic_calibrated"),
        }

    def get_logistic_weights(self) -> Optional[Dict[str, float]]:
        """Return standardized logistic regression coefficients and intercept."""
        if self._logistic_pipeline is None:
            return None
        clf: LogisticRegression = self._logistic_pipeline.named_steps["clf"]
        coefs = clf.coef_[0]
        weights = {name: float(val) for name, val in zip(KEYWORD_FEATURE_NAMES, coefs)}
        weights["intercept"] = float(clf.intercept_[0])
        return weights

    def evaluate(
        self,
        tasks: Sequence[Mapping[str, Any]],
        include_bins: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate all three variants with genre and progress stratification."""
        if not tasks:
            return {"status": "empty", "n": 0}

        preds_map = self.predict_all(tasks)
        report: Dict[str, Any] = {
            "n_tasks": len(tasks),
            "logistic_weights": self.get_logistic_weights(),
            "variants": {},
        }

        for variant, probs in preds_map.items():
            enriched = [
                {
                    "genre": task.get("genre", ""),
                    "progress_frac": float(task.get("progress_frac", 0.0)),
                    "prob": float(p),
                    "label": int(task["label"]),
                }
                for task, p in zip(tasks, probs)
            ]

            def _metric_fn(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
                return evaluate_keyword_predictions(
                    probs=[r["prob"] for r in subset],
                    labels=[r["label"] for r in subset],
                    include_bins=include_bins,
                )

            report["variants"][variant] = {
                "by_genre": stratify_by_genre(enriched, _metric_fn, genre_key="genre"),
                "by_progress": stratify_by_progress(
                    enriched, _metric_fn, progress_key="progress_frac"
                ),
            }

        return report


def run_statistical_baselines(
    paths: Optional[ProjectPaths] = None,
    output_path: Optional[Path] = None,
    smoothing: str = "interpolated",
    min_count: int = 2,
    use_recency_weights_ngram: bool = False,
    half_life_days: float = RECENCY_HALF_LIFE_DAYS,
    max_train_speeches: Optional[int] = None,
    max_eval_speeches: Optional[int] = None,
) -> Dict[str, Any]:
    """Train and evaluate statistical baselines on canonical processed datasets."""
    paths = paths or ProjectPaths()
    paths.ensure_dirs()
    out_file = output_path or (paths.eval_dir / "statistical_baselines.json")

    results: Dict[str, Any] = {
        "config": {
            "smoothing": smoothing,
            "min_count": min_count,
            "use_recency_weights_ngram": use_recency_weights_ngram,
            "half_life_days": half_life_days,
        },
        "ngram_lm": {},
        "keyword_baselines": {},
    }

    # 1. N-gram Language Model
    train_speeches = load_jsonl(paths.sft_train_path, max_rows=max_train_speeches)
    if train_speeches:
        lm = InterpolatedNgramLM(smoothing=smoothing, min_count=min_count)
        lm.fit_records(train_speeches, use_recency_weights=use_recency_weights_ngram)
        results["ngram_lm"]["train_speeches"] = len(train_speeches)
        results["ngram_lm"]["vocab_size"] = len(lm.vocab)

        for split_name, split_path in (
            ("val", paths.sft_val_path),
            ("test_prospective", paths.eval_prospective_path),
        ):
            eval_rows = load_jsonl(split_path, max_rows=max_eval_speeches)
            if eval_rows:
                results["ngram_lm"][split_name] = lm.evaluate_records(eval_rows, stratify=True)
            else:
                results["ngram_lm"][split_name] = {"status": "skipped_empty", "n": 0}
    else:
        results["ngram_lm"]["status"] = "skipped_missing_train"

    # 2. Keyword Frequency & Calibrated Logistic Baselines
    kw_train = load_jsonl(paths.keyword_tasks_train_path)
    if kw_train:
        kw_model = KeywordFrequencyBaseline(half_life_days=half_life_days)
        kw_model.fit(kw_train)
        results["keyword_baselines"]["train_tasks"] = len(kw_train)
        results["keyword_baselines"]["global_base_rate"] = kw_model.global_base_rate
        results["keyword_baselines"]["global_recency_rate"] = kw_model.global_recency_rate

        for split_name, split_path in (
            ("val", paths.keyword_tasks_val_path),
            ("test_prospective", paths.keyword_tasks_test_path),
        ):
            eval_tasks = load_jsonl(split_path)
            if eval_tasks:
                results["keyword_baselines"][split_name] = kw_model.evaluate(eval_tasks)
            else:
                results["keyword_baselines"][split_name] = {"status": "skipped_empty", "n": 0}
    else:
        results["keyword_baselines"]["status"] = "skipped_missing_train"

    out_file.parent.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(results), f, indent=2)

    return results


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate SLF statistical baselines (N-gram LM + Keyword models)."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Optional project root override (defaults to SLF_ROOT or repo root).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=None,
        help="Output JSON path (default: outputs/eval/statistical_baselines.json).",
    )
    parser.add_argument(
        "--smoothing",
        choices=("interpolated", "kneser_ney"),
        default="interpolated",
        help="N-gram smoothing strategy.",
    )
    parser.add_argument(
        "--min-count",
        type=int,
        default=2,
        help="Minimum word count for N-gram vocabulary inclusion.",
    )
    parser.add_argument(
        "--recency-weighted-ngram",
        action="store_true",
        help="Apply speech recency_weight during N-gram fitting.",
    )
    parser.add_argument(
        "--half-life-days",
        type=float,
        default=RECENCY_HALF_LIFE_DAYS,
        help="Exponential decay half-life in days for recency-weighted keyword baseline.",
    )
    parser.add_argument(
        "--max-train-speeches",
        type=int,
        default=None,
        help="Optional cap on training speeches (for quick smoke runs).",
    )
    parser.add_argument(
        "--max-eval-speeches",
        type=int,
        default=None,
        help="Optional cap on eval speeches.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    paths = ProjectPaths(root=args.root.resolve()) if args.root else ProjectPaths()
    res = run_statistical_baselines(
        paths=paths,
        output_path=args.output_path,
        smoothing=args.smoothing,
        min_count=args.min_count,
        use_recency_weights_ngram=args.recency_weighted_ngram,
        half_life_days=args.half_life_days,
        max_train_speeches=args.max_train_speeches,
        max_eval_speeches=args.max_eval_speeches,
    )
    out_dest = args.output_path or (paths.eval_dir / "statistical_baselines.json")
    print(f"Saved statistical baseline results to {out_dest}")
    if "val" in res.get("ngram_lm", {}) and "OVERALL" in res["ngram_lm"]["val"]:
        ov = res["ngram_lm"]["val"]["OVERALL"]
        print(
            f"[N-gram Val OVERALL] Top-1={ov.get('next_word_top1')} "
            f"Top-5={ov.get('next_word_top5')} approx_BPB={ov.get('approx_bpb')}"
        )
    if "val" in res.get("keyword_baselines", {}) and "variants" in res["keyword_baselines"]["val"]:
        for v_name, v_res in res["keyword_baselines"]["val"]["variants"].items():
            ov = v_res["by_genre"]["OVERALL"]
            print(
                f"[Keyword Val {v_name}] Brier={ov['brier_score']:.4f} "
                f"ECE={ov['ece']:.4f} PR-AUC={ov['pr_auc']:.4f} "
                f"P@20%={ov['precision_at_k'].get('p@20%', float('nan')):.4f}"
            )


if __name__ == "__main__":
    main()
