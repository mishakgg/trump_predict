"""Arm 3 Non-RL Retrieval Control: strict-temporal BM25 + recency (+ optional dense rerank).

Retrieves strictly pre-speech historical Trump speeches and social-media posts
(enforcing ``t_retrieved < t_target_speech_utc`` with zero tolerance for leakage)
to serve as:
  1. The exact Arm 3 control ("Qwen3.5-9B SFT + Standard Retrieval") against Arm 4
     ("Qwen3.5-9B SFT + RL Context Selection"), and
  2. The candidate-pool & feature provider for ``rl_selector.py`` (Arm 4).

Zero external dependencies are required locally: BM25 and exponential recency decay
are implemented in pure Python; optional dense reranking via ``sentence_transformers``
is cleanly guarded for Colab GPU environments.
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?")
_DATE_ONLY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_DEFAULT_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "here", "him", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "just", "me", "more", "my", "no", "not", "now", "of", "on",
    "or", "our", "out", "she", "should", "so", "some", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "too",
    "up", "us", "very", "was", "we", "were", "what", "when", "where", "which",
    "who", "will", "with", "would", "you", "your",
}

TimestampLike = Union[str, datetime]


class TemporalLeakageError(RuntimeError):
    """Raised if any candidate violates strict ``t_retrieved < t_target_speech_utc``."""


def parse_utc_timestamp(
    ts: TimestampLike,
    *,
    date_only_end_of_day: bool = False,
) -> datetime:
    """Parse an ISO-8601 string or datetime into a timezone-aware UTC ``datetime``.

    Args:
        ts: ISO-8601 timestamp string, ``YYYY-MM-DD`` date string, or ``datetime``.
        date_only_end_of_day: When True (used conservatively for candidate documents
            lacking an exact time of day), ``YYYY-MM-DD`` is parsed as
            ``YYYY-MM-DDT23:59:59Z`` so a same-day undated document can never leak
            into a speech occurring earlier on that same date. When False (used for
            target speech timestamps), ``YYYY-MM-DD`` is parsed as ``00:00:00Z`` so
            all same-day candidates are excluded by strict ``<``.
    """
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            return ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc)

    if not isinstance(ts, str) or not ts.strip():
        raise ValueError(f"Invalid or empty timestamp: {ts!r}")

    s = ts.strip()
    if _DATE_ONLY_RE.match(s):
        suffix = "T23:59:59+00:00" if date_only_end_of_day else "T00:00:00+00:00"
        return datetime.fromisoformat(s + suffix)

    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError as exc:
        raise ValueError(f"Could not parse UTC timestamp: {ts!r}") from exc

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def tokenize_for_bm25(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize text into lowercase lexical terms for BM25 indexing/querying."""
    if not text:
        return []
    toks = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        filtered = [t for t in toks if len(t) > 1 and t not in _DEFAULT_STOPWORDS]
        return filtered if filtered else toks
    return toks


@dataclass(frozen=True)
class RetrievalDocument:
    """A single historical speech or social-media document in the temporal index."""

    doc_id: str
    timestamp_utc: datetime
    text: str
    source_type: str = "speech"  # "speech", "truth_social", "twitter", "social"
    title: str = ""
    genre: str = ""
    location: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_raw(
        cls,
        *,
        doc_id: str,
        timestamp_utc: TimestampLike,
        text: str,
        source_type: str = "speech",
        title: str = "",
        genre: str = "",
        location: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "RetrievalDocument":
        dt = parse_utc_timestamp(timestamp_utc, date_only_end_of_day=True)
        return cls(
            doc_id=str(doc_id),
            timestamp_utc=dt,
            text=str(text),
            source_type=str(source_type),
            title=str(title or ""),
            genre=str(genre or ""),
            location=str(location or ""),
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved historical document paired with its transparent scoring breakdown."""

    document: RetrievalDocument
    rank: int
    combined_score: float
    bm25_score: float
    bm25_norm: float
    recency_score: float
    dense_score: Optional[float]
    age_days: float

    def to_candidate_metadata(self, snippet_chars: int = 360) -> Dict[str, Any]:
        """Serialize candidate features for RL context-selection policies (Arm 4)."""
        doc = self.document
        snippet = _truncate_clean(doc.text, snippet_chars)
        return {
            "doc_id": doc.doc_id,
            "source_type": doc.source_type,
            "timestamp_utc": doc.timestamp_utc.isoformat().replace("+00:00", "Z"),
            "title": doc.title,
            "genre": doc.genre,
            "location": doc.location,
            "rank": self.rank,
            "combined_score": float(self.combined_score),
            "bm25_score": float(self.bm25_score),
            "bm25_norm": float(self.bm25_norm),
            "recency_score": float(self.recency_score),
            "dense_score": None if self.dense_score is None else float(self.dense_score),
            "age_days": float(self.age_days),
            "token_estimate": max(1, len(snippet) // 4),
            "text_snippet": snippet,
        }


def _truncate_clean(text: str, max_chars: int) -> str:
    compact = re.sub(r"\s+", " ", (text or "")).strip()
    if len(compact) <= max_chars:
        return compact
    if max_chars <= 3:
        return compact[:max_chars]
    cut = compact[: max_chars - 3].rsplit(" ", 1)[0]
    if len(cut) < max_chars // 2:
        cut = compact[: max_chars - 3]
    return cut + "..."


class PurePythonBM25:
    """Zero-dependency Okapi BM25 inverted index."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.remove_stopwords = bool(remove_stopwords)

        self.num_docs: int = 0
        self.avgdl: float = 0.0
        self.doc_lens: List[int] = []
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.idf: Dict[str, float] = {}

    def build(self, texts: Sequence[str]) -> "PurePythonBM25":
        self.num_docs = len(texts)
        self.doc_lens = []
        self.postings = defaultdict(list)
        self.idf = {}

        total_len = 0
        for doc_idx, text in enumerate(texts):
            toks = tokenize_for_bm25(text, remove_stopwords=self.remove_stopwords)
            dl = len(toks)
            self.doc_lens.append(dl)
            total_len += dl
            tf_map = Counter(toks)
            for term, tf in tf_map.items():
                self.postings[term].append((doc_idx, tf))

        self.avgdl = (total_len / self.num_docs) if self.num_docs > 0 else 0.0

        # Non-negative Lucene/BM25+ IDF variant: log((N - df + 0.5) / (df + 0.5) + 1)
        for term, plist in self.postings.items():
            df = len(plist)
            self.idf[term] = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)

        return self

    def score_subset(
        self,
        query: str,
        eligible_indices: Set[int],
    ) -> Dict[int, float]:
        """Compute BM25 scores strictly for ``eligible_indices``."""
        if self.num_docs == 0 or not eligible_indices:
            return {}
        q_terms = tokenize_for_bm25(query, remove_stopwords=self.remove_stopwords)
        if not q_terms:
            return {}

        scores: Dict[int, float] = defaultdict(float)
        avgdl = self.avgdl if self.avgdl > 0.0 else 1.0
        k1 = self.k1
        b = self.b

        # Deduplicate query terms or weight by query frequency
        q_counts = Counter(q_terms)
        for term, qtf in q_counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                if doc_idx not in eligible_indices:
                    continue
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] += qtf * idf * ((tf * (k1 + 1.0)) / denom)

        return dict(scores)


class TemporalRetriever:
    """Strict-temporal BM25 + recency decay (+ optional dense reranker) retriever.

    Guarantees that NO document with ``doc.timestamp_utc >= target_timestamp_utc``
    can ever be scored or returned.
    """

    def __init__(
        self,
        tau_days: float = 90.0,
        bm25_weight: float = 0.65,
        recency_weight: float = 0.35,
        dense_weight: float = 0.0,
        bm25_k1: float = 1.5,
        bm25_b: float = 0.75,
        remove_stopwords: bool = True,
        use_dense: bool = False,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        dense_rerank_pool: int = 50,
        strict_dense: bool = False,
    ) -> None:
        if tau_days <= 0:
            raise ValueError(f"tau_days must be > 0, got {tau_days}")
        if bm25_weight < 0 or recency_weight < 0 or dense_weight < 0:
            raise ValueError("Score weights must be non-negative")

        self.tau_days = float(tau_days)
        self.bm25_weight = float(bm25_weight)
        self.recency_weight = float(recency_weight)
        self.dense_weight = float(dense_weight if use_dense else 0.0)
        if use_dense and self.dense_weight == 0.0:
            # Sensible default blend when dense reranking is enabled without custom weight
            self.bm25_weight = 0.40
            self.recency_weight = 0.25
            self.dense_weight = 0.35

        self.bm25 = PurePythonBM25(
            k1=bm25_k1, b=bm25_b, remove_stopwords=remove_stopwords
        )
        self.use_dense = bool(use_dense)
        self.dense_model_name = dense_model_name
        self.dense_rerank_pool = int(dense_rerank_pool)
        self.strict_dense = bool(strict_dense)

        self.documents: List[RetrievalDocument] = []
        self._dense_encoder: Any = None
        self._doc_embeddings: Optional[np.ndarray] = None
        self._index_dirty: bool = True

        if self.use_dense:
            self._init_dense_encoder()

    def _init_dense_encoder(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            if self.strict_dense:
                raise ImportError(
                    "sentence-transformers is required when strict_dense=True"
                ) from exc
            logger.warning(
                "sentence-transformers not installed; falling back to BM25 + recency only."
            )
            self.use_dense = False
            self.dense_weight = 0.0
            return
        self._dense_encoder = SentenceTransformer(self.dense_model_name)

    def add_documents(self, docs: Iterable[RetrievalDocument]) -> "TemporalRetriever":
        """Add pre-constructed ``RetrievalDocument`` instances and mark index dirty."""
        for doc in docs:
            if doc.timestamp_utc.tzinfo is None:
                raise ValueError(f"Document {doc.doc_id!r} timestamp must be timezone-aware UTC")
            self.documents.append(doc)
        self._index_dirty = True
        return self

    def add_speeches_from_records(
        self,
        records: Sequence[Mapping[str, Any]],
        max_text_chars: int = 8000,
    ) -> "TemporalRetriever":
        """Index canonical ``sft_*.jsonl`` speech records."""
        docs: List[RetrievalDocument] = []
        for rec in records:
            ts = rec.get("speech_timestamp_utc") or rec.get("speech_date")
            if not ts:
                continue
            text = str(rec.get("trump_text") or "").strip()
            if not text:
                turns = rec.get("turns") or []
                text = " ".join(
                    str(t.get("text", "")).strip()
                    for t in turns
                    if str(t.get("speaker", "")).upper() == "TRUMP"
                ).strip()
            if not text:
                continue
            title = str(rec.get("title") or "")
            genre = str(rec.get("genre") or "")
            location = str(rec.get("location") or "")
            index_text = " ".join(p for p in (title, location, text[:max_text_chars]) if p)
            docs.append(
                RetrievalDocument.from_raw(
                    doc_id=str(rec.get("doc_id") or rec.get("sample_id") or f"speech_{len(docs)}"),
                    timestamp_utc=ts,
                    text=index_text,
                    source_type="speech",
                    title=title,
                    genre=genre,
                    location=location,
                    metadata={"split": rec.get("split", ""), "speech_date": rec.get("speech_date", "")},
                )
            )
        return self.add_documents(docs)

    def add_speeches_from_jsonl(self, path: Path, max_text_chars: int = 8000) -> "TemporalRetriever":
        """Load and index speeches from a canonical JSONL file."""
        if not path.exists():
            return self
        records: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return self.add_speeches_from_records(records, max_text_chars=max_text_chars)

    def add_social_from_parquet(
        self,
        path: Path,
        id_col: str = "post_id",
        timestamp_col: str = "timestamp_utc",
        text_col: str = "text",
        source_col: str = "platform",
    ) -> "TemporalRetriever":
        """Load and index social posts (Twitter / Truth Social) from ``social_clean.parquet``."""
        if not path.exists():
            return self
        import pandas as pd

        df = pd.read_parquet(path)
        if df.empty:
            return self

        docs: List[RetrievalDocument] = []
        for idx, row in df.iterrows():
            ts = row.get(timestamp_col) if timestamp_col in df.columns else row.get("created_at_utc")
            text = row.get(text_col) if text_col in df.columns else row.get("clean_text", "")
            if ts is None or not str(text).strip():
                continue
            if hasattr(ts, "to_pydatetime"):
                ts = ts.to_pydatetime()
            doc_id = str(row.get(id_col, f"social_{idx}"))
            src = str(row.get(source_col, "social")).strip().lower() or "social"
            docs.append(
                RetrievalDocument.from_raw(
                    doc_id=doc_id,
                    timestamp_utc=ts,
                    text=str(text).strip(),
                    source_type=src,
                )
            )
        return self.add_documents(docs)

    def build_index(self) -> "TemporalRetriever":
        """Build (or rebuild) BM25 inverted index and optional dense embeddings."""
        texts = [d.text for d in self.documents]
        self.bm25.build(texts)
        if self.use_dense and self._dense_encoder is not None and texts:
            embs = self._dense_encoder.encode(
                texts, normalize_embeddings=True, show_progress_bar=False
            )
            self._doc_embeddings = np.asarray(embs, dtype=np.float32)
        else:
            self._doc_embeddings = None
        self._index_dirty = False
        return self

    def _ensure_index(self) -> None:
        if self._index_dirty:
            self.build_index()

    def retrieve(
        self,
        query: str,
        target_timestamp_utc: TimestampLike,
        top_k: int = 5,
        *,
        source_types: Optional[Set[str]] = None,
        exclude_doc_ids: Optional[Set[str]] = None,
        max_lookback_days: Optional[float] = None,
        min_gap_seconds: float = 0.0,
    ) -> List[RetrievalResult]:
        """Retrieve up to ``top_k`` strictly historical documents before ``target_timestamp_utc``.

        STRICT ANTI-LEAKAGE GUARANTEE:
            Every returned document satisfies:
                ``doc.timestamp_utc < target_dt - min_gap_seconds``.
            Equal timestamps (``==``) and future timestamps (``>``) are strictly excluded,
            and a post-condition check raises ``TemporalLeakageError`` if ever violated.
        """
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}")
        if min_gap_seconds < 0.0:
            raise ValueError(f"min_gap_seconds must be >= 0, got {min_gap_seconds}")

        target_dt = parse_utc_timestamp(target_timestamp_utc, date_only_end_of_day=False)
        self._ensure_index()

        if not self.documents:
            return []

        exclude_ids = exclude_doc_ids or set()
        allowed_sources = {s.lower() for s in source_types} if source_types else None

        # Step 1: STRICT temporal pre-filter (ZERO future or simultaneous docs enter scoring)
        eligible_indices: Set[int] = set()
        age_days_map: Dict[int, float] = {}
        for idx, doc in enumerate(self.documents):
            if doc.doc_id in exclude_ids:
                continue
            if allowed_sources is not None and doc.source_type.lower() not in allowed_sources:
                continue
            delta_sec = (target_dt - doc.timestamp_utc).total_seconds()
            # Strictly greater than min_gap_seconds (and strictly > 0.0 when min_gap_seconds == 0)
            if delta_sec <= min_gap_seconds:
                continue
            age_days = delta_sec / 86400.0
            if max_lookback_days is not None and age_days > max_lookback_days:
                continue
            eligible_indices.add(idx)
            age_days_map[idx] = age_days

        if not eligible_indices:
            return []

        # Step 2: Pure-Python BM25 over strictly eligible historical docs
        bm25_scores = self.bm25.score_subset(query, eligible_indices)
        max_bm25 = max(bm25_scores.values()) if bm25_scores else 0.0

        # Step 3: Exponential temporal recency decay: exp(-days / tau)
        w_bm25 = self.bm25_weight
        w_rec = self.recency_weight
        w_dense = self.dense_weight if (self.use_dense and self._doc_embeddings is not None) else 0.0

        stage1_scored: List[Tuple[float, int, float, float, float]] = []
        for idx in eligible_indices:
            b_raw = bm25_scores.get(idx, 0.0)
            b_norm = (b_raw / max_bm25) if max_bm25 > 0.0 else 0.0
            rec = math.exp(-age_days_map[idx] / self.tau_days)
            base_denom = w_bm25 + w_rec
            prelim = (
                (w_bm25 * b_norm + w_rec * rec) / base_denom
                if base_denom > 0.0
                else (b_norm + rec) * 0.5
            )
            stage1_scored.append((prelim, idx, b_raw, b_norm, rec))

        # Deterministic tie-break: higher score, newer document, lexicographic doc_id
        stage1_scored.sort(
            key=lambda item: (-item[0], age_days_map[item[1]], self.documents[item[1]].doc_id)
        )

        # Step 4: Optional dense embedding reranking on top pool (Colab)
        final_rows: List[Tuple[float, int, float, float, float, Optional[float]]] = []
        if w_dense > 0.0 and self._dense_encoder is not None and self._doc_embeddings is not None:
            pool_limit = max(top_k, self.dense_rerank_pool)
            pool = stage1_scored[:pool_limit]
            q_emb = np.asarray(
                self._dense_encoder.encode(
                    [query], normalize_embeddings=True, show_progress_bar=False
                )[0],
                dtype=np.float32,
            )
            pool_indices = [item[1] for item in pool]
            raw_sims = self._doc_embeddings[pool_indices] @ q_emb
            # Map cosine similarity [-1, 1] -> [0, 1]
            dense_norms = np.clip((raw_sims + 1.0) * 0.5, 0.0, 1.0)
            total_w = w_bm25 + w_rec + w_dense
            for (_, idx, b_raw, b_norm, rec), d_raw, d_norm in zip(pool, raw_sims, dense_norms):
                comb = (w_bm25 * b_norm + w_rec * rec + w_dense * float(d_norm)) / total_w
                final_rows.append((comb, idx, b_raw, b_norm, rec, float(d_raw)))
            final_rows.sort(
                key=lambda item: (-item[0], age_days_map[item[1]], self.documents[item[1]].doc_id)
            )
        else:
            for prelim, idx, b_raw, b_norm, rec in stage1_scored[:top_k]:
                final_rows.append((prelim, idx, b_raw, b_norm, rec, None))

        results: List[RetrievalResult] = []
        for rank, (comb, idx, b_raw, b_norm, rec, d_score) in enumerate(final_rows[:top_k], start=1):
            doc = self.documents[idx]
            # Step 5: Hard post-condition assertion against temporal leakage
            if not (doc.timestamp_utc < target_dt):
                raise TemporalLeakageError(
                    f"Temporal leakage blocked: doc {doc.doc_id!r} timestamp "
                    f"{doc.timestamp_utc.isoformat()} >= target {target_dt.isoformat()}"
                )
            if (target_dt - doc.timestamp_utc).total_seconds() <= min_gap_seconds:
                raise TemporalLeakageError(
                    f"Temporal gap violation for doc {doc.doc_id!r}"
                )
            results.append(
                RetrievalResult(
                    document=doc,
                    rank=rank,
                    combined_score=float(comb),
                    bm25_score=float(b_raw),
                    bm25_norm=float(b_norm),
                    recency_score=float(rec),
                    dense_score=d_score,
                    age_days=float(age_days_map[idx]),
                )
            )

        return results

    def get_candidate_pool(
        self,
        query: str,
        target_timestamp_utc: TimestampLike,
        pool_size: int = 20,
        *,
        snippet_chars: int = 360,
        source_types: Optional[Set[str]] = None,
        exclude_doc_ids: Optional[Set[str]] = None,
        max_lookback_days: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """Expose candidate documents + scoring metadata for Arm 4 ``rl_selector.py``."""
        results = self.retrieve(
            query=query,
            target_timestamp_utc=target_timestamp_utc,
            top_k=pool_size,
            source_types=source_types,
            exclude_doc_ids=exclude_doc_ids,
            max_lookback_days=max_lookback_days,
        )
        return [r.to_candidate_metadata(snippet_chars=snippet_chars) for r in results]

    @staticmethod
    def format_retrieved_context(
        results: Sequence[RetrievalResult],
        max_chars: int = 2400,
        snippet_chars: int = 360,
    ) -> str:
        """Format retrieved historical docs into a compact ``[RETRIEVED_HISTORICAL_CONTEXT]`` block."""
        if not results:
            return "[RETRIEVED_HISTORICAL_CONTEXT]\n<NONE_AVAILABLE>\n[/RETRIEVED_HISTORICAL_CONTEXT]"

        header = "[RETRIEVED_HISTORICAL_CONTEXT]"
        footer = "[/RETRIEVED_HISTORICAL_CONTEXT]"
        lines: List[str] = [header]
        used_chars = len(header) + len(footer) + 2

        for res in results:
            doc = res.document
            ts_str = doc.timestamp_utc.strftime("%Y-%m-%d %H:%MZ")
            tag = doc.source_type.upper()
            meta_parts = [f"#{res.rank}", tag, ts_str]
            if doc.genre:
                meta_parts.append(doc.genre)
            if doc.title:
                meta_parts.append(_truncate_clean(doc.title, 60))
            meta_parts.append(f"score={res.combined_score:.2f}")

            prefix = f"- [{' | '.join(meta_parts)}] "
            remaining = max_chars - used_chars - len(prefix) - 1
            if remaining < 32:
                break
            snip = _truncate_clean(doc.text, min(snippet_chars, remaining))
            entry = prefix + snip
            lines.append(entry)
            used_chars += len(entry) + 1

        lines.append(footer)
        return "\n".join(lines)

    def retrieve_formatted(
        self,
        query: str,
        target_timestamp_utc: TimestampLike,
        top_k: int = 5,
        max_chars: int = 2400,
        snippet_chars: int = 360,
        **kwargs: Any,
    ) -> Tuple[str, List[RetrievalResult]]:
        """Convenience helper returning both formatted context block and raw results."""
        results = self.retrieve(
            query=query,
            target_timestamp_utc=target_timestamp_utc,
            top_k=top_k,
            **kwargs,
        )
        block = self.format_retrieved_context(
            results, max_chars=max_chars, snippet_chars=snippet_chars
        )
        return block, results
