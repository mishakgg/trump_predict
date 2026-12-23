"""Retrieve long passages from EARLIER Trump speeches that match what he is saying right now.

He retells the same stories, so the best predictor of the next minute is often the last time he told
this one. Each speech is cut into overlapping passages; a passage is matched on its first
`match_words` words and returned together with the words that FOLLOWED them.

Causality: only speeches dated strictly before `day_level_cutoff(speech)` can be returned.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _uni_bi(text: str) -> List[str]:
    toks = tokenize(text)
    return toks + [f"{a} {b}" for a, b in zip(toks, toks[1:])]


class PassageIndex:
    """BM25 over unigrams + bigrams of past-speech passages, filtered by date at query time."""

    def __init__(
        self,
        speeches: Sequence[Mapping[str, Any]],
        *,
        match_words: int = 200,
        follow_words: int = 300,
        stride_words: int = 100,
        k1: float = 1.2,
        b: float = 0.5,
        max_df: float = 0.2,
    ) -> None:
        from sklearn.feature_extraction.text import CountVectorizer

        self.match_words, self.follow_words = match_words, follow_words
        self._words: Dict[str, List[str]] = {}
        rows: List[Tuple[int, str, int]] = []
        for rec in speeches:
            if str(rec.get("genre", "")).upper().endswith("_DAILY"):
                continue
            doc_id = str(rec["doc_id"])
            words = str(rec.get("trump_text") or "").split()
            if len(words) < 80 or doc_id in self._words:
                continue
            self._words[doc_id] = words
            day = dt.date.fromisoformat(str(rec["speech_date"])[:10]).toordinal()
            # The last start still leaves something to continue with
            for start in range(0, max(1, len(words) - match_words // 2), stride_words):
                rows.append((day, doc_id, start))
        rows.sort()
        self.rows = rows
        self.days = np.asarray([r[0] for r in rows], dtype=np.int64)
        self._vec = CountVectorizer(analyzer=_uni_bi, min_df=2, max_df=max_df, dtype=np.float32)
        tf = self._vec.fit_transform(
            " ".join(self._words[d][s : s + match_words]) for _, d, s in rows
        ).tocsr()
        n, df = tf.shape[0], np.bincount(tf.indices, minlength=tf.shape[1])
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        length = np.asarray(tf.sum(axis=1)).ravel()
        norm = k1 * (1 - b + b * length / max(1e-6, float(length.mean())))
        row_of = np.repeat(np.arange(n), np.diff(tf.indptr))
        tf.data = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + norm[row_of])
        self._w = tf

    def search(
        self,
        query: str,
        *,
        before_day: str,
        k: int,
        exclude_doc_ids: Optional[Set[str]] = None,
        max_per_doc: int = 1,
        half_life_days: Optional[float] = None,
        max_age_days: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Top-`k` passages from speeches dated strictly before `before_day` (ISO date), best first."""
        cutoff = dt.date.fromisoformat(before_day[:10]).toordinal()
        hi = int(np.searchsorted(self.days, cutoff, side="left"))
        lo = 0 if max_age_days is None else int(np.searchsorted(self.days, cutoff - max_age_days, side="left"))
        if hi <= lo or k <= 0:
            return []
        q = self._vec.transform([query])
        q.data[:] = 1.0
        scores = np.asarray((self._w[lo:hi] @ q.T).todense()).ravel()
        if half_life_days:
            scores = scores * np.power(0.5, (cutoff - self.days[lo:hi]) / float(half_life_days))
        out: List[Dict[str, Any]] = []
        per_doc: Dict[str, int] = {}
        for i in np.argsort(-scores)[: 50 * k]:
            if scores[i] <= 0:
                break
            day, doc_id, start = self.rows[lo + int(i)]
            if (exclude_doc_ids and doc_id in exclude_doc_ids) or per_doc.get(doc_id, 0) >= max_per_doc:
                continue
            per_doc[doc_id] = per_doc.get(doc_id, 0) + 1
            words = self._words[doc_id][start : start + self.match_words + self.follow_words]
            out.append({
                "item_id": f"psg_{doc_id}_{start}", "doc_id": doc_id, "start": start,
                "date": dt.date.fromordinal(day).isoformat(), "age_days": cutoff - day,
                "score": float(scores[i]), "text": " ".join(words),
            })
            if len(out) >= k:
                break
        return out


def format_passage_block(passages: Sequence[Mapping[str, Any]]) -> str:
    """`[RELATED_PASSAGES]` block; the best match goes LAST, next to the transcript."""
    if not passages:
        return ""
    lines = ["[RELATED_PASSAGES]"]
    lines += [f"<PRIOR_SPEECH> [{p['date']}] {p['text']}" for p in reversed(list(passages))]
    return "\n".join(lines + ["[/RELATED_PASSAGES]"])


def add_passages_to_header(header: str, passages: Sequence[Mapping[str, Any]]) -> str:
    """Append the passage block after the SFT header (metadata + recent posts)."""
    return "\n".join(x for x in (header.strip(), format_passage_block(passages)) if x)
