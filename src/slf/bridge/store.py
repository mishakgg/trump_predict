"""Timestamped event store, single-post targets and context pools for the gated context encoder.

One leakage rule covers every source: each item has an `avail` time and may be used for a target only
if `avail <= target time`.
  - Posts become available `post_delay_s` after posting (default 1 h). This also keeps earlier parts
    of a multi-post thread out of the context of its later parts.
  - Items that only have a date (news, White House documents, speeches) become available at midnight
    US Eastern at the END of that date.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from slf.data.build_corpus import format_post_line
from slf.data.build_v3_corpus import is_daily_bundle, is_other_voice

SOURCES: Tuple[str, ...] = ("post", "news", "official", "speech")
SOURCE_ID = {s: i for i, s in enumerate(SOURCES)}
_LINE_TAG = {"news": "NEWS_HEADLINE", "official": "DCPD_OFFICIAL", "speech": "PRIOR_SPEECH_EXCERPT"}
EASTERN = ZoneInfo("America/New_York")
DAY = 86400.0
MAX_ITEM_CHARS = 480

# [start, end) in UTC. The encoder never trains on `agent` targets, so agent rewards there are
# out-of-sample for both the forecaster and the encoder. Val and test match the SFT protocol.
SPLITS: Dict[str, Tuple[str, str]] = {
    "encoder": ("2022-02-21", "2025-07-01"),
    "agent": ("2025-07-01", "2025-11-01"),
    "val": ("2025-11-01", "2026-02-10"),
    "test": ("2026-03-03", "2100-01-01"),
}
# (source, how many, lookback in days) of the fixed, hand-made pool
FIXED_POOL: Tuple[Tuple[str, int, float], ...] = (
    ("post", 16, 14.0), ("news", 10, 3.0), ("official", 6, 14.0), ("speech", 8, 30.0),
)

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WORD_RE = re.compile(r"[a-z0-9']+")


def utc_seconds(iso: str) -> float:
    return dt.datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()


def end_of_eastern_day(date_iso: str) -> float:
    day = dt.date.fromisoformat(str(date_iso)[:10]) + dt.timedelta(days=1)
    return dt.datetime(day.year, day.month, day.day, tzinfo=EASTERN).timestamp()


def eastern_date(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, EASTERN).date().isoformat()


def split_of(ts: float) -> Optional[str]:
    day = dt.datetime.fromtimestamp(ts, dt.timezone.utc).date().isoformat()
    return next((name for name, (lo, hi) in SPLITS.items() if lo <= day < hi), None)


@dataclass(frozen=True)
class Target:
    target_id: str
    ts: float
    text: str
    split: str

    @property
    def cluster(self) -> str:
        """Bootstrap unit: posts of one day share events, so they are resampled together."""
        return eastern_date(self.ts)


class EventStore:
    """Items of each source sorted by availability; `emb` (n x d, unit rows) enables similarity search."""

    def __init__(self, items: Iterable[Mapping[str, Any]]) -> None:
        rows = sorted(items, key=lambda r: (SOURCE_ID[r["source"]], float(r["avail"]), str(r["item_id"])))
        self.item_id: List[str] = [str(r["item_id"]) for r in rows]
        self.text: List[str] = [str(r["text"])[:MAX_ITEM_CHARS] for r in rows]
        self.stamp: List[str] = [str(r["stamp"]) for r in rows]
        self.source = np.array([SOURCE_ID[r["source"]] for r in rows], dtype=np.int64)
        self.avail = np.array([float(r["avail"]) for r in rows], dtype=np.float64)
        self.emb: Optional[np.ndarray] = None
        self._range = {
            s: (int(np.searchsorted(self.source, i, "left")), int(np.searchsorted(self.source, i, "right")))
            for i, s in enumerate(SOURCES)
        }

    def __len__(self) -> int:
        return len(self.item_id)

    def window(self, source: str, ts: float, days: float) -> Tuple[int, int]:
        """Index range of items of `source` that became available in `(ts - days, ts]`."""
        lo, hi = self._range[source]
        a = self.avail[lo:hi]
        return (lo + int(np.searchsorted(a, ts - days * DAY, "right")), lo + int(np.searchsorted(a, ts, "right")))

    def search(
        self, source: str, ts: float, days: float, k: int,
        query: Optional[np.ndarray] = None, exclude: Sequence[int] = (),
    ) -> List[int]:
        """The `k` newest items, or the `k` most similar to `query` when one is given."""
        lo, hi = self.window(source, ts, days)
        if hi <= lo or k <= 0:
            return []
        if query is None:
            order: Iterable[int] = range(hi - 1, lo - 1, -1)
        else:
            if self.emb is None:
                raise RuntimeError("similarity search needs `store.emb`")
            order = (lo + np.argsort(-(self.emb[lo:hi] @ query), kind="stable")).tolist()
        banned, out = set(exclude), []
        for i in order:
            if i not in banned:
                out.append(int(i))
                if len(out) == k:
                    break
        return out

    def fixed_pool(self, ts: float) -> List[int]:
        return [i for source, k, days in FIXED_POOL for i in self.search(source, ts, days, k)]

    def random_pool(self, ts: float, rng: np.random.Generator, max_items: int = 40) -> List[int]:
        """Pool from random searches, so the encoder sees the kind of mixtures an agent can gather."""
        if rng.random() < 0.5:
            keep = rng.uniform(0.3, 1.0)
            return [i for i in self.fixed_pool(ts) if rng.random() < keep]
        pool = []
        for _ in range(int(rng.integers(1, 9))):
            source = SOURCES[int(rng.integers(len(SOURCES)))]
            query = None
            if pool and self.emb is not None and rng.random() < 0.5:
                query = self.emb[pool].mean(0)
            pool += self.search(source, ts, float(rng.choice([2.0, 30.0])), 4, query, pool)
        return pool[:max_items]

    def age_hours(self, idx: Sequence[int], ts: float) -> np.ndarray:
        return np.maximum(0.0, (ts - self.avail[list(idx)]) / 3600.0)

    def lines(self, idx: Sequence[int]) -> List[str]:
        """Items as SFT-style header lines, oldest first."""
        out = []
        for i in sorted(idx, key=lambda j: (self.avail[j], self.item_id[j])):
            s = SOURCES[self.source[i]]
            if s == "post":
                platform = "TWITTER" if self.item_id[i].startswith("tw_") else "TRUTH_SOCIAL"
                out.append(format_post_line(platform, self.stamp[i], self.text[i]))
            else:
                out.append(f"<{_LINE_TAG[s]}> [{self.stamp[i]}] {self.text[i]}")
        return out


def speech_chunks(rec: Mapping[str, Any], words_per_chunk: int = 75, max_chunks: int = 6) -> List[str]:
    """Evenly spaced excerpts of a speech, skipping the greeting."""
    words = str(rec.get("trump_text") or "").split()
    words = words[90:] if len(words) > 420 else words
    if len(words) < 40:
        return []
    n = min(max_chunks, max(1, len(words) // words_per_chunk))
    starts = np.linspace(0, max(0, len(words) - words_per_chunk), n).astype(int)
    return [" ".join(words[s : s + words_per_chunk]) for s in sorted(set(starts.tolist()))]


def build_store(
    social: pd.DataFrame, news: Optional[pd.DataFrame], official: Optional[pd.DataFrame],
    speeches: Iterable[Mapping[str, Any]], post_delay_s: float = 3600.0,
) -> EventStore:
    items: List[Dict[str, Any]] = []
    for r in social.itertuples(index=False):
        text = str(r.text or "").strip()
        if text and not is_other_voice(text):
            stamp = str(r.created_at_utc)
            items.append({"item_id": r.post_id, "source": "post", "text": text, "stamp": stamp,
                          "avail": utc_seconds(stamp) + post_delay_s})

    def dated(item_id: str, source: str, date_iso: str, text: str) -> None:
        items.append({"item_id": item_id, "source": source, "text": text, "stamp": f"{date_iso[:10]}T00:00:00Z",
                      "avail": end_of_eastern_day(date_iso)})

    for r in (news.itertuples(index=False) if news is not None else ()):
        dated(r.headline_id, "news", str(r.date_iso), str(r.text))
    for r in (official.itertuples(index=False) if official is not None else ()):
        dated(r.doc_id, "official", str(r.date_iso), str(r.text))
    seen = set()
    for rec in speeches:
        if is_daily_bundle(rec.get("genre")) or rec["doc_id"] in seen:
            continue
        seen.add(rec["doc_id"])
        for c, chunk in enumerate(speech_chunks(rec)):
            dated(f"{rec['doc_id']}__c{c}", "speech", str(rec["speech_date"]), f"[{rec.get('genre', 'SPEECH')}] {chunk}")
    return EventStore(items)


def _shingles(text: str) -> set:
    w = _WORD_RE.findall(_URL_RE.sub(" ", text.lower()))
    return {tuple(w[i : i + 3]) for i in range(max(1, len(w) - 2))}


def build_targets(social: pd.DataFrame, min_words: int = 8, dup_lookback: int = 300) -> Tuple[List[Target], Dict[str, int]]:
    """Single Truth Social posts in the speaker's own words, without near-copies of recent posts.

    A repeated post can be predicted by copying it from the context, which would reward the encoder
    for spotting repeats rather than for using events.
    """
    df = social[social["platform"] == "TRUTH_SOCIAL"].sort_values(["created_at_utc", "post_id"])
    stats = {"posts": len(df), "other_voice": 0, "short": 0, "near_duplicate": 0, "outside_splits": 0}
    recent: List[set] = []
    out: List[Target] = []
    for r in df.itertuples(index=False):
        text = str(r.text or "").strip()
        if is_other_voice(text):
            stats["other_voice"] += 1
            continue
        if len(_WORD_RE.findall(_URL_RE.sub(" ", text.lower()))) < min_words:
            stats["short"] += 1
            continue
        sh = _shingles(text)
        dup = any(len(sh & o) > 0.5 * min(len(sh), len(o)) for o in recent[-dup_lookback:])
        recent.append(sh)
        if dup:
            stats["near_duplicate"] += 1
            continue
        ts = utc_seconds(r.created_at_utc)
        split = split_of(ts)
        if split is None:
            stats["outside_splits"] += 1
            continue
        out.append(Target(str(r.post_id), ts, text, split))
    for name in SPLITS:
        stats[f"split_{name}"] = sum(t.split == name for t in out)
    return out, stats


def wrong_time(ts: float, rng: np.random.Generator) -> float:
    """A moment 60 to 365 days earlier: realistic but irrelevant context that cannot leak the future."""
    return ts - float(rng.uniform(60, 365)) * DAY


def assert_no_leak(store: EventStore, idx: Sequence[int], ts: float) -> None:
    late = [store.item_id[i] for i in idx if store.avail[i] > ts]
    if late:
        raise AssertionError(f"items from after the target time: {late[:3]}")


def find_file(root: Path, name: str) -> Path:
    """Newest copy of `name` under the usual data folders of the Drive project."""
    hits = [p for d in ("data", "outputs") if (root / d).exists() for p in (root / d).rglob(name)]
    hits += [root / name] if (root / name).exists() else []
    if not hits:
        raise FileNotFoundError(f"{name} not found under {root}")
    return max(hits, key=lambda p: p.stat().st_mtime)
