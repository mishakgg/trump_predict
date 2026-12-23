"""Step 1 (CPU): Build strictly-prior-day candidate context pools for RL context selection.

Builds a 25-35 item candidate pool per speech from strictly pre-speech timestamped archives:
  1. Up to 22 most recent original social posts (`truth_social` / `twitter`) strictly BEFORE
     the speech date (`post.timestamp[:10] < speech_date`).
  2. Up to 6 BM25-retrieved older original social posts (7-90 days prior to `speech_date`,
     deduplicated against the recent posts) to test topical selection beyond raw recency.
  3. Up to 6 prior speech excerpts (`prior_speech_excerpt`, strictly `prior_date < speech_date`):
     prioritizing same-state/same-location rallies + recent prior speeches.

Every item is truncated to <= 160 approximate tokens (~640 chars), near-deduplicated via
5-gram overlap, and verified by an automated hard assertion that ZERO items have
`timestamp[:10] >= speech_date`.

Outputs (in `--out-dir`, e.g. `F:\\slf_cache\\rl_pilot\\pools`):
  - `all_pools.jsonl` (one compact JSON line per speech_id with its candidate list)
  - `leakage_audit.json` (hard audit counts, pool-size distribution, source mix)
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from slf.baselines.retrieval import PurePythonBM25, tokenize_for_bm25
from slf.config import ProjectPaths

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")

MAX_ITEM_TOKENS = 160
MAX_ITEM_CHARS = 640  # ~160 tokens at 4 chars/token


def _truncate_item_text(text: str, max_chars: int = MAX_ITEM_CHARS) -> Tuple[str, int]:
    clean = _WS_RE.sub(" ", (text or "").strip())
    if len(clean) > max_chars:
        cut = clean[: max_chars - 3].rsplit(" ", 1)[0]
        if len(cut) < max_chars // 2:
            cut = clean[: max_chars - 3]
        clean = cut.rstrip() + "..."
    approx_toks = max(1, int(round(len(clean.split()) * 1.33)))
    return clean, min(MAX_ITEM_TOKENS, approx_toks)


def _shingles(text: str, n: int = 5) -> Set[str]:
    toks = _WORD_RE.findall((text or "").lower())
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def _is_near_duplicate(cand_shingles: Set[str], seen_shingles: Sequence[Set[str]], thresh: float = 0.55) -> bool:
    if not cand_shingles:
        return True
    for prev in seen_shingles:
        if not prev:
            continue
        inter = len(cand_shingles & prev)
        if inter == 0:
            continue
        cont = inter / min(len(cand_shingles), len(prev))
        if cont >= thresh:
            return True
    return False


def _extract_state_token(location: str) -> str:
    """Extract coarse US state/city token from a speech location string for same-state matching."""
    loc = (location or "").strip()
    if not loc or loc.lower() in ("unknown", "twitter"):
        return ""
    parts = [p.strip() for p in re.split(r"[,;—\-]", loc) if p.strip()]
    return parts[-1].lower() if parts else loc.lower()


def _parse_iso_day(date_str: str) -> dt.date:
    return dt.date.fromisoformat(str(date_str).strip()[:10])


# Sources dated only by calendar day (no clock time), so same-evening items need a stricter cutoff.
DAY_LEVEL_SOURCES = frozenset({"prior_speech_excerpt", "dcpd_official", "news_headline"})
_MAX_US_UTC_OFFSET_HOURS = 10  # Hawaii; the largest offset `parse_dcpd_timestamp` can apply


def day_level_cutoff(speech: Mapping[str, Any]) -> str:
    """First calendar date NOT allowed for day-level context items (`item_date < cutoff`).

    `speech_date` is a UTC date when the start time is known, so a 9:06 pm ET speech is dated
    the NEXT day and `item_date < speech_date` would admit news and documents from its own evening.
    When the UTC hour shows the local date may be the previous day, the cutoff moves back one day.
    Posts carry exact timestamps and keep the plain `speech_date` rule.
    """
    speech_date = str(speech["speech_date"])[:10]
    ts = str(speech.get("speech_timestamp_utc") or "")
    exact = speech.get("has_exact_time")
    if len(ts) < 13 or (exact is not None and not bool(exact)):
        return speech_date  # undated speeches keep their local calendar date
    # Unknown exactness is treated as exact: at worst this costs one day of freshness.
    if int(ts[11:13]) < _MAX_US_UTC_OFFSET_HOURS:
        return (_parse_iso_day(speech_date) - dt.timedelta(days=1)).isoformat()
    return speech_date


def assert_item_is_prior(item: Mapping[str, Any], speech_date: str, day_cutoff: str, label: str) -> None:
    """Hard leakage guard shared by every pool builder and the audit."""
    limit = day_cutoff if item["source"] in DAY_LEVEL_SOURCES else speech_date
    if str(item["timestamp"])[:10] >= limit:
        raise AssertionError(
            f"Temporal leakage blocked on {label}: {item['source']} item {item['item_id']} "
            f"({item['timestamp']}) >= {limit} (speech_date={speech_date})"
        )


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class CandidatePoolBuilder:
    """Strictly-prior-day timestamped archive index for RL candidate pool generation."""

    def __init__(
        self,
        social_df: pd.DataFrame,
        speech_records: Sequence[Mapping[str, Any]],
    ) -> None:
        # 1. Social archive sorted strictly by UTC timestamp
        sdf = social_df.copy()
        sdf = sdf.dropna(subset=["created_at_utc", "text"])
        sdf = sdf.sort_values(["created_at_utc", "post_id"]).reset_index(drop=True)
        self.social_records: List[Dict[str, Any]] = sdf.to_dict(orient="records")
        self.social_dates: List[str] = [str(r["created_at_utc"])[:10] for r in self.social_records]
        self.social_ordinals: List[int] = [_parse_iso_day(d).toordinal() for d in self.social_dates]

        # Build BM25 index over social posts for older-topical retrieval
        self.social_bm25 = PurePythonBM25().build([str(r["text"]) for r in self.social_records])

        # 2. Spoken archive sorted strictly by speech_date (excluding daily twitter bundles!)
        spoken = [
            dict(r)
            for r in speech_records
            if not str(r.get("genre", "")).upper().endswith("_DAILY")
            and str(r.get("trump_text", "")).strip()
            and str(r.get("speech_date", "")).strip()
        ]
        spoken.sort(key=lambda r: (str(r["speech_date"])[:10], str(r.get("doc_id", ""))))
        self.speech_records: List[Dict[str, Any]] = spoken
        self.speech_dates: List[str] = [str(r["speech_date"])[:10] for r in spoken]
        self.speech_ordinals: List[int] = [_parse_iso_day(d).toordinal() for d in self.speech_dates]
        self.speech_states: List[str] = [_extract_state_token(str(r.get("location") or "")) for r in spoken]

    def _make_social_item(self, rec: Mapping[str, Any], speech_ord: int) -> Dict[str, Any]:
        plat = str(rec.get("platform") or "SOCIAL").lower()
        src = "truth_social" if "truth" in plat else ("twitter" if "twit" in plat else plat)
        ts = str(rec["created_at_utc"])
        day_ord = _parse_iso_day(ts[:10]).toordinal()
        age_days = max(1, speech_ord - day_ord)
        txt, n_toks = _truncate_item_text(str(rec["text"]))
        return {
            "item_id": str(rec["post_id"]),
            "source": src,
            "timestamp": ts,
            "text": txt,
            "n_tokens": int(n_toks),
            "age_days": int(age_days),
            "location": "",
        }

    def _make_speech_excerpt_item(self, rec: Mapping[str, Any], speech_ord: int) -> Dict[str, Any]:
        s_date = str(rec["speech_date"])[:10]
        day_ord = _parse_iso_day(s_date).toordinal()
        age_days = max(1, speech_ord - day_ord)
        loc = str(rec.get("location") or "").strip()
        genre = str(rec.get("genre") or "SPEECH").upper()
        title = str(rec.get("title") or "").strip()
        # Take the most informative opening+early-body snippet of Trump's remarks
        raw_body = str(rec.get("trump_text") or "").strip()
        prefix_meta = f"[{genre}" + (f", {loc}" if loc else "") + "] "
        txt, n_toks = _truncate_item_text(prefix_meta + raw_body[:1200])
        return {
            "item_id": f"sp_{rec['doc_id']}",
            "source": "prior_speech_excerpt",
            "timestamp": f"{s_date}T00:00:00Z",
            "text": txt,
            "n_tokens": int(n_toks),
            "age_days": int(age_days),
            "location": loc,
            "title": title[:120],
        }

    def build_pool_for_speech(
        self,
        speech: Mapping[str, Any],
        *,
        n_recent_social: int = 22,
        n_older_bm25_social: int = 6,
        n_prior_speeches: int = 6,
        recent_lookback_days: int = 14,
        older_lookback_days: int = 90,
    ) -> List[Dict[str, Any]]:
        """Build deduplicated, strictly-prior-day candidate pool (~25-34 items) for one speech."""
        speech_date = str(speech["speech_date"])[:10]
        speech_doc_id = str(speech.get("doc_id") or "")
        speech_ord = _parse_iso_day(speech_date).toordinal()
        day_cutoff = day_level_cutoff(speech)
        day_ord = _parse_iso_day(day_cutoff).toordinal()
        speech_state = _extract_state_token(str(speech.get("location") or ""))

        items: List[Dict[str, Any]] = []
        seen_ids: Set[str] = set()
        seen_shingles: List[Set[str]] = []

        def _try_add(item: Dict[str, Any]) -> bool:
            assert_item_is_prior(item, speech_date, day_cutoff, speech_doc_id)
            if item["item_id"] in seen_ids:
                return False
            sh = _shingles(item["text"])
            if _is_near_duplicate(sh, seen_shingles):
                return False
            seen_ids.add(item["item_id"])
            seen_shingles.append(sh)
            items.append(item)
            return True

        # 1. Most recent strictly-prior-day social posts (up to n_recent_social)
        # bisect_left on ordinal guarantees EVERY index < hi_idx has day_ord < speech_ord (strictly prior day!)
        hi_soc = bisect.bisect_left(self.social_ordinals, speech_ord)
        lo_recent = bisect.bisect_left(self.social_ordinals, speech_ord - recent_lookback_days)
        recent_added = 0
        # Walk backward from most recent strictly-prior-day post
        for idx in range(hi_soc - 1, max(lo_recent - 1, hi_soc - 120), -1):
            if idx < 0:
                break
            cand = self._make_social_item(self.social_records[idx], speech_ord)
            if _try_add(cand):
                recent_added += 1
                if recent_added >= n_recent_social:
                    break

        # 2. Older topically relevant social posts (within older_lookback_days, strictly prior day)
        lo_older = bisect.bisect_left(self.social_ordinals, speech_ord - older_lookback_days)
        if hi_soc > lo_older and n_older_bm25_social > 0:
            query_str = " ".join(
                [
                    str(speech.get("location") or ""),
                    str(speech.get("title") or ""),
                    str(speech.get("genre") or ""),
                    # Use ONLY the speech's opening 120 words + metadata? NO — pool is per-speech
                    # strictly before target! Even safer: query using ONLY pre-speech event metadata
                    # (location + title + genre + most recent 3 posts) so ZERO target text leaks into pool construction!
                ]
                + [it["text"][:160] for it in items[:3]]
            )
            eligible_idx = {
                i for i in range(lo_older, hi_soc) if str(self.social_records[i]["post_id"]) not in seen_ids
            }
            if eligible_idx and query_str.strip():
                bm_scores = self.social_bm25.score_subset(query_str, eligible_idx)
                ranked = sorted(bm_scores.items(), key=lambda kv: (-kv[1], -kv[0]))
                added_older = 0
                for idx, _sc in ranked[: n_older_bm25_social * 3]:
                    cand = self._make_social_item(self.social_records[idx], speech_ord)
                    if _try_add(cand):
                        added_older += 1
                        if added_older >= n_older_bm25_social:
                            break

        # 3. Prior speech excerpts (strictly prior day, same-state first then most recent rallies/speeches)
        hi_sp = bisect.bisect_left(self.speech_ordinals, day_ord)
        if hi_sp > 0 and n_prior_speeches > 0:
            added_sp = 0
            # First up to 3 same-state prior speeches (most recent first)
            if speech_state and len(speech_state) >= 2:
                for idx in range(hi_sp - 1, max(-1, hi_sp - 800), -1):
                    rec = self.speech_records[idx]
                    if str(rec.get("doc_id")) == speech_doc_id:
                        continue
                    if self.speech_states[idx] == speech_state:
                        cand = self._make_speech_excerpt_item(rec, speech_ord)
                        if _try_add(cand):
                            added_sp += 1
                            if added_sp >= min(3, n_prior_speeches):
                                break
            # Fill remaining slots with most recent prior rallies/speeches (strictly prior day)
            for idx in range(hi_sp - 1, max(-1, hi_sp - 80), -1):
                if added_sp >= n_prior_speeches:
                    break
                rec = self.speech_records[idx]
                if str(rec.get("doc_id")) == speech_doc_id:
                    continue
                cand = self._make_speech_excerpt_item(rec, speech_ord)
                if _try_add(cand):
                    added_sp += 1

        # Sort pool ascending by timestamp so any index order is deterministic
        items.sort(key=lambda it: (it["timestamp"], it["item_id"]))
        return items


def audit_pools_strict(pools_by_speech: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Hard audit asserting ZERO temporal leakage across every speech and candidate item."""
    total_speeches = len(pools_by_speech)
    total_items = 0
    pool_sizes: List[int] = []
    source_counts: Dict[str, int] = {}
    min_age_days = 10**9
    violations = 0

    for sid, entry in pools_by_speech.items():
        s_date = str(entry["speech_date"])[:10]
        day_cutoff = str(entry.get("day_level_cutoff") or day_level_cutoff(entry))
        cands = entry["candidates"]
        pool_sizes.append(len(cands))
        for item in cands:
            total_items += 1
            assert_item_is_prior(item, s_date, day_cutoff, f"{sid} [audit]")
            src = str(item["source"])
            source_counts[src] = source_counts.get(src, 0) + 1
            min_age_days = min(min_age_days, int(item.get("age_days", 1)))

    pool_sizes_sorted = sorted(pool_sizes) if pool_sizes else [0]
    return {
        "leakage_violations": violations,
        "audit_passed": violations == 0,
        "total_speeches": total_speeches,
        "total_items": total_items,
        "min_age_days_observed": int(min_age_days) if total_items > 0 else None,
        "pool_size_min": pool_sizes_sorted[0],
        "pool_size_median": pool_sizes_sorted[len(pool_sizes_sorted) // 2],
        "pool_size_mean": round(sum(pool_sizes) / max(1, len(pool_sizes)), 2),
        "pool_size_max": pool_sizes_sorted[-1],
        "source_counts": source_counts,
    }


def build_all_candidate_pools(
    *,
    processed_dir: Path,
    v2_dir: Path,
    out_dir: Path,
    target_speeches: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    social_df = pd.read_parquet(processed_dir / "social_clean.parquet")

    # Load ALL spoken docs across train + val + prospective as the archive source (strictly filtered per speech_date!)
    all_spoken: List[Dict[str, Any]] = []
    for fname in ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl"):
        p = v2_dir / fname if (v2_dir / fname).exists() else (processed_dir / fname.replace("_v2", ""))
        if p.exists():
            all_spoken.extend(_read_jsonl(p))

    builder = CandidatePoolBuilder(social_df=social_df, speech_records=all_spoken)

    pools_by_speech: Dict[str, Dict[str, Any]] = {}
    for sp in target_speeches:
        doc_id = str(sp["doc_id"])
        if doc_id in pools_by_speech:
            continue
        cands = builder.build_pool_for_speech(sp)
        pools_by_speech[doc_id] = {
            "doc_id": doc_id,
            "speech_date": str(sp["speech_date"])[:10],
            "speech_timestamp_utc": str(sp.get("speech_timestamp_utc") or f"{sp['speech_date']}T00:00:00Z"),
            "day_level_cutoff": day_level_cutoff(sp),
            "genre": str(sp.get("genre") or "SPEECH"),
            "location": str(sp.get("location") or ""),
            "title": str(sp.get("title") or ""),
            "candidates": cands,
        }

    audit = audit_pools_strict(pools_by_speech)

    pools_file = out_dir / "all_pools.jsonl"
    with pools_file.open("w", encoding="utf-8", newline="\n") as f:
        for doc_id in sorted(pools_by_speech.keys()):
            f.write(json.dumps(pools_by_speech[doc_id], ensure_ascii=False) + "\n")

    (out_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    logger.info("Wrote %d speech candidate pools -> %s | audit=%s", len(pools_by_speech), pools_file, audit)
    return pools_by_speech, audit


def load_pools_map(pools_jsonl: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with pools_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            out[str(obj["doc_id"])] = obj
    return out
