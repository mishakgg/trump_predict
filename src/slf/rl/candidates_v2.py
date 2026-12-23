"""Arm A v2 Data Builder (CPU): Multi-Genre RL States & Enriched 5-Source Topical-Chunk Pools.

Key upgrades over v1 (`candidates.py` + `states.py`):
  1. **5 strictly-prior-day (`item_date < speech_date`) context sources** (~42-46 items/speech):
       - `truth_social` / `twitter` (recent <= 14d, up to 18) WITH causal `engagement_z`
       - `truth_social` / `twitter` (older topical BM25 7-90d, up to 6)
       - `prior_speech_excerpt` (TOPICAL MULTI-CHUNK, up to 10 — splits prior speeches into
         substantive ~160-token body chunks skipping boilerplate openings, combining same-state
         + BM25-topical chunks across ALL spoken genres!)
       - `dcpd_official` (NEW! Up to 6 GovInfo official written White House Executive Orders,
         Statements, Joint Statements, Memoranda, Messages, Proclamations strictly < speech_date)
       - `news_headline` (NEW! Up to 6 strictly-prior-day Wikipedia Current Events US/world
         daily headlines covering 2015-2026, filling the 2021-2024 non-DCPD gap!)
  2. **Multi-genre `rl_train_v2`**: expands training from 195 rallies-only to ~360 multi-genre
     speeches (`RALLY` + GovInfo DCPD `REMARKS` + `GAGGLE` + `PRESS_CONF`/`INTERVIEW`), closing
     the 96% val/prospective genre mismatch while staying 100% disjoint from `rl_val_historical`,
     `sft_val_v2`, and `eval_prospective_v2`.
  3. **Same eval speeches as v1**: reuses the v1 `rl_val_historical`, `rl_val_chrono` and
     `rl_prospective_locked` speeches (`F:\\slf_cache\\rl_pilot\\states\\`). Their states are re-cut
     with the SFT-aligned prompt, so scores are NOT comparable with results from older states.
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import pandas as pd

from slf.baselines.retrieval import PurePythonBM25
from slf.config import ProjectPaths
from slf.rl.candidates import (
    MAX_ITEM_CHARS,
    MAX_ITEM_TOKENS,
    _extract_state_token,
    _is_near_duplicate,
    _parse_iso_day,
    _read_jsonl,
    _shingles,
    _truncate_item_text,
    assert_item_is_prior,
    audit_pools_strict,
    day_level_cutoff,
)
from slf.rl.states import cut_speech_into_states, year_bucket_for_date

logger = logging.getLogger(__name__)


def _chunk_speech_substantive(
    rec: Mapping[str, Any],
    *,
    chunk_words: int = 115,
    max_chunks: int = 5,
) -> List[Dict[str, Any]]:
    """Split a prior spoken document into substantive ~160-token body chunks (skipping opening greetings)."""
    raw_body = str(rec.get("trump_text") or "").strip()
    words = raw_body.split()
    if len(words) < 60:
        return []
    s_date = str(rec["speech_date"])[:10]
    loc = str(rec.get("location") or "").strip()
    genre = str(rec.get("genre") or "SPEECH").upper()
    title = str(rec.get("title") or "").strip()
    prefix_meta = f"[{genre}" + (f", {loc}" if loc else "") + "] "

    # Skip first ~90 words of greeting boilerplate for long speeches so chunks carry real policy/topic content
    start_offset = 90 if len(words) > 420 else 0
    usable = words[start_offset:]
    if len(usable) <= chunk_words:
        positions = [0]
    else:
        n_pos = min(max_chunks, max(1, len(usable) // chunk_words))
        if n_pos == 1:
            positions = [0]
        else:
            step = max(chunk_words, (len(usable) - chunk_words) // max(1, n_pos - 1))
            positions = [min(len(usable) - chunk_words, i * step) for i in range(n_pos)]
            positions = sorted(set(positions))

    chunks: List[Dict[str, Any]] = []
    for c_idx, pos in enumerate(positions):
        snippet = " ".join(usable[pos : pos + chunk_words])
        txt, n_toks = _truncate_item_text(prefix_meta + snippet, max_chars=MAX_ITEM_CHARS)
        chunks.append(
            {
                "chunk_id": f"sp_{rec['doc_id']}__c{c_idx}",
                "doc_id": str(rec["doc_id"]),
                "speech_date": s_date,
                "genre": genre,
                "location": loc,
                "state_token": _extract_state_token(loc),
                "title": title[:120],
                "text": txt,
                "n_tokens": int(n_toks),
            }
        )
    return chunks


class CandidatePoolBuilderV2:
    """Strictly-prior-day 5-source timestamped archive index for Arm A v2 candidate pools."""

    def __init__(
        self,
        *,
        social_df: pd.DataFrame,
        speech_records: Sequence[Mapping[str, Any]],
        dcpd_written_df: Optional[pd.DataFrame] = None,
        news_df: Optional[pd.DataFrame] = None,
    ) -> None:
        # 1. Enriched Social archive
        sdf = social_df.dropna(subset=["created_at_utc", "text"]).copy()
        sdf = sdf.sort_values(["created_at_utc", "post_id"]).reset_index(drop=True)
        self.social_records: List[Dict[str, Any]] = sdf.to_dict(orient="records")
        self.social_dates: List[str] = [str(r["created_at_utc"])[:10] for r in self.social_records]
        self.social_ordinals: List[int] = [_parse_iso_day(d).toordinal() for d in self.social_dates]
        self.social_bm25 = PurePythonBM25().build([str(r["text"]) for r in self.social_records])

        # 2. Topical Multi-Chunk Prior Speech archive
        spoken = [
            dict(r)
            for r in speech_records
            if not str(r.get("genre", "")).upper().endswith("_DAILY")
            and str(r.get("trump_text", "")).strip()
            and str(r.get("speech_date", "")).strip()
        ]
        spoken.sort(key=lambda r: (str(r["speech_date"])[:10], str(r.get("doc_id", ""))))
        chunks: List[Dict[str, Any]] = []
        for rec in spoken:
            chunks.extend(_chunk_speech_substantive(rec))
        chunks.sort(key=lambda c: (c["speech_date"], c["chunk_id"]))
        self.speech_chunks: List[Dict[str, Any]] = chunks
        self.chunk_ordinals: List[int] = [_parse_iso_day(c["speech_date"]).toordinal() for c in chunks]
        self.chunk_bm25 = PurePythonBM25().build([c["text"] for c in chunks]) if chunks else None

        # 3. Official White House Written DCPD archive (Executive Orders, Statements, Memoranda...)
        self.dcpd_records: List[Dict[str, Any]] = []
        self.dcpd_ordinals: List[int] = []
        self.dcpd_bm25: Optional[PurePythonBM25] = None
        if dcpd_written_df is not None and not dcpd_written_df.empty:
            ddf = dcpd_written_df.dropna(subset=["date_iso", "text"]).copy()
            ddf = ddf.sort_values(["date_iso", "doc_id"]).reset_index(drop=True)
            self.dcpd_records = ddf.to_dict(orient="records")
            self.dcpd_ordinals = [_parse_iso_day(str(r["date_iso"])).toordinal() for r in self.dcpd_records]
            self.dcpd_bm25 = PurePythonBM25().build([str(r["text"]) for r in self.dcpd_records])

        # 4. Strictly-dated Daily News Headlines (Wikipedia Current Events Portal 2015-2026)
        self.news_records: List[Dict[str, Any]] = []
        self.news_ordinals: List[int] = []
        self.news_bm25: Optional[PurePythonBM25] = None
        if news_df is not None and not news_df.empty:
            ndf = news_df.dropna(subset=["date_iso", "text"]).copy()
            ndf = ndf.sort_values(["date_iso", "headline_id"]).reset_index(drop=True)
            self.news_records = ndf.to_dict(orient="records")
            self.news_ordinals = [_parse_iso_day(str(r["date_iso"])).toordinal() for r in self.news_records]
            self.news_bm25 = PurePythonBM25().build([str(r["text"]) for r in self.news_records])

        logger.info(
            "CandidatePoolBuilderV2 indexed: %d social | %d speech chunks | %d DCPD written | %d news headlines",
            len(self.social_records),
            len(self.speech_chunks),
            len(self.dcpd_records),
            len(self.news_records),
        )

    def _make_social_item(self, rec: Mapping[str, Any], speech_ord: int) -> Dict[str, Any]:
        plat = str(rec.get("platform") or "SOCIAL").lower()
        src = "truth_social" if "truth" in plat else ("twitter" if "twit" in plat else plat)
        ts = str(rec["created_at_utc"])
        age_days = max(1, speech_ord - _parse_iso_day(ts[:10]).toordinal())
        txt, n_toks = _truncate_item_text(str(rec["text"]))
        return {
            "item_id": str(rec["post_id"]),
            "source": src,
            "timestamp": ts,
            "text": txt,
            "n_tokens": int(n_toks),
            "age_days": int(age_days),
            "engagement_z": round(float(rec.get("engagement_z", 0.0) or 0.0), 4),
            "location": "",
        }

    def _make_chunk_item(self, ch: Mapping[str, Any], speech_ord: int) -> Dict[str, Any]:
        s_date = str(ch["speech_date"])[:10]
        age_days = max(1, speech_ord - _parse_iso_day(s_date).toordinal())
        return {
            "item_id": str(ch["chunk_id"]),
            "source": "prior_speech_excerpt",
            "timestamp": f"{s_date}T00:00:00Z",
            "text": str(ch["text"]),
            "n_tokens": int(ch["n_tokens"]),
            "age_days": int(age_days),
            "engagement_z": 0.0,
            "location": str(ch.get("location") or ""),
            "title": str(ch.get("title") or ""),
        }

    def _make_dcpd_item(self, rec: Mapping[str, Any], speech_ord: int) -> Dict[str, Any]:
        d_iso = str(rec["date_iso"])[:10]
        age_days = max(1, speech_ord - _parse_iso_day(d_iso).toordinal())
        dtype = str(rec.get("doc_type") or "official").upper()
        txt, n_toks = _truncate_item_text(f"[WH {dtype}] {rec['text']}")
        return {
            "item_id": str(rec["doc_id"]),
            "source": "dcpd_official",
            "timestamp": f"{d_iso}T00:00:00Z",
            "text": txt,
            "n_tokens": int(n_toks),
            "age_days": int(age_days),
            "engagement_z": 0.0,
            "location": str(rec.get("locations") or ""),
            "title": str(rec.get("title") or "")[:120],
        }

    def _make_news_item(self, rec: Mapping[str, Any], speech_ord: int) -> Dict[str, Any]:
        d_iso = str(rec["date_iso"])[:10]
        age_days = max(1, speech_ord - _parse_iso_day(d_iso).toordinal())
        txt, n_toks = _truncate_item_text(f"[NEWS {d_iso}] {rec['text']}")
        return {
            "item_id": str(rec["headline_id"]),
            "source": "news_headline",
            "timestamp": f"{d_iso}T00:00:00Z",
            "text": txt,
            "n_tokens": int(n_toks),
            "age_days": int(age_days),
            "engagement_z": 0.0,
            "location": "",
        }

    def build_pool_for_speech(
        self,
        speech: Mapping[str, Any],
        *,
        n_recent_social: int = 18,
        n_older_bm25_social: int = 6,
        n_prior_speech_chunks: int = 10,
        n_dcpd_official: int = 6,
        n_news_headlines: int = 6,
    ) -> List[Dict[str, Any]]:
        """Build deduplicated strictly-prior-day 5-source pool (~40-46 items) for one speech."""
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

        # 1. Recent strictly-prior-day social posts (up to n_recent_social)
        hi_soc = bisect.bisect_left(self.social_ordinals, speech_ord)
        lo_recent = bisect.bisect_left(self.social_ordinals, speech_ord - 14)
        recent_added = 0
        for idx in range(hi_soc - 1, max(lo_recent - 1, hi_soc - 120), -1):
            if idx < 0:
                break
            if _try_add(self._make_social_item(self.social_records[idx], speech_ord)):
                recent_added += 1
                if recent_added >= n_recent_social:
                    break

        # Build strictly pre-speech metadata query (ZERO target text!)
        pre_query = " ".join(
            [
                str(speech.get("location") or ""),
                str(speech.get("title") or ""),
                str(speech.get("genre") or ""),
            ]
            + [it["text"][:160] for it in items[:4]]
        ).strip()

        # 2. Older topical BM25 social posts (within 90d, strictly < speech_date)
        lo_older = bisect.bisect_left(self.social_ordinals, speech_ord - 90)
        if hi_soc > lo_older and n_older_bm25_social > 0 and pre_query:
            elig = {i for i in range(lo_older, hi_soc) if str(self.social_records[i]["post_id"]) not in seen_ids}
            if elig:
                bm = self.social_bm25.score_subset(pre_query, elig)
                ranked = sorted(bm.items(), key=lambda kv: (-kv[1], -kv[0]))
                added = 0
                for idx, _ in ranked[: n_older_bm25_social * 3]:
                    if _try_add(self._make_social_item(self.social_records[idx], speech_ord)):
                        added += 1
                        if added >= n_older_bm25_social:
                            break

        # 3. Topical Multi-Chunk Prior Speech Excerpts (same-state + recent + BM25 topical!)
        hi_ch = bisect.bisect_left(self.chunk_ordinals, day_ord)
        if hi_ch > 0 and n_prior_speech_chunks > 0:
            added_ch = 0
            per_doc_cap: Dict[str, int] = {}

            def _try_add_chunk(c_idx: int) -> bool:
                nonlocal added_ch
                ch = self.speech_chunks[c_idx]
                if ch["doc_id"] == speech_doc_id:
                    return False
                if per_doc_cap.get(ch["doc_id"], 0) >= 2:
                    return False
                if _try_add(self._make_chunk_item(ch, speech_ord)):
                    per_doc_cap[ch["doc_id"]] = per_doc_cap.get(ch["doc_id"], 0) + 1
                    added_ch += 1
                    return True
                return False

            # 3a. Up to 3 same-state prior speech chunks
            if speech_state and len(speech_state) >= 2:
                lo_st = bisect.bisect_left(self.chunk_ordinals, speech_ord - 540)
                for idx in range(hi_ch - 1, lo_st - 1, -1):
                    if self.speech_chunks[idx]["state_token"] == speech_state:
                        if _try_add_chunk(idx) and added_ch >= 3:
                            break
            # 3b. Up to 2 most recent prior speech chunks (strictly prior day)
            rec_target = min(n_prior_speech_chunks, added_ch + 2)
            for idx in range(hi_ch - 1, max(-1, hi_ch - 80), -1):
                if added_ch >= rec_target:
                    break
                _try_add_chunk(idx)
            # 3c. Remaining slots via BM25 topical chunk retrieval over past 150 days!
            if added_ch < n_prior_speech_chunks and self.chunk_bm25 is not None and pre_query:
                lo_top = bisect.bisect_left(self.chunk_ordinals, speech_ord - 150)
                elig_ch = {
                    i for i in range(lo_top, hi_ch)
                    if self.speech_chunks[i]["doc_id"] != speech_doc_id
                    and self.speech_chunks[i]["chunk_id"] not in seen_ids
                }
                if elig_ch:
                    bm_ch = self.chunk_bm25.score_subset(pre_query, elig_ch)
                    for idx, _ in sorted(bm_ch.items(), key=lambda kv: (-kv[1], -kv[0]))[:40]:
                        if added_ch >= n_prior_speech_chunks:
                            break
                        _try_add_chunk(idx)

        # 4. Official White House Written DCPD Context (strictly prior day, <= 45d)
        if self.dcpd_records and n_dcpd_official > 0:
            hi_dc = bisect.bisect_left(self.dcpd_ordinals, day_ord)
            lo_dc_rec = bisect.bisect_left(self.dcpd_ordinals, speech_ord - 10)
            added_dc = 0
            # 4a. Up to 3 freshest official White House docs
            for idx in range(hi_dc - 1, lo_dc_rec - 1, -1):
                if added_dc >= min(3, n_dcpd_official):
                    break
                if _try_add(self._make_dcpd_item(self.dcpd_records[idx], speech_ord)):
                    added_dc += 1
            # 4b. Remaining up to n_dcpd_official via BM25 over past 45d
            if added_dc < n_dcpd_official and self.dcpd_bm25 is not None and pre_query:
                lo_dc_top = bisect.bisect_left(self.dcpd_ordinals, speech_ord - 45)
                elig_dc = {
                    i for i in range(lo_dc_top, hi_dc)
                    if str(self.dcpd_records[i]["doc_id"]) not in seen_ids
                }
                if elig_dc:
                    bm_dc = self.dcpd_bm25.score_subset(pre_query, elig_dc)
                    for idx, _ in sorted(bm_dc.items(), key=lambda kv: (-kv[1], -kv[0]))[:20]:
                        if added_dc >= n_dcpd_official:
                            break
                        if _try_add(self._make_dcpd_item(self.dcpd_records[idx], speech_ord)):
                            added_dc += 1

        # 5. Daily News Headlines (strictly prior day, 2015-2026)
        if self.news_records and n_news_headlines > 0:
            hi_nw = bisect.bisect_left(self.news_ordinals, day_ord)
            lo_nw_rec = bisect.bisect_left(self.news_ordinals, speech_ord - 4)
            added_nw = 0
            # 5a. Up to 4 most recent US-priority headlines (1-4 days prior)
            recent_nw_idxs = list(range(hi_nw - 1, lo_nw_rec - 1, -1))
            recent_nw_idxs.sort(
                key=lambda i: (0 if self.news_records[i].get("is_us_priority") else 1, -i)
            )
            for idx in recent_nw_idxs:
                if added_nw >= min(4, n_news_headlines):
                    break
                if _try_add(self._make_news_item(self.news_records[idx], speech_ord)):
                    added_nw += 1
            # 5b. Remaining up to n_news_headlines via BM25 over past 14 days
            if added_nw < n_news_headlines and self.news_bm25 is not None and pre_query:
                lo_nw_top = bisect.bisect_left(self.news_ordinals, speech_ord - 14)
                elig_nw = {
                    i for i in range(lo_nw_top, hi_nw)
                    if str(self.news_records[i]["headline_id"]) not in seen_ids
                }
                if elig_nw:
                    bm_nw = self.news_bm25.score_subset(pre_query, elig_nw)
                    for idx, _ in sorted(bm_nw.items(), key=lambda kv: (-kv[1], -kv[0]))[:20]:
                        if added_nw >= n_news_headlines:
                            break
                        if _try_add(self._make_news_item(self.news_records[idx], speech_ord)):
                            added_nw += 1

        items.sort(key=lambda it: (it["timestamp"], it["item_id"]))
        return items


def build_rl_v2_dataset(
    *,
    processed_dir: Path,
    v2_corpus_dir: Path,
    v1_rl_dir: Path,
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build RL v2 multi-genre train states + enriched 5-source pools preserving exact v1 eval splits."""
    out_dir.mkdir(parents=True, exist_ok=True)
    states_dir = out_dir / "states"
    pools_dir = out_dir / "pools"
    states_dir.mkdir(parents=True, exist_ok=True)
    pools_dir.mkdir(parents=True, exist_ok=True)

    train_all = _read_jsonl(v2_corpus_dir / "sft_train_v2.jsonl")
    val_all = _read_jsonl(v2_corpus_dir / "sft_val_v2.jsonl")
    prosp_all = _read_jsonl(v2_corpus_dir / "eval_prospective_v2.jsonl")
    all_by_id: Dict[str, Dict[str, Any]] = {}
    for rec in train_all + val_all + prosp_all:
        if not str(rec.get("genre", "")).upper().endswith("_DAILY"):
            all_by_id[str(rec["doc_id"])] = rec

    # Keep the v1 eval & prospective SPEECHES, but re-cut their states with the current prompt format
    preserved_eval_doc_ids: Set[str] = set()
    preserved_ids: Dict[str, List[str]] = {}
    for sp in ("rl_val_historical", "rl_val_chrono", "rl_prospective_locked"):
        v1_pq = v1_rl_dir / "states" / f"{sp}.parquet"
        df = pd.read_parquet(v1_pq)
        preserved_ids[sp] = df["doc_id"].astype(str).unique().tolist()
        preserved_eval_doc_ids.update(preserved_ids[sp])
    lost = preserved_eval_doc_ids - set(all_by_id)
    if lost:
        raise ValueError(f"{len(lost)} v1 eval speeches are missing from the corpus, e.g. {sorted(lost)[:3]}")

    # Build expanded multi-genre rl_train strictly disjoint from all eval/prospective doc_ids!
    rng = random.Random(seed)
    train_spoken = [
        r for r in train_all
        if not str(r.get("genre", "")).upper().endswith("_DAILY")
        and str(r["doc_id"]) not in preserved_eval_doc_ids
        and len(str(r.get("trump_text", "")).split()) >= 750
    ]
    by_genre: Dict[str, List[Dict[str, Any]]] = {}
    for r in train_spoken:
        by_genre.setdefault(str(r.get("genre", "OTHER")).upper(), []).append(r)

    def _sample(lst: List[Dict[str, Any]], cap: int) -> List[Dict[str, Any]]:
        if len(lst) <= cap:
            return list(lst)
        return rng.sample(lst, cap)

    train_speeches: List[Dict[str, Any]] = []
    train_speeches.extend(_sample([r for r in by_genre.get("RALLY", []) if len(r["trump_text"].split()) >= 1100], 195))
    train_speeches.extend(_sample([r for r in by_genre.get("REMARKS", []) if len(r["trump_text"].split()) >= 900], 125))
    train_speeches.extend(_sample(by_genre.get("GAGGLE", []), 35))
    train_speeches.extend(_sample(by_genre.get("PRESS_CONF", []) + by_genre.get("INTERVIEW", []) + by_genre.get("SPEECH", []), 35))
    # Shuffle deterministically so evenly-spaced subsets (e.g., train singleton warm-start) are genre-balanced!
    rng.shuffle(train_speeches)

    train_ids = {str(r["doc_id"]) for r in train_speeches}
    assert train_ids.isdisjoint(preserved_eval_doc_ids), "rl_train_v2 leaked into eval/prospective!"

    target_speeches = list(train_speeches) + [all_by_id[did] for did in sorted(preserved_eval_doc_ids) if did in all_by_id]

    # Load enriched context tables
    social_p = v2_corpus_dir / "social_enriched.parquet"
    social_df = pd.read_parquet(social_p if social_p.exists() else (processed_dir / "social_clean.parquet"))
    dcpd_p = v2_corpus_dir / "dcpd_official_written.parquet"
    dcpd_df = pd.read_parquet(dcpd_p) if dcpd_p.exists() else None
    news_p = v2_corpus_dir / "daily_news_headlines.parquet"
    news_df = pd.read_parquet(news_p) if news_p.exists() else None

    builder = CandidatePoolBuilderV2(
        social_df=social_df,
        speech_records=list(all_by_id.values()),
        dcpd_written_df=dcpd_df,
        news_df=news_df,
    )

    pools_by_speech: Dict[str, Dict[str, Any]] = {}
    for sp in target_speeches:
        did = str(sp["doc_id"])
        if did in pools_by_speech:
            continue
        cands = builder.build_pool_for_speech(sp)
        pools_by_speech[did] = {
            "doc_id": did,
            "speech_date": str(sp["speech_date"])[:10],
            "speech_timestamp_utc": str(sp.get("speech_timestamp_utc") or f"{sp['speech_date']}T00:00:00Z"),
            "day_level_cutoff": day_level_cutoff(sp),
            "genre": str(sp.get("genre") or "SPEECH"),
            "location": str(sp.get("location") or ""),
            "title": str(sp.get("title") or ""),
            "candidates": cands,
        }

    pool_audit = audit_pools_strict(pools_by_speech)
    pools_file = pools_dir / "all_pools.jsonl"
    with pools_file.open("w", encoding="utf-8", newline="\n") as f:
        for did in sorted(pools_by_speech.keys()):
            f.write(json.dumps(pools_by_speech[did], ensure_ascii=False) + "\n")
    (pools_dir / "leakage_audit.json").write_text(json.dumps(pool_audit, indent=2), encoding="utf-8")

    # Materialize states parquets (new multi-genre rl_train + preserved exact eval/prospective!)
    split_stats: Dict[str, Any] = {}

    train_rows: List[Dict[str, Any]] = []
    train_used_docs: Set[str] = set()
    for sp in train_speeches:
        did = str(sp["doc_id"])
        pe = pools_by_speech.get(did)
        if not pe or len(pe["candidates"]) < 8:
            continue
        st_list = cut_speech_into_states(sp, split_name="rl_train")
        if st_list:
            train_used_docs.add(did)
            for st in st_list:
                st["pool_size"] = len(pe["candidates"])
                train_rows.append(st)
    train_df = pd.DataFrame(train_rows)
    train_pq = states_dir / "rl_train.parquet"
    train_df.to_parquet(train_pq, index=False, compression="zstd", compression_level=9)
    split_stats["rl_train"] = {
        "n_speeches": len(train_used_docs),
        "n_states": len(train_df),
        "by_genre": train_df["genre"].value_counts().to_dict() if not train_df.empty else {},
        "by_year_bucket": train_df["year_bucket"].value_counts().to_dict() if not train_df.empty else {},
        "file_mb": round(train_pq.stat().st_size / 1e6, 2),
    }

    for sp_name, doc_ids in preserved_ids.items():
        df2 = pd.DataFrame(
            [st for did in doc_ids for st in cut_speech_into_states(all_by_id[did], split_name=sp_name)]
        )
        df2["pool_size"] = [len(pools_by_speech[str(d)]["candidates"]) for d in df2["doc_id"]]
        out_pq = states_dir / f"{sp_name}.parquet"
        df2.to_parquet(out_pq, index=False, compression="zstd", compression_level=9)
        split_stats[sp_name] = {
            "n_speeches": int(df2["doc_id"].nunique()),
            "n_states": int(len(df2)),
            "by_genre": df2["genre"].value_counts().to_dict() if not df2.empty else {},
            "by_year_bucket": df2["year_bucket"].value_counts().to_dict() if not df2.empty else {},
            "file_mb": round(out_pq.stat().st_size / 1e6, 2),
        }

    manifest = {
        "version": "rl_v2",
        "seed": seed,
        "pool_audit": pool_audit,
        "splits": split_stats,
    }
    (out_dir / "rl_v2_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Built RL v2 dataset -> %s | audit=%s", out_dir, pool_audit)
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    paths = ProjectPaths()
    p = argparse.ArgumentParser(description="Build RL v2 multi-genre states and 5-source enriched pools.")
    p.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    p.add_argument("--v2-corpus-dir", type=Path, default=Path(r"F:\slf_cache\v2_corpus"))
    p.add_argument("--v1-rl-dir", type=Path, default=Path(r"F:\slf_cache\rl_pilot"))
    p.add_argument("--out-dir", type=Path, default=Path(r"F:\slf_cache\rl_v2"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    manifest = build_rl_v2_dataset(
        processed_dir=args.processed_dir,
        v2_corpus_dir=args.v2_corpus_dir,
        v1_rl_dir=args.v1_rl_dir,
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
