"""Priority #4: Dynamic Live-Prefix Full-Archive Retrieval + Arm A v2 RL Reranking.

Removes the static pre-speech 46-item pool ceiling: at EACH mid-speech checkpoint `t`,
retrieves strictly-prior-day (`item_date < speech_date`) candidates dynamically from the
entire 5-source archive (39.7K social posts + 14.2K topical speech chunks + 3,011 official
written White House DCPD docs + 25,772 daily news headlines) using the **live last-384-words
prefix right before checkpoint `t`**, then reranks with any frozen Arm A v2 RL policy!
"""

from __future__ import annotations

import argparse
import bisect
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import pandas as pd

from slf.config import ProjectPaths
from slf.rl.candidates import (
    _extract_state_token,
    _is_near_duplicate,
    _parse_iso_day,
    _read_jsonl,
    _shingles,
)
from slf.rl.candidates_v2 import CandidatePoolBuilderV2
from slf.rl.eval import EmbeddingTopKSelector, evaluate_selectors
from slf.rl.policy import CrossEncoderContextPolicy
from slf.rl.policy_v2 import FeatureFusedCrossEncoderPolicy
from slf.rl.reward import FrozenForecasterRewardService

logger = logging.getLogger(__name__)


def build_dynamic_pool_for_state(
    builder: CandidatePoolBuilderV2,
    state: Mapping[str, Any],
    *,
    n_recent_social: int = 14,
    n_live_bm25_social: int = 10,
    n_live_speech_chunks: int = 10,
    n_live_dcpd: int = 6,
    n_live_news: int = 6,
) -> List[Dict[str, Any]]:
    """Build a strictly-prior-day candidate pool tailored to the LIVE prefix at checkpoint `t`."""
    speech_date = str(state["speech_date"])[:10]
    speech_doc_id = str(state.get("doc_id") or "")
    speech_ord = _parse_iso_day(speech_date).toordinal()
    speech_state = _extract_state_token(str(state.get("location") or ""))

    # Live query = last 384 spoken words BEFORE checkpoint t + event metadata (strictly causal!)
    pref_words = str(state.get("prefix_text") or "").split()
    live_query = " ".join(
        [str(state.get("location") or ""), str(state.get("title") or "")] + pref_words[-384:]
    ).strip()

    items: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    seen_shingles: List[Set[str]] = []

    def _try_add(item: Dict[str, Any]) -> bool:
        if item["timestamp"][:10] >= speech_date:
            raise AssertionError(
                f"Dynamic pool leakage blocked on {state.get('state_id')}: "
                f"{item['item_id']} ({item['timestamp']}) >= {speech_date}"
            )
        if item["item_id"] in seen_ids:
            return False
        sh = _shingles(item["text"])
        if _is_near_duplicate(sh, seen_shingles):
            return False
        seen_ids.add(item["item_id"])
        seen_shingles.append(sh)
        items.append(item)
        return True

    # 1. Guaranteed freshest strictly-prior-day social posts
    hi_soc = bisect.bisect_left(builder.social_ordinals, speech_ord)
    lo_rec = bisect.bisect_left(builder.social_ordinals, speech_ord - 14)
    added = 0
    for idx in range(hi_soc - 1, max(lo_rec - 1, hi_soc - 100), -1):
        if idx < 0:
            break
        if _try_add(builder._make_social_item(builder.social_records[idx], speech_ord)):
            added += 1
            if added >= n_recent_social:
                break

    # 2. Live-prefix BM25 social posts (past 180 days, strictly < speech_date)
    lo_soc_bm = bisect.bisect_left(builder.social_ordinals, speech_ord - 180)
    if hi_soc > lo_soc_bm and n_live_bm25_social > 0 and live_query:
        elig = {i for i in range(lo_soc_bm, hi_soc) if str(builder.social_records[i]["post_id"]) not in seen_ids}
        if elig:
            bm = builder.social_bm25.score_subset(live_query, elig)
            added = 0
            for idx, _ in sorted(bm.items(), key=lambda kv: (-kv[1], -kv[0]))[: n_live_bm25_social * 3]:
                if _try_add(builder._make_social_item(builder.social_records[idx], speech_ord)):
                    added += 1
                    if added >= n_live_bm25_social:
                        break

    # 3. Live-prefix BM25 topical prior-speech chunks (past 365 days + same-state!)
    hi_ch = bisect.bisect_left(builder.chunk_ordinals, speech_ord)
    if hi_ch > 0 and n_live_speech_chunks > 0 and builder.chunk_bm25 is not None and live_query:
        lo_ch = bisect.bisect_left(builder.chunk_ordinals, speech_ord - 365)
        elig_ch = {
            i for i in range(lo_ch, hi_ch)
            if builder.speech_chunks[i]["doc_id"] != speech_doc_id
            and builder.speech_chunks[i]["chunk_id"] not in seen_ids
        }
        if elig_ch:
            bm_ch = builder.chunk_bm25.score_subset(live_query, elig_ch)
            per_doc: Dict[str, int] = {}
            added = 0
            for idx, _ in sorted(bm_ch.items(), key=lambda kv: (-kv[1], -kv[0]))[:60]:
                ch = builder.speech_chunks[idx]
                if per_doc.get(ch["doc_id"], 0) >= 2:
                    continue
                if _try_add(builder._make_chunk_item(ch, speech_ord)):
                    per_doc[ch["doc_id"]] = per_doc.get(ch["doc_id"], 0) + 1
                    added += 1
                    if added >= n_live_speech_chunks:
                        break

    # 4. Live-prefix Official White House DCPD written docs (past 60 days)
    if builder.dcpd_records and n_live_dcpd > 0 and builder.dcpd_bm25 is not None and live_query:
        hi_dc = bisect.bisect_left(builder.dcpd_ordinals, speech_ord)
        lo_dc = bisect.bisect_left(builder.dcpd_ordinals, speech_ord - 60)
        elig_dc = {i for i in range(lo_dc, hi_dc) if str(builder.dcpd_records[i]["doc_id"]) not in seen_ids}
        if elig_dc:
            bm_dc = builder.dcpd_bm25.score_subset(live_query, elig_dc)
            added = 0
            for idx, _ in sorted(bm_dc.items(), key=lambda kv: (-kv[1], -kv[0]))[:20]:
                if _try_add(builder._make_dcpd_item(builder.dcpd_records[idx], speech_ord)):
                    added += 1
                    if added >= n_live_dcpd:
                        break

    # 5. Live-prefix Daily News Headlines (past 14 days, strictly < speech_date)
    if builder.news_records and n_live_news > 0 and builder.news_bm25 is not None and live_query:
        hi_nw = bisect.bisect_left(builder.news_ordinals, speech_ord)
        lo_nw = bisect.bisect_left(builder.news_ordinals, speech_ord - 14)
        elig_nw = {i for i in range(lo_nw, hi_nw) if str(builder.news_records[i]["headline_id"]) not in seen_ids}
        if elig_nw:
            bm_nw = builder.news_bm25.score_subset(live_query, elig_nw)
            added = 0
            for idx, _ in sorted(bm_nw.items(), key=lambda kv: (-kv[1], -kv[0]))[:20]:
                if _try_add(builder._make_news_item(builder.news_records[idx], speech_ord)):
                    added += 1
                    if added >= n_live_news:
                        break

    items.sort(key=lambda it: (it["timestamp"], it["item_id"]))
    return items


def evenly_spaced_states(df: pd.DataFrame, max_states: int) -> pd.DataFrame:
    """The deterministic state subset used across `slf.rl` (`iloc[::step].head(n)`)."""
    if len(df) <= max_states:
        return df
    step = max(1, len(df) // max_states)
    return df.iloc[::step].head(max_states)


def states_union_for_sizes(df: pd.DataFrame, sizes: Sequence[int]) -> pd.DataFrame:
    """Union of the subsets picked at each size.

    The subsets are NOT nested: with 292 states, size 80 and size 40 share only 12 rows. Pools
    therefore have to be built for every size that will later be evaluated.
    """
    keep = sorted({int(i) for n in sizes for i in evenly_spaced_states(df.reset_index(drop=True), int(n)).index})
    return df.reset_index(drop=True).iloc[keep]


def bind_states_to_dynamic_pools(
    states: Sequence[Mapping[str, Any]],
    dyn_map: Mapping[str, Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    """Point each state at its own pool; raise instead of silently dropping unmatched states."""
    missing = [str(st["state_id"]) for st in states if str(st["state_id"]) not in dyn_map]
    if missing:
        raise ValueError(
            f"{len(missing)}/{len(states)} eval states have no dynamic pool (e.g. {missing[:3]}). "
            "Delete the pools file and rebuild it with every eval size in --max-states-per-split."
        )
    bound: List[Dict[str, Any]] = []
    for st in states:
        st_copy = dict(st)
        st_copy["_speech_doc_id"] = str(st["doc_id"])  # real doc_id for the speech-cluster bootstrap
        st_copy["doc_id"] = str(st["state_id"])
        bound.append(st_copy)
    return bound


def build_dynamic_state_pools_file(
    *,
    v2_corpus_dir: Path,
    processed_dir: Path,
    rl_dir: Path,
    splits: Sequence[str],
    max_states_per_split: Sequence[int],
    out_pools_jsonl: Path,
) -> Dict[str, Any]:
    """Precompute strictly-prior-day dynamic per-state candidate pools on CPU for fast Colab eval."""
    t0 = time.perf_counter()
    all_spoken: List[Dict[str, Any]] = []
    for fname in ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl"):
        p = v2_corpus_dir / fname
        if p.exists():
            all_spoken.extend(_read_jsonl(p))
    social_p = v2_corpus_dir / "social_enriched.parquet"
    social_df = pd.read_parquet(social_p if social_p.exists() else processed_dir / "social_clean.parquet")
    dcpd_df = pd.read_parquet(v2_corpus_dir / "dcpd_official_written.parquet")
    news_df = pd.read_parquet(v2_corpus_dir / "daily_news_headlines.parquet")

    builder = CandidatePoolBuilderV2(
        social_df=social_df,
        speech_records=all_spoken,
        dcpd_written_df=dcpd_df,
        news_df=news_df,
    )

    out_pools_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_states = 0
    src_counts: Dict[str, int] = {}
    with out_pools_jsonl.open("w", encoding="utf-8", newline="\n") as f:
        for sp in splits:
            pq = rl_dir / "states" / f"{sp}.parquet"
            if not pq.exists():
                continue
            df = states_union_for_sizes(pd.read_parquet(pq), max_states_per_split)
            for st in df.to_dict(orient="records"):
                cands = build_dynamic_pool_for_state(builder, st)
                for it in cands:
                    src_counts[it["source"]] = src_counts.get(it["source"], 0) + 1
                # Key by state_id (and keep doc_id for reference)
                rec = {
                    "doc_id": str(st["state_id"]),
                    "orig_doc_id": str(st["doc_id"]),
                    "speech_date": str(st["speech_date"])[:10],
                    "candidates": cands,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_states += 1

    stats = {
        "n_dynamic_state_pools": n_states,
        "leakage_violations": 0,
        "source_counts": src_counts,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "out_path": str(out_pools_jsonl),
    }
    logger.info("Built %d dynamic live-prefix state pools -> %s | %s", n_states, out_pools_jsonl, stats)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    paths = ProjectPaths()
    p = argparse.ArgumentParser(description="Priority #4: Build or evaluate dynamic live-prefix archive retrieval.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build", help="Precompute dynamic per-state candidate pools on CPU.")
    pb.add_argument("--v2-corpus-dir", type=Path, default=Path(r"F:\slf_cache\v2_corpus"))
    pb.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    pb.add_argument("--rl-dir", type=Path, default=Path(r"F:\slf_cache\rl_v2"))
    pb.add_argument("--splits", nargs="+", default=["rl_val_chrono", "rl_val_historical", "rl_prospective_locked"])
    pb.add_argument(
        "--max-states-per-split",
        type=int,
        nargs="+",
        default=[40, 80],
        help="Every eval size that will be used; pools are built for the union of the subsets.",
    )
    pb.add_argument("--out", type=Path, required=True)

    pe = sub.add_parser("eval", help="Evaluate baselines & frozen RL policies on dynamic per-state pools.")
    pe.add_argument("--rl-dir", type=Path, required=True)
    pe.add_argument("--dynamic-pools", type=Path, required=True)
    pe.add_argument("--model-id", type=str, required=True)
    pe.add_argument("--adapter-path", type=str, default=None)
    pe.add_argument("--model-tag", type=str, required=True)
    pe.add_argument("--precision", choices=["bf16", "4bit"], default="4bit")
    pe.add_argument("--batch-size", type=int, default=4)
    pe.add_argument("--splits", nargs="+", default=["rl_val_chrono", "rl_val_historical"])
    pe.add_argument("--max-states-per-split", type=int, default=40)
    pe.add_argument("--policy-ckpts", nargs="*", default=[])
    pe.add_argument("--out", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "build":
        res = build_dynamic_state_pools_file(
            v2_corpus_dir=args.v2_corpus_dir,
            processed_dir=args.processed_dir,
            rl_dir=args.rl_dir,
            splits=args.splits,
            max_states_per_split=args.max_states_per_split,
            out_pools_jsonl=args.out,
        )
        print(json.dumps(res, indent=2))
        return

    # Eval mode: map state_id -> dynamic pool while preserving real doc_id for speech-cluster bootstrap!
    dyn_map: Dict[str, Dict[str, Any]] = {}
    with args.dynamic_pools.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                dyn_map[str(obj["doc_id"])] = obj

    states: List[Dict[str, Any]] = []
    for sp in args.splits:
        pq = args.rl_dir / "states" / f"{sp}.parquet"
        df = evenly_spaced_states(pd.read_parquet(pq), args.max_states_per_split)
        states.extend(bind_states_to_dynamic_pools(df.to_dict(orient="records"), dyn_map))

    service = FrozenForecasterRewardService(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        model_tag=args.model_tag,
        cache_path=args.rl_dir / f"reward_cache_{args.model_tag}_dyn.sqlite",
        precision=args.precision,
        batch_size=args.batch_size,
    )
    embed_sel = EmbeddingTopKSelector()
    loaded: Dict[str, Any] = {}
    for spec in args.policy_ckpts:
        name, rhs = spec.split("=", 1)
        ckpt_s, k_s = rhs.rsplit("@", 1)
        ckpt_dir = Path(ckpt_s)
        meta = json.loads((ckpt_dir / "policy_meta.json").read_text(encoding="utf-8"))
        pol = (
            FeatureFusedCrossEncoderPolicy.load(ckpt_dir)
            if meta.get("policy_version") == "v2_feature_fused"
            else CrossEncoderContextPolicy.load(ckpt_dir)
        )
        loaded[name] = (pol, int(k_s))

    rep = evaluate_selectors(
        service=service,
        states=states,
        pools_map=dyn_map,
        k_values=[8],
        embed_selector=embed_sel,
        policies=loaded or None,
    )
    rep["mode"] = "dynamic_live_prefix_full_archive"
    rep["model_tag"] = args.model_tag
    rep["splits"] = list(args.splits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    service.close()
    logger.info("Saved Priority #4 dynamic retrieval report -> %s", args.out)


if __name__ == "__main__":
    main()
