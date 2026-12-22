"""Step 2 (CPU): Build RL checkpoint states across disjoint train, historical-val, chrono-val, and prospective splits.

Matches `rl_pilot_plan.md` §3.2, §3.3, and §4.6:
  - `rl_train`: ~200 rallies sampled from `sft_train_v2.jsonl` (RALLY genre, >= 1,200 words)
  - `rl_val_historical`: 30 held-out rallies strictly DISJOINT from `rl_train` (10 each in
    `2016-2019`, `2020-2022`, `2023-2025`) to test the §4.6 per-year generalization gate
  - `rl_val_chrono`: 50 chronological unseen speeches from `sft_val_v2.jsonl` (Nov 2025 - Feb 2026)
  - `rl_prospective_locked`: 50 speeches from `eval_prospective_v2.jsonl` (Mar - Oct 2026;
    NEVER used for pilot decisions, reserved strictly for final confirmation)

Checkpoints per speech (§3.3):
  - Skip first ~400 tokens (~300 words)
  - Cut every ~800 tokens (~600 words), up to 10 states per speech
  - Prefix: last ~2,048 tokens (~1,536 words) before checkpoint t
  - Target: next ~384 tokens (~288 words) after checkpoint t (measured in exact UTF-8 bytes)

Also calls `build_all_candidate_pools()` so pools and states stay 100% synchronized and audited!
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from slf.config import ProjectPaths
from slf.rl.candidates import build_all_candidate_pools

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def year_bucket_for_date(speech_date: str, split_name: str = "") -> str:
    yr = int(str(speech_date)[:4])
    if split_name == "rl_val_chrono" or (yr >= 2026 and split_name != "rl_prospective_locked"):
        return "2025-2026_val"
    if split_name == "rl_prospective_locked":
        return "2026_prospective"
    if 2015 <= yr <= 2019:
        return "2016-2019"
    if 2020 <= yr <= 2022:
        return "2020-2022"
    return "2023-2025"


def cut_speech_into_states(
    speech: Mapping[str, Any],
    *,
    split_name: str,
    skip_words: int = 300,       # ~400 tokens
    stride_words: int = 600,     # ~800 tokens
    max_prefix_words: int = 1536,  # ~2,048 tokens
    target_words: int = 288,     # ~384 tokens
    max_states_per_speech: int = 10,
) -> List[Dict[str, Any]]:
    """Cut a single speech's TRUMP spoken text into non-overlapping target checkpoints."""
    doc_id = str(speech["doc_id"])
    speech_date = str(speech["speech_date"])[:10]
    text = str(speech.get("trump_text") or "").strip()
    words = text.split()
    n_words = len(words)
    if n_words < skip_words + target_words:
        return []

    states: List[Dict[str, Any]] = []
    pos = skip_words
    ckpt_idx = 0
    while pos + target_words <= n_words and ckpt_idx < max_states_per_speech:
        pref_start = max(0, pos - max_prefix_words)
        prefix_text = " ".join(words[pref_start:pos])
        target_text = " ".join(words[pos : pos + target_words])
        rem_text = " ".join(words[pos : min(n_words, pos + 2000)])  # for secondary full-remainder check
        states.append(
            {
                "state_id": f"{doc_id}__s{ckpt_idx:02d}",
                "doc_id": doc_id,
                "split": split_name,
                "year_bucket": year_bucket_for_date(speech_date, split_name),
                "speech_date": speech_date,
                "speech_timestamp_utc": str(speech.get("speech_timestamp_utc") or f"{speech_date}T00:00:00Z"),
                # Records without a timestamp are undated; see `candidates.day_level_cutoff`
                "has_exact_time": bool(speech.get("has_exact_time", bool(speech.get("speech_timestamp_utc")))),
                "genre": str(speech.get("genre") or "SPEECH"),
                "location": str(speech.get("location") or ""),
                "title": str(speech.get("title") or ""),
                "ckpt_index": ckpt_idx,
                "progress_frac": round(pos / max(1, n_words), 4),
                "prefix_text": prefix_text,
                "target_text": target_text,
                "target_utf8_bytes": len(target_text.encode("utf-8")),
                "remainder_preview": rem_text[:2400],
            }
        )
        ckpt_idx += 1
        pos += stride_words

    return states


def build_rl_pilot_dataset(
    *,
    processed_dir: Path,
    v2_dir: Path,
    out_dir: Path,
    n_train_rallies: int = 200,
    n_val_hist_per_bucket: int = 10,
    n_val_chrono: int = 50,
    n_prospective: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """Materialize strictly disjoint RL splits, states parquet files, and audited candidate pools."""
    out_dir.mkdir(parents=True, exist_ok=True)
    states_dir = out_dir / "states"
    pools_dir = out_dir / "pools"
    states_dir.mkdir(parents=True, exist_ok=True)
    pools_dir.mkdir(parents=True, exist_ok=True)

    train_p = v2_dir / "sft_train_v2.jsonl" if (v2_dir / "sft_train_v2.jsonl").exists() else processed_dir / "sft_train.jsonl"
    val_p = v2_dir / "sft_val_v2.jsonl" if (v2_dir / "sft_val_v2.jsonl").exists() else processed_dir / "sft_val.jsonl"
    prosp_p = v2_dir / "eval_prospective_v2.jsonl" if (v2_dir / "eval_prospective_v2.jsonl").exists() else processed_dir / "eval_prospective.jsonl"

    train_all = _read_jsonl(train_p)
    val_all = _read_jsonl(val_p)
    prosp_all = _read_jsonl(prosp_p)

    rng = random.Random(seed)

    # Filter eligible train rallies (>= 1,100 words so they yield rich checkpoints)
    rallies_train = [
        r for r in train_all
        if str(r.get("genre", "")).upper() == "RALLY"
        and len(str(r.get("trump_text", "")).split()) >= 1100
    ]

    # Carve out strictly DISJOINT historical val rallies across the 3 year buckets first!
    buckets_rallies: Dict[str, List[Dict[str, Any]]] = {"2016-2019": [], "2020-2022": [], "2023-2025": []}
    for r in rallies_train:
        b = year_bucket_for_date(str(r["speech_date"]), "rl_val_historical")
        buckets_rallies[b].append(r)

    val_hist_speeches: List[Dict[str, Any]] = []
    val_hist_ids: set[str] = set()
    for bname in ("2016-2019", "2020-2022", "2023-2025"):
        pool = buckets_rallies[bname]
        k = min(n_val_hist_per_bucket, max(1, len(pool) // 4))
        chosen = rng.sample(pool, k)
        for r in chosen:
            val_hist_speeches.append(r)
            val_hist_ids.add(str(r["doc_id"]))

    remaining_rallies = [r for r in rallies_train if str(r["doc_id"]) not in val_hist_ids]
    train_speeches = rng.sample(remaining_rallies, min(n_train_rallies, len(remaining_rallies)))
    train_ids = {str(r["doc_id"]) for r in train_speeches}
    assert train_ids.isdisjoint(val_hist_ids), "rl_train and rl_val_historical must be strictly disjoint!"

    # Chronological unseen val docs (Nov 2025 - Feb 2026): include ALL rallies + longest spoken docs
    val_eligible = [r for r in val_all if len(str(r.get("trump_text", "")).split()) >= 700]
    val_rallies = [r for r in val_eligible if str(r.get("genre", "")).upper() == "RALLY"]
    val_other = [r for r in val_eligible if str(r.get("genre", "")).upper() != "RALLY"]
    val_chrono_speeches = val_rallies + rng.sample(val_other, min(max(0, n_val_chrono - len(val_rallies)), len(val_other)))

    # Prospective locked speeches (Mar - Oct 2026): prioritize all rallies + sampled spoken
    prosp_eligible = [r for r in prosp_all if len(str(r.get("trump_text", "")).split()) >= 700]
    prosp_rallies = [r for r in prosp_eligible if str(r.get("genre", "")).upper() == "RALLY"]
    prosp_other = [r for r in prosp_eligible if str(r.get("genre", "")).upper() != "RALLY"]
    prosp_speeches = prosp_rallies[: min(len(prosp_rallies), 25)] + rng.sample(
        prosp_other, min(max(0, n_prospective - min(len(prosp_rallies), 25)), len(prosp_other))
    )

    all_target_speeches = train_speeches + val_hist_speeches + val_chrono_speeches + prosp_speeches

    # Build & strictly audit candidate pools for ALL target speeches
    pools_by_speech, pool_audit = build_all_candidate_pools(
        processed_dir=processed_dir,
        v2_dir=v2_dir,
        out_dir=pools_dir,
        target_speeches=all_target_speeches,
    )

    # Cut states for each split (requiring >= 8 candidates in pool so k=4 and k=8 are always valid!)
    split_map = {
        "rl_train": train_speeches,
        "rl_val_historical": val_hist_speeches,
        "rl_val_chrono": val_chrono_speeches,
        "rl_prospective_locked": prosp_speeches,
    }
    split_stats: Dict[str, Any] = {}
    for sname, sp_list in split_map.items():
        rows: List[Dict[str, Any]] = []
        used_docs: set[str] = set()
        for sp in sp_list:
            doc_id = str(sp["doc_id"])
            pool_entry = pools_by_speech.get(doc_id)
            if not pool_entry or len(pool_entry["candidates"]) < 8:
                continue
            st_list = cut_speech_into_states(sp, split_name=sname)
            if st_list:
                used_docs.add(doc_id)
                for st in st_list:
                    st["pool_size"] = len(pool_entry["candidates"])
                    rows.append(st)
        df = pd.DataFrame(rows)
        out_pq = states_dir / f"{sname}.parquet"
        df.to_parquet(out_pq, index=False, compression="zstd", compression_level=9)
        by_bucket = df["year_bucket"].value_counts().to_dict() if not df.empty else {}
        split_stats[sname] = {
            "n_speeches": len(used_docs),
            "n_states": len(df),
            "by_year_bucket": by_bucket,
            "file_mb": round(out_pq.stat().st_size / 1e6, 2),
        }
        logger.info("Split %s -> %d speeches, %d states (%s)", sname, len(used_docs), len(df), by_bucket)

    manifest = {
        "seed": seed,
        "pool_audit": pool_audit,
        "splits": split_stats,
    }
    (out_dir / "rl_pilot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    paths = ProjectPaths()
    p = argparse.ArgumentParser(description="Build RL pilot candidate pools and checkpoint states (CPU).")
    p.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    p.add_argument("--v2-dir", type=Path, default=Path(r"F:\slf_cache\v2_corpus"))
    p.add_argument("--out-dir", type=Path, default=Path(r"F:\slf_cache\rl_pilot"))
    p.add_argument("--n-train-rallies", type=int, default=200)
    p.add_argument("--n-val-hist-per-bucket", type=int, default=10)
    p.add_argument("--n-val-chrono", type=int, default=50)
    p.add_argument("--n-prospective", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    manifest = build_rl_pilot_dataset(
        processed_dir=args.processed_dir,
        v2_dir=args.v2_dir,
        out_dir=args.out_dir,
        n_train_rallies=args.n_train_rallies,
        n_val_hist_per_bucket=args.n_val_hist_per_bucket,
        n_val_chrono=args.n_val_chrono,
        n_prospective=args.n_prospective,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
