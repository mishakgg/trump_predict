"""Score frozen forecasters with long passages from earlier speeches added to the SFT header.

Runs on held-out RL states only (`rl_val_chrono` by default). Every arm sees the same transcript prefix
and target; gains are paired against the plain SFT header.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from slf.data.passage_index import PassageIndex, add_passages_to_header
from slf.header_budget import fit_header_to_budget
from slf.rl.candidates import day_level_cutoff
from slf.rl.eval import SFT_HEADER_TOKENS
from slf.rl.reward import FrozenForecasterRewardService, speech_cluster_bootstrap_ci

logger = logging.getLogger(__name__)

# name -> (query, k, half-life in days, passages per speech)
ARMS: Dict[str, Dict[str, Any]] = {
    "live_k2": {"query": "live", "k": 2},
    "live_k4": {"query": "live", "k": 4},
    "live_k8": {"query": "live", "k": 8},
    "live_k4_halflife180": {"query": "live", "k": 4, "half_life_days": 180.0},
    "live_k4_last_year": {"query": "live", "k": 4, "max_age_days": 365},
    "title_k4": {"query": "title", "k": 4},
}


def query_text(state: Dict[str, Any], kind: str, live_words: int = 120) -> str:
    if kind == "live":
        return " ".join(str(state["prefix_text"]).split()[-live_words:])
    return f"{state['title']} {state['location']} {state['genre']}"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rl-dir", type=Path, required=True)
    p.add_argument("--corpus", type=Path, nargs="+", required=True, help="v2 JSONL files with every speech")
    p.add_argument("--model-id", required=True)
    p.add_argument("--adapter-path", default=None)
    p.add_argument("--model-tag", required=True)
    p.add_argument("--precision", choices=["bf16", "4bit"], default="4bit")
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-seq-len", type=int, default=12288)
    p.add_argument("--split", default="rl_val_chrono")
    p.add_argument("--max-states", type=int, default=100)
    p.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    speeches = [json.loads(l) for f in args.corpus for l in f.open(encoding="utf-8") if l.strip()]
    index = PassageIndex(speeches)
    logger.info("Indexed %d passages", len(index.rows))

    df = pd.read_parquet(args.rl_dir / "states" / f"{args.split}.parquet")
    if len(df) > args.max_states:
        df = df.iloc[np.linspace(0, len(df) - 1, args.max_states).round().astype(int)]
    states: List[Dict[str, Any]] = df.to_dict(orient="records")
    service = FrozenForecasterRewardService(
        model_id=args.model_id, adapter_path=args.adapter_path, model_tag=args.model_tag,
        cache_path=args.rl_dir / f"reward_cache_{args.model_tag}.sqlite",
        precision=args.precision, batch_size=args.batch_size, max_seq_len=args.max_seq_len,
    )
    headers = [
        fit_header_to_budget(service.tokenizer, str(s["sft_context_header"]).strip() + "\n\n", SFT_HEADER_TOKENS)
        for s in states
    ]
    ids = [str(s["doc_id"]) for s in states]

    def score(hdrs: List[str]) -> np.ndarray:
        return np.asarray(service.score_batch([({**s, "header_override": h}, []) for s, h in zip(states, hdrs)]))

    base = score(headers)
    report: Dict[str, Any] = {
        "model_tag": args.model_tag, "split": args.split, "n_states": len(states), "n_speeches": len(set(ids)),
        "sft_header": {"mean_bpb": round(float(base.mean()), 6)}, "arms": {},
    }
    for name in args.arms:
        cfg = dict(ARMS[name])
        kind = cfg.pop("query")
        found = [
            index.search(query_text(s, kind), before_day=day_level_cutoff(s), exclude_doc_ids={str(s["doc_id"])}, **cfg)
            for s in states
        ]
        bpb = score([add_passages_to_header(h, ps) for h, ps in zip(headers, found)])
        report["arms"][name] = {
            "mean_bpb": round(float(bpb.mean()), 6),
            "gain_over_sft_header": speech_cluster_bootstrap_ci(ids, list(base - bpb)),
            "share_of_states_improved": round(float((base > bpb).mean()), 3),
            "median_age_days": float(np.median([x["age_days"] for ps in found for x in ps] or [0])),
        }
        logger.info("%s %s", name, json.dumps(report["arms"][name]))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    service.close()


if __name__ == "__main__":
    main()
