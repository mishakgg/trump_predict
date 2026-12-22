"""Step 4 & §4.5/§4.6: RL Context-Selection Baselines, Speech-Cluster Bootstrap CIs, and Decision Gate.

Evaluates all 5 required baselines (plus any trained cross-encoder policy) on the exact same
frozen forecaster and `k in {4, 8}`:
  1. `no_posts`: empty context `S = ∅`
  2. `random_k`: seeded random `k` candidates
  3. `most_recent_k`: `k` most recent original social posts (matching SFT header — THE BAR TO BEAT)
  4. `embedding_topk`: cosine similarity between last 512 prefix tokens and each item (`BAAI/bge-small-en-v1.5`,
     falling back cleanly to BM25 if `sentence_transformers` is unavailable)
  5. `singleton_oracle_topk`: top-`k` items ranked by measured singleton gain (upper bound, non-deployable)
  6. `rl_policy` (optional): any trained `CrossEncoderContextPolicy` checkpoint!

Reports:
  - Primary metric: mean next-segment BPB gain over `most_recent_k` with 95% **speech-level bootstrap CI**
  - Per-year-bucket breakdown (`2016-2019`, `2020-2022`, `2023-2025`, `2025-2026_val`)
  - Exact §4.6 **Decision Gate** check (`gain >= 0.005 bpb`, CI_lo > 0, positive in >= 2 of 3 historical year buckets)
  - Diagnostics (RQ3): selected source mix, mean/median item age in days, mean selected tokens, latency ms/state
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from slf.baselines.retrieval import PurePythonBM25
from slf.rl.candidates import load_pools_map
from slf.rl.policy import CrossEncoderContextPolicy, format_policy_query_text
from slf.rl.policy_v2 import FeatureFusedCrossEncoderPolicy, get_anchored_recent_indices
from slf.rl.reward import FrozenForecasterRewardService, speech_cluster_bootstrap_ci

logger = logging.getLogger(__name__)


def select_most_recent_k(pool: Sequence[Mapping[str, Any]], k: int) -> List[Dict[str, Any]]:
    """Select the `k` most recent original social posts (falling back to any item if < k)."""
    social = [dict(it) for it in pool if it.get("source") in ("truth_social", "twitter")]
    if len(social) >= k:
        return social[-k:]
    picked = list(social)
    picked_ids = {it["item_id"] for it in picked}
    for it in reversed(pool):
        if len(picked) >= k:
            break
        if it["item_id"] not in picked_ids:
            picked.append(dict(it))
            picked_ids.add(it["item_id"])
    return picked


def select_random_k(pool: Sequence[Mapping[str, Any]], k: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    k_eff = min(k, len(pool))
    return [dict(pool[i]) for i in rng.sample(range(len(pool)), k_eff)]


class EmbeddingTopKSelector:
    """Cosine similarity selector (`BAAI/bge-small-en-v1.5`, with BM25 fallback)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_name = model_name
        self.encoder = None
        self._item_emb_cache: Dict[str, np.ndarray] = {}
        try:
            import torch
            from sentence_transformers import SentenceTransformer

            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            self.encoder = SentenceTransformer(model_name, device=dev)
            logger.info("EmbeddingTopKSelector loaded %s on %s", model_name, dev)
        except Exception as exc:
            logger.warning("SentenceTransformer unavailable (%s); EmbeddingTopK using BM25 lexical fallback.", exc)

    def select_k(self, state: Mapping[str, Any], pool: Sequence[Mapping[str, Any]], k: int) -> List[Dict[str, Any]]:
        k_eff = min(k, len(pool))
        if k_eff <= 0:
            return []
        q_text = format_policy_query_text(state)
        if self.encoder is not None:
            missing_texts: List[str] = []
            missing_ids: List[str] = []
            for it in pool:
                iid = str(it["item_id"])
                if iid not in self._item_emb_cache:
                    missing_ids.append(iid)
                    missing_texts.append(str(it["text"]))
            if missing_texts:
                embs = self.encoder.encode(missing_texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
                for iid, emb in zip(missing_ids, embs):
                    self._item_emb_cache[iid] = np.asarray(emb, dtype=np.float32)
            q_emb = np.asarray(
                self.encoder.encode([q_text], normalize_embeddings=True, show_progress_bar=False)[0],
                dtype=np.float32,
            )
            mat = np.stack([self._item_emb_cache[str(it["item_id"])] for it in pool], axis=0)
            sims = mat @ q_emb
            top_idx = np.argsort(-sims)[:k_eff]
            return [dict(pool[int(i)]) for i in top_idx]

        # BM25 fallback
        bm = PurePythonBM25().build([str(it["text"]) for it in pool])
        sc = bm.score_subset(q_text, set(range(len(pool))))
        ranked = sorted(range(len(pool)), key=lambda i: (-sc.get(i, 0.0), -i))
        return [dict(pool[i]) for i in ranked[:k_eff]]


def check_arm_a_decision_gate(
    *,
    overall_gain_vs_recent: Mapping[str, Any],
    by_year_bucket_vs_recent: Mapping[str, Mapping[str, Any]],
    min_gain_bpb: float = 0.005,
) -> Dict[str, Any]:
    """Evaluate exact §4.6 decision gate:
      1. Gain over most_recent_k >= 0.005 bpb AND 95% speech-bootstrap CI_lo > 0
      2. Gain > 0 in at least 2 of 3 historical year buckets (2016-2019, 2020-2022, 2023-2025)
    """
    mean_gain = float(overall_gain_vs_recent.get("mean", 0.0))
    ci_lo = float(overall_gain_vs_recent.get("ci_lo", 0.0))
    hist_buckets = ("2016-2019", "2020-2022", "2023-2025")
    pos_buckets = [
        bk for bk in hist_buckets
        if bk in by_year_bucket_vs_recent and float(by_year_bucket_vs_recent[bk].get("mean", 0.0)) > 0.0
    ]
    passes_mag = mean_gain >= min_gain_bpb and ci_lo > 0.0
    passes_era = len(pos_buckets) >= 2
    return {
        "passes_gate": bool(passes_mag and passes_era),
        "passes_magnitude_and_ci": bool(passes_mag),
        "passes_year_buckets": bool(passes_era),
        "mean_gain_over_recent_bpb": round(mean_gain, 6),
        "ci_lo_bpb": round(ci_lo, 6),
        "ci_hi_bpb": round(float(overall_gain_vs_recent.get("ci_hi", 0.0)), 6),
        "positive_year_buckets": pos_buckets,
        "positive_year_bucket_count": len(pos_buckets),
    }


def evaluate_selectors(
    *,
    service: FrozenForecasterRewardService,
    states: Sequence[Mapping[str, Any]],
    pools_map: Mapping[str, Mapping[str, Any]],
    k_values: Sequence[int] = (4, 8),
    singleton_gains_map: Optional[Mapping[str, Mapping[str, float]]] = None,
    embed_selector: Optional[EmbeddingTopKSelector] = None,
    policies: Optional[Mapping[str, Tuple[CrossEncoderContextPolicy, int]]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate baselines and optional trained policies on `states`, returning full report."""
    # 1. Score no_posts once
    empty_bpbs = service.score_batch([(st, []) for st in states])
    speech_ids = [str(st.get("_speech_doc_id") or st["doc_id"]) for st in states]
    year_buckets = [str(st["year_bucket"]) for st in states]

    def _summarize_method(
        name: str,
        chosen_lists: Sequence[Sequence[Mapping[str, Any]]],
        bpbs: Sequence[float],
        recent_bpbs_ref: Optional[Sequence[float]],
        latencies_ms: Sequence[float],
    ) -> Dict[str, Any]:
        gains_vs_empty = [e - b for e, b in zip(empty_bpbs, bpbs)]
        src_counts: Dict[str, int] = {}
        ages: List[float] = []
        tok_counts: List[int] = []
        for items in chosen_lists:
            tok_counts.append(sum(int(it.get("n_tokens", 0)) for it in items))
            for it in items:
                s = str(it.get("source", "unknown"))
                src_counts[s] = src_counts.get(s, 0) + 1
                if it.get("age_days") is not None:
                    ages.append(float(it["age_days"]))

        out: Dict[str, Any] = {
            "method": name,
            "mean_bpb": round(float(np.mean(bpbs)), 6),
            "gain_over_empty": speech_cluster_bootstrap_ci(speech_ids, gains_vs_empty),
            "mean_selected_items": round(float(np.mean([len(x) for x in chosen_lists])), 2),
            "mean_selected_tokens": round(float(np.mean(tok_counts)), 1),
            "mean_age_days": round(float(np.mean(ages)), 2) if ages else None,
            "median_age_days": round(float(np.median(ages)), 2) if ages else None,
            "source_mix": src_counts,
            "mean_selection_latency_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else 0.0,
        }
        if recent_bpbs_ref is not None:
            gains_vs_recent = [r - b for r, b in zip(recent_bpbs_ref, bpbs)]
            ov_vs_rec = speech_cluster_bootstrap_ci(speech_ids, gains_vs_recent)
            by_bk: Dict[str, Any] = {}
            for bk in sorted(set(year_buckets)):
                idxs = [i for i, b in enumerate(year_buckets) if b == bk]
                by_bk[bk] = speech_cluster_bootstrap_ci(
                    [speech_ids[i] for i in idxs],
                    [gains_vs_recent[i] for i in idxs],
                )
            out["gain_over_recent"] = ov_vs_rec
            out["gain_over_recent_by_year_bucket"] = by_bk
            out["decision_gate"] = check_arm_a_decision_gate(
                overall_gain_vs_recent=ov_vs_rec,
                by_year_bucket_vs_recent=by_bk,
            )
        return out

    results: Dict[str, Any] = {
        "n_states": len(states),
        "n_speeches": len(set(speech_ids)),
        "no_posts": _summarize_method("no_posts", [[] for _ in states], empty_bpbs, None, [0.0] * len(states)),
        "by_k": {},
    }

    recent_bpbs_by_k: Dict[int, List[float]] = {}
    for k in k_values:
        k_int = int(k)
        # Most recent k (bar to beat)
        rec_lists = [select_most_recent_k(pools_map[str(st["doc_id"])]["candidates"], k_int) for st in states]
        rec_bpbs = service.score_batch(list(zip(states, rec_lists)))
        recent_bpbs_by_k[k_int] = rec_bpbs

        k_block: Dict[str, Any] = {
            "most_recent": _summarize_method(f"most_recent_k{k_int}", rec_lists, rec_bpbs, rec_bpbs, [0.0] * len(states))
        }

        # Random k
        rnd_lists = [
            select_random_k(pools_map[str(st["doc_id"])]["candidates"], k_int, seed=seed + i * 17 + k_int)
            for i, st in enumerate(states)
        ]
        rnd_bpbs = service.score_batch(list(zip(states, rnd_lists)))
        k_block["random"] = _summarize_method(f"random_k{k_int}", rnd_lists, rnd_bpbs, rec_bpbs, [0.0] * len(states))

        # Embedding top-k (and Hybrid Recent + Embedding strong deployable baseline for k >= 8!)
        if embed_selector is not None:
            emb_lists: List[List[Dict[str, Any]]] = []
            emb_lats: List[float] = []
            for st in states:
                t0 = time.perf_counter()
                emb_lists.append(embed_selector.select_k(st, pools_map[str(st["doc_id"])]["candidates"], k_int))
                emb_lats.append((time.perf_counter() - t0) * 1000.0)
            emb_bpbs = service.score_batch(list(zip(states, emb_lists)))
            k_block["embedding_topk"] = _summarize_method(
                f"embedding_topk_k{k_int}", emb_lists, emb_bpbs, rec_bpbs, emb_lats
            )
            if k_int >= 4:
                for anc_k in ([2, 4] if k_int >= 8 else [2]):
                    hyb_lists: List[List[Dict[str, Any]]] = []
                    hyb_lats: List[float] = []
                    for st in states:
                        pool = pools_map[str(st["doc_id"])]["candidates"]
                        t0 = time.perf_counter()
                        a_idxs = get_anchored_recent_indices(pool, min(anc_k, k_int))
                        a_set = set(a_idxs)
                        rem_pool = [pool[i] for i in range(len(pool)) if i not in a_set]
                        rem_sel = embed_selector.select_k(st, rem_pool, max(0, k_int - len(a_idxs)))
                        hyb_lists.append([dict(pool[i]) for i in a_idxs] + rem_sel)
                        hyb_lats.append((time.perf_counter() - t0) * 1000.0)
                    hyb_bpbs = service.score_batch(list(zip(states, hyb_lists)))
                    k_block[f"hybrid_recent{anc_k}_embed"] = _summarize_method(
                        f"hybrid_recent{anc_k}_embed_k{k_int}", hyb_lists, hyb_bpbs, rec_bpbs, hyb_lats
                    )

        # Singleton oracle top-k (upper bound, if singleton gains provided)
        if singleton_gains_map:
            ora_lists: List[List[Dict[str, Any]]] = []
            valid_oracle = True
            for st in states:
                sid = str(st["state_id"])
                pool = pools_map[str(st["doc_id"])]["candidates"]
                gmap = singleton_gains_map.get(sid)
                if not gmap:
                    valid_oracle = False
                    break
                ranked = sorted(pool, key=lambda it: -float(gmap.get(str(it["item_id"]), -1e9)))
                ora_lists.append([dict(it) for it in ranked[: min(k_int, len(ranked))]])
            if valid_oracle and len(ora_lists) == len(states):
                ora_bpbs = service.score_batch(list(zip(states, ora_lists)))
                k_block["singleton_oracle"] = _summarize_method(
                    f"singleton_oracle_k{k_int}", ora_lists, ora_bpbs, rec_bpbs, [0.0] * len(states)
                )

        results["by_k"][str(k_int)] = k_block

    # Optional trained RL policies
    if policies:
        results["policies"] = {}
        for pname, (pol, k_pol) in policies.items():
            pol.eval()
            p_lists: List[List[Dict[str, Any]]] = []
            p_lats: List[float] = []
            for st in states:
                pool = pools_map[str(st["doc_id"])]["candidates"]
                t0 = time.perf_counter()
                idxs = pol.select_topk(st, pool, k=k_pol)
                p_lats.append((time.perf_counter() - t0) * 1000.0)
                p_lists.append([dict(pool[i]) for i in idxs])
            p_bpbs = service.score_batch(list(zip(states, p_lists)))
            ref_recent = recent_bpbs_by_k.get(k_pol)
            if ref_recent is None:
                ref_lists = [select_most_recent_k(pools_map[str(st["doc_id"])]["candidates"], k_pol) for st in states]
                ref_recent = service.score_batch(list(zip(states, ref_lists)))
            results["policies"][pname] = _summarize_method(pname, p_lists, p_bpbs, ref_recent, p_lats)

    return results


def load_singleton_gains_map(gains_jsonl: Optional[Path]) -> Dict[str, Dict[str, float]]:
    if gains_jsonl is None or not gains_jsonl.exists():
        return {}
    out: Dict[str, Dict[str, float]] = {}
    with gains_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            out[str(rec["state_id"])] = {k: float(v) for k, v in rec.get("item_gains", {}).items()}
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Evaluate RL context-selection baselines and trained policies.")
    p.add_argument("--rl-dir", type=Path, required=True)
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--model-tag", type=str, required=True)
    p.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--splits", nargs="+", default=["rl_val_chrono", "rl_val_historical"])
    p.add_argument("--max-states-per-split", type=int, default=160)
    p.add_argument("--ks", nargs="+", type=int, default=[4, 8])
    p.add_argument("--singleton-gains", type=Path, default=None)
    p.add_argument("--policy-ckpts", nargs="*", default=[], help="List of name=ckpt_dir@k")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    pools_map = load_pools_map(args.rl_dir / "pools/all_pools.jsonl")
    states: List[Dict[str, Any]] = []
    for sp in args.splits:
        pq = args.rl_dir / "states" / f"{sp}.parquet"
        if not pq.exists():
            continue
        df = pd.read_parquet(pq)
        if len(df) > args.max_states_per_split:
            step = max(1, len(df) // args.max_states_per_split)
            df = df.iloc[::step].head(args.max_states_per_split)
        states.extend(df.to_dict(orient="records"))

    service = FrozenForecasterRewardService(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        model_tag=args.model_tag,
        cache_path=args.rl_dir / f"reward_cache_{args.model_tag}.sqlite",
        precision=args.precision,
        batch_size=args.batch_size,
    )
    embed_sel = EmbeddingTopKSelector()
    sg_map = load_singleton_gains_map(args.singleton_gains)

    loaded_policies: Dict[str, Tuple[Any, int]] = {}
    for spec in args.policy_ckpts:
        name, rhs = spec.split("=", 1)
        ckpt_s, k_s = rhs.rsplit("@", 1)
        ckpt_dir = Path(ckpt_s)
        meta_p = ckpt_dir / "policy_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        if meta.get("policy_version") == "v2_feature_fused":
            pol = FeatureFusedCrossEncoderPolicy.load(ckpt_dir)
        else:
            pol = CrossEncoderContextPolicy.load(ckpt_dir)
        loaded_policies[name] = (pol, int(k_s))

    rep = evaluate_selectors(
        service=service,
        states=states,
        pools_map=pools_map,
        k_values=args.ks,
        singleton_gains_map=sg_map or None,
        embed_selector=embed_sel,
        policies=loaded_policies or None,
    )
    rep["model_tag"] = args.model_tag
    rep["model_id"] = args.model_id
    rep["adapter_path"] = args.adapter_path
    rep["splits"] = list(args.splits)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    logger.info("Saved RL evaluation report -> %s", args.out)
    service.close()


if __name__ == "__main__":
    main()
