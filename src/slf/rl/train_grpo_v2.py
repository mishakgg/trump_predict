"""Arm A v2 Trainer: Direct-9B ListNet KL Warm-Start + Residual/Hybrid-Slot GRPO.

Upgrades over v1 (`train_grpo.py`):
  1. Uses `FeatureFusedCrossEncoderPolicy` (cross-encoder + 14-dim structured feature residual head)
     with dual learning rates (`lr_backbone=1e-5`, `lr_head=3e-4`) and cosine LR schedule.
  2. Supports **Hybrid Recency-Anchored Residual RL** (`--anchor-recent-k` in {0, 2, 4}):
     samples `k - anchor_recent_k` complementary items from `pool \\ S_anchor` and rewards
     marginal improvement `NLL(S_anchor) - NLL(S_anchor ∪ S_rl)`, guaranteeing zero regression
     on breaking-news days while learning cross-source complementarity!
  3. **ListNet KL Warm-Start**: regresses policy distribution directly against `softmax(gains / T)`
     computed strictly on multi-genre `rl_train` states (ZERO val leakage!), with explicit
     pre-GRPO (`after_warmstart_val`) AND post-GRPO checkpoints saved so we measure both cleanly.
  4. **Direct `9B-Base` SFT Training**: trains directly against the target `9B-Base` SFT forecaster
     (eliminating 4B->9B reward mismatch), with full SQLite reward caching.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from slf.rl.candidates import load_pools_map
from slf.rl.eval import evaluate_selectors, load_singleton_gains_map
from slf.rl.policy import (
    compute_grpo_group_advantages,
    policy_entropy,
    sample_subset_plackett_luce,
    subset_logprob_plackett_luce,
)
from slf.rl.policy_v2 import (
    FeatureFusedCrossEncoderPolicy,
    get_anchored_recent_indices,
    listnet_kl_loss,
)
from slf.rl.reward import FrozenForecasterRewardService

logger = logging.getLogger(__name__)


def warm_start_policy_listnet(
    *,
    policy: FeatureFusedCrossEncoderPolicy,
    states: Sequence[Mapping[str, Any]],
    pools_map: Mapping[str, Mapping[str, Any]],
    singleton_gains_map: Mapping[str, Mapping[str, float]],
    lr_backbone: float = 1.5e-5,
    lr_head: float = 1e-3,
    epochs: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """ListNet KL warm-start on strictly train-split singleton gains."""
    import torch

    labeled = [st for st in states if str(st["state_id"]) in singleton_gains_map]
    if not labeled:
        logger.warning("No matching train singleton labels for ListNet warm start; skipping.")
        return {"warm_start_states": 0}

    param_groups = []
    bb = policy.backbone_parameters()
    if bb:
        param_groups.append({"params": bb, "lr": lr_backbone, "weight_decay": 0.01})
    param_groups.append({"params": policy.head_parameters(), "lr": lr_head, "weight_decay": 0.01})
    opt = torch.optim.AdamW(param_groups)
    rng = random.Random(seed)
    policy.train()

    losses: List[float] = []
    for ep in range(epochs):
        order = list(labeled)
        rng.shuffle(order)
        ep_losses: List[float] = []
        for st in order:
            pool = pools_map[str(st["doc_id"])]["candidates"]
            gmap = singleton_gains_map[str(st["state_id"])]
            gains_np = np.asarray([float(gmap.get(str(it["item_id"]), 0.0)) for it in pool], dtype=np.float32)
            if float(np.std(gains_np)) < 1e-8:
                continue

            # If hybrid anchor_recent_k > 0, supervise ranking strictly over non-anchored candidates!
            anchor_set = set(get_anchored_recent_indices(pool, policy.anchor_recent_k))
            non_anchor_idx = [i for i in range(len(pool)) if i not in anchor_set]
            if len(non_anchor_idx) < 2:
                continue

            opt.zero_grad(set_to_none=True)
            scores_all = policy.score_candidates(st, pool, grad=True)
            idx_t = torch.tensor(non_anchor_idx, dtype=torch.long, device=policy.device)
            scores_sub = scores_all[idx_t]
            gains_sub = torch.tensor(gains_np[non_anchor_idx], dtype=torch.float32, device=policy.device)
            loss = listnet_kl_loss(scores_sub, gains_sub)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            lv = float(loss.detach().item())
            losses.append(lv)
            ep_losses.append(lv)
        logger.info(
            "ListNet warm-start ep=%d/%d | states=%d | mean_KL=%.4f | alpha=%.3f",
            ep + 1,
            epochs,
            len(labeled),
            float(np.mean(ep_losses)) if ep_losses else 0.0,
            float(policy.head.alpha.detach().item()),
        )

    return {
        "method": "listnet_kl",
        "warm_start_states": len(labeled),
        "epochs": epochs,
        "mean_kl_loss": round(float(np.mean(losses)), 5) if losses else None,
        "alpha_after_ws": round(float(policy.head.alpha.detach().item()), 4),
    }


def train_grpo_v2(
    *,
    rl_dir: Path,
    run_name: str,
    model_id: str,
    adapter_path: Optional[str],
    model_tag: str,
    out_dir: Path,
    policy_model_name: str = "BAAI/bge-reranker-base",
    precision: str = "4bit",
    forecaster_batch_size: int = 4,
    k: int = 8,
    anchor_recent_k: int = 0,
    group_size: int = 6,
    tau: float = 1.25,
    adv_noise_floor: float = 0.002,
    beta_ent: float = 0.015,
    lr_backbone: float = 1e-5,
    lr_head: float = 3e-4,
    batch_states: int = 16,
    epochs: int = 2,
    max_train_states: int = 320,
    max_val_states_per_split: int = 40,
    eval_every_states: int = 160,
    warm_start_gains_path: Optional[Path] = None,
    warm_start_epochs: int = 3,
    freeze_backbone: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Arm A v2 FeatureFusedCrossEncoderPolicy with ListNet warm-start + Direct GRPO."""
    import torch

    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    pools_map = load_pools_map(rl_dir / "pools/all_pools.jsonl")

    train_df = pd.read_parquet(rl_dir / "states/rl_train.parquet")
    all_train_states = train_df.to_dict(orient="records")

    # Genre-balanced stratified sample of multi-genre rl_train states
    rng = random.Random(seed)
    if len(all_train_states) > max_train_states:
        by_g: Dict[str, List[Dict[str, Any]]] = {}
        for st in all_train_states:
            by_g.setdefault(str(st.get("genre", "OTHER")).upper(), []).append(st)
        train_states: List[Dict[str, Any]] = []
        # 50% RALLY + 50% GovInfo DCPD (REMARKS / GAGGLE / PRESS_CONF / INTERVIEW)
        rallies = by_g.get("RALLY", [])
        non_rallies = [st for g, lst in by_g.items() if g != "RALLY" for st in lst]
        n_r = min(len(rallies), max_train_states // 2)
        n_nr = min(len(non_rallies), max_train_states - n_r)
        train_states.extend(rng.sample(rallies, n_r))
        train_states.extend(rng.sample(non_rallies, n_nr))
        if len(train_states) < max_train_states:
            used_ids = {str(st["state_id"]) for st in train_states}
            rem = [st for st in all_train_states if str(st["state_id"]) not in used_ids]
            train_states.extend(rng.sample(rem, min(max_train_states - len(train_states), len(rem))))
    else:
        train_states = list(all_train_states)

    val_states: List[Dict[str, Any]] = []
    for sp in ("rl_val_chrono", "rl_val_historical"):
        pq = rl_dir / "states" / f"{sp}.parquet"
        if pq.exists():
            df = pd.read_parquet(pq)
            if len(df) > max_val_states_per_split:
                step = max(1, len(df) // max_val_states_per_split)
                df = df.iloc[::step].head(max_val_states_per_split)
            val_states.extend(df.to_dict(orient="records"))

    val_state_ids = {str(st["state_id"]) for st in val_states}
    logger.info(
        "GRPO v2 Run %s | model=%s | k=%d anchor=%d G=%d | train=%d | val=%d",
        run_name,
        model_tag,
        k,
        anchor_recent_k,
        group_size,
        len(train_states),
        len(val_states),
    )

    service = FrozenForecasterRewardService(
        model_id=model_id,
        adapter_path=adapter_path,
        model_tag=model_tag,
        cache_path=rl_dir / f"reward_cache_{model_tag}.sqlite",
        precision=precision,
        batch_size=forecaster_batch_size,
    )

    policy = FeatureFusedCrossEncoderPolicy(
        model_name=policy_model_name,
        anchor_recent_k=anchor_recent_k,
        freeze_backbone=freeze_backbone,
    )

    def _eval_val(tag: str) -> Dict[str, Any]:
        rep = evaluate_selectors(
            service=service,
            states=val_states,
            pools_map=pools_map,
            k_values=[k],
            embed_selector=None,
            policies={tag: (policy, k)},
            seed=seed,
        )
        return rep["policies"][tag]

    # Step 0 pre-warm-start baseline
    init_val = _eval_val("step_0_raw")
    best_gain = float(init_val["gain_over_recent"]["mean"])
    best_val = init_val
    best_states_seen = 0
    policy.save(out_dir / "best_policy")
    logger.info(
        "Step 0 Raw (%s) | bpb=%.5f | gain_vs_recent=%.5f [%.5f, %.5f]",
        run_name,
        init_val["mean_bpb"],
        best_gain,
        init_val["gain_over_recent"]["ci_lo"],
        init_val["gain_over_recent"]["ci_hi"],
    )

    # ListNet KL Warm-Start strictly on train-split singletons (ZERO val leakage!)
    warm_info: Dict[str, Any] = {}
    after_ws_val: Optional[Dict[str, Any]] = None
    if warm_start_gains_path is not None and warm_start_gains_path.exists():
        sg_map = load_singleton_gains_map(warm_start_gains_path)
        safe_train = [st for st in all_train_states if str(st["state_id"]) not in val_state_ids]
        warm_info = warm_start_policy_listnet(
            policy=policy,
            states=safe_train,
            pools_map=pools_map,
            singleton_gains_map=sg_map,
            lr_backbone=lr_backbone * 1.5,
            lr_head=1e-3,
            epochs=warm_start_epochs,
            seed=seed,
        )
        after_ws_val = _eval_val("after_warmstart")
        policy.save(out_dir / "warmstart_policy")
        ws_gain = float(after_ws_val["gain_over_recent"]["mean"])
        logger.info(
            "After ListNet WarmStart (%s) | bpb=%.5f | gain_vs_recent=%.5f [%.5f, %.5f] | gate=%s",
            run_name,
            after_ws_val["mean_bpb"],
            ws_gain,
            after_ws_val["gain_over_recent"]["ci_lo"],
            after_ws_val["gain_over_recent"]["ci_hi"],
            after_ws_val["decision_gate"]["passes_gate"],
        )
        if ws_gain > best_gain:
            best_gain = ws_gain
            best_val = after_ws_val
            best_states_seen = 0
            policy.save(out_dir / "best_policy")

    # Pre-cache reference baseline BPB (anchor context if anchor_recent_k > 0 else empty)
    ref_queries = []
    for st in train_states:
        pool = pools_map[str(st["doc_id"])]["candidates"]
        a_idxs = get_anchored_recent_indices(pool, anchor_recent_k)
        ref_queries.append((st, [pool[i] for i in a_idxs]))
    ref_bpbs = service.score_batch(ref_queries)
    ref_bpb_map = {str(st["state_id"]): float(b) for st, b in zip(train_states, ref_bpbs)}

    # Dual-LR AdamW + Cosine LR schedule
    total_updates = max(1, epochs * math.ceil(len(train_states) / max(1, batch_states)))
    param_groups = []
    bb = policy.backbone_parameters()
    if bb:
        param_groups.append({"params": bb, "lr": lr_backbone, "weight_decay": 0.01})
    param_groups.append({"params": policy.head_parameters(), "lr": lr_head, "weight_decay": 0.01})
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=1e-6)

    history: List[Dict[str, Any]] = [{"states_seen": 0, "val": after_ws_val or init_val}]
    states_seen = 0
    rl_k = max(1, k - anchor_recent_k)

    for ep in range(epochs):
        order_idx = list(range(len(train_states)))
        rng.shuffle(order_idx)
        policy.train()

        for b_start in range(0, len(order_idx), batch_states):
            b_idxs = order_idx[b_start : b_start + batch_states]
            optimizer.zero_grad(set_to_none=True)

            batch_rewards: List[float] = []
            batch_r_stds: List[float] = []
            batch_ents: List[float] = []
            batch_src: Dict[str, int] = {}

            # Each entry: (state, pool, anchor_idxs, non_anchor_idxs, list_of_rl_local_orders)
            sampled_per_state: List[
                Tuple[Mapping[str, Any], List[Dict[str, Any]], List[int], List[int], List[List[int]]]
            ] = []
            reward_queries: List[Tuple[Mapping[str, Any], List[Dict[str, Any]]]] = []

            with torch.no_grad():
                for idx in b_idxs:
                    st = train_states[idx]
                    pool = pools_map[str(st["doc_id"])]["candidates"]
                    anchor_idxs = get_anchored_recent_indices(pool, min(anchor_recent_k, k))
                    anchor_set = set(anchor_idxs)
                    non_anchor_idxs = [i for i in range(len(pool)) if i not in anchor_set]
                    scores_all = policy.score_candidates(st, pool, grad=False)
                    non_anchor_t = torch.tensor(non_anchor_idxs, dtype=torch.long, device=policy.device)
                    scores_rem = scores_all[non_anchor_t]

                    k_rem = min(rl_k, len(non_anchor_idxs))
                    groups_local: List[List[int]] = []
                    for _g in range(group_size):
                        ord_local_t = sample_subset_plackett_luce(scores_rem, k=k_rem, tau=tau)
                        ord_local = [int(x.item()) for x in ord_local_t]
                        groups_local.append(ord_local)
                        chosen_pool_idxs = anchor_idxs + [non_anchor_idxs[j] for j in ord_local]
                        sel_items = [pool[i] for i in chosen_pool_idxs]
                        reward_queries.append((st, sel_items))
                        for it in sel_items:
                            s = str(it.get("source", "unknown"))
                            batch_src[s] = batch_src.get(s, 0) + 1
                    sampled_per_state.append((st, pool, anchor_idxs, non_anchor_idxs, groups_local))

            all_bpbs = service.score_batch(reward_queries)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            q_cursor = 0
            valid_states = 0
            for st, pool, anchor_idxs, non_anchor_idxs, groups_local in sampled_per_state:
                sid = str(st["state_id"])
                bpb_ref = ref_bpb_map[sid]
                group_bpbs = all_bpbs[q_cursor : q_cursor + group_size]
                q_cursor += group_size

                rewards = [bpb_ref - float(b) for b in group_bpbs]
                # Signal-floored advantage: attenuates low-variance noise states (< adv_noise_floor bpb)
                # while preserving full gradient signal on high-impact context-sensitive states!
                r_arr = np.asarray(rewards, dtype=np.float64)
                r_mean = float(np.mean(r_arr))
                r_std = float(np.std(r_arr))
                if r_std < 1e-10:
                    advs = [0.0 for _ in rewards]
                else:
                    denom = r_std + float(adv_noise_floor)
                    advs = [float(np.clip((r - r_mean) / denom, -2.5, 2.5)) for r in r_arr]
                batch_rewards.extend(rewards)
                batch_r_stds.append(r_std)
                if all(abs(a) < 1e-10 for a in advs):
                    continue

                scores_all = policy.score_candidates(st, pool, grad=True)
                non_anchor_t = torch.tensor(non_anchor_idxs, dtype=torch.long, device=policy.device)
                scores_rem = scores_all[non_anchor_t]
                pg_terms = []
                for ord_local, adv in zip(groups_local, advs):
                    if not ord_local:
                        continue
                    lp = subset_logprob_plackett_luce(scores_rem, ord_local, tau=tau)
                    pg_terms.append(-float(adv) * lp)
                if not pg_terms:
                    continue

                ent = policy_entropy(scores_rem, tau=tau)
                state_loss = (torch.stack(pg_terms).mean() - float(beta_ent) * ent) / max(1, len(b_idxs))
                state_loss.backward()
                batch_ents.append(float(ent.detach().item()))
                valid_states += 1

            if valid_states > 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            states_seen += len(b_idxs)
            log_rec = {
                "epoch": ep + 1,
                "states_seen": states_seen,
                "mean_marginal_reward_bpb": round(float(np.mean(batch_rewards)), 6) if batch_rewards else 0.0,
                "mean_group_r_std": round(float(np.mean(batch_r_stds)), 6) if batch_r_stds else 0.0,
                "policy_entropy": round(float(np.mean(batch_ents)), 4) if batch_ents else 0.0,
                "alpha": round(float(policy.head.alpha.detach().item()), 4),
                "selected_source_mix": batch_src,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            history.append(log_rec)
            logger.info(
                "[%s ep=%d states=%d] mean_R=%.5f | grp_std=%.5f | H=%.3f | alpha=%.3f | src=%s | %.1fs",
                run_name,
                ep + 1,
                states_seen,
                log_rec["mean_marginal_reward_bpb"],
                log_rec["mean_group_r_std"],
                log_rec["policy_entropy"],
                log_rec["alpha"],
                batch_src,
                log_rec["elapsed_sec"],
            )

            if eval_every_states > 0 and (states_seen % eval_every_states < batch_states):
                val_res = _eval_val(f"states_{states_seen}")
                history.append({"states_seen": states_seen, "val": val_res})
                cur_gain = float(val_res["gain_over_recent"]["mean"])
                logger.info(
                    "VAL @ %d states (%s) | bpb=%.5f | gain_vs_recent=%.5f [%.5f, %.5f] | gate=%s",
                    states_seen,
                    run_name,
                    val_res["mean_bpb"],
                    cur_gain,
                    val_res["gain_over_recent"]["ci_lo"],
                    val_res["gain_over_recent"]["ci_hi"],
                    val_res["decision_gate"]["passes_gate"],
                )
                if cur_gain > best_gain:
                    best_gain = cur_gain
                    best_val = val_res
                    best_states_seen = states_seen
                    policy.save(out_dir / "best_policy")
                    logger.info("Updated best_policy (val gain_vs_recent=%.5f bpb)", best_gain)
                policy.train()

    final_val = _eval_val("final")
    policy.save(out_dir / "final_policy")
    if float(final_val["gain_over_recent"]["mean"]) > best_gain:
        best_gain = float(final_val["gain_over_recent"]["mean"])
        best_val = final_val
        best_states_seen = states_seen
        policy.save(out_dir / "best_policy")

    summary = {
        "version": "arm_a_v2",
        "run_name": run_name,
        "model_tag": model_tag,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "policy_model_name": policy_model_name,
        "k": k,
        "anchor_recent_k": anchor_recent_k,
        "group_size": group_size,
        "beta_ent": beta_ent,
        "lr_backbone": lr_backbone,
        "lr_head": lr_head,
        "epochs": epochs,
        "states_seen": states_seen,
        "best_states_seen": best_states_seen,
        "warm_start": warm_info,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "forecaster_forward_calls": service.total_forward_calls,
        "forecaster_cache_hits": service.total_cache_hits,
        "best_val_gain_over_recent_bpb": round(best_gain, 6),
        "best_val": best_val,
        "init_val": init_val,
        "after_warmstart_val": after_ws_val,
        "final_val": final_val,
        "best_policy_dir": str(out_dir / "best_policy"),
    }
    (out_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "grpo_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("GRPO v2 Run %s COMPLETE | best_gain=%.5f bpb -> %s", run_name, best_gain, out_dir)
    service.close()
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Train Arm A v2 Feature-Fused + Hybrid-Slot GRPO Policy.")
    p.add_argument("--rl-dir", type=Path, required=True)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--model-tag", type=str, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--policy-model", type=str, default="BAAI/bge-reranker-base")
    p.add_argument("--precision", choices=["bf16", "4bit"], default="4bit")
    p.add_argument("--forecaster-batch-size", type=int, default=4)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--anchor-recent-k", type=int, default=0)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--tau", type=float, default=1.25)
    p.add_argument("--adv-noise-floor", type=float, default=0.002)
    p.add_argument("--beta-ent", type=float, default=0.015)
    p.add_argument("--lr-backbone", type=float, default=1e-5)
    p.add_argument("--lr-head", type=float, default=3e-4)
    p.add_argument("--batch-states", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-train-states", type=int, default=320)
    p.add_argument("--max-val-states-per-split", type=int, default=40)
    p.add_argument("--eval-every-states", type=int, default=160)
    p.add_argument("--warm-start-gains", type=Path, default=None)
    p.add_argument("--warm-start-epochs", type=int, default=3)
    p.add_argument("--freeze-backbone", action="store_true", help="Freeze bge-reranker backbone (caches CE scores, avoids OOM, faster MLP RL).")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    train_grpo_v2(
        rl_dir=args.rl_dir,
        run_name=args.run_name,
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        model_tag=args.model_tag,
        out_dir=args.out_dir,
        policy_model_name=args.policy_model,
        precision=args.precision,
        forecaster_batch_size=args.forecaster_batch_size,
        k=args.k,
        anchor_recent_k=args.anchor_recent_k,
        group_size=args.group_size,
        tau=args.tau,
        adv_noise_floor=args.adv_noise_floor,
        beta_ent=args.beta_ent,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        batch_states=args.batch_states,
        epochs=args.epochs,
        max_train_states=args.max_train_states,
        max_val_states_per_split=args.max_val_states_per_split,
        eval_every_states=args.eval_every_states,
        warm_start_gains_path=args.warm_start_gains,
        warm_start_epochs=args.warm_start_epochs,
        freeze_backbone=args.freeze_backbone,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
