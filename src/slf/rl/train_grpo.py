"""Step 5 & 6: GRPO Trainer for Arm A Cross-Encoder Context Selector (Runs A1, A2, A3, A4).

Matches `rl_pilot_plan.md` §4.3, §5 Step 5, and §5 Step 6:
  - Draws `G = 8` subsets per state via Plackett-Luce Gumbel top-k without replacement.
  - Batches all `G` subsets into a single frozen-forecaster reward call (`FrozenForecasterRewardService`).
  - Reward: `R(s, S) = NLL(∅) - NLL(S) - λ * tokens(S) / 1000` (in bits per byte).
  - Advantage: `A_j = (R_j - mean(R)) / (std(R) + 1e-6)`.
  - Loss: `-mean_j(A_j * logp_j) - β_ent * H(softmax(scores / tau))` (`β_ent = 0.01`).
  - Optional warm-start regression (Run A3) from singleton gains before GRPO.
  - Periodic validation every `eval_every_states` (default 200), checkpointing the best
    policy by val gain over `most_recent_k`.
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

from slf.rl.candidates import load_pools_map
from slf.rl.eval import evaluate_selectors, load_singleton_gains_map, select_most_recent_k
from slf.rl.policy import (
    CrossEncoderContextPolicy,
    compute_grpo_group_advantages,
    policy_entropy,
    sample_subset_plackett_luce,
    subset_logprob_plackett_luce,
)
from slf.rl.reward import FrozenForecasterRewardService

logger = logging.getLogger(__name__)


def warm_start_policy_from_singletons(
    *,
    policy: CrossEncoderContextPolicy,
    states: Sequence[Mapping[str, Any]],
    pools_map: Mapping[str, Mapping[str, Any]],
    singleton_gains_map: Mapping[str, Mapping[str, float]],
    lr: float = 2e-5,
    epochs: int = 1,
) -> Dict[str, Any]:
    """Run A3 optional 1-pass supervised regression warm start on measured singleton gains."""
    import torch
    import torch.nn.functional as F

    labeled = [st for st in states if str(st["state_id"]) in singleton_gains_map]
    if not labeled:
        logger.warning("No matching singleton labels found for warm start; skipping.")
        return {"warm_start_states": 0}

    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)
    policy.train()
    losses: List[float] = []
    for _ep in range(epochs):
        for st in labeled:
            pool = pools_map[str(st["doc_id"])]["candidates"]
            gmap = singleton_gains_map[str(st["state_id"])]
            raw_y = np.asarray([float(gmap.get(str(it["item_id"]), 0.0)) for it in pool], dtype=np.float32)
            # Standardize within state so regression targets match scale of Plackett-Luce logits
            std = float(np.std(raw_y))
            if std < 1e-8:
                continue
            y_norm = (raw_y - float(np.mean(raw_y))) / (std + 1e-6)
            y_t = torch.tensor(y_norm, dtype=torch.float32, device=policy.device)

            opt.zero_grad(set_to_none=True)
            scores = policy.score_candidates(st, pool, grad=True)
            loss = F.smooth_l1_loss(scores, y_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach().item()))

    logger.info(
        "Warm-started policy on %d singleton-labeled states (mean SmoothL1=%.4f)",
        len(labeled),
        float(np.mean(losses)) if losses else 0.0,
    )
    return {"warm_start_states": len(labeled), "mean_loss": round(float(np.mean(losses)), 5) if losses else None}


def train_grpo_context_selector(
    *,
    rl_dir: Path,
    run_name: str,
    model_id: str,
    adapter_path: Optional[str],
    model_tag: str,
    out_dir: Path,
    policy_model_name: str = "BAAI/bge-reranker-base",
    init_policy_dir: Optional[Path] = None,
    precision: str = "bf16",
    forecaster_batch_size: int = 4,
    k: int = 4,
    group_size: int = 8,
    tau: float = 1.0,
    token_penalty_lambda: float = 0.0,
    beta_ent: float = 0.01,
    lr: float = 1e-5,
    batch_states: int = 16,
    epochs: int = 2,
    max_train_states: int = 800,
    max_val_states_per_split: int = 80,
    eval_every_states: int = 200,
    warm_start_gains_path: Optional[Path] = None,
    enable_stop_token: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train Arm A GRPO Cross-Encoder Context Selector and save best checkpoint by val gain."""
    import torch

    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir.mkdir(parents=True, exist_ok=True)
    pools_map = load_pools_map(rl_dir / "pools/all_pools.jsonl")

    train_df = pd.read_parquet(rl_dir / "states/rl_train.parquet")
    all_train_states = train_df.to_dict(orient="records")
    train_states = list(all_train_states)
    rng = random.Random(seed)
    if len(train_states) > max_train_states:
        train_states = rng.sample(train_states, max_train_states)

    val_states: List[Dict[str, Any]] = []
    for sp in ("rl_val_chrono", "rl_val_historical"):
        pq = rl_dir / "states" / f"{sp}.parquet"
        if pq.exists():
            df = pd.read_parquet(pq)
            if len(df) > max_val_states_per_split:
                step = max(1, len(df) // max_val_states_per_split)
                df = df.iloc[::step].head(max_val_states_per_split)
            val_states.extend(df.to_dict(orient="records"))

    logger.info(
        "GRPO Run %s | k=%d G=%d lambda=%.4f | train_states=%d | val_states=%d | policy=%s",
        run_name,
        k,
        group_size,
        token_penalty_lambda,
        len(train_states),
        len(val_states),
        policy_model_name,
    )

    service = FrozenForecasterRewardService(
        model_id=model_id,
        adapter_path=adapter_path,
        model_tag=model_tag,
        cache_path=rl_dir / f"reward_cache_{model_tag}.sqlite",
        precision=precision,
        batch_size=forecaster_batch_size,
    )

    if init_policy_dir is not None and init_policy_dir.exists():
        policy = CrossEncoderContextPolicy.load(init_policy_dir)
        was_stop = policy.enable_stop_token
        policy.enable_stop_token = bool(enable_stop_token)
        if enable_stop_token and not was_stop and train_states:
            with torch.no_grad():
                sample_s = policy.score_candidates(
                    train_states[0],
                    pools_map[str(train_states[0]["doc_id"])]["candidates"],
                    grad=False,
                )
                if len(sample_s) > 0:
                    q_val = float(torch.quantile(sample_s.float(), 0.25).item()) - 0.5
                    policy.stop_logit.data.fill_(q_val)
                    logger.info("Initialized stop_logit=%.3f (25th pct - 0.5 of candidate scores)", q_val)
    else:
        policy = CrossEncoderContextPolicy(
            model_name=policy_model_name,
            enable_stop_token=enable_stop_token,
        )

    warm_info: Dict[str, Any] = {}
    if warm_start_gains_path is not None and warm_start_gains_path.exists():
        sg_map = load_singleton_gains_map(warm_start_gains_path)
        # Strictly train-split states ONLY — never touch val_states for warm start!
        val_state_ids = {str(st["state_id"]) for st in val_states}
        safe_train_states = [st for st in all_train_states if str(st["state_id"]) not in val_state_ids]
        warm_info = warm_start_policy_from_singletons(
            policy=policy,
            states=safe_train_states,
            pools_map=pools_map,
            singleton_gains_map=sg_map,
        )

    # Pre-cache empty NLL(∅) for all training states (fast & clean reward logging)
    empty_train_bpbs = service.score_batch([(st, []) for st in train_states])
    empty_bpb_map = {str(st["state_id"]): float(b) for st, b in zip(train_states, empty_train_bpbs)}

    # Initial step-0 validation baseline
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

    init_val = _eval_val("step_0")
    best_gain = float(init_val["gain_over_recent"]["mean"])
    best_val = init_val
    best_states_seen = 0
    policy.save(out_dir / "best_policy")
    logger.info(
        "Step 0 Val (%s) | bpb=%.5f | gain_vs_recent=%.5f [%.5f, %.5f] | gate=%s",
        run_name,
        init_val["mean_bpb"],
        best_gain,
        init_val["gain_over_recent"]["ci_lo"],
        init_val["gain_over_recent"]["ci_hi"],
        init_val["decision_gate"]["passes_gate"],
    )

    optimizer = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)
    history: List[Dict[str, Any]] = [{"states_seen": 0, "val": init_val}]
    states_seen = 0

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

            # 1. Sample G subsets per state (without grad first to batch reward scoring across whole state batch!)
            # Each group stores `(action_trajectory_indices, selected_item_indices)`.
            sampled_per_state: List[
                Tuple[Mapping[str, Any], List[Dict[str, Any]], List[Tuple[List[int], List[int]]]]
            ] = []
            reward_queries: List[Tuple[Mapping[str, Any], List[Dict[str, Any]]]] = []

            with torch.no_grad():
                for idx in b_idxs:
                    st = train_states[idx]
                    pool = pools_map[str(st["doc_id"])]["candidates"]
                    scores_ng = policy.score_candidates(st, pool, grad=False)
                    stop_idx = len(pool)
                    groups: List[Tuple[List[int], List[int]]] = []
                    for _g in range(group_size):
                        if enable_stop_token:
                            scores_aug = torch.cat([scores_ng, policy.stop_logit.detach().view(1)], dim=0)
                            ord_t = sample_subset_plackett_luce(scores_aug, k=min(k + 1, stop_idx + 1), tau=tau)
                            raw_list = [int(x.item()) for x in ord_t]
                            if stop_idx in raw_list:
                                stop_pos = raw_list.index(stop_idx)
                                if stop_pos < k:
                                    traj = raw_list[: stop_pos + 1]
                                    sel_idxs = raw_list[:stop_pos]
                                else:
                                    traj = raw_list[:k]
                                    sel_idxs = raw_list[:k]
                            else:
                                traj = raw_list[:k]
                                sel_idxs = raw_list[:k]
                        else:
                            ord_t = sample_subset_plackett_luce(scores_ng, k=k, tau=tau)
                            traj = [int(x.item()) for x in ord_t]
                            sel_idxs = traj
                        groups.append((traj, sel_idxs))
                        sel_items = [pool[i] for i in sel_idxs]
                        reward_queries.append((st, sel_items))
                        for it in sel_items:
                            s = str(it.get("source", "unknown"))
                            batch_src[s] = batch_src.get(s, 0) + 1
                    sampled_per_state.append((st, pool, groups))

            # 2. Single batched frozen-forecaster reward pass for all `batch_states * G` selections!
            all_bpbs = service.score_batch(reward_queries)

            # 3. Compute GRPO policy-gradient loss + entropy bonus per state and accumulate grads
            q_cursor = 0
            valid_states_in_batch = 0
            for st, pool, groups in sampled_per_state:
                sid = str(st["state_id"])
                bpb_empty = empty_bpb_map[sid]
                group_bpbs = all_bpbs[q_cursor : q_cursor + group_size]
                q_cursor += group_size

                rewards: List[float] = []
                for (_traj, sel_idxs), bpb_val in zip(groups, group_bpbs):
                    tok_cost = sum(int(pool[i].get("n_tokens", 0)) for i in sel_idxs) / 1000.0
                    rew = (bpb_empty - float(bpb_val)) - float(token_penalty_lambda) * tok_cost
                    rewards.append(rew)

                advs = compute_grpo_group_advantages(rewards)
                batch_rewards.extend(rewards)
                batch_r_stds.append(float(np.std(rewards)))

                if all(abs(a) < 1e-10 for a in advs):
                    continue

                scores = policy.score_candidates(st, pool, grad=True)
                scores_for_pg = (
                    torch.cat([scores, policy.stop_logit.view(1)], dim=0)
                    if enable_stop_token
                    else scores
                )
                pg_terms = []
                for (traj, _sel_idxs), adv in zip(groups, advs):
                    if not traj:
                        continue
                    lp = subset_logprob_plackett_luce(scores_for_pg, traj, tau=tau)
                    pg_terms.append(-float(adv) * lp)
                if not pg_terms:
                    continue

                ent = policy_entropy(scores_for_pg, tau=tau)
                state_loss = (torch.stack(pg_terms).mean() - float(beta_ent) * ent) / max(1, len(b_idxs))
                state_loss.backward()
                batch_ents.append(float(ent.detach().item()))
                valid_states_in_batch += 1

            if valid_states_in_batch > 0:
                torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                optimizer.step()

            states_seen += len(b_idxs)
            log_rec = {
                "epoch": ep + 1,
                "states_seen": states_seen,
                "mean_reward_bpb": round(float(np.mean(batch_rewards)), 6) if batch_rewards else 0.0,
                "mean_group_r_std": round(float(np.mean(batch_r_stds)), 6) if batch_r_stds else 0.0,
                "policy_entropy": round(float(np.mean(batch_ents)), 4) if batch_ents else 0.0,
                "selected_source_mix": batch_src,
                "elapsed_sec": round(time.perf_counter() - t0, 1),
            }
            history.append(log_rec)
            logger.info(
                "[%s ep=%d states=%d] mean_R=%.5f | grp_std=%.5f | H=%.3f | src=%s | %.1fs",
                run_name,
                ep + 1,
                states_seen,
                log_rec["mean_reward_bpb"],
                log_rec["mean_group_r_std"],
                log_rec["policy_entropy"],
                batch_src,
                log_rec["elapsed_sec"],
            )

            # Periodic validation & best checkpointing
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

    # Final validation & export
    final_val = _eval_val("final")
    policy.save(out_dir / "final_policy")
    if float(final_val["gain_over_recent"]["mean"]) > best_gain:
        best_gain = float(final_val["gain_over_recent"]["mean"])
        best_val = final_val
        best_states_seen = states_seen
        policy.save(out_dir / "best_policy")

    summary = {
        "run_name": run_name,
        "model_tag": model_tag,
        "model_id": model_id,
        "adapter_path": adapter_path,
        "policy_model_name": policy_model_name,
        "k": k,
        "group_size": group_size,
        "token_penalty_lambda": token_penalty_lambda,
        "beta_ent": beta_ent,
        "lr": lr,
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
        "final_val": final_val,
        "best_policy_dir": str(out_dir / "best_policy"),
    }
    (out_dir / "grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "grpo_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("GRPO Run %s COMPLETE | best_gain=%.5f bpb -> %s", run_name, best_gain, out_dir)
    service.close()
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Train Arm A GRPO Cross-Encoder Context Selector.")
    p.add_argument("--rl-dir", type=Path, required=True)
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--adapter-path", type=str, default=None)
    p.add_argument("--model-tag", type=str, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--policy-model", type=str, default="BAAI/bge-reranker-base")
    p.add_argument("--init-policy-dir", type=Path, default=None)
    p.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    p.add_argument("--forecaster-batch-size", type=int, default=4)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--tau", type=float, default=1.0)
    p.add_argument("--token-penalty-lambda", type=float, default=0.0)
    p.add_argument("--beta-ent", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch-states", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--max-train-states", type=int, default=800)
    p.add_argument("--max-val-states-per-split", type=int, default=80)
    p.add_argument("--eval-every-states", type=int, default=200)
    p.add_argument("--warm-start-gains", type=Path, default=None)
    p.add_argument("--enable-stop-token", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    train_grpo_context_selector(
        rl_dir=args.rl_dir,
        run_name=args.run_name,
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        model_tag=args.model_tag,
        out_dir=args.out_dir,
        policy_model_name=args.policy_model,
        init_policy_dir=args.init_policy_dir,
        precision=args.precision,
        forecaster_batch_size=args.forecaster_batch_size,
        k=args.k,
        group_size=args.group_size,
        tau=args.tau,
        token_penalty_lambda=args.token_penalty_lambda,
        beta_ent=args.beta_ent,
        lr=args.lr,
        batch_states=args.batch_states,
        epochs=args.epochs,
        max_train_states=args.max_train_states,
        max_val_states_per_split=args.max_val_states_per_split,
        eval_every_states=args.eval_every_states,
        warm_start_gains_path=args.warm_start_gains,
        enable_stop_token=args.enable_stop_token,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
