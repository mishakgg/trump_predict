"""Resumable End-to-End Runner for Arm A v2 (Enriched 5-Source Pools + Direct-9B Feature-Fused Hybrid GRPO).

Runs completely autonomously on L4 GPU (~5.3 hours, ~14.5 CUs total):
  1. True 9B-Base SFT Singleton Diagnostic & Baselines (including Hybrid Recent+Embed) on v2 val pool
  2. Multi-Genre Train-Only 9B-Base SFT Singleton Labels (96 rl_train states, ZERO val leakage)
  3. Three Direct-9B-Base SFT GRPO Runs (FeatureFusedCrossEncoderPolicy + ListNet KL Warm-Start):
       - V2_free_k8       (anchor_recent_k=0, k=8)
       - V2_hybrid_2r6rl  (anchor_recent_k=2 freshest social + 6 RL slots)
       - V2_hybrid_4r4rl  (anchor_recent_k=4 freshest social + 4 RL slots)
  4. Formal §4.6 Decision Gate Check + Cross-Model Confirmation (`9B-Base` SFT + `v1 4B` SFT)
     on BOTH validation AND locked `Mar-Oct 2026` prospective splits (including ListNet-only ablation!).
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _run_cmd(cmd: List[str], label: str) -> None:
    logger.info("=== START: %s ===", label)
    logger.info("CMD: %s", " ".join(cmd))
    t0 = time.perf_counter()
    import os
    env = os.environ.copy()
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    res = subprocess.run(cmd, check=False, env=env)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with exit code {res.returncode} after {dt:.1f}s")
    logger.info("=== DONE: %s (%.1f min) ===", label, dt / 60.0)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Run Arm A v2 Optimized RL Context Selection autonomously.")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--rl-dir", type=Path, default=None, help="RL dataset + runs dir (default: <root>/data/rl_v2)")
    p.add_argument("--stop-after", choices=["baselines", "train", "val", "all"], default="all",
                   help="`val` stops before the locked prospective speeches are scored")
    p.add_argument("--max-train-states", type=int, default=288)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-states", type=int, default=16)
    p.add_argument("--group-size", type=int, default=6)
    p.add_argument("--eval-every-states", type=int, default=144)
    p.add_argument("--val-states-per-split", type=int, default=40)
    p.add_argument("--prosp-states", type=int, default=80)
    p.add_argument("--warm-start-train-states", type=int, default=96)
    p.add_argument("--forecaster-batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = args.project_root
    rl_dir = args.rl_dir or root / "data/rl_v2"
    runs_dir = rl_dir / "runs"
    eval_dir = rl_dir / "eval"
    ckpts = root / "outputs/checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    sft_9b_model = "Qwen/Qwen3.5-9B-Base"
    sft_9b_adapter = str(ckpts / "v2_sft_qwen35_9b_base/best_adapter")
    v1_4b_model = "Qwen/Qwen3.5-4B"
    v1_4b_adapter = str(ckpts / "sft_qwen35_4b/final_adapter")
    py = sys.executable

    # ------------------------------------------------------------------
    # Stage 1: True 9B-Base SFT Val Singleton Diagnostic + v2 Baselines
    # ------------------------------------------------------------------
    val_diag_dir = rl_dir / "diagnostics/9b_base_val"
    val_gains_p = val_diag_dir / "singleton_gains.jsonl"
    if not val_gains_p.exists():
        _run_cmd(
            [
                py, "-m", "slf.rl.reward",
                "--rl-dir", str(rl_dir),
                "--model-id", sft_9b_model,
                "--adapter-path", sft_9b_adapter,
                "--model-tag", "9b_base_v2",
                "--precision", "4bit",
                "--batch-size", str(args.forecaster_batch_size),
                "--splits", "rl_val_chrono", "rl_val_historical",
                "--max-states-per-split", str(args.val_states_per_split),
                "--out-dir", str(val_diag_dir),
            ],
            "Stage 1a: True 9B-Base SFT Val Singleton Diagnostic (5-source v2 pool)",
        )
    else:
        logger.info("SKIP Stage 1a (already exists: %s)", val_gains_p)

    base_v2_9b_p = eval_dir / "baselines_v2_9b_base.json"
    if not base_v2_9b_p.exists():
        _run_cmd(
            [
                py, "-m", "slf.rl.eval",
                "--rl-dir", str(rl_dir),
                "--model-id", sft_9b_model,
                "--adapter-path", sft_9b_adapter,
                "--model-tag", "9b_base_v2",
                "--precision", "4bit",
                "--batch-size", str(args.forecaster_batch_size),
                "--splits", "rl_val_chrono", "rl_val_historical",
                "--max-states-per-split", str(args.val_states_per_split),
                "--ks", "4", "8",
                "--singleton-gains", str(val_gains_p),
                "--out", str(base_v2_9b_p),
            ],
            "Stage 1b: 9B-Base SFT v2 Baselines (incl. Hybrid Recent+Embed & True 9B Oracle)",
        )
    else:
        logger.info("SKIP Stage 1b (already exists: %s)", base_v2_9b_p)

    if args.stop_after == "baselines":
        return

    # ------------------------------------------------------------------
    # Stage 2: Direct 9B-Base SFT Train-Only Singleton Labels (ZERO val leakage!)
    # ------------------------------------------------------------------
    ws_dir = rl_dir / "diagnostics/9b_base_train_ws"
    ws_gains_p = ws_dir / "singleton_gains.jsonl"
    if not ws_gains_p.exists():
        _run_cmd(
            [
                py, "-m", "slf.rl.reward",
                "--rl-dir", str(rl_dir),
                "--model-id", sft_9b_model,
                "--adapter-path", sft_9b_adapter,
                "--model-tag", "9b_base_v2",
                "--precision", "4bit",
                "--batch-size", str(args.forecaster_batch_size),
                "--splits", "rl_train",
                "--max-states-per-split", str(args.warm_start_train_states),
                "--out-dir", str(ws_dir),
            ],
            f"Stage 2: Direct 9B-Base SFT Train-Only Singletons ({args.warm_start_train_states} multi-genre states)",
        )
    else:
        logger.info("SKIP Stage 2 (already exists: %s)", ws_gains_p)

    # ------------------------------------------------------------------
    # Stage 3: Three Direct-9B-Base SFT Feature-Fused GRPO Runs
    # ------------------------------------------------------------------
    run_configs = [
        ("V2_free_k8", 0, args.seed),
        ("V2_hybrid_2r6rl", 2, args.seed + 1),
        ("V2_hybrid_4r4rl", 4, args.seed + 2),
    ]
    summaries: Dict[str, Dict[str, Any]] = {}
    for rname, anchor_k, rseed in run_configs:
        rdir = runs_dir / rname
        rsum_p = rdir / "grpo_summary.json"
        if not rsum_p.exists():
            _run_cmd(
                [
                    py, "-m", "slf.rl.train_grpo_v2",
                    "--rl-dir", str(rl_dir),
                    "--run-name", rname,
                    "--model-id", sft_9b_model,
                    "--adapter-path", sft_9b_adapter,
                    "--model-tag", "9b_base_v2",
                    "--out-dir", str(rdir),
                    "--precision", "4bit",
                    "--forecaster-batch-size", str(args.forecaster_batch_size),
                    "--k", "8",
                    "--anchor-recent-k", str(anchor_k),
                    "--group-size", str(args.group_size),
                    "--tau", "0.70",
                    "--adv-noise-floor", "0.0005",
                    "--beta-ent", "0.005",
                    "--lr-backbone", "1e-5",
                    "--lr-head", "3e-3",
                    "--batch-states", "4",
                    "--epochs", str(args.epochs),
                    "--max-train-states", str(args.max_train_states),
                    "--max-val-states-per-split", str(args.val_states_per_split),
                    "--eval-every-states", str(args.eval_every_states),
                    "--warm-start-gains", str(ws_gains_p),
                    "--warm-start-epochs", "5",
                    "--freeze-backbone",
                    "--seed", str(rseed),
                ],
                f"Stage 3: Direct-9B Feature-Fused GRPO ({rname}, anchor={anchor_k})",
            )
        else:
            logger.info("SKIP %s (already exists: %s)", rname, rsum_p)
        summaries[rname] = _read_json(rsum_p)

    # Record formal v2 §4.6 gate verdict BEFORE touching locked prospective!
    best_rname = max(summaries.keys(), key=lambda r: float(summaries[r]["best_val_gain_over_recent_bpb"]))
    best_sum = summaries[best_rname]
    gate_obj = best_sum.get("best_val", {}).get("decision_gate", {})
    verdict = {
        "version": "arm_a_v2",
        "best_run": best_rname,
        "passes_gate": bool(gate_obj.get("passes_gate", False)),
        "gate_details": gate_obj,
        "runs_summary": {
            rn: {
                "anchor_recent_k": int(rs["anchor_recent_k"]),
                "init_gain": rs["init_val"]["gain_over_recent"]["mean"],
                "after_warmstart_gain": (rs.get("after_warmstart_val") or {}).get("gain_over_recent", {}).get("mean"),
                "best_val_gain_over_recent_bpb": rs["best_val_gain_over_recent_bpb"],
                "best_states_seen": rs.get("best_states_seen"),
                "passes_gate": bool(rs.get("best_val", {}).get("decision_gate", {}).get("passes_gate", False)),
            }
            for rn, rs in summaries.items()
        },
    }
    (eval_dir / "arm_a_v2_gate_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    logger.info("Saved Arm A v2 gate verdict -> %s", eval_dir / "arm_a_v2_gate_verdict.json")

    if args.stop_after == "train":
        return

    # Build unified policy checkpoint list (all 3 best GRPO policies + ListNet-only ablation of winner!)
    policy_specs = [
        f"{rn}={summaries[rn]['best_policy_dir']}@8" for rn in summaries
    ]
    ws_winner_dir = runs_dir / best_rname / "warmstart_policy"
    if ws_winner_dir.exists():
        policy_specs.append(f"{best_rname}_listnet_only={ws_winner_dir}@8")

    # ------------------------------------------------------------------
    # Stage 4: Full Cross-Model Confirmation (Val + Locked Prospective!)
    # ------------------------------------------------------------------
    confirm_jobs: List[Tuple[str, str, str, str, str, List[str], int, Optional[Path], Path]] = [
        (
            "Stage 4a: Confirm V2 VAL — 9B-Base SFT",
            sft_9b_model, sft_9b_adapter, "9b_base_v2", "4bit",
            ["rl_val_chrono", "rl_val_historical"], args.val_states_per_split,
            val_gains_p, eval_dir / "confirm_v2_val_9b_base.json",
        ),
        (
            "Stage 4b: Confirm V2 VAL — v1 4B SFT",
            v1_4b_model, v1_4b_adapter, "v1_4b_v2", "bf16",
            ["rl_val_chrono", "rl_val_historical"], args.val_states_per_split,
            val_gains_p, eval_dir / "confirm_v2_val_v1_4b.json",
        ),
        (
            "Stage 4c: Confirm V2 PROSPECTIVE LOCKED — 9B-Base SFT",
            sft_9b_model, sft_9b_adapter, "9b_base_v2", "4bit",
            ["rl_prospective_locked"], args.prosp_states,
            None, eval_dir / "confirm_v2_prospective_9b_base.json",
        ),
        (
            "Stage 4d: Confirm V2 PROSPECTIVE LOCKED — v1 4B SFT",
            v1_4b_model, v1_4b_adapter, "v1_4b_v2", "bf16",
            ["rl_prospective_locked"], args.prosp_states,
            None, eval_dir / "confirm_v2_prospective_v1_4b.json",
        ),
    ]

    for label, mid, adp, tag, prec, splits, max_sp, sg_p, out_p in confirm_jobs:
        if args.stop_after == "val" and "rl_prospective_locked" in splits:
            continue
        if out_p.exists():
            logger.info("SKIP %s (already exists: %s)", label, out_p)
            continue
        cmd = [
            py, "-m", "slf.rl.eval",
            "--rl-dir", str(rl_dir),
            "--model-id", mid,
            "--adapter-path", adp,
            "--model-tag", tag,
            "--precision", prec,
            "--batch-size", str(args.forecaster_batch_size),
            "--splits", *splits,
            "--max-states-per-split", str(max_sp),
            "--ks", "4", "8",
            "--policy-ckpts", *policy_specs,
            "--out", str(out_p),
        ]
        if sg_p is not None and sg_p.exists():
            cmd.extend(["--singleton-gains", str(sg_p)])
        _run_cmd(cmd, label)

    if args.stop_after == "val":
        return
    (eval_dir / "RL_V2_COMPLETE.json").write_text(
        json.dumps({"status": "COMPLETE", "verdict": verdict, "policy_specs": policy_specs}, indent=2),
        encoding="utf-8",
    )
    logger.info("ALL ARM A V2 RUNS & CONFIRMATIONS COMPLETE!")


if __name__ == "__main__":
    main()
