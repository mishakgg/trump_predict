"""Resumable end-to-end runner for RL Pilot Steps 5, 6 (A1-A4), and Step 7 Confirmation (9B-Base + v1 4B).

Designed to run autonomously in Colab with zero manual intervention:
  - Resumable: every stage checks for its completed JSON summary on Drive and skips if present.
  - Subprocess-isolated: each stage runs in a fresh Python subprocess so GPU VRAM is fully reclaimed.
  - Strict scientific hygiene:
      * A1, A2, A3, A4 use ONLY `rl_train` + `rl_val_chrono` + `rl_val_historical`.
      * A3 warm-start computes singleton gains strictly on `rl_train` (ZERO val leakage!).
      * §4.6 decision gate is evaluated strictly on val BEFORE any locked prospective eval.
      * Step 7 confirms frozen best policies on BOTH `9B-Base` SFT and prior `v1 4B` SFT.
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
    res = subprocess.run(cmd, check=False)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Stage '{label}' failed with exit code {res.returncode} after {dt:.1f}s")
    logger.info("=== DONE: %s (%.1f min) ===", label, dt / 60.0)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _best_val_block(summary: Dict[str, Any]) -> Dict[str, Any]:
    if "best_val" in summary and isinstance(summary["best_val"], dict):
        return summary["best_val"]
    # Fallback for older summaries
    init_v = summary.get("init_val", {})
    fin_v = summary.get("final_val", {})
    ig = float(init_v.get("gain_over_recent", {}).get("mean", -1e9))
    fg = float(fin_v.get("gain_over_recent", {}).get("mean", -1e9))
    return fin_v if fg >= ig else init_v


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Run RL Pilot Steps 5-7 autonomously.")
    p.add_argument("--project-root", type=Path, required=True)
    p.add_argument("--max-train-states", type=int, default=640)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-states", type=int, default=16)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--eval-every-states", type=int, default=320)
    p.add_argument("--val-states-per-split", type=int, default=40)
    p.add_argument("--prosp-states", type=int, default=80)
    p.add_argument("--warm-start-train-states", type=int, default=64)
    p.add_argument("--forecaster-batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    root = args.project_root
    rl_dir = root / "data/rl_pilot"
    runs_dir = rl_dir / "runs"
    eval_dir = rl_dir / "eval"
    ckpts = root / "outputs/checkpoints"
    runs_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    pilot_4b_model = "Qwen/Qwen3.5-4B-Base"
    pilot_4b_adapter = str(ckpts / "v2_pilot_4b_base_4bit_fixed/final_adapter")
    v1_4b_model = "Qwen/Qwen3.5-4B"
    v1_4b_adapter = str(ckpts / "sft_qwen35_4b/final_adapter")
    sft_9b_model = "Qwen/Qwen3.5-9B-Base"
    sft_9b_adapter = str(ckpts / "v2_sft_qwen35_9b_base/best_adapter")

    py = sys.executable

    # ------------------------------------------------------------------
    # Step 6 — Run A1: k=4, lambda=0, no warm start
    # ------------------------------------------------------------------
    a1_dir = runs_dir / "A1_k4"
    a1_sum_path = a1_dir / "grpo_summary.json"
    if not a1_sum_path.exists():
        _run_cmd(
            [
                py, "-m", "slf.rl.train_grpo",
                "--rl-dir", str(rl_dir),
                "--run-name", "A1_k4",
                "--model-id", pilot_4b_model,
                "--adapter-path", pilot_4b_adapter,
                "--model-tag", "4b_pilot",
                "--out-dir", str(a1_dir),
                "--precision", "bf16",
                "--forecaster-batch-size", str(args.forecaster_batch_size),
                "--k", "4",
                "--group-size", str(args.group_size),
                "--token-penalty-lambda", "0.0",
                "--lr", "1e-5",
                "--batch-states", str(args.batch_states),
                "--epochs", str(args.epochs),
                "--max-train-states", str(args.max_train_states),
                "--max-val-states-per-split", str(args.val_states_per_split),
                "--eval-every-states", str(args.eval_every_states),
                "--seed", str(args.seed),
            ],
            "Run A1 (GRPO k=4, lambda=0, no warm start)",
        )
    else:
        logger.info("SKIP A1_k4 (already exists: %s)", a1_sum_path)
    a1_sum = _read_json(a1_sum_path)

    # ------------------------------------------------------------------
    # Step 6 — Run A2: k=8, lambda=0, no warm start
    # ------------------------------------------------------------------
    a2_dir = runs_dir / "A2_k8"
    a2_sum_path = a2_dir / "grpo_summary.json"
    if not a2_sum_path.exists():
        _run_cmd(
            [
                py, "-m", "slf.rl.train_grpo",
                "--rl-dir", str(rl_dir),
                "--run-name", "A2_k8",
                "--model-id", pilot_4b_model,
                "--adapter-path", pilot_4b_adapter,
                "--model-tag", "4b_pilot",
                "--out-dir", str(a2_dir),
                "--precision", "bf16",
                "--forecaster-batch-size", str(args.forecaster_batch_size),
                "--k", "8",
                "--group-size", str(args.group_size),
                "--token-penalty-lambda", "0.0",
                "--lr", "1e-5",
                "--batch-states", str(args.batch_states),
                "--epochs", str(args.epochs),
                "--max-train-states", str(args.max_train_states),
                "--max-val-states-per-split", str(args.val_states_per_split),
                "--eval-every-states", str(args.eval_every_states),
                "--seed", str(args.seed + 1),
            ],
            "Run A2 (GRPO k=8, lambda=0, no warm start)",
        )
    else:
        logger.info("SKIP A2_k8 (already exists: %s)", a2_sum_path)
    a2_sum = _read_json(a2_sum_path)

    # Choose best k from A1 vs A2 on val for Run A3
    a1_gain = float(a1_sum["best_val_gain_over_recent_bpb"])
    a2_gain = float(a2_sum["best_val_gain_over_recent_bpb"])
    best_k = 4 if a1_gain >= a2_gain else 8
    logger.info("A1 (k=4) best_gain=%.5f | A2 (k=8) best_gain=%.5f -> A3 uses best_k=%d", a1_gain, a2_gain, best_k)

    # ------------------------------------------------------------------
    # Train-only singleton gains for clean Run A3 warm start (ZERO val leakage!)
    # ------------------------------------------------------------------
    ws_dir = rl_dir / "diagnostics/4b_pilot_train_warmstart"
    ws_gains_path = ws_dir / "singleton_gains.jsonl"
    if not ws_gains_path.exists():
        _run_cmd(
            [
                py, "-m", "slf.rl.reward",
                "--rl-dir", str(rl_dir),
                "--model-id", pilot_4b_model,
                "--adapter-path", pilot_4b_adapter,
                "--model-tag", "4b_pilot",
                "--precision", "bf16",
                "--batch-size", str(args.forecaster_batch_size),
                "--splits", "rl_train",
                "--max-states-per-split", str(args.warm_start_train_states),
                "--out-dir", str(ws_dir),
            ],
            f"Train-only Singleton Labels ({args.warm_start_train_states} rl_train states) for A3",
        )
    else:
        logger.info("SKIP train-only singletons (already exists: %s)", ws_gains_path)

    # ------------------------------------------------------------------
    # Step 6 — Run A3: best k, lambda=0, warm-started on rl_train singletons
    # ------------------------------------------------------------------
    a3_name = f"A3_warmstart_k{best_k}"
    a3_dir = runs_dir / a3_name
    a3_sum_path = a3_dir / "grpo_summary.json"
    if not a3_sum_path.exists():
        _run_cmd(
            [
                py, "-m", "slf.rl.train_grpo",
                "--rl-dir", str(rl_dir),
                "--run-name", a3_name,
                "--model-id", pilot_4b_model,
                "--adapter-path", pilot_4b_adapter,
                "--model-tag", "4b_pilot",
                "--out-dir", str(a3_dir),
                "--precision", "bf16",
                "--forecaster-batch-size", str(args.forecaster_batch_size),
                "--k", str(best_k),
                "--group-size", str(args.group_size),
                "--token-penalty-lambda", "0.0",
                "--lr", "1e-5",
                "--batch-states", str(args.batch_states),
                "--epochs", str(args.epochs),
                "--max-train-states", str(args.max_train_states),
                "--max-val-states-per-split", str(args.val_states_per_split),
                "--eval-every-states", str(args.eval_every_states),
                "--warm-start-gains", str(ws_gains_path),
                "--seed", str(args.seed + 2),
            ],
            f"Run A3 (GRPO k={best_k}, train-only singleton warm start)",
        )
    else:
        logger.info("SKIP %s (already exists: %s)", a3_name, a3_sum_path)
    a3_sum = _read_json(a3_sum_path)

    # ------------------------------------------------------------------
    # Evaluate §4.6 Decision Gate across A1, A2, A3
    # ------------------------------------------------------------------
    runs_map: Dict[str, Dict[str, Any]] = {"A1_k4": a1_sum, "A2_k8": a2_sum, a3_name: a3_sum}
    best_run_name = max(runs_map.keys(), key=lambda r: float(runs_map[r]["best_val_gain_over_recent_bpb"]))
    best_run_sum = runs_map[best_run_name]
    best_val_blk = _best_val_block(best_run_sum)
    gate_obj = best_val_blk.get("decision_gate", {})
    arm_a_passed = bool(gate_obj.get("passes_gate", False))

    logger.info(
        "=== ARM A DECISION GATE (after A1-A3) === best=%s | gain=%.5f bpb | passes_gate=%s | gate=%s",
        best_run_name,
        float(best_run_sum["best_val_gain_over_recent_bpb"]),
        arm_a_passed,
        json.dumps(gate_obj),
    )

    # ------------------------------------------------------------------
    # Optional Run A4: variable-k (lambda=0.005, STOP token) ONLY if Arm A passes gate
    # ------------------------------------------------------------------
    a4_name = f"A4_vark_k{int(best_run_sum['k'])}"
    a4_dir = runs_dir / a4_name
    a4_sum_path = a4_dir / "grpo_summary.json"
    a4_sum: Optional[Dict[str, Any]] = None
    if arm_a_passed:
        if not a4_sum_path.exists():
            _run_cmd(
                [
                    py, "-m", "slf.rl.train_grpo",
                    "--rl-dir", str(rl_dir),
                    "--run-name", a4_name,
                    "--model-id", pilot_4b_model,
                    "--adapter-path", pilot_4b_adapter,
                    "--model-tag", "4b_pilot",
                    "--out-dir", str(a4_dir),
                    "--init-policy-dir", str(best_run_sum["best_policy_dir"]),
                    "--precision", "bf16",
                    "--forecaster-batch-size", str(args.forecaster_batch_size),
                    "--k", str(int(best_run_sum["k"])),
                    "--group-size", str(args.group_size),
                    "--token-penalty-lambda", "0.005",
                    "--enable-stop-token",
                    "--lr", "1e-5",
                    "--batch-states", str(args.batch_states),
                    "--epochs", "1",
                    "--max-train-states", str(args.max_train_states),
                    "--max-val-states-per-split", str(args.val_states_per_split),
                    "--eval-every-states", str(args.eval_every_states),
                    "--seed", str(args.seed + 3),
                ],
                f"Run A4 (Variable-k lambda=0.005 from {best_run_name})",
            )
        a4_sum = _read_json(a4_sum_path)
        runs_map[a4_name] = a4_sum
    else:
        logger.info("Arm A did NOT pass §4.6 gate (>=0.005 bpb + CI>0 + >=2/3 eras); skipping A4 per plan.")

    # Save formal Gate Verdict BEFORE touching locked prospective split!
    verdict = {
        "best_run_a1_a3": best_run_name,
        "arm_a_passes_gate": arm_a_passed,
        "gate_details": gate_obj,
        "runs_val_summary": {
            rname: {
                "k": int(rsum["k"]),
                "best_val_gain_over_recent_bpb": rsum["best_val_gain_over_recent_bpb"],
                "best_states_seen": rsum.get("best_states_seen"),
                "passes_gate": bool(_best_val_block(rsum).get("decision_gate", {}).get("passes_gate", False)),
                "best_policy_dir": rsum["best_policy_dir"],
            }
            for rname, rsum in runs_map.items()
        },
        "arm_b_recommendation": "PROCEED" if arm_a_passed else "NO_GO (Arm A failed §4.6 gate)",
        "arm_c_recommendation": "OPTIONAL_IF_COMPUTE" if arm_a_passed else "NO_GO (stop RL per §4.6)",
    }
    (eval_dir / "arm_a_gate_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    logger.info("Saved Arm A gate verdict -> %s", eval_dir / "arm_a_gate_verdict.json")

    # Build policy specs for Step 7 Confirmation (all trained policies!)
    policy_specs: List[str] = [
        f"A1_k4={a1_sum['best_policy_dir']}@4",
        f"A2_k8={a2_sum['best_policy_dir']}@8",
        f"{a3_name}={a3_sum['best_policy_dir']}@{int(a3_sum['k'])}",
    ]
    if a4_sum is not None:
        policy_specs.append(f"{a4_name}={a4_sum['best_policy_dir']}@{int(a4_sum['k'])}")

    val_singletons = rl_dir / "diagnostics/4b_pilot/singleton_gains.jsonl"

    # ------------------------------------------------------------------
    # Step 7 Confirmation — Validation (9B-Base SFT + prior v1 4B SFT)
    # ------------------------------------------------------------------
    confirm_jobs: List[Tuple[str, str, str, str, str, List[str], int, Optional[Path], Path]] = [
        # (label, model_id, adapter, tag, precision, splits, max_per_split, singletons, out_json)
        (
            "Step 7 Confirm VAL — 9B-Base SFT",
            sft_9b_model, sft_9b_adapter, "9b_base_sft", "4bit",
            ["rl_val_chrono", "rl_val_historical"], args.val_states_per_split,
            val_singletons, eval_dir / "confirm_val_9b_base.json",
        ),
        (
            "Step 7 Confirm VAL — v1 4B SFT",
            v1_4b_model, v1_4b_adapter, "v1_4b", "bf16",
            ["rl_val_chrono", "rl_val_historical"], args.val_states_per_split,
            val_singletons, eval_dir / "confirm_val_v1_4b.json",
        ),
        (
            "Step 7 Confirm VAL — 4B-Base Pilot (all policies unified)",
            pilot_4b_model, pilot_4b_adapter, "4b_pilot", "bf16",
            ["rl_val_chrono", "rl_val_historical"], args.val_states_per_split,
            val_singletons, eval_dir / "confirm_val_4b_pilot.json",
        ),
        # Final Locked Prospective Confirmation (Mar-Oct 2026 — untouched during all decisions!)
        (
            "Step 7 Confirm PROSPECTIVE LOCKED — 9B-Base SFT",
            sft_9b_model, sft_9b_adapter, "9b_base_sft", "4bit",
            ["rl_prospective_locked"], args.prosp_states,
            None, eval_dir / "confirm_prospective_9b_base.json",
        ),
        (
            "Step 7 Confirm PROSPECTIVE LOCKED — v1 4B SFT",
            v1_4b_model, v1_4b_adapter, "v1_4b", "bf16",
            ["rl_prospective_locked"], args.prosp_states,
            None, eval_dir / "confirm_prospective_v1_4b.json",
        ),
        (
            "Step 7 Confirm PROSPECTIVE LOCKED — 4B-Base Pilot",
            pilot_4b_model, pilot_4b_adapter, "4b_pilot", "bf16",
            ["rl_prospective_locked"], args.prosp_states,
            None, eval_dir / "confirm_prospective_4b_pilot.json",
        ),
    ]

    for label, mid, adp, tag, prec, splits, max_sp, sg_p, out_p in confirm_jobs:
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

    # Write final completion sentinel
    (eval_dir / "RL_STEPS_5_6_7_COMPLETE.json").write_text(
        json.dumps({"status": "COMPLETE", "verdict": verdict, "policy_specs": policy_specs}, indent=2),
        encoding="utf-8",
    )
    logger.info("ALL RL STEPS 5, 6, AND 7 COMPLETE!")


if __name__ == "__main__":
    main()
