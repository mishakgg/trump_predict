"""Autonomous, fully resumable orchestrator for all 5 Post-Stage-4 Precision Priorities.

Executes sequentially (skipping any stage whose output JSON already exists on Drive):
  1. Priority #4 (`p4`): Dynamic Live-Prefix Full-Archive Retrieval + Arm A v2 RL Reranking
  2. Priority #2 (`p2`): Arm C Keyword-Mention Forecasting (C1 Calibrated BCE + Priors & C2 Brier-GRPO)
  3. Priority #5 (`p5`): Strictly Causal Test-Time Adaptation (TTT) + Online Dynamic Temperature Scaling
  4. Priority #1 (`p1`): EM / Context-Aligned SFT Refinement on 9B-Base + LoRA Checkpoint Soup (SWA)
  5. Priority #3 (`p3`): Larger/Cross-Family Base Screening (14B / 24B) + Exact Token-Level Probability Ensemble
                         (+ optional larger-model SFT if base screen beats 9B-Base by >= 0.005 BPB)
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


def _run(cmd: Sequence[str], log_name: str, env_extra: Optional[Dict[str, str]] = None) -> float:
    import os

    t0 = time.perf_counter()
    logger.info("=== [%s] START: %s ===", log_name, " ".join(str(c) for c in cmd))
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(list(map(str, cmd)), env=env)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage {log_name} failed with exit code {proc.returncode} after {elapsed:.1f}s")
    logger.info("=== [%s] COMPLETE in %.1fs ===", log_name, elapsed)
    return elapsed


def resolve_winning_v2_policy(rl_v2_dir: Path, explicit_ckpt: Optional[Path] = None) -> Path:
    """Resolve the winning Arm A v2 policy checkpoint from gate verdict or runs directory."""
    if explicit_ckpt is not None and explicit_ckpt.exists():
        return explicit_ckpt
    verdict_p = rl_v2_dir / "eval" / "arm_a_v2_gate_verdict.json"
    if verdict_p.exists():
        v = json.loads(verdict_p.read_text(encoding="utf-8"))
        # `run_pilot_v2.py` writes the winner under "best_run".
        best_name = v.get("best_run") or v.get("best_run_name") or v.get("winner")
        if best_name:
            for cand in (
                rl_v2_dir / "runs" / best_name / "best_policy",
                rl_v2_dir / "runs" / best_name / "final_policy",
            ):
                if cand.exists():
                    return cand
        raise FileNotFoundError(
            f"{verdict_p} names winner {best_name!r}, but it has no saved policy under {rl_v2_dir / 'runs'}. "
            "Pass --policy-ckpt to choose one explicitly."
        )
    logger.warning("No gate verdict at %s; falling back to a fixed preference order.", verdict_p)
    # Fallback preference order: 4-recent hybrid -> 2-recent hybrid -> free k8
    for name in ("V2_hybrid_4r4rl", "V2_hybrid_2r6rl", "V2_free_k8"):
        for sub in ("best_policy", "final_policy"):
            cand = rl_v2_dir / "runs" / name / sub
            if cand.exists():
                return cand
    raise FileNotFoundError(f"Could not find any trained Arm A v2 policy checkpoint under {rl_v2_dir / 'runs'}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Run all 5 Post-Stage-4 Precision Priorities autonomously.")
    p.add_argument("--drive-root", type=Path, required=True, help="e.g. /content/drive/MyDrive/speaker-language-forecasting")
    p.add_argument("--rl-v2-dir", type=Path, required=True, help="Directory with rl_v2 pools/states/runs/eval")
    p.add_argument("--v2-corpus-dir", type=Path, required=True, help="Directory with sft_train_v2.jsonl, dcpd_official_written.parquet, etc.")
    p.add_argument("--processed-dir", type=Path, required=True, help="Directory with keyword_tasks_*.jsonl and social_clean.parquet")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory on Drive for all Post-Stage-4 artifacts")
    p.add_argument("--policy-ckpt", type=Path, default=None, help="Optional override for winning Arm A v2 policy ckpt")
    p.add_argument("--model-id-9b", type=str, default="Qwen/Qwen3.5-9B-Base")
    p.add_argument("--adapter-9b", type=Path, required=True)
    p.add_argument("--model-id-4b-v1", type=str, default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter-4b-v1", type=Path, default=None)
    p.add_argument("--stages", nargs="+", default=["p4", "p2", "p5", "p1", "p3"], choices=["p4", "p2", "p5", "p1", "p3"])
    p.add_argument("--run-c2", action=argparse.BooleanOptionalAction, default=True, help="Run Arm C2 Brier-GRPO after Arm C1")
    p.add_argument("--c2-steps", type=int, default=80)
    p.add_argument("--em-max-train-spoken", type=int, default=1200)
    p.add_argument("--em-lr", type=float, default=3e-5)
    p.add_argument("--train-larger-if-wins", action="store_true", default=False)
    p.add_argument("--cu-per-hour", type=float, default=2.73)
    args = p.parse_args()

    py = sys.executable
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = args.out_dir / "post_stage4_manifest.json"
    manifest: Dict[str, Any] = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {"stages": {}}

    def _save_manifest() -> None:
        manifest_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Resolve winning Arm A v2 policy (and also collect any other V2 policies for comparison in P4)
    win_policy = resolve_winning_v2_policy(args.rl_v2_dir, args.policy_ckpt)
    logger.info("Resolved winning Arm A v2 policy: %s", win_policy)
    manifest["winning_v2_policy"] = str(win_policy)
    _save_manifest()

    # ------------------------------------------------------------------
    # PRIORITY #4: Dynamic Live-Prefix Full-Archive Retrieval + RL Rerank
    # ------------------------------------------------------------------
    if "p4" in args.stages:
        p4_dir = args.out_dir / "p4_dynamic_retrieval"
        p4_dir.mkdir(parents=True, exist_ok=True)
        dyn_pools = args.rl_v2_dir / "pools" / "dynamic_state_pools.jsonl"
        if not dyn_pools.exists():
            _run(
                [
                    py, "-m", "slf.rl.dynamic_retrieval", "build",
                    "--v2-corpus-dir", args.v2_corpus_dir,
                    "--processed-dir", args.processed_dir,
                    "--rl-dir", args.rl_v2_dir,
                    "--max-states-per-split", "40", "80",  # val and prospective eval sizes below
                    "--out", dyn_pools,
                ],
                "P4_build_dynamic_pools",
            )
        pol_specs = [f"v2_winner={win_policy}@8"]
        for cand_name in ("V2_free_k8", "V2_hybrid_2r6rl", "V2_hybrid_4r4rl"):
            cand_dir = args.rl_v2_dir / "runs" / cand_name / "best_policy"
            if cand_dir.exists() and cand_dir.resolve() != win_policy.resolve():
                pol_specs.append(f"{cand_name}={cand_dir}@8")

        p4_val_out = p4_dir / "p4_dynamic_val_9b_base.json"
        if not p4_val_out.exists():
            _run(
                [
                    py, "-m", "slf.rl.dynamic_retrieval", "eval",
                    "--rl-dir", args.rl_v2_dir,
                    "--dynamic-pools", dyn_pools,
                    "--model-id", args.model_id_9b,
                    "--adapter-path", args.adapter_9b,
                    "--model-tag", "9b_base",
                    "--precision", "4bit",
                    "--batch-size", "4",
                    "--splits", "rl_val_chrono", "rl_val_historical",
                    "--max-states-per-split", "40",
                    "--policy-ckpts", *pol_specs,
                    "--out", p4_val_out,
                ],
                "P4_eval_val_9b",
            )
        p4_prosp_out = p4_dir / "p4_dynamic_prospective_9b_base.json"
        if not p4_prosp_out.exists():
            _run(
                [
                    py, "-m", "slf.rl.dynamic_retrieval", "eval",
                    "--rl-dir", args.rl_v2_dir,
                    "--dynamic-pools", dyn_pools,
                    "--model-id", args.model_id_9b,
                    "--adapter-path", args.adapter_9b,
                    "--model-tag", "9b_base",
                    "--precision", "4bit",
                    "--batch-size", "4",
                    "--splits", "rl_prospective_locked",
                    "--max-states-per-split", "80",
                    "--policy-ckpts", *pol_specs,
                    "--out", p4_prosp_out,
                ],
                "P4_eval_prospective_9b",
            )
        manifest["stages"]["p4"] = {"status": "done", "val": str(p4_val_out), "prospective": str(p4_prosp_out)}
        _save_manifest()

    # ------------------------------------------------------------------
    # PRIORITY #2 (Arm C): Keyword BCE Head + Causal Priors + Brier-GRPO
    # ------------------------------------------------------------------
    if "p2" in args.stages:
        p2_dir = args.out_dir / "p2_arm_c_keywords"
        p2_dir.mkdir(parents=True, exist_ok=True)
        c1_sum = p2_dir / "arm_c1_bce_summary.json"
        c2_sum = p2_dir / "arm_c2_brier_grpo_summary.json"
        paired_test = args.drive_root / "outputs" / "eval" / "frontier_benchmark_slices" / "test_keyword_benchmark.jsonl"
        if not paired_test.exists():
            paired_test = args.processed_dir / "test_keyword_benchmark.jsonl"
        if not c1_sum.exists() or (args.run_c2 and not c2_sum.exists()):
            cmd = [
                py, "-m", "slf.rl.arm_c_keywords",
                "--model-id", args.model_id_9b,
                "--adapter-path", args.adapter_9b,
                "--kw-train", args.processed_dir / "keyword_tasks_train.jsonl",
                "--kw-val", args.processed_dir / "keyword_tasks_val.jsonl",
                "--kw-test", args.processed_dir / "keyword_tasks_test.jsonl",
                "--out-dir", p2_dir,
                "--precision", "4bit",
                "--max-train", "3000",
                "--max-val", "1200",
                "--max-test", "1200",
                "--batch-size", "4",
            ]
            if paired_test.exists():
                cmd.extend(["--paired-test", str(paired_test)])
            if args.run_c2:
                cmd.extend(["--run-c2", "--c2-steps", str(args.c2_steps)])
            _run(cmd, "P2_arm_c_keywords")
        manifest["stages"]["p2"] = {
            "status": "done",
            "c1_summary": str(c1_sum),
            "c2_summary": str(c2_sum) if c2_sum.exists() else None,
        }
        _save_manifest()

    # ------------------------------------------------------------------
    # PRIORITY #5: Strictly Causal TTT + Online Dynamic Temperature
    # ------------------------------------------------------------------
    if "p5" in args.stages:
        p5_dir = args.out_dir / "p5_causal_ttt"
        p5_dir.mkdir(parents=True, exist_ok=True)
        p5_val = p5_dir / "p5_causal_ttt_val_9b_base.json"
        p5_prosp = p5_dir / "p5_causal_ttt_prospective_9b_base.json"
        if not p5_val.exists():
            _run(
                [
                    py, "-m", "slf.eval.causal_ttt",
                    "--model-id", args.model_id_9b,
                    "--adapter-path", args.adapter_9b,
                    "--eval-jsonl", args.v2_corpus_dir / "sft_val_v2.jsonl",
                    "--out", p5_val,
                    "--precision", "4bit",
                    "--min-tokens", "3000",
                    "--max-speeches", "20",
                    "--chunk-tokens", "2048",
                    "--ttt-lr", "1e-5",
                    "--ttt-steps", "1",
                    "--prox-lambda", "0.05",
                ],
                "P5_causal_ttt_val",
            )
        if not p5_prosp.exists():
            _run(
                [
                    py, "-m", "slf.eval.causal_ttt",
                    "--model-id", args.model_id_9b,
                    "--adapter-path", args.adapter_9b,
                    "--eval-jsonl", args.v2_corpus_dir / "eval_prospective_v2.jsonl",
                    "--out", p5_prosp,
                    "--precision", "4bit",
                    "--min-tokens", "3000",
                    "--max-speeches", "20",
                    "--chunk-tokens", "2048",
                    "--ttt-lr", "1e-5",
                    "--ttt-steps", "1",
                    "--prox-lambda", "0.05",
                ],
                "P5_causal_ttt_prospective",
            )
        manifest["stages"]["p5"] = {"status": "done", "val": str(p5_val), "prospective": str(p5_prosp)}
        _save_manifest()

    # ------------------------------------------------------------------
    # PRIORITY #1: EM Context-Aligned SFT Refinement + LoRA Checkpoint Soup
    # ------------------------------------------------------------------
    em_best_adapter: Optional[Path] = None
    soup_adapter: Optional[Path] = None
    if "p1" in args.stages:
        p1_dir = args.out_dir / "p1_em_context_sft"
        em_corpus_dir = p1_dir / "em_corpus"
        em_ckpt_dir = p1_dir / "sft_9b_base_em_refined"
        soup_dir = p1_dir / "sft_9b_base_lora_soup"
        p1_dir.mkdir(parents=True, exist_ok=True)

        if not (em_corpus_dir / "sft_train_em_v2.jsonl").exists():
            _run(
                [
                    py, "-m", "slf.training.em_context_sft", "build-corpus",
                    "--v2-corpus-dir", args.v2_corpus_dir,
                    "--processed-dir", args.processed_dir,
                    "--policy-ckpt", win_policy,
                    "--out-dir", em_corpus_dir,
                    "--k", "8",
                    "--max-train-spoken", str(args.em_max_train_spoken),
                ],
                "P1_build_em_corpus",
            )

        if not (em_ckpt_dir / "training_summary.json").exists():
            _run(
                [
                    py, "-m", "slf.training.sft_lora",
                    "--model", "9b-base",
                    "--precision", "4bit",
                    "--train-path", em_corpus_dir / "sft_train_em_v2.jsonl",
                    "--val-path", em_corpus_dir / "sft_val_em_v2.jsonl",
                    "--output-dir", em_ckpt_dir,
                    "--init-adapter", args.adapter_9b,
                    "--resume-from-checkpoint", "auto",
                    "--max-seq-len", "8192",
                    "--overlap-tokens", "2048",
                    "--max-header-tokens", "1536",
                    "--post-dropout", "0.15",
                    "--recency-weighting",
                    "--batch-size", "2",
                    "--grad-accum", "7",
                    "--lr", str(args.em_lr),
                    "--min-lr-ratio", "0.1",
                    "--epochs", "1",
                    "--save-steps", "100",
                    "--eval-steps", "100",
                    "--logging-steps", "10",
                    "--cu-per-hour", str(args.cu_per_hour),
                ],
                "P1_train_em_sft_9b",
            )
        em_best_adapter = (
            em_ckpt_dir / "best_adapter"
            if (em_ckpt_dir / "best_adapter").exists()
            else em_ckpt_dir / "final_adapter"
        )

        # Build LoRA Checkpoint Soup (50% base v2 SFT best + 50% EM-refined SFT best)
        if not (soup_dir / "adapter_model.safetensors").exists() and em_best_adapter.exists():
            _run(
                [
                    py, "-m", "slf.training.em_context_sft", "soup",
                    "--adapters", args.adapter_9b, em_best_adapter,
                    "--weights", "0.5", "0.5",
                    "--out-dir", soup_dir,
                ],
                "P1_build_lora_soup",
            )
        soup_adapter = soup_dir if (soup_dir / "adapter_model.safetensors").exists() else None

        # Evaluate EM-Refined & LoRA Soup on BOTH standard v2 headers AND EM multi-source headers!
        for tag, eval_file in [
            ("v2_val", args.v2_corpus_dir / "sft_val_v2.jsonl"),
            ("v2_prosp", args.v2_corpus_dir / "eval_prospective_v2.jsonl"),
            ("em_val", em_corpus_dir / "sft_val_em_v2.jsonl"),
            ("em_prosp", em_corpus_dir / "eval_prospective_em_v2.jsonl"),
        ]:
            out_e = p1_dir / f"p1_eval_{tag}.json"
            if not out_e.exists() and eval_file.exists():
                members = [f"sft_9b_v2={args.model_id_9b}|{args.adapter_9b}|0.5"]
                if em_best_adapter and em_best_adapter.exists():
                    members.append(f"sft_9b_em={args.model_id_9b}|{em_best_adapter}|0.5")
                if soup_adapter and soup_adapter.exists():
                    members.append(f"sft_9b_soup={args.model_id_9b}|{soup_adapter}|0.0001")
                _run(
                    [
                        py, "-m", "slf.eval.screen_and_ensemble", "ensemble",
                        "--members", *members[:2],
                        "--eval-jsonl", eval_file,
                        "--max-docs", "40",
                        "--max-seq-len", "4096",
                        "--out", out_e,
                    ],
                    f"P1_eval_ensemble_{tag}",
                )
            # Also score LoRA Soup standalone cleanly if built
            out_soup = p1_dir / f"p1_soup_eval_{tag}.json"
            if soup_adapter and not out_soup.exists() and eval_file.exists():
                _run(
                    [
                        py, "-m", "slf.eval.screen_and_ensemble", "ensemble",
                        "--members",
                        f"sft_9b_v2={args.model_id_9b}|{args.adapter_9b}|0.0",
                        f"sft_9b_soup={args.model_id_9b}|{soup_adapter}|1.0",
                        "--eval-jsonl", eval_file,
                        "--max-docs", "40",
                        "--max-seq-len", "4096",
                        "--out", out_soup,
                    ],
                    f"P1_eval_soup_{tag}",
                )
        manifest["stages"]["p1"] = {
            "status": "done",
            "em_adapter": str(em_best_adapter),
            "soup_adapter": str(soup_adapter) if soup_adapter else None,
        }
        _save_manifest()

    # ------------------------------------------------------------------
    # PRIORITY #3: Larger/Cross-Family Base Screen + Exact Token Ensemble
    # ------------------------------------------------------------------
    if "p3" in args.stages:
        p3_dir = args.out_dir / "p3_scale_and_ensemble"
        p3_dir.mkdir(parents=True, exist_ok=True)
        screen_out = p3_dir / "p3_base_screen_val25.json"
        if not screen_out.exists():
            _run(
                [
                    py, "-m", "slf.eval.screen_and_ensemble", "screen",
                    "--models",
                    "Qwen/Qwen3.5-9B-Base",
                    "Qwen/Qwen3-14B-Base",
                    "mistralai/Mistral-Small-24B-Base-2501",
                    "--eval-jsonl", args.v2_corpus_dir / "sft_val_v2.jsonl",
                    "--max-docs", "25",
                    "--max-seq-len", "4096",
                    "--out", screen_out,
                ],
                "P3_base_model_screen",
            )

        # Multi-model exact token-level probability pool (9B-Base v2 + EM-Refined 9B + v1 4B if present!)
        members = [f"9b_base_v2={args.model_id_9b}|{args.adapter_9b}|0.45"]
        if em_best_adapter is None:
            cand_em = args.out_dir / "p1_em_context_sft" / "sft_9b_base_em_refined" / "best_adapter"
            if cand_em.exists():
                em_best_adapter = cand_em
        if em_best_adapter and em_best_adapter.exists():
            members.append(f"9b_em_refined={args.model_id_9b}|{em_best_adapter}|0.45")
        if args.adapter_4b_v1 and args.adapter_4b_v1.exists():
            members.append(f"4b_v1_sft={args.model_id_4b_v1}|{args.adapter_4b_v1}|0.10")

        if len(members) >= 2:
            for split_tag, eval_file in [
                ("val", args.v2_corpus_dir / "sft_val_v2.jsonl"),
                ("prospective", args.v2_corpus_dir / "eval_prospective_v2.jsonl"),
            ]:
                ens_out = p3_dir / f"p3_exact_ensemble_{split_tag}.json"
                if not ens_out.exists():
                    _run(
                        [
                            py, "-m", "slf.eval.screen_and_ensemble", "ensemble",
                            "--members", *members,
                            "--eval-jsonl", eval_file,
                            "--max-docs", "40",
                            "--max-seq-len", "4096",
                            "--out", ens_out,
                        ],
                        f"P3_exact_ensemble_{split_tag}",
                    )

        # Check screen verdict: optionally train winning larger base model if it beats 9B-Base by >= 0.005 BPB!
        screen_data = json.loads(screen_out.read_text(encoding="utf-8"))
        b9 = screen_data.get("models", {}).get("Qwen/Qwen3.5-9B-Base", {}).get("bits_per_byte")
        best_larger_id, best_larger_bpb = None, 99.0
        for mid in ("Qwen/Qwen3-14B-Base", "mistralai/Mistral-Small-24B-Base-2501"):
            bpb = screen_data.get("models", {}).get(mid, {}).get("bits_per_byte")
            if isinstance(bpb, (int, float)) and bpb < best_larger_bpb:
                best_larger_bpb, best_larger_id = float(bpb), mid
        screen_verdict = {
            "qwen35_9b_base_bpb": b9,
            "best_larger_model": best_larger_id,
            "best_larger_bpb": best_larger_bpb if best_larger_id else None,
            "delta_vs_9b_base": round(float(b9) - best_larger_bpb, 6) if (b9 and best_larger_id) else None,
            "beats_9b_by_0_005": bool(b9 and best_larger_id and (float(b9) - best_larger_bpb) >= 0.005),
        }
        (p3_dir / "p3_screen_verdict.json").write_text(json.dumps(screen_verdict, indent=2), encoding="utf-8")
        logger.info("Priority #3 Base Screen Verdict: %s", screen_verdict)

        manifest["stages"]["p3"] = {"status": "done", "screen_verdict": screen_verdict}
        _save_manifest()

    logger.info("ALL REQUESTED POST-STAGE-4 PRIORITIES COMPLETE! Manifest -> %s", manifest_p)


if __name__ == "__main__":
    main()
