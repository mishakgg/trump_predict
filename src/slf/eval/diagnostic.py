"""Zero-cost base-model pre-screen gate across Qwen3.5 (4B, 9B, 27B).

CLI designed for Colab ``00_setup_and_diagnostic.ipynb``:
    ``python -m slf.eval.diagnostic --models 4b 9b 27b --num-speeches 20``

Evaluates base ``Qwen3.5-4B``, ``9B``, and ``27B`` (BF16, vision frozen, non-thinking)
on a genre-balanced sample of held-out speeches across BOTH:
  1. **Style (Unconditional speech-only):**
     ``uncond_bpb``, ``uncond_perplexity``, ``uncond_next_word_top1``, ``uncond_next_word_top5``
  2. **Substance (Context-conditioned forecasting):**
     ``cond_bpb``, ``cond_bpb_delta = cond_bpb - uncond_bpb``, and context-conditioned
     keyword-mention ``brier_score``, ``pr_auc``, ``p@20%``, ``ece`` (plus optional
     topic accuracy / macro-F1 when topic probes are supplied).

Outputs a crisp side-by-side decision table and saves full results to
``outputs/eval/diagnostic_prescreen.json``.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from slf.config import ProjectPaths, QWEN35_MODELS, REPLAY_FRACTIONS
from slf.eval.metrics import (
    brier_score,
    classify_genre_bucket,
    sanitize_for_json,
)
from slf.eval.replay import (
    IncrementalReplayHarness,
    ReplayScorer,
    TorchReplayScorer,
    VLLMReplayScorer,
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def select_stratified_speeches(
    speeches: Sequence[Mapping[str, Any]],
    num_speeches: int = 20,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically select up to ``num_speeches`` balanced across RALLY and NON_RALLY_SPOKEN."""
    if num_speeches <= 0 or not speeches:
        return []
    if len(speeches) <= num_speeches:
        return [dict(s) for s in speeches]

    rng = random.Random(seed)
    rallies = [dict(s) for s in speeches if classify_genre_bucket(s.get("genre")) == "RALLY"]
    non_rallies = [
        dict(s) for s in speeches if classify_genre_bucket(s.get("genre")) != "RALLY"
    ]
    rng.shuffle(rallies)
    rng.shuffle(non_rallies)

    target_rally = min(len(rallies), num_speeches // 2)
    target_non = min(len(non_rallies), num_speeches - target_rally)

    # Top up from whichever bucket still has surplus
    selected = rallies[:target_rally] + non_rallies[:target_non]
    if len(selected) < num_speeches:
        rem = num_speeches - len(selected)
        leftover = rallies[target_rally:] + non_rallies[target_non:]
        selected.extend(leftover[:rem])

    selected.sort(key=lambda s: str(s.get("speech_timestamp_utc") or s.get("doc_id") or ""))
    return selected


def filter_keyword_tasks_for_speeches(
    keyword_tasks: Sequence[Mapping[str, Any]],
    selected_speeches: Sequence[Mapping[str, Any]],
    max_tasks_fallback: int = 400,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Return keyword tasks matching selected speech ``doc_id``s (with deterministic fallback)."""
    if not keyword_tasks:
        return []
    doc_ids = {str(s.get("doc_id", "")) for s in selected_speeches if s.get("doc_id")}
    matched = [dict(t) for t in keyword_tasks if str(t.get("doc_id", "")) in doc_ids]
    if matched:
        return matched
    # Fallback if doc_ids differ or speeches are synthetic
    rng = random.Random(seed)
    pool = [dict(t) for t in keyword_tasks]
    if len(pool) <= max_tasks_fallback:
        return pool
    return rng.sample(pool, k=max_tasks_fallback)


def evaluate_model_diagnostic(
    model_key: str,
    scorer: ReplayScorer,
    speeches: Sequence[Mapping[str, Any]],
    keyword_tasks: Sequence[Mapping[str, Any]],
    *,
    replay_fractions: Sequence[float] = tuple(REPLAY_FRACTIONS),
    scoring_mode: str = "yes_no_logodds",
) -> Dict[str, Any]:
    """Run Style (unconditional) + Substance (context-conditioned) diagnostic for one model."""
    spec = QWEN35_MODELS.get(model_key)
    harness = IncrementalReplayHarness(
        scorer=scorer,
        replay_fractions=replay_fractions,
        scoring_mode=scoring_mode,
    )

    # 1. Style: unconditional speech-only scoring (no context_header)
    uncond_eval = harness.evaluate_speeches(speeches, include_context=False)
    uncond_ov = uncond_eval["by_genre"].get("OVERALL", {})

    # 2. Substance (A): context-conditioned speech scoring (with context_header)
    cond_eval = harness.evaluate_speeches(speeches, include_context=True)
    cond_ov = cond_eval["by_genre"].get("OVERALL", {})

    uncond_bpb = uncond_ov.get("bits_per_byte")
    cond_bpb = cond_ov.get("bits_per_byte")
    cond_bpb_delta = (
        float(cond_bpb - uncond_bpb)
        if (uncond_bpb is not None and cond_bpb is not None)
        else None
    )

    # 3. Substance (B): context-conditioned keyword forecasting
    kw_eval = (
        harness.evaluate_keywords(keyword_tasks, include_bins=False)
        if keyword_tasks
        else {"status": "empty", "by_genre": {"OVERALL": {"n": 0}}}
    )
    kw_ov = kw_eval.get("by_genre", {}).get("OVERALL", {})

    # Compute base-rate reference Brier over the exact same tasks for lift comparison
    base_rate_brier: Optional[float] = None
    if keyword_tasks:
        br_probs = [float(t.get("historical_base_rate", 0.5)) for t in keyword_tasks]
        br_labels = [int(t["label"]) for t in keyword_tasks]
        base_rate_brier = brier_score(br_probs, br_labels)

    kw_brier = kw_ov.get("brier_score")
    kw_brier_lift = (
        float(base_rate_brier - kw_brier)
        if (base_rate_brier is not None and kw_brier is not None)
        else None
    )

    speech_perf = cond_eval.get("performance", {})
    kw_perf = kw_eval.get("performance", {}) if isinstance(kw_eval, dict) else {}

    summary = {
        "model_key": model_key,
        "hf_id": spec.hf_id if spec else scorer.model_name,
        "params_b": spec.params_b if spec else None,
        # Style metrics
        "uncond_bpb": uncond_bpb,
        "uncond_perplexity": uncond_ov.get("perplexity"),
        "uncond_next_word_top1": uncond_ov.get("next_word_top1"),
        "uncond_next_word_top5": uncond_ov.get("next_word_top5"),
        # Substance metrics
        "cond_bpb": cond_bpb,
        "cond_perplexity": cond_ov.get("perplexity"),
        "cond_bpb_delta": cond_bpb_delta,
        "cond_next_word_top1": cond_ov.get("next_word_top1"),
        "cond_next_word_top5": cond_ov.get("next_word_top5"),
        "keyword_brier": kw_brier,
        "keyword_base_rate_brier": base_rate_brier,
        "keyword_brier_lift_vs_base_rate": kw_brier_lift,
        "keyword_log_loss": kw_ov.get("log_loss"),
        "keyword_ece": kw_ov.get("ece"),
        "keyword_pr_auc": kw_ov.get("pr_auc"),
        "keyword_p20": (kw_ov.get("precision_at_k") or {}).get("p@20%"),
        # Real-time viability
        "speech_tokens_per_sec": speech_perf.get("tokens_per_sec"),
        "keyword_mean_latency_ms": kw_perf.get("mean_latency_ms"),
    }

    return {
        "summary": summary,
        "unconditional_speech_eval": uncond_eval,
        "conditional_speech_eval": cond_eval,
        "keyword_eval": kw_eval,
    }


def _fmt(val: Optional[float], spec: str = ".4f", signed: bool = False) -> str:
    if val is None:
        return "N/A"
    fmt_spec = f"+{spec}" if signed else spec
    return format(val, fmt_spec)


def format_decision_table(model_results: Mapping[str, Mapping[str, Any]]) -> str:
    """Render a crisp side-by-side Style vs Substance decision table across 4B -> 9B -> 27B."""
    headers = [
        "Model",
        "Params",
        "Uncond BPB",
        "Cond BPB",
        "Ctx ΔBPB",
        "Top-1",
        "Top-5",
        "KW Brier",
        "KW PR-AUC",
        "KW P@20%",
        "Tok/s",
        "KW ms",
    ]
    rows: List[List[str]] = []
    for key, res in model_results.items():
        s = res["summary"]
        rows.append(
            [
                f"Qwen3.5-{key.upper()}",
                f"{s['params_b']:.1f}B" if s.get("params_b") is not None else "?",
                _fmt(s.get("uncond_bpb"), ".4f"),
                _fmt(s.get("cond_bpb"), ".4f"),
                _fmt(s.get("cond_bpb_delta"), ".4f", signed=True),
                _fmt(s.get("uncond_next_word_top1"), ".3f"),
                _fmt(s.get("uncond_next_word_top5"), ".3f"),
                _fmt(s.get("keyword_brier"), ".4f"),
                _fmt(s.get("keyword_pr_auc"), ".4f"),
                _fmt(s.get("keyword_p20"), ".4f"),
                _fmt(s.get("speech_tokens_per_sec"), ".1f"),
                _fmt(s.get("keyword_mean_latency_ms"), ".1f"),
            ]
        )

    widths = [
        max(len(headers[col]), *(len(r[col]) for r in rows)) if rows else len(headers[col])
        for col in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    header_line = "| " + " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers))) + " |"

    lines = [sep, header_line, sep]
    for r in rows:
        lines.append(
            "| "
            + " | ".join(
                (r[c].ljust(widths[c]) if c == 0 else r[c].rjust(widths[c]))
                for c in range(len(headers))
            )
            + " |"
        )
    lines.append(sep)
    return "\n".join(lines)


def summarize_scale_decision(model_results: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute Style vs Substance scaling deltas across ordered models (4b -> 9b -> 27b)."""
    ordered = [k for k in ("4b", "9b", "27b") if k in model_results]
    for k in model_results:
        if k not in ordered:
            ordered.append(k)

    transitions: List[Dict[str, Any]] = []
    for a, b in zip(ordered, ordered[1:]):
        sa = model_results[a]["summary"]
        sb = model_results[b]["summary"]
        style_bpb_gain = (
            float(sa["uncond_bpb"] - sb["uncond_bpb"])
            if sa.get("uncond_bpb") is not None and sb.get("uncond_bpb") is not None
            else None
        )
        substance_brier_gain = (
            float(sa["keyword_brier"] - sb["keyword_brier"])
            if sa.get("keyword_brier") is not None and sb.get("keyword_brier") is not None
            else None
        )
        substance_prauc_gain = (
            float(sb["keyword_pr_auc"] - sa["keyword_pr_auc"])
            if sa.get("keyword_pr_auc") is not None and sb.get("keyword_pr_auc") is not None
            else None
        )
        transitions.append(
            {
                "from": a,
                "to": b,
                "style_uncond_bpb_reduction": style_bpb_gain,
                "substance_keyword_brier_reduction": substance_brier_gain,
                "substance_keyword_pr_auc_gain": substance_prauc_gain,
            }
        )

    recommendation = (
        "Inspect both Style (Uncond BPB reduction) and Substance (Context ΔBPB + Keyword "
        "Brier/PR-AUC gain): proceed with full 4B/9B/27B SFT arms if 9B→27B shows clear "
        "Substance lift; if Substance plateaus by 9B, prioritize Arm 3 (Retrieval) & Arm 4 (RL) "
        "compute budget alongside the single 27B SFT anchor."
    )
    if transitions:
        last = transitions[-1]
        brier_gain = last.get("substance_keyword_brier_reduction")
        bpb_gain = last.get("style_uncond_bpb_reduction")
        if brier_gain is not None and brier_gain >= 0.015:
            recommendation = (
                f"Strong Substance scaling detected ({last['from']}→{last['to']} Brier "
                f"-{brier_gain:.4f}): commit full 27B BF16 LoRA SFT anchor (Arm 5) AND "
                "benchmark against 9B SFT + Retrieval (Arm 3) / RL (Arm 4)."
            )
        elif brier_gain is not None and bpb_gain is not None and bpb_gain > 0.02 and brier_gain < 0.005:
            recommendation = (
                f"Style scales ({last['from']}→{last['to']} BPB -{bpb_gain:.4f}) while "
                f"zero-shot Substance is flat (Brier Δ={brier_gain:+.4f}): consider a 10%-data "
                "mini-SFT check before finalizing 27B vs 9B+RL compute allocation."
            )

    return {
        "evaluated_models": ordered,
        "transitions": transitions,
        "recommendation": recommendation,
    }


def run_diagnostic_with_scorers(
    model_scorers: Mapping[str, Callable[[], ReplayScorer]],
    speeches: Sequence[Mapping[str, Any]],
    keyword_tasks: Sequence[Mapping[str, Any]],
    *,
    num_speeches: int = 20,
    seed: int = 42,
    output_path: Optional[Path] = None,
    scoring_mode: str = "yes_no_logodds",
) -> Dict[str, Any]:
    """Run sequential pre-screen diagnostic across model factories, freeing VRAM between models."""
    selected_speeches = select_stratified_speeches(speeches, num_speeches=num_speeches, seed=seed)
    selected_kw_tasks = filter_keyword_tasks_for_speeches(
        keyword_tasks, selected_speeches, seed=seed
    )

    genre_counts = {
        "RALLY": sum(
            1 for s in selected_speeches if classify_genre_bucket(s.get("genre")) == "RALLY"
        ),
        "NON_RALLY_SPOKEN": sum(
            1 for s in selected_speeches if classify_genre_bucket(s.get("genre")) != "RALLY"
        ),
    }

    model_results: Dict[str, Any] = {}
    for model_key, factory in model_scorers.items():
        scorer = factory()
        try:
            model_results[model_key] = evaluate_model_diagnostic(
                model_key=model_key,
                scorer=scorer,
                speeches=selected_speeches,
                keyword_tasks=selected_kw_tasks,
                scoring_mode=scoring_mode,
            )
        finally:
            scorer.close()

    table_str = format_decision_table(model_results)
    decision = summarize_scale_decision(model_results)

    report = {
        "num_speeches_selected": len(selected_speeches),
        "selected_speech_genres": genre_counts,
        "num_keyword_tasks_selected": len(selected_kw_tasks),
        "decision_table": table_str,
        "scale_decision": decision,
        "models": model_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as f:
            json.dump(sanitize_for_json(report), f, indent=2)

    return report


def _make_scorer_factory(
    model_key: str,
    backend: str,
    max_seq_len: int,
    gpu_memory_utilization: float,
) -> Callable[[], ReplayScorer]:
    spec = QWEN35_MODELS[model_key]

    def _factory() -> ReplayScorer:
        if backend == "vllm":
            return VLLMReplayScorer(
                model_id=spec.hf_id,
                dtype="bfloat16",
                max_model_len=max_seq_len,
                gpu_memory_utilization=gpu_memory_utilization,
            )
        return TorchReplayScorer(
            model_id=spec.hf_id,
            dtype="bfloat16",
            max_seq_len=max_seq_len,
        )

    return _factory


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Zero-cost base-model diagnostic pre-screen across Qwen3.5 (4B, 9B, 27B)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=tuple(QWEN35_MODELS.keys()),
        default=["4b", "9b", "27b"],
        help="Qwen3.5 model sizes to evaluate sequentially.",
    )
    parser.add_argument(
        "--num-speeches",
        type=int,
        default=20,
        help="Number of genre-stratified held-out speeches to evaluate.",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
        help="Evaluation split (default: val for zero-leakage model selection).",
    )
    parser.add_argument(
        "--backend",
        choices=("vllm", "torch"),
        default="vllm",
        help="Inference backend (vllm with prefix caching or HuggingFace PyTorch BF16).",
    )
    parser.add_argument(
        "--scoring-mode",
        choices=("yes_no_logodds", "json"),
        default="yes_no_logodds",
        help="Keyword probability extraction method.",
    )
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.88)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    paths = ProjectPaths(root=args.root.resolve()) if args.root else ProjectPaths()
    paths.ensure_dirs()

    speech_path = paths.sft_val_path if args.split == "val" else paths.eval_prospective_path
    kw_path = (
        paths.keyword_tasks_val_path if args.split == "val" else paths.keyword_tasks_test_path
    )

    speeches = _load_jsonl(speech_path)
    if not speeches:
        raise FileNotFoundError(f"No speeches found at {speech_path}")
    kw_tasks = _load_jsonl(kw_path)

    factories = {
        key: _make_scorer_factory(
            model_key=key,
            backend=args.backend,
            max_seq_len=args.max_seq_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
        for key in args.models
    }

    out_path = args.output_path or (paths.eval_dir / "diagnostic_prescreen.json")
    report = run_diagnostic_with_scorers(
        model_scorers=factories,
        speeches=speeches,
        keyword_tasks=kw_tasks,
        num_speeches=args.num_speeches,
        seed=args.seed,
        output_path=out_path,
        scoring_mode=args.scoring_mode,
    )

    print("\n=== Qwen3.5 Base-Model Diagnostic Gate (Style vs Substance) ===")
    print(
        f"Speeches: {report['num_speeches_selected']} "
        f"(RALLY={report['selected_speech_genres']['RALLY']}, "
        f"NON_RALLY_SPOKEN={report['selected_speech_genres']['NON_RALLY_SPOKEN']}) | "
        f"Keyword tasks: {report['num_keyword_tasks_selected']}"
    )
    print(report["decision_table"])
    print(f"\nScale Recommendation: {report['scale_decision']['recommendation']}")
    print(f"Saved full diagnostic JSON to {out_path}")


if __name__ == "__main__":
    main()
