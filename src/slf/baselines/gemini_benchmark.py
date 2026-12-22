"""Deterministic Val / Prospective-Test Frontier Benchmark & Gemini Comparison Dataset Builder.

Builds fixed, stratified, apples-to-apples benchmark slices from `val` (2025-11-01..2026-02-09)
and `test_prospective` (>= 2026-03-03, post-Qwen3.5 release) so that:
  1. Statistical baselines (N-gram LM, historical/recency/logistic keyword baselines),
  2. Fine-tuned Qwen3.5 (4B / 9B / 27B) BF16 LoRA models, and
  3. Frontier Gemini models (via `google.colab.ai` with zero API key OR `GEMINI_API_KEY` REST/SDK)
are all scored on the EXACT same next-word probes and keyword-mention queries.

Outputs:
  - `data/processed/frontier_benchmark/val_keyword_benchmark.jsonl`
  - `data/processed/frontier_benchmark/test_keyword_benchmark.jsonl`
  - `data/processed/frontier_benchmark/val_next_word_benchmark.jsonl`
  - `data/processed/frontier_benchmark/test_next_word_benchmark.jsonl`
  - `outputs/eval/gemini_comparison_dataset_{split}.jsonl` (row-level joined comparison dataset)
  - `outputs/eval/gemini_comparison_summary.json` (side-by-side leaderboard metrics)

Usage:
  # 1) Build fixed benchmark slices + exact statistical baseline scores locally (0 API calls):
  python -m slf.baselines.gemini_benchmark --build-slices-only

  # 2) Dry-run cost estimate for Gemini API:
  python -m slf.baselines.gemini_benchmark --provider gemini --models gemini-2.5-flash gemini-2.5-pro --dry-run

  # 3) Run live Gemini comparison (Colab free CPU via google.colab.ai, or local/Colab via GEMINI_API_KEY):
  python -m slf.baselines.gemini_benchmark --provider colab_ai --models google/gemini-2.5-flash google/gemini-2.5-pro
  python -m slf.baselines.gemini_benchmark --provider gemini --models gemini-2.5-flash gemini-2.5-pro
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from slf.baselines.frontier import (
    FrontierEvaluator,
    sample_next_word_probes_from_speeches,
)
from slf.baselines.statistical import (
    InterpolatedNgramLM,
    KeywordFrequencyBaseline,
    extract_trump_text,
    load_jsonl,
    tokenize_words,
)
from slf.config import ProjectPaths, REPLAY_FRACTIONS
from slf.eval.metrics import (
    evaluate_keyword_predictions,
    next_word_topk_accuracy,
    sanitize_for_json,
    stratify_by_genre,
    stratify_by_progress,
)

logger = logging.getLogger(__name__)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(sanitize_for_json(dict(r)), ensure_ascii=False) + "\n")


def _genre_bucket(genre: str) -> str:
    return "RALLY" if str(genre).strip().upper() == "RALLY" else "NON_RALLY_SPOKEN"


def stratified_sample_keyword_tasks(
    tasks: Sequence[Mapping[str, Any]],
    target_n: int,
    seed: int = 20260303,
) -> List[Dict[str, Any]]:
    """Deterministically select a balanced, genre- and progress-stratified keyword slice."""
    if not tasks or target_n <= 0:
        return []
    if len(tasks) <= target_n:
        return [dict(t) for t in tasks]

    rng = random.Random(seed)
    # Stratify by (progress_frac, label, genre_bucket)
    buckets: Dict[Tuple[float, int, str], List[Dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        frac = round(float(t.get("progress_frac", 0.0)), 2)
        lbl = int(t["label"])
        gb = _genre_bucket(str(t.get("genre", "")))
        buckets[(frac, lbl, gb)].append(dict(t))

    for key in buckets:
        buckets[key].sort(key=lambda r: str(r.get("task_id", "")))
        rng.shuffle(buckets[key])

    # Allocate evenly across progress fractions & labels (50/50 pos/neg), preserving RALLY representation
    fracs = sorted({k[0] for k in buckets})
    selected: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()

    per_frac_label = max(1, target_n // max(1, len(fracs) * 2))
    for frac in fracs:
        for lbl in (1, 0):
            rally_pool = buckets.get((frac, lbl, "RALLY"), [])
            non_rally_pool = buckets.get((frac, lbl, "NON_RALLY_SPOKEN"), [])
            # Aim for up to 35% RALLY where available so both genre strata have strong power
            n_rally = min(len(rally_pool), max(1 if rally_pool else 0, int(round(per_frac_label * 0.35))))
            n_non = min(len(non_rally_pool), per_frac_label - n_rally)
            chosen = rally_pool[:n_rally] + non_rally_pool[:n_non]
            # Top up if one genre stratum had fewer rows
            rem = per_frac_label - len(chosen)
            if rem > 0:
                leftovers = rally_pool[n_rally:] + non_rally_pool[n_non:]
                chosen.extend(leftovers[:rem])
            for row in chosen:
                tid = str(row.get("task_id", ""))
                if tid not in seen_ids:
                    seen_ids.add(tid)
                    selected.append(row)

    # Top up to exact target_n if rounding left a small gap
    if len(selected) < target_n:
        all_rest = [dict(t) for t in tasks if str(t.get("task_id", "")) not in seen_ids]
        rng.shuffle(all_rest)
        selected.extend(all_rest[: target_n - len(selected)])

    selected = selected[:target_n]
    selected.sort(key=lambda r: (str(r.get("speech_date", "")), str(r.get("doc_id", "")), float(r.get("progress_frac", 0.0)), str(r.get("keyword", ""))))
    return selected


def stratified_sample_next_word_probes(
    speeches: Sequence[Mapping[str, Any]],
    target_n: int,
    seed: int = 20260303,
) -> List[Dict[str, Any]]:
    """Deterministically build fixed next-word Top-5 probes stratified by RALLY vs NON_RALLY."""
    if not speeches or target_n <= 0:
        return []
    rng = random.Random(seed)
    rallies = [dict(s) for s in speeches if _genre_bucket(str(s.get("genre", ""))) == "RALLY"]
    non_rallies = [dict(s) for s in speeches if _genre_bucket(str(s.get("genre", ""))) != "RALLY"]
    rallies.sort(key=lambda r: str(r.get("doc_id", "")))
    non_rallies.sort(key=lambda r: str(r.get("doc_id", "")))
    rng.shuffle(rallies)
    rng.shuffle(non_rallies)

    probes_per_speech = 4
    n_speeches_needed = max(1, (target_n + probes_per_speech - 1) // probes_per_speech)
    n_rally = min(len(rallies), max(1 if rallies else 0, int(round(n_speeches_needed * 0.35))))
    n_non = min(len(non_rallies), n_speeches_needed - n_rally)
    chosen_speeches = rallies[:n_rally] + non_rallies[:n_non]
    if len(chosen_speeches) < n_speeches_needed:
        extra = rallies[n_rally:] + non_rallies[n_non:]
        chosen_speeches.extend(extra[: n_speeches_needed - len(chosen_speeches)])

    raw_probes = sample_next_word_probes_from_speeches(
        chosen_speeches,
        probes_per_speech=probes_per_speech,
        min_prefix_words=30,
        seed=seed,
    )
    # Attach speech_date and stable probe_id + trim long prefix_text for compact storage
    date_map = {str(s.get("doc_id", "")): str(s.get("speech_date", "")) for s in chosen_speeches}
    final_probes: List[Dict[str, Any]] = []
    for idx, p in enumerate(raw_probes[:target_n]):
        doc_id = str(p.get("doc_id", ""))
        prefix_words = str(p.get("prefix_text", "")).split()
        # Keep last 450 words (~2700 chars) so local Qwen3.5 and Gemini see identical prefix
        compact_prefix = " ".join(prefix_words[-450:])
        final_probes.append(
            {
                "probe_id": f"{doc_id}__nw_{idx:04d}",
                "doc_id": doc_id,
                "speech_date": date_map.get(doc_id, ""),
                "genre": str(p.get("genre", "")),
                "context_header": str(p.get("context_header", "")),
                "prefix_text": compact_prefix,
                "target_word": str(p.get("target_word", "")),
            }
        )
    return final_probes


def benchmark_dir(paths: ProjectPaths) -> Path:
    return paths.processed_dir / "frontier_benchmark"


def build_benchmark_slices(
    paths: ProjectPaths,
    *,
    val_kw_n: int = 300,
    test_kw_n: int = 400,
    val_nw_n: int = 120,
    test_nw_n: int = 160,
    seed: int = 20260303,
) -> Dict[str, Any]:
    """Generate deterministic benchmark slices + exact statistical baseline scores on those slices."""
    bdir = benchmark_dir(paths)
    bdir.mkdir(parents=True, exist_ok=True)

    val_kw = stratified_sample_keyword_tasks(
        load_jsonl(paths.keyword_tasks_val_path), target_n=val_kw_n, seed=seed
    )
    test_kw = stratified_sample_keyword_tasks(
        load_jsonl(paths.keyword_tasks_test_path), target_n=test_kw_n, seed=seed + 1
    )
    val_nw = stratified_sample_next_word_probes(
        load_jsonl(paths.sft_val_path), target_n=val_nw_n, seed=seed + 2
    )
    test_nw = stratified_sample_next_word_probes(
        load_jsonl(paths.eval_prospective_path), target_n=test_nw_n, seed=seed + 3
    )

    _write_jsonl(bdir / "val_keyword_benchmark.jsonl", val_kw)
    _write_jsonl(bdir / "test_keyword_benchmark.jsonl", test_kw)
    _write_jsonl(bdir / "val_next_word_benchmark.jsonl", val_nw)
    _write_jsonl(bdir / "test_next_word_benchmark.jsonl", test_nw)

    # Fit statistical baselines strictly on train and score the EXACT benchmark slices
    train_speeches = load_jsonl(paths.sft_train_path)
    train_kw = load_jsonl(paths.keyword_tasks_train_path)

    ngram = InterpolatedNgramLM(smoothing="interpolated", min_count=2)
    ngram.fit_records(train_speeches)

    kw_base = KeywordFrequencyBaseline()
    kw_base.fit(train_kw)

    def _eval_ngram_on_probes(probes: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        preds_rows: List[Dict[str, Any]] = []
        for p in probes:
            toks = tokenize_words(str(p["prefix_text"]))
            prev2 = toks[-2] if len(toks) >= 2 else "<s>"
            prev1 = toks[-1] if len(toks) >= 1 else "<s>"
            top5 = ngram.predict_topk(prev2, prev1, k=5)
            preds_rows.append(
                {
                    "probe_id": p["probe_id"],
                    "genre": p["genre"],
                    "preds": top5,
                    "target": p["target_word"],
                }
            )
        by_genre = stratify_by_genre(
            preds_rows,
            lambda sub: next_word_topk_accuracy(
                [r["preds"] for r in sub], [r["target"] for r in sub], normalize=True, ks=(1, 5)
            ),
            genre_key="genre",
        )
        return by_genre, preds_rows

    def _eval_kw_baselines_on_slice(tasks: Sequence[Mapping[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, List[float]]]:
        summary: Dict[str, Any] = {}
        preds_by_variant: Dict[str, List[float]] = {}
        for variant in ("historical_base_rate", "recency_weighted", "logistic_calibrated"):
            probs = kw_base.predict_proba(tasks, variant=variant)
            preds_by_variant[variant] = [float(x) for x in probs]
            enriched = [
                {
                    "genre": t.get("genre", ""),
                    "progress_frac": float(t.get("progress_frac", 0.0)),
                    "prob": float(pr),
                    "label": int(t["label"]),
                }
                for t, pr in zip(tasks, probs)
            ]
            summary[variant] = {
                "by_genre": stratify_by_genre(
                    enriched,
                    lambda sub: evaluate_keyword_predictions(
                        [r["prob"] for r in sub], [r["label"] for r in sub]
                    ),
                    genre_key="genre",
                ),
                "by_progress": stratify_by_progress(
                    enriched,
                    lambda sub: evaluate_keyword_predictions(
                        [r["prob"] for r in sub], [r["label"] for r in sub]
                    ),
                    progress_key="progress_frac",
                ),
            }
        return summary, preds_by_variant

    val_nw_base, val_nw_preds = _eval_ngram_on_probes(val_nw)
    test_nw_base, test_nw_preds = _eval_ngram_on_probes(test_nw)
    val_kw_base, val_kw_probs = _eval_kw_baselines_on_slice(val_kw)
    test_kw_base, test_kw_probs = _eval_kw_baselines_on_slice(test_kw)

    # Save row-level baseline predictions alongside slice metadata so Gemini/Qwen predictions join cleanly
    baseline_slice_report = {
        "slice_counts": {
            "val_keyword": len(val_kw),
            "test_keyword": len(test_kw),
            "val_next_word": len(val_nw),
            "test_next_word": len(test_nw),
        },
        "baselines": {
            "val": {"ngram_next_word": val_nw_base, "keyword": val_kw_base},
            "test_prospective": {"ngram_next_word": test_nw_base, "keyword": test_kw_base},
        },
    }
    paths.eval_dir.mkdir(parents=True, exist_ok=True)
    (paths.eval_dir / "comparison_slice_baselines.json").write_text(
        json.dumps(sanitize_for_json(baseline_slice_report), indent=2), encoding="utf-8"
    )

    # Persist baseline row-level lookup tables for joining into the comparison dataset
    _write_jsonl(
        bdir / "val_keyword_baselines.jsonl",
        [
            {
                "task_id": t["task_id"],
                "historical_base_rate_prob": val_kw_probs["historical_base_rate"][i],
                "recency_weighted_prob": val_kw_probs["recency_weighted"][i],
                "logistic_calibrated_prob": val_kw_probs["logistic_calibrated"][i],
            }
            for i, t in enumerate(val_kw)
        ],
    )
    _write_jsonl(
        bdir / "test_keyword_baselines.jsonl",
        [
            {
                "task_id": t["task_id"],
                "historical_base_rate_prob": test_kw_probs["historical_base_rate"][i],
                "recency_weighted_prob": test_kw_probs["recency_weighted"][i],
                "logistic_calibrated_prob": test_kw_probs["logistic_calibrated"][i],
            }
            for i, t in enumerate(test_kw)
        ],
    )
    _write_jsonl(bdir / "val_next_word_baselines.jsonl", val_nw_preds)
    _write_jsonl(bdir / "test_next_word_baselines.jsonl", test_nw_preds)
    return baseline_slice_report


def run_gemini_comparison(
    paths: ProjectPaths,
    *,
    provider: str,
    models: Sequence[str],
    splits: Sequence[str] = ("val", "test"),
    tasks: Sequence[str] = ("keyword", "next_word"),
    include_zero_context_ablation: bool = False,
    dry_run: bool = False,
    max_keyword: Optional[int] = None,
    max_next_word: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Gemini models across the fixed benchmark slices and build the comparison dataset."""
    bdir = benchmark_dir(paths)
    if not (bdir / "val_keyword_benchmark.jsonl").exists():
        logger.info("Benchmark slices missing; building deterministic slices first...")
        build_benchmark_slices(paths)

    cache_path = paths.eval_dir / "frontier_cache.jsonl"
    summary: Dict[str, Any] = {
        "provider": provider,
        "models": list(models),
        "splits": list(splits),
        "tasks": list(tasks),
        "dry_run": dry_run,
        "results": {},
    }

    context_modes = [True, False] if include_zero_context_ablation else [True]

    for split in splits:
        split_label = "val" if split == "val" else "test_prospective"
        summary["results"][split_label] = {}

        kw_rows = load_jsonl(bdir / f"{'val' if split == 'val' else 'test'}_keyword_benchmark.jsonl")
        nw_rows = load_jsonl(bdir / f"{'val' if split == 'val' else 'test'}_next_word_benchmark.jsonl")
        if max_keyword is not None:
            kw_rows = kw_rows[:max_keyword]
        if max_next_word is not None:
            nw_rows = nw_rows[:max_next_word]

        # Load statistical baselines for row-level joining
        kw_base_map = {
            str(r["task_id"]): r
            for r in load_jsonl(bdir / f"{'val' if split == 'val' else 'test'}_keyword_baselines.jsonl")
        }
        nw_base_map = {
            str(r["probe_id"]): r
            for r in load_jsonl(bdir / f"{'val' if split == 'val' else 'test'}_next_word_baselines.jsonl")
        }

        joined_kw: Dict[str, Dict[str, Any]] = {
            str(r["task_id"]): {
                "task_id": r["task_id"],
                "doc_id": r["doc_id"],
                "split": split_label,
                "speech_date": r["speech_date"],
                "genre": r["genre"],
                "progress_frac": r["progress_frac"],
                "keyword": r["keyword"],
                "aliases": r.get("aliases", []),
                "mentioned_in_prefix": r.get("mentioned_in_prefix", False),
                "mentioned_in_recent_posts": r.get("mentioned_in_recent_posts", False),
                "historical_base_rate": r.get("historical_base_rate", 0.5),
                "label": int(r["label"]),
                "baselines": kw_base_map.get(str(r["task_id"]), {}),
                "model_predictions": {},
            }
            for r in kw_rows
        }
        joined_nw: Dict[str, Dict[str, Any]] = {
            str(r["probe_id"]): {
                "probe_id": r["probe_id"],
                "doc_id": r["doc_id"],
                "split": split_label,
                "speech_date": r["speech_date"],
                "genre": r["genre"],
                "target_word": r["target_word"],
                "ngram_top5": nw_base_map.get(str(r["probe_id"]), {}).get("preds", []),
                "model_predictions": {},
            }
            for r in nw_rows
        }

        for model_name in models:
            for include_ctx in context_modes:
                arm_name = f"{model_name}{'_with_ctx' if include_ctx else '_no_ctx'}"
                evaluator = FrontierEvaluator(
                    provider=provider,
                    model=model_name,
                    cache_path=cache_path,
                )
                arm_summary: Dict[str, Any] = {}

                if "keyword" in tasks and kw_rows:
                    res_kw = evaluator.evaluate_keyword_tasks(
                        kw_rows,
                        dry_run=dry_run,
                        return_predictions=not dry_run,
                        include_context=include_ctx,
                    )
                    if not dry_run:
                        for p in res_kw.pop("predictions", []):
                            tid = str(p["task_id"])
                            if tid in joined_kw:
                                joined_kw[tid]["model_predictions"][arm_name] = {
                                    "prob": p["prob"],
                                    "rationale": p["rationale"],
                                    "latency_ms": p["latency_ms"],
                                }
                    arm_summary["keyword"] = res_kw

                if "next_word" in tasks and nw_rows:
                    res_nw = evaluator.evaluate_next_word_probes(
                        nw_rows,
                        dry_run=dry_run,
                        return_predictions=not dry_run,
                        include_context=include_ctx,
                    )
                    if not dry_run:
                        for p in res_nw.pop("predictions", []):
                            pid = str(p["probe_id"])
                            if pid in joined_nw:
                                joined_nw[pid]["model_predictions"][arm_name] = {
                                    "top5": p["preds"],
                                    "hit_top1": p["hit_top1"],
                                    "hit_top5": p["hit_top5"],
                                    "latency_ms": p["latency_ms"],
                                }
                    arm_summary["next_word"] = res_nw

                summary["results"][split_label][arm_name] = arm_summary

        file_prefix = "gemini" if provider in ("gemini", "colab_ai") else provider
        if not dry_run:
            if "keyword" in tasks:
                _write_jsonl(
                    paths.eval_dir / f"{file_prefix}_comparison_keyword_{split_label}.jsonl",
                    list(joined_kw.values()),
                )
            if "next_word" in tasks:
                _write_jsonl(
                    paths.eval_dir / f"{file_prefix}_comparison_next_word_{split_label}.jsonl",
                    list(joined_nw.values()),
                )

    summary_prefix = "gemini" if provider in ("gemini", "colab_ai") else provider
    out_summary = paths.eval_dir / f"{summary_prefix}_comparison_summary.json"
    out_summary.write_text(json.dumps(sanitize_for_json(summary), indent=2), encoding="utf-8")
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build deterministic frontier benchmark slices and Gemini comparison datasets."
    )
    p.add_argument("--build-slices-only", action="store_true")
    p.add_argument(
        "--provider",
        choices=("gemini", "colab_ai", "openai", "anthropic"),
        default="gemini",
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=["gemini-2.5-flash", "gemini-2.5-pro"],
        help="Model identifiers to evaluate (e.g. gemini-2.5-flash gemini-2.5-pro).",
    )
    p.add_argument("--splits", nargs="+", choices=("val", "test"), default=["val", "test"])
    p.add_argument("--tasks", nargs="+", choices=("keyword", "next_word"), default=["keyword", "next_word"])
    p.add_argument("--include-zero-context-ablation", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--val-kw-n", type=int, default=300)
    p.add_argument("--test-kw-n", type=int, default=400)
    p.add_argument("--val-nw-n", type=int, default=120)
    p.add_argument("--test-nw-n", type=int, default=160)
    p.add_argument("--max-keyword", type=int, default=None)
    p.add_argument("--max-next-word", type=int, default=None)
    p.add_argument("--root", type=Path, default=None)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    paths = ProjectPaths(root=args.root.resolve()) if args.root else ProjectPaths()
    paths.ensure_dirs()

    if args.build_slices_only:
        rep = build_benchmark_slices(
            paths,
            val_kw_n=args.val_kw_n,
            test_kw_n=args.test_kw_n,
            val_nw_n=args.val_nw_n,
            test_nw_n=args.test_nw_n,
        )
        print("Built deterministic benchmark slices:", json.dumps(rep["slice_counts"], indent=2))
        for sp in ("val", "test_prospective"):
            nw = rep["baselines"][sp]["ngram_next_word"]["OVERALL"]
            kw_log = rep["baselines"][sp]["keyword"]["logistic_calibrated"]["by_genre"]["OVERALL"]
            print(
                f"[{sp} slice baseline] N-gram Top1={nw['top1']:.4f} Top5={nw['top5']:.4f} | "
                f"Logistic KW Brier={kw_log['brier_score']:.4f} PR-AUC={kw_log['pr_auc']:.4f} "
                f"P@20%={kw_log['precision_at_k']['p@20%']:.4f}"
            )
        return

    rep = run_gemini_comparison(
        paths,
        provider=args.provider,
        models=args.models,
        splits=args.splits,
        tasks=args.tasks,
        include_zero_context_ablation=args.include_zero_context_ablation,
        dry_run=args.dry_run,
        max_keyword=args.max_keyword,
        max_next_word=args.max_next_word,
    )
    if args.dry_run:
        print("=== DRY-RUN GEMINI COST ESTIMATE ===")
        for sp, arms in rep["results"].items():
            for arm, tasks_map in arms.items():
                tot_usd = sum(
                    t["cost_estimate"]["estimated_total_usd"] for t in tasks_map.values()
                )
                tot_req = sum(
                    t["cost_estimate"]["uncached_requests"] for t in tasks_map.values()
                )
                print(f"  {sp:<17s} | {arm:<30s} | uncached={tot_req:>4d} | est_usd=${tot_usd:.4f}")
    else:
        print("Saved Gemini comparison dataset & summary to", paths.eval_dir)


if __name__ == "__main__":
    main()
