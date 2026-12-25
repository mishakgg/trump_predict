"""Training Plan v2 Evaluation Protocol (Step 1 & reusable evaluator for Steps 3–6).

Performs sliding-window teacher-forced evaluation with up to 8K tokens of earlier context
(`max_seq_len=8192`, `stride=6144` -> 2,048 tokens of masked context overlap so EVERY Trump
token is scored strictly once with 2K–8K left context).

Reports:
  1. Chronological validation set (`sft_val_v2.jsonl`, falling back to `sft_val.jsonl`):
     - BOTH `with_header` AND `without_header` views
     - Stratified by `OVERALL`, `RALLY`, and `NON_RALLY_SPOKEN`
  2. Per-year BPB contamination audit (zero-shot across 2016..2026_post_mar3):
     - Stratified balanced sample of RALLY (TRUMP-CHRONOS + 2026 DCPD) and REMARKS (GPO DCPD)
       across years (`2016`, `2018`, `2020`, `2022`, `2024`, `2025_pre_nov`, `2025_val`,
       `2026_val`, `2026_prospective_post_mar3`) to detect whether Qwen3.5 Base models look
       suspiciously good on 2025 speeches relative to guaranteed post-release Mar–Oct 2026 speeches.
  3. Optional full prospective evaluation (`--include-prospective`, reserved for Step 6 final eval).

Usage (Step 1):
    python -m slf.eval.eval_v2_protocol --root /content/drive/MyDrive/speaker-language-forecasting \
        --arms "4b_base=Qwen/Qwen3.5-4B-Base" \
               "9b_base=Qwen/Qwen3.5-9B-Base" \
               "v1_4b_sft=Qwen/Qwen3.5-4B@/content/drive/MyDrive/speaker-language-forecasting/outputs/checkpoints/sft_qwen35_4b/final_adapter" \
        --out outputs/eval/v2_step1_eval_protocol.json
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from slf.eval.metrics import bits_per_byte, perplexity_from_nll, sanitize_for_json
from slf.eval.replay import TorchReplayScorer, SpeechScoreResult

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _aggregate_speech_results(results: Sequence[SpeechScoreResult]) -> Dict[str, Any]:
    if not results:
        return {"n_speeches": 0}
    total_nll = sum(r.total_nll_nats for r in results)
    total_toks = sum(r.n_scored_tokens for r in results)
    total_bytes = sum(r.scored_utf8_bytes for r in results)
    top1 = sum(r.top1_hits for r in results)
    top5 = sum(r.top5_hits for r in results)
    w_pos = sum(r.n_word_positions for r in results)
    w1 = sum(r.word_top1_hits for r in results)
    w5 = sum(r.word_top5_hits for r in results)
    return {
        "n_speeches": len(results),
        "n_scored_tokens": int(total_toks),
        "scored_utf8_bytes": int(total_bytes),
        "token_log_loss": round(total_nll / max(1, total_toks), 5),
        "perplexity": round(perplexity_from_nll(total_nll, max(1, total_toks)), 4),
        "bits_per_byte": round(bits_per_byte(total_nll, max(1, total_bytes)), 5),
        "next_token_top1": round(top1 / max(1, total_toks), 4),
        "next_token_top5": round(top5 / max(1, total_toks), 4),
        "next_word_top1": round(w1 / max(1, w_pos), 4) if w_pos else None,
        "next_word_top5": round(w5 / max(1, w_pos), 4) if w_pos else None,
    }


def _aggregate_by_genre(results: Sequence[SpeechScoreResult]) -> Dict[str, Any]:
    rallies = [r for r in results if r.genre.upper() == "RALLY"]
    non_rallies = [r for r in results if r.genre.upper() != "RALLY"]
    out: Dict[str, Any] = {"OVERALL": _aggregate_speech_results(results)}
    if rallies:
        out["RALLY"] = _aggregate_speech_results(rallies)
    if non_rallies:
        out["NON_RALLY_SPOKEN"] = _aggregate_speech_results(non_rallies)
    return out


def build_per_year_contamination_audit_set(
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    prosp_rows: Sequence[Mapping[str, Any]],
    *,
    per_bucket: int = 4,
    seed: int = 42,
) -> Dict[str, List[Dict[str, Any]]]:
    """Build deterministic year x genre buckets to test 2025 pretraining contamination.

    Separates RALLY from GPO REMARKS/NON-RALLY so genre/transcription-style differences
    (Whisper rallies vs GPO DCPD) are NEVER confounded with pretraining contamination!
    """
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {}

    def _sample(rows: Sequence[Mapping[str, Any]], k: int) -> List[Dict[str, Any]]:
        pool = [dict(r) for r in rows if len(str(r.get("trump_text", "")).split()) >= 250]
        if len(pool) <= k:
            return pool
        idx = sorted(rng.sample(range(len(pool)), k))
        return [pool[i] for i in idx]

    # RALLY across years (2016, 2018, 2020, 2022, 2024, 2025_pre_nov, 2025_val, 2026_post_mar3)
    for yr in ("2016", "2018", "2020", "2022", "2024", "2025"):
        sub = [
            r for r in train_rows
            if str(r.get("speech_date", "")).startswith(yr)
            and str(r.get("genre", "")).upper() == "RALLY"
        ]
        if sub:
            buckets[f"RALLY_{yr}_train"] = _sample(sub, per_bucket)

    val_rallies = [r for r in val_rows if str(r.get("genre", "")).upper() == "RALLY"]
    if val_rallies:
        buckets["RALLY_2025_2026_val"] = _sample(val_rallies, per_bucket)

    prosp_rallies = [r for r in prosp_rows if str(r.get("genre", "")).upper() == "RALLY"]
    if prosp_rallies:
        buckets["RALLY_2026_post_mar3"] = _sample(prosp_rallies, per_bucket)

    # GPO DCPD REMARKS across years (2017, 2019, 2020, 2025_pre_nov, 2025_val, 2026_val, 2026_post_mar3)
    for yr in ("2017", "2019", "2020", "2025"):
        sub = [
            r for r in train_rows
            if str(r.get("speech_date", "")).startswith(yr)
            and str(r.get("genre", "")).upper() == "REMARKS"
        ]
        if sub:
            buckets[f"REMARKS_{yr}_train"] = _sample(sub, per_bucket)

    for yr in ("2025", "2026"):
        sub = [
            r for r in val_rows
            if str(r.get("speech_date", "")).startswith(yr)
            and str(r.get("genre", "")).upper() == "REMARKS"
        ]
        if sub:
            buckets[f"REMARKS_{yr}_val"] = _sample(sub, per_bucket)

    prosp_rem = [r for r in prosp_rows if str(r.get("genre", "")).upper() == "REMARKS"]
    if prosp_rem:
        buckets["REMARKS_2026_post_mar3"] = _sample(prosp_rem, per_bucket)

    return buckets


def parse_arm_spec(spec: str) -> Tuple[str, str, Optional[str]]:
    """Parse `label=hf_model_id[@adapter_path]`."""
    if "=" not in spec:
        raise ValueError(f"Expected label=model_id[@adapter], got {spec!r}")
    label, rhs = spec.split("=", 1)
    if "@" in rhs:
        model_id, adapter_path = rhs.split("@", 1)
        return label.strip(), model_id.strip(), adapter_path.strip()
    return label.strip(), rhs.strip(), None


def score_records(
    scorer: TorchReplayScorer,
    records: Sequence[Mapping[str, Any]],
    *,
    include_context: bool,
) -> List[SpeechScoreResult]:
    out: List[SpeechScoreResult] = []
    for rec in records:
        res = scorer.score_speech(rec, include_context=include_context)
        if res.n_scored_tokens > 0:
            out.append(res)
    return out


def _per_doc(results: Sequence[SpeechScoreResult]) -> List[List[Any]]:
    """[doc_id, genre, bpb, scored bytes] per document, for paired comparisons between arms."""
    return [[r.doc_id, r.genre, round(float(r.bpb), 6), int(r.scored_utf8_bytes)] for r in results if r.bpb is not None]


def _fit_headers(records: Sequence[Mapping[str, Any]], tokenizer: Any, max_header_tokens: Optional[int]) -> List[Dict[str, Any]]:
    """Trim each header the way training does (oldest posts first), so eval sees what training saw."""
    from slf.header_budget import fit_header_to_budget

    if not max_header_tokens:
        return [dict(r) for r in records]
    return [{**r, "context_header": fit_header_to_budget(tokenizer, str(r.get("context_header") or "").strip() + "\n\n",
                                                          max_header_tokens).strip()} for r in records]


def run_v2_eval_protocol(
    *,
    root: Path,
    arm_specs: Sequence[str],
    out_path: Path,
    max_seq_len: int = 8192,
    stride: int = 2048,
    val_max_docs: Optional[int] = 40,
    audit_per_bucket: int = 3,
    skip_year_audit: bool = False,
    include_prospective: bool = False,
    prospective_max_docs: int = 40,
    seed: int = 42,
    with_header_only: bool = False,
    max_header_tokens: Optional[int] = None,
    extra_path: Optional[Path] = None,
    extra_max_docs: int = 0,
) -> Dict[str, Any]:
    import torch

    for _noisy in ("kernels", "kernels.utils", "kernels.layer", "httpx", "huggingface_hub.utils._http"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    proc = root / "data/processed"
    train_p = proc / "sft_train_v2.jsonl" if (proc / "sft_train_v2.jsonl").exists() else proc / "sft_train.jsonl"
    val_p = proc / "sft_val_v2.jsonl" if (proc / "sft_val_v2.jsonl").exists() else proc / "sft_val.jsonl"
    prosp_p = proc / "eval_prospective_v2.jsonl" if (proc / "eval_prospective_v2.jsonl").exists() else proc / "eval_prospective.jsonl"

    val_all = _read_jsonl(val_p)
    # Deterministic genre-preserving selection: include ALL rallies in val + evenly spaced non-rallies
    val_rallies = [r for r in val_all if str(r.get("genre", "")).upper() == "RALLY"]
    val_non = [r for r in val_all if str(r.get("genre", "")).upper() != "RALLY"]
    if val_max_docs and len(val_all) > val_max_docs:
        n_non = max(1, val_max_docs - len(val_rallies))
        rng = random.Random(seed)
        idx = sorted(rng.sample(range(len(val_non)), min(n_non, len(val_non))))
        val_eval = val_rallies + [val_non[i] for i in idx]
    else:
        val_eval = val_all
    val_eval.sort(key=lambda r: (str(r.get("speech_timestamp_utc", "")), str(r.get("doc_id", ""))))

    audit_buckets: Dict[str, List[Dict[str, Any]]] = {}
    if not skip_year_audit:
        train_all = _read_jsonl(train_p)
        prosp_all = _read_jsonl(prosp_p)
        audit_buckets = build_per_year_contamination_audit_set(
            train_all, val_all, prosp_all, per_bucket=audit_per_bucket, seed=seed
        )
    else:
        prosp_all = _read_jsonl(prosp_p) if include_prospective else []

    prosp_eval: List[Dict[str, Any]] = []
    if include_prospective and prosp_all:
        p_rallies = [r for r in prosp_all if str(r.get("genre", "")).upper() == "RALLY"]
        p_non = [r for r in prosp_all if str(r.get("genre", "")).upper() != "RALLY"]
        rng = random.Random(seed + 1)
        r_keep = p_rallies[: min(len(p_rallies), prospective_max_docs // 2)]
        n_rem = max(0, prospective_max_docs - len(r_keep))
        n_idx = sorted(rng.sample(range(len(p_non)), min(n_rem, len(p_non))))
        prosp_eval = r_keep + [p_non[i] for i in n_idx]

    logger.info(
        "v2 Eval Protocol | max_seq_len=%d stride=%d | val_docs=%d (rallies=%d) | audit_buckets=%d | prosp_docs=%d",
        max_seq_len,
        stride,
        len(val_eval),
        len(val_rallies),
        len(audit_buckets),
        len(prosp_eval),
    )

    report: Dict[str, Any] = {
        "protocol": {
            "max_seq_len": max_seq_len,
            "overlap_tokens": stride,
            "step_tokens": max_seq_len - stride,
            "val_source": val_p.name,
            "val_n_docs": len(val_eval),
            "val_n_rallies": len(val_rallies),
            "audit_buckets": {k: len(v) for k, v in audit_buckets.items()},
        },
        "arms": {},
    }
    report["protocol"]["max_header_tokens"] = max_header_tokens
    # Optional extra held-out set (e.g. eval_extra_v4.jsonl: transcribed interviews), scored with header
    extra_eval: List[Dict[str, Any]] = []
    if extra_path is not None and Path(extra_path).exists():
        extra_eval = _read_jsonl(Path(extra_path))
        if extra_max_docs and len(extra_eval) > extra_max_docs:
            rng = random.Random(seed + 2)
            extra_eval = [extra_eval[i] for i in sorted(rng.sample(range(len(extra_eval)), extra_max_docs))]
        report["protocol"]["extra_source"] = Path(extra_path).name
        report["protocol"]["extra_n_docs"] = len(extra_eval)
    if out_path.exists():  # resume: keep arms already scored with the same protocol
        old = json.loads(out_path.read_text(encoding="utf-8"))
        if old.get("protocol") == report["protocol"]:
            report["arms"] = old.get("arms", {})

    for spec in arm_specs:
        label, model_id, adapter_path = parse_arm_spec(spec)
        if label in report["arms"]:
            logger.info("Arm %s already scored, skipping", label)
            continue
        t0 = time.perf_counter()
        logger.info("=== Evaluating arm=%s (%s, adapter=%s) ===", label, model_id, adapter_path)
        scorer = TorchReplayScorer(
            model_id=model_id,
            adapter_path=adapter_path,
            dtype="bfloat16",
            device_map={"": 0} if torch.cuda.is_available() else "auto",
            max_seq_len=max_seq_len,
            stride=stride,
            trust_remote_code=False,
        )

        arm_out: Dict[str, Any] = {
            "model_id": model_id,
            "adapter_path": adapter_path,
        }

        # 1. Chronological validation set: WITH header & WITHOUT header
        val_with = score_records(scorer, _fit_headers(val_eval, scorer.tokenizer, max_header_tokens), include_context=True)
        arm_out["val_with_header"] = _aggregate_by_genre(val_with)
        arm_out["per_doc"] = {"val_with_header": _per_doc(val_with)}
        if not with_header_only:
            val_without = score_records(scorer, val_eval, include_context=False)
            arm_out["val_without_header"] = _aggregate_by_genre(val_without)

        # 2. Per-year contamination audit (without_header isolates pure text memorization!)
        if audit_buckets:
            by_year: Dict[str, Any] = {}
            for bname, brecs in audit_buckets.items():
                bres = score_records(scorer, brecs, include_context=False)
                by_year[bname] = _aggregate_speech_results(bres)
            arm_out["per_year_without_header"] = by_year

        # 3. Optional prospective test set (Step 6 only)
        if prosp_eval:
            p_with = score_records(scorer, _fit_headers(prosp_eval, scorer.tokenizer, max_header_tokens), include_context=True)
            arm_out["prospective_with_header"] = _aggregate_by_genre(p_with)
            arm_out["per_doc"]["prospective_with_header"] = _per_doc(p_with)
            if not with_header_only:
                p_without = score_records(scorer, prosp_eval, include_context=False)
                arm_out["prospective_without_header"] = _aggregate_by_genre(p_without)

        if extra_eval:
            x_with = score_records(scorer, _fit_headers(extra_eval, scorer.tokenizer, max_header_tokens), include_context=True)
            arm_out["extra_with_header"] = _aggregate_by_genre(x_with)
            arm_out["per_doc"]["extra_with_header"] = _per_doc(x_with)

        arm_out["elapsed_sec"] = round(time.perf_counter() - t0, 1)
        report["arms"][label] = arm_out

        # Summary log line
        vw = arm_out["val_with_header"]["OVERALL"]
        vwo = arm_out.get("val_without_header", {}).get("OVERALL") or {"bits_per_byte": float("nan"), "perplexity": float("nan")}
        vr = arm_out["val_with_header"].get("RALLY", {})
        logger.info(
            "Done %s in %.1fs | val_with BPB=%.5f (PPL=%.2f) | val_without BPB=%.5f (PPL=%.2f) | val_rally_with BPB=%s",
            label,
            arm_out["elapsed_sec"],
            vw["bits_per_byte"],
            vw["perplexity"],
            vwo["bits_per_byte"],
            vwo["perplexity"],
            vr.get("bits_per_byte"),
        )

        # Release VRAM cleanly before next model
        del scorer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Incremental checkpoint save after each arm so partial progress is never lost
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(sanitize_for_json(report), indent=2), encoding="utf-8")

    logger.info("Saved v2 eval protocol report -> %s", out_path)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True, help="List of label=model_id[@adapter_dir]")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--stride", type=int, default=2048)
    p.add_argument("--val-max-docs", type=int, default=40)
    p.add_argument("--audit-per-bucket", type=int, default=3)
    p.add_argument("--skip-year-audit", action="store_true")
    p.add_argument("--include-prospective", action="store_true")
    p.add_argument("--prospective-max-docs", type=int, default=40)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--with-header-only", action="store_true", help="Skip the no-header passes (half the time)")
    p.add_argument("--max-header-tokens", type=int, default=None, help="Trim headers as training did (e.g. 1536)")
    p.add_argument("--extra-path", type=Path, default=None, help="Extra held-out set, e.g. eval_extra_v4.jsonl")
    p.add_argument("--extra-max-docs", type=int, default=0, help="Cap on extra docs (0 = all)")
    args = p.parse_args()

    out_path = args.out if args.out.is_absolute() else (args.root / args.out)
    run_v2_eval_protocol(
        root=args.root,
        arm_specs=args.arms,
        out_path=out_path,
        max_seq_len=args.max_seq_len,
        stride=args.stride,
        val_max_docs=args.val_max_docs if args.val_max_docs > 0 else None,
        audit_per_bucket=args.audit_per_bucket,
        skip_year_audit=args.skip_year_audit,
        include_prospective=args.include_prospective,
        prospective_max_docs=args.prospective_max_docs,
        seed=args.seed,
        with_header_only=args.with_header_only,
        max_header_tokens=args.max_header_tokens,
        extra_path=args.extra_path,
        extra_max_docs=args.extra_max_docs,
    )


if __name__ == "__main__":
    main()
