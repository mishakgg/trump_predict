"""Exact apples-to-apples Head-to-Head Evaluator: Qwen3.5 (Base & SFT) vs GPT-5.4 & Gemini.

Evaluates a single Qwen3.5 base model + LoRA adapter (toggling the adapter off/on so
weights load ONLY ONCE) on the EXACT SAME deterministic benchmark slices scored by
`gpt-5.4-mini`, `gpt-5.4`, and `google/gemini-3.1-pro-preview`:
  - `val_keyword_benchmark.jsonl` (300 tasks) & `test_keyword_benchmark.jsonl` (400 tasks)
  - `val_next_word_benchmark.jsonl` (120 probes) & `test_next_word_benchmark.jsonl` (160 probes)
  - Plus 20 genre-stratified post-March 2026 speeches from `eval_prospective.jsonl` for BPB/PPL!

Fits Platt scaling and LogOddsStacker strictly on `val` (300 tasks) and evaluates on
`test_prospective` (400 tasks), then prints a unified head-to-head leaderboard joining
`openai_comparison_summary.json`, `comparison_slice_baselines.json`, and cached Gemini rows.

Usage (Colab L4/A100/G4):
    python -m slf.eval.eval_slice_head_to_head --model 4b \
        --adapter-dir /content/drive/MyDrive/speaker-language-forecasting/outputs/checkpoints/sft_qwen35_4b/final_adapter
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logit as scipy_logit

from slf.baselines.frontier import (
    FrontierRequest,
    SYSTEM_PROMPT,
    build_keyword_prompt,
    build_next_word_prompt,
    parse_keyword_response,
    parse_next_word_response,
)
from slf.baselines.gemini_benchmark import benchmark_dir
from slf.baselines.statistical import load_jsonl
from slf.config import ProjectPaths, QWEN35_MODELS
from slf.eval.metrics import (
    bits_per_byte,
    evaluate_keyword_predictions,
    next_word_topk_accuracy,
    normalize_word,
    perplexity_from_nll,
    sanitize_for_json,
    stratify_by_genre,
)
from slf.eval.replay import (
    _resolve_yes_no_token_ids,
    align_tokens_to_segments,
    build_speech_segments,
    format_keyword_yesno_prompt,
    log_odds_to_prob,
    logsumexp,
)
from slf.training.calibration import LogOddsStacker, PlattScaler

logger = logging.getLogger(__name__)


def _extract_top5_words_from_logits(logits_1d: Any, tokenizer: Any, top_k_tokens: int = 40) -> List[str]:
    """Decode top next-token logits into top-5 unique normalized words."""
    import torch

    top_ids = torch.topk(logits_1d, k=min(top_k_tokens, int(logits_1d.shape[-1]))).indices.tolist()
    words: List[str] = []
    seen: set[str] = set()
    for tid in top_ids:
        piece = tokenizer.decode([int(tid)], skip_special_tokens=True)
        # Keep words (skip pure whitespace/punctuation)
        w = normalize_word(piece.strip().split()[0] if piece.strip() else "")
        if not w or w in seen:
            continue
        seen.add(w)
        words.append(w)
        if len(words) >= 5:
            break
    return words


def _score_next_word_probes(
    model: Any,
    tokenizer: Any,
    probes: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int = 4096,
    include_context: bool = True,
) -> List[Dict[str, Any]]:
    import torch

    device = next(model.parameters()).device
    results: List[Dict[str, Any]] = []
    with torch.inference_mode():
        for p in probes:
            hdr = str(p.get("context_header") or "").strip() if include_context else ""
            pref = str(p.get("prefix_text") or "").strip()
            prompt = f"{hdr}\n\n[TRUMP]: {pref}" if hdr else f"[TRUMP]: {pref}"
            enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_seq_len - 4)
            input_ids = enc["input_ids"].to(device)
            try:
                logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
            except TypeError:
                logits = model(input_ids=input_ids, use_cache=False).logits[0, -1, :].float()
            top5 = _extract_top5_words_from_logits(logits, tokenizer)
            del input_ids, logits
            results.append(
                {
                    "probe_id": str(p["probe_id"]),
                    "genre": str(p.get("genre", "")),
                    "preds": top5,
                    "target": str(p["target_word"]),
                }
            )
    return results


_FEW_SHOT_KW_PREFIX = (
    'Example 1:\n'
    '[EVENT_META]\nGENRE: RALLY\n[/EVENT_META]\n'
    '[SPEECH_PREFIX_AT_25%]\nWe are going to secure our southern border and stop illegal immigration.\n'
    'Question: Will Donald Trump mention "border" in the remainder of this speech (after the 25% mark)? Answer strictly Yes or No.\n'
    'Answer: Yes\n\n'
    'Example 2:\n'
    '[EVENT_META]\nGENRE: REMARKS\n[/EVENT_META]\n'
    '[SPEECH_PREFIX_AT_50%]\nToday we celebrate American manufacturing and lower energy prices.\n'
    'Question: Will Donald Trump mention "antarctica" in the remainder of this speech (after the 50% mark)? Answer strictly Yes or No.\n'
    'Answer: No\n\n'
)


def _score_keyword_tasks(
    model: Any,
    tokenizer: Any,
    yes_ids: Sequence[int],
    no_ids: Sequence[int],
    tasks: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int = 4096,
    few_shot: bool = False,
) -> List[Dict[str, Any]]:
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    results: List[Dict[str, Any]] = []
    with torch.inference_mode():
        for t in tasks:
            prompt = format_keyword_yesno_prompt(
                context_header=str(t.get("context_header") or ""),
                prefix_text=str(t.get("prefix_text") or ""),
                keyword=str(t.get("keyword") or ""),
                aliases=t.get("aliases") or [],
                progress_frac=float(t.get("progress_frac", 0.0)),
            )
            if few_shot:
                prompt = _FEW_SHOT_KW_PREFIX + prompt
            enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_seq_len - 4)
            input_ids = enc["input_ids"].to(device)
            try:
                logits = model(input_ids=input_ids, use_cache=False, logits_to_keep=1).logits[0, -1, :].float()
            except TypeError:
                logits = model(input_ids=input_ids, use_cache=False).logits[0, -1, :].float()
            log_probs = F.log_softmax(logits, dim=-1)
            yes_lp = logsumexp([float(log_probs[i].item()) for i in yes_ids])
            no_lp = logsumexp([float(log_probs[i].item()) for i in no_ids])
            raw_logit = float(yes_lp - no_lp)
            prob = float(log_odds_to_prob(yes_lp, no_lp))
            del input_ids, logits, log_probs
            results.append(
                {
                    "task_id": str(t["task_id"]),
                    "genre": str(t.get("genre", "")),
                    "progress_frac": float(t.get("progress_frac", 0.0)),
                    "mentioned_in_prefix": bool(t.get("mentioned_in_prefix", False)),
                    "mentioned_in_recent_posts": bool(t.get("mentioned_in_recent_posts", False)),
                    "historical_base_rate": float(t.get("historical_base_rate", 0.5)),
                    "model_logit": raw_logit,
                    "prob": prob,
                    "label": int(t["label"]),
                }
            )
    return results


def _score_prospective_bpb(
    model: Any,
    tokenizer: Any,
    speeches: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int = 4096,
    stride: int = 2048,
    logit_chunk_size: int = 256,
) -> Dict[str, Any]:
    """Chunked teacher-forced BPB & PPL on held-out prospective speeches."""
    import torch
    import torch.nn.functional as F

    device = next(model.parameters()).device
    lm_head = model.get_output_embeddings()
    unwrapped = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    backbone = getattr(unwrapped, "model", None)
    if backbone is not None and hasattr(backbone, "language_model"):
        backbone = backbone.language_model

    total_nll = 0.0
    total_toks = 0
    total_bytes = 0
    top1_hits = 0
    top5_hits = 0
    with torch.inference_mode():
        for rec in speeches:
            segments = build_speech_segments(rec, include_context=True)
            input_ids, scored_mask, scored_bytes, _ = align_tokens_to_segments(tokenizer, segments)
            n_total = len(input_ids)
            if n_total < 2 or not any(scored_mask[1:]):
                continue
            total_bytes += scored_bytes
            prev_end = 0
            start = 0
            while start < n_total:
                end = min(start + max_seq_len, n_total)
                w_ids = torch.tensor([input_ids[start:end]], dtype=torch.long, device=device)
                targets = w_ids[0, 1:]
                local_begin = max(0, prev_end - start - 1) if prev_end > 0 else 0
                seq_s = int(targets.shape[0])

                nll_cpu: List[float] = []
                top5_cpu: List[List[int]] = []
                if backbone is not None and lm_head is not None:
                    out = backbone(input_ids=w_ids, use_cache=False)
                    hid = (out[0] if isinstance(out, tuple) else out.last_hidden_state)[0, :-1, :]
                    del out
                    for c0 in range(0, seq_s, logit_chunk_size):
                        c1 = min(c0 + logit_chunk_size, seq_s)
                        cl = lm_head(hid[c0:c1]).float()
                        nll_cpu.extend(F.cross_entropy(cl, targets[c0:c1], reduction="none").cpu().tolist())
                        top5_cpu.extend(torch.topk(cl, k=5, dim=-1).indices.cpu().tolist())
                        del cl
                    del hid
                else:
                    logits = model(input_ids=w_ids, use_cache=False).logits[0, :-1, :]
                    for c0 in range(0, seq_s, logit_chunk_size):
                        c1 = min(c0 + logit_chunk_size, seq_s)
                        cl = logits[c0:c1].float()
                        nll_cpu.extend(F.cross_entropy(cl, targets[c0:c1], reduction="none").cpu().tolist())
                        top5_cpu.extend(torch.topk(cl, k=5, dim=-1).indices.cpu().tolist())
                        del cl
                    del logits
                targ_cpu = targets.cpu().tolist()
                del w_ids, targets

                for pos in range(local_begin, seq_s):
                    if scored_mask[start + pos + 1]:
                        total_nll += float(nll_cpu[pos])
                        total_toks += 1
                        tid = int(targ_cpu[pos])
                        c5 = top5_cpu[pos]
                        if tid == c5[0]:
                            top1_hits += 1
                            top5_hits += 1
                        elif tid in c5:
                            top5_hits += 1
                prev_end = end
                if end == n_total:
                    break
                start = max(start + 1, end - stride)

    avg_nll = total_nll / max(1, total_toks)
    return {
        "n_speeches": len(speeches),
        "n_scored_tokens": total_toks,
        "scored_utf8_bytes": total_bytes,
        "token_log_loss": round(avg_nll, 5),
        "perplexity": round(perplexity_from_nll(total_nll, max(1, total_toks)), 4),
        "bits_per_byte": round(bits_per_byte(total_nll, total_bytes), 5),
        "continuation_token_top1": round(top1_hits / max(1, total_toks), 4),
        "continuation_token_top5": round(top5_hits / max(1, total_toks), 4),
    }


def _select_prospective_speeches(speeches: Sequence[Mapping[str, Any]], n: int = 20) -> List[Dict[str, Any]]:
    rallies = [dict(s) for s in speeches if str(s.get("genre", "")).upper() == "RALLY"]
    non_rallies = [dict(s) for s in speeches if str(s.get("genre", "")).upper() != "RALLY"]
    n_rally = min(len(rallies), max(1, n // 4))
    n_non = min(len(non_rallies), n - n_rally)
    r_step = max(1, len(rallies) // max(1, n_rally))
    nr_step = max(1, len(non_rallies) // max(1, n_non))
    return rallies[::r_step][:n_rally] + non_rallies[::nr_step][:n_non]


def _summarize_kw(rows: Sequence[Mapping[str, Any]], probs_key: str = "prob") -> Dict[str, Any]:
    return stratify_by_genre(
        rows,
        lambda sub: evaluate_keyword_predictions([float(r[probs_key]) for r in sub], [int(r["label"]) for r in sub]),
        genre_key="genre",
    )


def _summarize_nw(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    return stratify_by_genre(
        rows,
        lambda sub: next_word_topk_accuracy([r["preds"] for r in sub], [r["target"] for r in sub], normalize=True, ks=(1, 5)),
        genre_key="genre",
    )


def _extract_cached_gemini_val(paths: ProjectPaths, val_kw: Sequence[Mapping[str, Any]], val_nw: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    cache_path = paths.eval_dir / "frontier_cache.jsonl"
    if not cache_path.exists():
        return {}
    cache_map: Dict[str, Dict[str, Any]] = {}
    models_found: set[str] = set()
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("provider") in ("colab_ai", "gemini"):
                    cache_map[str(rec["cache_key"])] = rec
                    models_found.add(str(rec["model"]))
            except json.JSONDecodeError:
                continue
    out: Dict[str, Any] = {}
    for m in sorted(models_found):
        probs, labels = [], []
        for t in val_kw:
            prompt = build_keyword_prompt(
                str(t.get("context_header") or ""), str(t.get("prefix_text") or ""),
                str(t.get("keyword") or ""), t.get("aliases") or [], float(t.get("progress_frac", 0.0)),
            )
            for prov in ("colab_ai", "gemini"):
                k = FrontierRequest("keyword", prov, m, SYSTEM_PROMPT, prompt, 0.0, 160).cache_key()
                if k in cache_map:
                    p, _ = parse_keyword_response(cache_map[k]["raw_text"])
                    probs.append(p)
                    labels.append(int(t["label"]))
                    break
        preds, targs = [], []
        for p in val_nw:
            prompt = build_next_word_prompt(str(p.get("context_header") or ""), str(p.get("prefix_text") or ""))
            for prov in ("colab_ai", "gemini"):
                k = FrontierRequest("next_word", prov, m, SYSTEM_PROMPT, prompt, 0.0, 96).cache_key()
                if k in cache_map:
                    preds.append(parse_next_word_response(cache_map[k]["raw_text"], k=5))
                    targs.append(str(p["target_word"]))
                    break
        if probs or preds:
            out[m] = {
                "val_keyword_n": len(probs),
                "val_keyword": evaluate_keyword_predictions(probs, labels) if probs else {},
                "val_next_word_n": len(preds),
                "val_next_word": next_word_topk_accuracy(preds, targs, normalize=True, ks=(1, 5)) if preds else {},
            }
    return out


def run_head_to_head(
    model_key: str,
    adapter_dir: Path,
    *,
    root: Optional[Path] = None,
    max_seq_len: int = 8192,
    bpb_speeches_n: int = 20,
    few_shot_kw: bool = False,
    skip_base: bool = False,
    out_file: Optional[Path] = None,
) -> Dict[str, Any]:
    import warnings
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    warnings.filterwarnings("ignore", category=FutureWarning)
    for _noisy in ("kernels", "kernels.utils", "kernels.layer", "httpx", "huggingface_hub.utils._http"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    paths = ProjectPaths(root=root.resolve()) if root else ProjectPaths()
    bdir = benchmark_dir(paths)
    spec = QWEN35_MODELS[model_key]

    val_kw = load_jsonl(bdir / "val_keyword_benchmark.jsonl")
    test_kw = load_jsonl(bdir / "test_keyword_benchmark.jsonl")
    val_nw = load_jsonl(bdir / "val_next_word_benchmark.jsonl")
    test_nw = load_jsonl(bdir / "test_next_word_benchmark.jsonl")
    prosp_p = paths.processed_dir / "eval_prospective_v2.jsonl"
    if not prosp_p.exists():
        prosp_p = paths.eval_prospective_path
    prosp_speeches = _select_prospective_speeches(load_jsonl(prosp_p), n=bpb_speeches_n)

    # Identify exact gpt-5.4 paired test IDs if openai comparison exists
    gpt54_test_kw_ids: set[str] = set()
    gpt54_test_nw_ids: set[str] = set()
    oai_kw_test_p = paths.eval_dir / "openai_comparison_keyword_test_prospective.jsonl"
    oai_nw_test_p = paths.eval_dir / "openai_comparison_next_word_test_prospective.jsonl"
    if oai_kw_test_p.exists():
        for r in load_jsonl(oai_kw_test_p):
            if "gpt-5.4_with_ctx" in r.get("model_predictions", {}):
                gpt54_test_kw_ids.add(str(r["task_id"]))
    if oai_nw_test_p.exists():
        for r in load_jsonl(oai_nw_test_p):
            if "gpt-5.4_with_ctx" in r.get("model_predictions", {}):
                gpt54_test_nw_ids.add(str(r["probe_id"]))

    logger.info("Loading %s (BF16) + adapter %s ...", spec.hf_id, adapter_dir)
    tokenizer = AutoTokenizer.from_pretrained(spec.hf_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    yes_ids, no_ids = _resolve_yes_no_token_ids(tokenizer)

    try:
        base_model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    except TypeError:
        base_model = AutoModelForCausalLM.from_pretrained(
            spec.hf_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    model.eval()

    arms_out: Dict[str, Any] = {}
    t_all = time.perf_counter()

    arm_list = (
        ((f"qwen35_{model_key}_sft", False),)
        if skip_base
        else ((f"qwen35_{model_key}_base", True), (f"qwen35_{model_key}_sft", False))
    )
    for arm_name, disable_adapter in arm_list:
        t0 = time.perf_counter()
        logger.info("=== Scoring %s (few_shot_kw=%s) ===", arm_name, few_shot_kw)
        ctx = model.disable_adapter() if disable_adapter else _NullContext()
        with ctx:
            v_nw = _score_next_word_probes(model, tokenizer, val_nw, max_seq_len=max_seq_len)
            t_nw = _score_next_word_probes(model, tokenizer, test_nw, max_seq_len=max_seq_len)
            v_kw = _score_keyword_tasks(model, tokenizer, yes_ids, no_ids, val_kw, max_seq_len=max_seq_len, few_shot=few_shot_kw)
            t_kw = _score_keyword_tasks(model, tokenizer, yes_ids, no_ids, test_kw, max_seq_len=max_seq_len, few_shot=few_shot_kw)
            p_bpb = _score_prospective_bpb(model, tokenizer, prosp_speeches, max_seq_len=max_seq_len)

        # Fit PlattScaler and LogOddsStacker STRICTLY on val (300 tasks) and evaluate on test (400 tasks)
        v_logits = np.array([r["model_logit"] for r in v_kw], dtype=np.float64)
        v_y = np.array([r["label"] for r in v_kw], dtype=np.int64)
        t_logits = np.array([r["model_logit"] for r in t_kw], dtype=np.float64)

        platt = PlattScaler().fit(v_logits, v_y)
        t_platt = platt.predict_proba(t_logits)
        v_platt = platt.predict_proba(v_logits)

        stacker = LogOddsStacker(tune_c=True).fit(v_kw, v_y)
        t_stack = stacker.predict_proba(t_kw)
        v_stack = stacker.predict_proba(v_kw)

        for i, r in enumerate(t_kw):
            r["platt_prob"] = float(t_platt[i])
            r["stacker_prob"] = float(t_stack[i])
        for i, r in enumerate(v_kw):
            r["platt_prob"] = float(v_platt[i])
            r["stacker_prob"] = float(v_stack[i])

        # Exact paired metrics on gpt-5.4's 56 test kw / 24 test nw IDs
        paired_kw = [r for r in t_kw if r["task_id"] in gpt54_test_kw_ids]
        paired_nw = [r for r in t_nw if r["probe_id"] in gpt54_test_nw_ids]

        arms_out[arm_name] = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "prospective_speech_bpb": p_bpb,
            "val": {
                "next_word": _summarize_nw(v_nw),
                "keyword_raw": _summarize_kw(v_kw, "prob"),
                "keyword_platt": _summarize_kw(v_kw, "platt_prob"),
                "keyword_stacker": _summarize_kw(v_kw, "stacker_prob"),
            },
            "test_prospective": {
                "next_word": _summarize_nw(t_nw),
                "keyword_raw": _summarize_kw(t_kw, "prob"),
                "keyword_platt": _summarize_kw(t_kw, "platt_prob"),
                "keyword_stacker": _summarize_kw(t_kw, "stacker_prob"),
                "paired_gpt54_subset": {
                    "n_kw": len(paired_kw),
                    "n_nw": len(paired_nw),
                    "keyword_raw": evaluate_keyword_predictions([r["prob"] for r in paired_kw], [r["label"] for r in paired_kw]) if paired_kw else {},
                    "keyword_platt": evaluate_keyword_predictions([r["platt_prob"] for r in paired_kw], [r["label"] for r in paired_kw]) if paired_kw else {},
                    "keyword_stacker": evaluate_keyword_predictions([r["stacker_prob"] for r in paired_kw], [r["label"] for r in paired_kw]) if paired_kw else {},
                    "next_word": next_word_topk_accuracy([r["preds"] for r in paired_nw], [r["target"] for r in paired_nw], normalize=True, ks=(1, 5)) if paired_nw else {},
                },
            },
        }
        logger.info(
            "Done %s in %.1fs | prosp BPB=%.4f (PPL=%.2f) | test NW Top1=%.3f Top5=%.3f | test KW Raw Brier=%.4f -> Platt=%.4f -> Stacker=%.4f (PR-AUC=%.4f, P@20%%=%.3f)",
            arm_name,
            arms_out[arm_name]["elapsed_sec"],
            p_bpb["bits_per_byte"],
            p_bpb["perplexity"],
            arms_out[arm_name]["test_prospective"]["next_word"]["OVERALL"]["top1"],
            arms_out[arm_name]["test_prospective"]["next_word"]["OVERALL"]["top5"],
            arms_out[arm_name]["test_prospective"]["keyword_raw"]["OVERALL"]["brier_score"],
            arms_out[arm_name]["test_prospective"]["keyword_platt"]["OVERALL"]["brier_score"],
            arms_out[arm_name]["test_prospective"]["keyword_stacker"]["OVERALL"]["brier_score"],
            arms_out[arm_name]["test_prospective"]["keyword_stacker"]["OVERALL"]["pr_auc"],
            arms_out[arm_name]["test_prospective"]["keyword_stacker"]["OVERALL"]["precision_at_k"]["p@20%"],
        )

    del model, base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    report = {
        "model_key": model_key,
        "adapter_dir": str(adapter_dir),
        "total_elapsed_sec": round(time.perf_counter() - t_all, 1),
        "qwen_arms": arms_out,
        "cached_gemini_val": _extract_cached_gemini_val(paths, val_kw, val_nw),
    }

    out_path = out_file if out_file is not None else (paths.eval_dir / f"head_to_head_{model_key}_vs_frontier.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sanitize_for_json(report), indent=2), encoding="utf-8")
    logger.info("Saved unified head-to-head report -> %s", out_path)
    return report


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Exact head-to-head slice evaluation: Qwen3.5 vs GPT-5.4 & Gemini.")
    p.add_argument("--model", dest="model_key", choices=list(QWEN35_MODELS.keys()), default="4b")
    p.add_argument("--adapter-dir", type=Path, required=True)
    p.add_argument("--max-seq-len", type=int, default=8192)
    p.add_argument("--bpb-speeches", type=int, default=20)
    p.add_argument("--few-shot-kw", action="store_true")
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--root", type=Path, default=None)
    args = p.parse_args()
    out_file = args.out
    if out_file is not None and not out_file.is_absolute() and args.root is not None:
        out_file = args.root / out_file
    run_head_to_head(
        args.model_key,
        args.adapter_dir,
        root=args.root,
        max_seq_len=args.max_seq_len,
        bpb_speeches_n=args.bpb_speeches,
        few_shot_kw=args.few_shot_kw,
        skip_base=args.skip_base,
        out_file=out_file,
    )


if __name__ == "__main__":
    main()
