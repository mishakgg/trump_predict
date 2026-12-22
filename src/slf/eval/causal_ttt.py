"""Priority #5: Strictly Causal Test-Time Adaptation (TTT) + Online Dynamic Temperature Scaling.

For long speeches (>= 3,000 tokens), evaluates chunk-by-chunk (`chunk_tokens=2048`) strictly
causally (zero leakage):
  1. Score chunk `c` with the current adapted LoRA weights + current online temperature `T_c`.
  2. AFTER scoring chunk `c`, take `ttt_steps` (default 1) tiny proximal-regularized gradient
     step on chunk `c`'s observed Trump tokens (`L_ce + prox_lambda * ||θ - θ_0||^2`), and update
     scalar temperature `T_{c+1}` via 1D NLL minimization on strictly past chunks `0..c`.
  3. Reset cleanly to base SFT weights `θ_0` and `T=1.0` before the next speech!

Reports exact overall BPB, PPL, and per-chunk improvement curve (`static_sft` vs `online_temp_only`
vs `causal_ttt` vs `causal_ttt_plus_temp`) on val and locked prospective long speeches.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _chunked_ce_sum_and_temp_grid(
    logits_bf16: Any,
    targets: Any,
    temp_grid: Sequence[float] = (0.85, 0.90, 0.95, 0.98, 1.0, 1.02, 1.05, 1.10, 1.15),
    slice_len: int = 512,
) -> Tuple[float, Dict[float, float]]:
    """Compute exact FP32 cross-entropy sums across temperature grid in memory-safe 512-token slices."""
    import torch.nn.functional as F

    grid_sums: Dict[float, float] = {float(t): 0.0 for t in temp_grid}
    n_tok = int(targets.shape[0])
    for s in range(0, n_tok, slice_len):
        e = min(n_tok, s + slice_len)
        sl_logits = logits_bf16[s:e].float()
        sl_y = targets[s:e]
        for t in temp_grid:
            t_f = float(t)
            scaled = sl_logits if t_f == 1.0 else (sl_logits / t_f)
            grid_sums[t_f] += float(F.cross_entropy(scaled, sl_y, reduction="sum").item())
    return grid_sums[1.0], grid_sums


def _chunked_ce_mean_trainable(logits_bf16: Any, targets: Any, slice_len: int = 512) -> Any:
    """Differentiable memory-safe FP32 cross-entropy mean over 512-token slices."""
    import torch.nn.functional as F

    n_tok = int(targets.shape[0])
    total = None
    for s in range(0, n_tok, slice_len):
        e = min(n_tok, s + slice_len)
        part = F.cross_entropy(logits_bf16[s:e].float(), targets[s:e], reduction="sum")
        total = part if total is None else (total + part)
    return total / float(max(1, n_tok))


def evaluate_causal_ttt(
    *,
    model_id: str,
    adapter_path: str,
    eval_jsonl: Path,
    out_path: Path,
    precision: str = "4bit",
    min_tokens: int = 3000,
    max_speeches: int = 20,
    chunk_tokens: int = 2048,
    ttt_lr: float = 1e-5,
    ttt_steps: int = 1,
    prox_lambda: float = 0.05,
) -> Dict[str, Any]:
    """Run strictly causal per-speech TTT + dynamic temperature scaling on long speeches."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    load_kw: Dict[str, Any] = {
        "trust_remote_code": False,
        "low_cpu_mem_usage": True,
        "device_map": {"": 0} if torch.cuda.is_available() else "auto",
        "dtype": torch.bfloat16,
    }
    if precision == "4bit":
        load_kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    try:
        base = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    except TypeError:
        load_kw["torch_dtype"] = load_kw.pop("dtype")
        base = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)

    for p in base.parameters():
        p.requires_grad_(False)
    if hasattr(base, "gradient_checkpointing_enable"):
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(base, "enable_input_require_grads"):
        base.enable_input_require_grads()

    model = PeftModel.from_pretrained(base, adapter_path, is_trainable=True)

    # Snapshot initial LoRA weights θ_0 cleanly in CPU float32 for instant per-speech reset & proximal anchor
    lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    init_state = {n: p.detach().cpu().clone() for n, p in lora_params}
    device = next(model.parameters()).device

    def _reset_lora() -> None:
        with torch.no_grad():
            for n, p in lora_params:
                p.copy_(init_state[n].to(device=device, dtype=p.dtype))

    docs = _read_jsonl(eval_jsonl)
    long_docs: List[Tuple[Dict[str, Any], List[int], List[int]]] = []
    for d in docs:
        hdr = str(d.get("context_header") or "").strip()
        txt = str(d.get("trump_text") or "").strip()
        if not txt:
            continue
        hdr_ids = tok.encode(f"{hdr}\n\n[TRUMP]: ", add_special_tokens=False) if hdr else tok.encode("[TRUMP]: ", add_special_tokens=False)
        body_ids = tok.encode(txt, add_special_tokens=False)
        if len(body_ids) >= min_tokens:
            long_docs.append((d, hdr_ids[:1024], body_ids))
    long_docs = long_docs[:max_speeches]
    logger.info("Causal TTT eval on %d long speeches (>= %d tokens, chunk=%d)", len(long_docs), min_tokens, chunk_tokens)

    temp_grid = (0.85, 0.90, 0.95, 0.98, 1.0, 1.02, 1.05, 1.10, 1.15)
    totals = {
        "static_nll": 0.0,
        "static_temp_nll": 0.0,
        "ttt_nll": 0.0,
        "ttt_temp_nll": 0.0,
        "tokens": 0,
        "bytes": 0,
        "static_later_nll": 0.0,
        "static_temp_later_nll": 0.0,
        "ttt_later_nll": 0.0,
        "ttt_temp_later_nll": 0.0,
        "later_tokens": 0,
        "later_bytes": 0,
    }
    per_speech_rows: List[Dict[str, Any]] = []

    for sp_idx, (doc, hdr_ids, body_ids) in enumerate(long_docs):
        # Cut body into non-overlapping scored chunks of `chunk_tokens`
        chunks: List[Tuple[List[int], List[int], int]] = []
        pos = 0
        while pos < len(body_ids):
            c_end = min(len(body_ids), pos + chunk_tokens)
            # Context before this chunk: header + last 1024 tokens of prior speech
            prev_ctx = body_ids[max(0, pos - 1024) : pos]
            c_toks = body_ids[pos:c_end]
            if len(c_toks) < 64:
                break
            c_bytes = max(1, len(tok.decode(c_toks, skip_special_tokens=True).encode("utf-8")))
            chunks.append((hdr_ids + prev_ctx, c_toks, c_bytes))
            pos = c_end
        if len(chunks) < 2:
            continue

        # 1. Static SFT + Online Dynamic Temperature Scaling baseline pass (strictly causal!)
        _reset_lora()
        model.eval()
        sp_stat_nll, sp_stat_temp_nll, sp_stat_later, sp_stat_temp_later = 0.0, 0.0, 0.0, 0.0
        sp_toks, sp_bytes, sp_later_b = 0, 0, 0
        past_stat_grid: Dict[float, float] = {t: 0.0 for t in temp_grid}
        cur_stat_t = 1.0
        with torch.inference_mode():
            for c_i, (pref, c_toks, c_bytes) in enumerate(chunks):
                full = pref + c_toks
                inp = torch.tensor([full], dtype=torch.long, device=device)
                logits_bf16 = model(input_ids=inp, use_cache=False).logits[0, len(pref) - 1 : len(full) - 1]
                y = inp[0, len(pref) : len(full)]
                nll, g_sums = _chunked_ce_sum_and_temp_grid(logits_bf16, y, temp_grid=temp_grid)
                nll_t = g_sums[cur_stat_t]
                sp_stat_nll += nll
                sp_stat_temp_nll += nll_t
                sp_toks += len(c_toks)
                sp_bytes += c_bytes
                if c_i >= 1:
                    sp_stat_later += nll
                    sp_stat_temp_later += nll_t
                    sp_later_b += c_bytes
                # Update causal online temperature strictly AFTER scoring chunk c_i!
                for t_val, s_val in g_sums.items():
                    past_stat_grid[t_val] += s_val
                cur_stat_t = min(past_stat_grid, key=lambda t_val: past_stat_grid[t_val])
                del inp, logits_bf16

        # 2. Strictly Causal TTT + Online Dynamic Temperature pass
        _reset_lora()
        opt = torch.optim.AdamW([p for _, p in lora_params], lr=ttt_lr, weight_decay=0.0)
        sp_ttt_nll, sp_ttt_temp_nll, sp_ttt_later, sp_ttt_temp_later = 0.0, 0.0, 0.0, 0.0
        past_ttt_grid: Dict[float, float] = {t: 0.0 for t in temp_grid}
        cur_ttt_t = 1.0
        for c_i, (pref, c_toks, c_bytes) in enumerate(chunks):
            full = pref + c_toks
            inp = torch.tensor([full], dtype=torch.long, device=device)
            y = inp[0, len(pref) : len(full)]
            # (a) Strictly causal evaluation BEFORE updating on chunk c!
            model.eval()
            with torch.inference_mode():
                logits_bf16 = model(input_ids=inp, use_cache=False).logits[0, len(pref) - 1 : len(full) - 1]
                nll, g_sums = _chunked_ce_sum_and_temp_grid(logits_bf16, y, temp_grid=temp_grid)
                nll_t = g_sums[cur_ttt_t]
                sp_ttt_nll += nll
                sp_ttt_temp_nll += nll_t
                if c_i >= 1:
                    sp_ttt_later += nll
                    sp_ttt_temp_later += nll_t
                for t_val, s_val in g_sums.items():
                    past_ttt_grid[t_val] += s_val
                cur_ttt_t = min(past_ttt_grid, key=lambda t_val: past_ttt_grid[t_val])
                del logits_bf16
            # (b) Proximal-regularized causal adaptation AFTER scoring chunk c (if not last chunk)
            if c_i < len(chunks) - 1:
                model.train()
                for _st in range(ttt_steps):
                    opt.zero_grad(set_to_none=True)
                    logits_tr = model(input_ids=inp, use_cache=False).logits[0, len(pref) - 1 : len(full) - 1]
                    ce_loss = _chunked_ce_mean_trainable(logits_tr, y, slice_len=512)
                    prox = sum(
                        ((p.float() - init_state[n].to(device=device, dtype=torch.float32)) ** 2).sum()
                        for n, p in lora_params
                    )
                    loss = ce_loss + float(prox_lambda) * prox
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([p for _, p in lora_params], 1.0)
                    opt.step()
                    del logits_tr, loss
            del inp

        stat_bpb = sp_stat_nll / (sp_bytes * math.log(2.0))
        stat_t_bpb = sp_stat_temp_nll / (sp_bytes * math.log(2.0))
        ttt_bpb = sp_ttt_nll / (sp_bytes * math.log(2.0))
        ttt_t_bpb = sp_ttt_temp_nll / (sp_bytes * math.log(2.0))
        later_stat_bpb = sp_stat_later / (max(1, sp_later_b) * math.log(2.0))
        later_ttt_bpb = sp_ttt_later / (max(1, sp_later_b) * math.log(2.0))

        totals["static_nll"] += sp_stat_nll
        totals["static_temp_nll"] += sp_stat_temp_nll
        totals["ttt_nll"] += sp_ttt_nll
        totals["ttt_temp_nll"] += sp_ttt_temp_nll
        totals["tokens"] += sp_toks
        totals["bytes"] += sp_bytes
        totals["static_later_nll"] += sp_stat_later
        totals["static_temp_later_nll"] += sp_stat_temp_later
        totals["ttt_later_nll"] += sp_ttt_later
        totals["ttt_temp_later_nll"] += sp_ttt_temp_later
        totals["later_tokens"] += (sp_toks - len(chunks[0][1]))
        totals["later_bytes"] += sp_later_b

        per_speech_rows.append(
            {
                "doc_id": str(doc.get("doc_id")),
                "speech_date": str(doc.get("speech_date")),
                "n_chunks": len(chunks),
                "static_bpb": round(stat_bpb, 5),
                "online_temp_bpb": round(stat_t_bpb, 5),
                "ttt_bpb": round(ttt_bpb, 5),
                "ttt_plus_temp_bpb": round(ttt_t_bpb, 5),
                "gain_bpb": round(stat_bpb - ttt_bpb, 5),
                "later_chunks_gain_bpb": round(later_stat_bpb - later_ttt_bpb, 5),
                "final_ttt_temp": cur_ttt_t,
            }
        )
        logger.info(
            "TTT [%d/%d] %s (%d chunks) | static=%.5f -> temp=%.5f -> ttt=%.5f -> ttt+temp=%.5f (later=%+.5f)",
            sp_idx + 1,
            len(long_docs),
            doc.get("doc_id"),
            len(chunks),
            stat_bpb,
            stat_t_bpb,
            ttt_bpb,
            ttt_t_bpb,
            later_stat_bpb - later_ttt_bpb,
        )

    ov_stat_bpb = totals["static_nll"] / (max(1, totals["bytes"]) * math.log(2.0))
    ov_temp_bpb = totals["static_temp_nll"] / (max(1, totals["bytes"]) * math.log(2.0))
    ov_ttt_bpb = totals["ttt_nll"] / (max(1, totals["bytes"]) * math.log(2.0))
    ov_ttt_temp_bpb = totals["ttt_temp_nll"] / (max(1, totals["bytes"]) * math.log(2.0))
    ov_later_stat = totals["static_later_nll"] / (max(1, totals["later_bytes"]) * math.log(2.0))
    ov_later_temp = totals["static_temp_later_nll"] / (max(1, totals["later_bytes"]) * math.log(2.0))
    ov_later_ttt = totals["ttt_later_nll"] / (max(1, totals["later_bytes"]) * math.log(2.0))
    ov_later_ttt_temp = totals["ttt_temp_later_nll"] / (max(1, totals["later_bytes"]) * math.log(2.0))

    summary = {
        "model_id": model_id,
        "adapter_path": adapter_path,
        "eval_jsonl": str(eval_jsonl),
        "n_long_speeches": len(per_speech_rows),
        "chunk_tokens": chunk_tokens,
        "ttt_lr": ttt_lr,
        "ttt_steps": ttt_steps,
        "prox_lambda": prox_lambda,
        "overall_static_bpb": round(ov_stat_bpb, 6),
        "overall_online_temp_bpb": round(ov_temp_bpb, 6),
        "overall_ttt_bpb": round(ov_ttt_bpb, 6),
        "overall_ttt_plus_temp_bpb": round(ov_ttt_temp_bpb, 6),
        "overall_gain_bpb": round(ov_stat_bpb - ov_ttt_bpb, 6),
        "overall_ttt_plus_temp_gain_bpb": round(ov_stat_bpb - ov_ttt_temp_bpb, 6),
        "later_chunks_static_bpb": round(ov_later_stat, 6),
        "later_chunks_online_temp_bpb": round(ov_later_temp, 6),
        "later_chunks_ttt_bpb": round(ov_later_ttt, 6),
        "later_chunks_ttt_plus_temp_bpb": round(ov_later_ttt_temp, 6),
        "later_chunks_gain_bpb": round(ov_later_stat - ov_later_ttt, 6),
        "later_chunks_ttt_plus_temp_gain_bpb": round(ov_later_stat - ov_later_ttt_temp, 6),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "per_speech": per_speech_rows,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Priority #5 Causal TTT COMPLETE | overall_gain=%+.5f bpb | later_gain=%+.5f bpb", summary["overall_gain_bpb"], summary["later_chunks_gain_bpb"])
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Priority #5: Strictly Causal Test-Time Adaptation on long speeches.")
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--adapter-path", type=str, required=True)
    p.add_argument("--eval-jsonl", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--precision", choices=["bf16", "4bit"], default="4bit")
    p.add_argument("--min-tokens", type=int, default=3000)
    p.add_argument("--max-speeches", type=int, default=20)
    p.add_argument("--chunk-tokens", type=int, default=2048)
    p.add_argument("--ttt-lr", type=float, default=1e-5)
    p.add_argument("--ttt-steps", type=int, default=1)
    p.add_argument("--prox-lambda", type=float, default=0.05)
    args = p.parse_args()
    evaluate_causal_ttt(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        eval_jsonl=args.eval_jsonl,
        out_path=args.out,
        precision=args.precision,
        min_tokens=args.min_tokens,
        max_speeches=args.max_speeches,
        chunk_tokens=args.chunk_tokens,
        ttt_lr=args.ttt_lr,
        ttt_steps=args.ttt_steps,
        prox_lambda=args.prox_lambda,
    )


if __name__ == "__main__":
    main()
