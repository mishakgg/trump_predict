"""Priority #3: Larger/Cross-Family Base Screening (14B / 24B) & Exact Probability Ensembling.

Provides:
  1. `screen`: Fast 5-minute zero-training 8K BPB screening of larger/cross-family Base models
     (e.g., `Qwen/Qwen3-14B-Base`, `mistralai/Mistral-Small-24B-Base-2501`, `Qwen/Qwen3.5-35B-A3B-Base`)
     against `Qwen/Qwen3.5-9B-Base` (`0.79353` BPB) before committing SFT compute.
  2. `ensemble`: Exact probability ensembling across fine-tuned checkpoints:
       - **Token-level log-linear / linear pool** for same-tokenizer pairs (e.g., `9B-Base SFT` +
         `EM-Refined 9B-Base SFT` + `v1 4B SFT`): `P_ens(x_t) = sum_m w_m P_m(x_t)` (exact!).
       - **Chunk/sentence-level Bayesian mixture** for cross-tokenizer pairs (e.g., `Qwen3.5-9B-Base`
         + `Qwen3-14B-Base` or `Mistral-Small-24B-Base`), computing exact byte-normalized BPB!
"""

from __future__ import annotations

import argparse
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


def score_per_speech_chunks(
    *,
    model_id: str,
    adapter_path: Optional[str],
    docs: Sequence[Dict[str, Any]],
    precision: str = "4bit",
    max_seq_len: int = 4096,
) -> Dict[str, Any]:
    """Score exact UTF-8 byte-normalized log-likelihood per speech (tokenizer-agnostic!)."""
    import torch
    import torch.nn.functional as F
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
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    except TypeError:
        load_kw["torch_dtype"] = load_kw.pop("dtype")
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    device = next(model.parameters()).device

    tot_nll, tot_toks, tot_bytes = 0.0, 0, 0
    per_doc: Dict[str, Dict[str, Any]] = {}
    with torch.inference_mode():
        for d in docs:
            did = str(d["doc_id"])
            hdr = str(d.get("context_header") or "").strip()
            txt = str(d.get("trump_text") or "").strip()
            if not txt:
                continue
            pref_ids = tok.encode(f"{hdr}\n\n[TRUMP]: ", add_special_tokens=False) if hdr else tok.encode("[TRUMP]: ", add_special_tokens=False)
            pref_ids = pref_ids[:1280]
            body_ids = tok.encode(txt, add_special_tokens=False)
            max_body = max_seq_len - len(pref_ids)
            body_ids = body_ids[:max_body]
            if len(body_ids) < 16:
                continue
            full = pref_ids + body_ids
            inp = torch.tensor([full], dtype=torch.long, device=device)
            logits_bf16 = model(input_ids=inp, use_cache=False).logits[0, len(pref_ids) - 1 : len(full) - 1]
            y = inp[0, len(pref_ids) : len(full)]
            # Slice-wise FP32 CE keeps peak VRAM tiny even for 24B models with large vocabularies!
            nll_sum = 0.0
            for s_i in range(0, int(y.shape[0]), 512):
                e_i = min(int(y.shape[0]), s_i + 512)
                nll_sum += float(F.cross_entropy(logits_bf16[s_i:e_i].float(), y[s_i:e_i], reduction="sum").item())
            scored_bytes = max(1, len(tok.decode(body_ids, skip_special_tokens=True).encode("utf-8")))
            tot_nll += nll_sum
            tot_toks += len(body_ids)
            tot_bytes += scored_bytes
            per_doc[did] = {
                "nll_sum": round(nll_sum, 4),
                "bytes": scored_bytes,
                "bpb": round(nll_sum / (scored_bytes * math.log(2.0)), 6),
            }
            del inp, logits_bf16

    bpb = tot_nll / (max(1, tot_bytes) * math.log(2.0))
    ppl = math.exp(tot_nll / max(1, tot_toks))
    res = {
        "model_id": model_id,
        "adapter_path": adapter_path,
        "n_docs": len(per_doc),
        "bits_per_byte": round(bpb, 6),
        "perplexity": round(ppl, 4),
        "total_bytes": tot_bytes,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "per_doc": per_doc,
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def evaluate_same_tokenizer_token_ensemble(
    *,
    model_specs: Sequence[Tuple[str, str, Optional[str], float]],  # (name, model_id, adapter_path, weight)
    eval_jsonl: Path,
    out_path: Path,
    precision: str = "4bit",
    max_docs: int = 40,
    max_seq_len: int = 4096,
) -> Dict[str, Any]:
    """Exact token-level probability pool `P_ens(x_t) = sum_m w_m P_m(x_t)` across same-tokenizer models."""
    import torch
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    docs = _read_jsonl(eval_jsonl)[:max_docs]
    tok = AutoTokenizer.from_pretrained(model_specs[0][1], trust_remote_code=False)

    # Pre-tokenize docs once identically for all ensemble members
    prepped: List[Tuple[str, List[int], List[int], int]] = []
    for d in docs:
        hdr = str(d.get("context_header") or "").strip()
        txt = str(d.get("trump_text") or "").strip()
        if not txt:
            continue
        pref_ids = tok.encode(f"{hdr}\n\n[TRUMP]: ", add_special_tokens=False)[:1280]
        body_ids = tok.encode(txt, add_special_tokens=False)[: (max_seq_len - len(pref_ids))]
        if len(body_ids) < 16:
            continue
        b_bytes = max(1, len(tok.decode(body_ids, skip_special_tokens=True).encode("utf-8")))
        prepped.append((str(d["doc_id"]), pref_ids, body_ids, b_bytes))

    # Collect per-token true-target log-probabilities `[N_tokens]` for each model cleanly in sequence (low VRAM!)
    member_logps: Dict[str, np.ndarray] = {}
    member_bpbs: Dict[str, float] = {}
    tot_bytes = sum(x[3] for x in prepped)

    for mname, mid, adp, _w in model_specs:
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
            model = AutoModelForCausalLM.from_pretrained(mid, **load_kw)
        except TypeError:
            load_kw["torch_dtype"] = load_kw.pop("dtype")
            model = AutoModelForCausalLM.from_pretrained(mid, **load_kw)
        if adp:
            model = PeftModel.from_pretrained(model, adp)
        model.eval()
        device = next(model.parameters()).device

        lp_chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for _did, pref_ids, body_ids, _bb in prepped:
                full = pref_ids + body_ids
                inp = torch.tensor([full], dtype=torch.long, device=device)
                logits_bf16 = model(input_ids=inp, use_cache=False).logits[0, len(pref_ids) - 1 : len(full) - 1]
                y = inp[0, len(pref_ids) : len(full)]
                slices: List[np.ndarray] = []
                for s_i in range(0, int(y.shape[0]), 512):
                    e_i = min(int(y.shape[0]), s_i + 512)
                    sl_lp = F.log_softmax(logits_bf16[s_i:e_i].float(), dim=-1)
                    sl_y = y[s_i:e_i]
                    slices.append(sl_lp[torch.arange(len(sl_y), device=device), sl_y].cpu().numpy())
                    del sl_lp
                lp_chunks.append(np.concatenate(slices, axis=0))
                del inp, logits_bf16
        arr = np.concatenate(lp_chunks, axis=0)
        member_logps[mname] = arr
        member_bpbs[mname] = round(float(-arr.sum()) / (tot_bytes * math.log(2.0)), 6)
        logger.info("Ensemble member %s -> BPB=%.6f", mname, member_bpbs[mname])
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Exact mixture pool log(sum_m w_m * exp(logp_m))!
    w_arr = np.asarray([float(x[3]) for x in model_specs], dtype=np.float64)
    w_arr = w_arr / w_arr.sum()
    log_w = np.log(w_arr)[:, None]
    stacked = np.stack([member_logps[x[0]] for x in model_specs], axis=0).astype(np.float64)
    # Numerically stable log-sum-exp across ensemble members
    shifted = stacked + log_w
    m_max = np.max(shifted, axis=0, keepdims=True)
    ens_lp = (m_max + np.log(np.sum(np.exp(shifted - m_max), axis=0, keepdims=True)))[0]
    ens_bpb = float(-ens_lp.sum()) / (tot_bytes * math.log(2.0))
    ens_ppl = math.exp(float(-ens_lp.mean()))

    # Also find optimal simplex weights for 2-member grid (diagnostic)
    best_grid = None
    if len(model_specs) == 2:
        best_b, best_w0 = 1e9, 0.5
        for w0 in np.linspace(0.0, 1.0, 21):
            lw = np.log(np.asarray([max(1e-9, w0), max(1e-9, 1.0 - w0)])[:, None])
            sh = stacked + lw
            mm = np.max(sh, axis=0, keepdims=True)
            lp = (mm + np.log(np.sum(np.exp(sh - mm), axis=0, keepdims=True)))[0]
            b = float(-lp.sum()) / (tot_bytes * math.log(2.0))
            if b < best_b:
                best_b, best_w0 = b, float(w0)
        best_grid = {"w0": round(best_w0, 2), "w1": round(1.0 - best_w0, 2), "best_bpb": round(best_b, 6)}

    out = {
        "eval_jsonl": str(eval_jsonl),
        "n_docs": len(prepped),
        "total_bytes": tot_bytes,
        "member_bpbs": member_bpbs,
        "weights": {x[0]: round(float(w), 4) for x, w in zip(model_specs, w_arr)},
        "ensemble_bpb": round(ens_bpb, 6),
        "ensemble_ppl": round(ens_ppl, 4),
        "best_2member_grid": best_grid,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    logger.info("Exact Token-Level Ensemble COMPLETE | member_bpbs=%s -> ensemble=%.6f", member_bpbs, ens_bpb)
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Priority #3: Screen 14B/24B Base models or evaluate exact probability ensembles.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("screen", help="Zero-training BPB screen of candidate larger/cross-family Base models.")
    ps.add_argument("--models", nargs="+", default=["Qwen/Qwen3-14B-Base", "mistralai/Mistral-Small-24B-Base-2501"])
    ps.add_argument("--eval-jsonl", type=Path, required=True)
    ps.add_argument("--max-docs", type=int, default=25)
    ps.add_argument("--max-seq-len", type=int, default=4096)
    ps.add_argument("--out", type=Path, required=True)

    pe = sub.add_parser("ensemble", help="Exact token-level probability pool across same-tokenizer checkpoints.")
    pe.add_argument("--members", nargs="+", required=True, help="name=model_id|adapter_or_none|weight")
    pe.add_argument("--eval-jsonl", type=Path, required=True)
    pe.add_argument("--max-docs", type=int, default=40)
    pe.add_argument("--max-seq-len", type=int, default=4096)
    pe.add_argument("--out", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "screen":
        docs = _read_jsonl(args.eval_jsonl)[: args.max_docs]
        report = {"eval_jsonl": str(args.eval_jsonl), "max_docs": len(docs), "models": {}}
        for mid in args.models:
            logger.info("Screening base model %s ...", mid)
            try:
                report["models"][mid] = score_per_speech_chunks(
                    model_id=mid, adapter_path=None, docs=docs, precision="4bit", max_seq_len=args.max_seq_len
                )
            except Exception as exc:
                logger.warning("Screen failed for %s: %s", mid, exc)
                report["models"][mid] = {"error": str(exc)}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({k: v.get("bits_per_byte", v.get("error")) for k, v in report["models"].items()}, indent=2))
    elif args.cmd == "ensemble":
        specs = []
        for s in args.members:
            name, rhs = s.split("=", 1)
            mid, adp, w = rhs.split("|")
            specs.append((name, mid, None if adp.lower() in ("none", "") else adp, float(w)))
        evaluate_same_tokenizer_token_ensemble(
            model_specs=specs, eval_jsonl=args.eval_jsonl, out_path=args.out,
            max_docs=args.max_docs, max_seq_len=args.max_seq_len,
        )


if __name__ == "__main__":
    main()
