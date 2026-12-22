"""BF16 LoRA SFT trainer for Qwen3.5 (4B / 9B / 27B) on Colab G4 (RTX PRO 6000 96GB).

Key architectural safeguards for Qwen3.5 hybrid models (Gated DeltaNet + Gated Softmax Attn):
  - Full 16-bit BF16 LoRA by default (4-bit quantization is opt-in with warning due to
    Gated DeltaNet recurrent-layer quantization discrepancy).
  - Text-only multimodal safety: loads via AutoModelForCausalLM / AutoModelForImageTextToText,
    strictly freezes the entire vision encoder & visual projector, and attaches LoRA adapters
    ONLY to language-model attention / Gated DeltaNet / MLP linear projections (verified by
    post-attachment parameter audit).
  - Non-thinking causal completion mode: no <think> blocks injected during next-token SFT.
  - Exact span-based loss masking: labels = -100 on context_header and speaker != "TRUMP" turns;
    loss computed ONLY on speaker == "TRUMP" spoken text.
  - Context-preserving sliding windows for long speeches (overlap tokens masked -100) +
    length-bucketed dynamic batching (zero DeltaNet cross-document state bleed) OR explicit
    sequence packing (--pack) with per-document position_ids reset.
  - Memory-safe Chunked Linear Cross-Entropy (with optional Liger Kernel) so Qwen3.5's
    248,320-token vocabulary never causes multi-GB FP32 logit VRAM spikes.
  - Exponential recency sample weighting (--recency-weighting), Google Drive checkpoint
    save/resume (--resume-from-checkpoint auto), --data-fraction 0.1 diagnostic mode,
    --benchmark-steps 50 throughput/CU estimator, and --task keyword_sft calibration adapter.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import logging
import math
import os
import random
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from slf.config import QWEN35_MODELS, ProjectPaths
from slf.header_budget import fit_header_to_budget, resolve_header_cap
from slf.training.calibration import evaluate_calibration_metrics, logit_to_prob

logger = logging.getLogger(__name__)

# Keywords that identify vision / multimodal modules to freeze and exclude from LoRA.
VISION_MODULE_PATTERNS: Tuple[str, ...] = (
    "visual",
    "vision",
    "vision_tower",
    "vision_encoder",
    "patch_embed",
    "merger",
    "mm_projector",
    "multi_modal_projector",
    "image_newline",
)

# Candidate language-model linear projection leaf names covering Qwen3.5 hybrid layers
# (Gated Softmax Attention + Gated DeltaNet Linear Attention + SwiGLU MLP).
KNOWN_LM_LINEAR_NAMES: Tuple[str, ...] = (
    # Gated Softmax Attention
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    # Gated DeltaNet / Linear Attention projections (Qwen3.5 transformers v5 variants)
    "in_proj_qkv",
    "in_proj_qkvz",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "in_proj_ba",
    "qkv_proj",
    "z_proj",
    "a_proj",
    "b_proj",
    "dt_proj",
    "out_proj",
    # MLP
    "gate_proj",
    "up_proj",
    "down_proj",
)

EXCLUDED_LM_LEAF_NAMES: Tuple[str, ...] = (
    "lm_head",
    "embed_tokens",
    "wte",
    "shared",
)

IGNORE_INDEX: int = -100


# ---------------------------------------------------------------------------
# Pure-Python data formatting, span masking, chunking & packing (CPU-testable)
# ---------------------------------------------------------------------------


@dataclass
class TokenizedChunk:
    """Single training/validation sequence ready for batching or packing."""

    sample_id: str
    doc_id: str
    chunk_index: int
    input_ids: List[int]
    labels: List[int]
    recency_weight: float = 1.0
    supervised_tokens: int = 0
    supervised_utf8_bytes: int = 0
    position_ids: Optional[List[int]] = None
    token_weights: Optional[List[float]] = None
    doc_boundaries: Optional[List[int]] = None


_RECENT_POSTS_BLOCK_RE = re.compile(
    r"\[RECENT_POSTS\].*?\[/RECENT_POSTS\]",
    flags=re.DOTALL,
)


def drop_recent_posts_from_header(header_text: str) -> str:
    """Replace the [RECENT_POSTS] payload with <NO_RECENT_POSTS> while keeping [EVENT_META]."""
    if not header_text or "[RECENT_POSTS]" not in header_text:
        return header_text
    return _RECENT_POSTS_BLOCK_RE.sub(
        "[RECENT_POSTS]\n<NO_RECENT_POSTS>\n[/RECENT_POSTS]",
        header_text,
    )


def build_speech_spans(
    record: Mapping[str, Any],
    *,
    drop_posts: bool = False,
) -> Tuple[str, List[Tuple[str, bool]]]:
    """Convert a canonical SFT JSONL record into (header_text, [(text, is_supervised), ...]).

    Aligned 100% with `slf.eval.replay.build_speech_segments` (non-thinking format):
      - Header:  `<context_header>\\n\\n` (always labels=-100)
      - Speaker tag: `[TRUMP]: ` / `\\n[OTHER]: ` (always labels=-100)
      - OTHER turn body: always labels=-100
      - TRUMP turn body: SUPERVISED (real token IDs in labels)
    """
    context_header = str(record.get("context_header") or "").strip()
    if drop_posts and context_header:
        context_header = drop_recent_posts_from_header(context_header)
    header_text = f"{context_header}\n\n" if context_header else ""

    turns = record.get("turns") or []
    spans: List[Tuple[str, bool]] = []
    emitted_idx = 0

    for turn in turns:
        speaker = str(turn.get("speaker", "OTHER")).strip().upper()
        text = str(turn.get("text") or "").strip()
        if not text:
            continue
        tag = f"\n[{speaker}]: " if emitted_idx > 0 else f"[{speaker}]: "
        spans.append((tag, False))
        spans.append((text, speaker == "TRUMP"))
        emitted_idx += 1

    if emitted_idx == 0:
        trump_text = str(record.get("trump_text") or "").strip()
        if trump_text:
            spans.append(("[TRUMP]: ", False))
            spans.append((trump_text, True))

    return header_text, spans


def format_keyword_sft_prompt(
    record: Mapping[str, Any],
    *,
    max_prefix_chars: int = 4000,
) -> str:
    """Format a canonical keyword_tasks record into a Yes/No prompt aligned with replay.py."""
    header = str(record.get("context_header") or "").strip()
    prefix = str(record.get("prefix_text") or "").strip()
    keyword = str(record.get("keyword") or "").strip()
    aliases = [str(a).strip() for a in (record.get("aliases") or []) if str(a).strip()]
    progress_frac = float(record.get("progress_frac", 0.0))
    pct = int(round(progress_frac * 100))

    sections: List[str] = []
    if header:
        sections.append(header)
    trimmed_prefix = prefix[-max_prefix_chars:] if len(prefix) > max_prefix_chars else prefix
    prefix_body = trimmed_prefix if trimmed_prefix else "<SPEECH_NOT_STARTED_YET>"
    sections.append(f"[SPEECH_PREFIX_AT_{pct}%]\n{prefix_body}")

    alias_note = f" (or aliases: {', '.join(aliases)})" if aliases else ""
    sections.append(
        f'Question: Will Donald Trump mention "{keyword}"{alias_note} in the remainder '
        f"of this speech (after the {pct}% mark)? Answer strictly Yes or No.\n"
        f"Answer:"
    )
    return "\n\n".join(sections) + " "


def tokenize_spans_with_exact_mask(
    tokenizer: Any,
    spans: Sequence[Tuple[str, bool]],
    *,
    eos_token_id: Optional[int] = None,
    supervise_eos: bool = False,
) -> Tuple[List[int], List[int], int]:
    """Tokenize (text, is_supervised) spans with exact character-aligned loss masking.

    When a HuggingFace Fast Tokenizer (`is_fast=True`) is available, tokenizes the
    concatenated string ONCE with `return_offsets_mapping=True` so BPE merges match
    inference 100% with zero boundary discrepancy. Falls back cleanly to span-wise
    tokenization for slow or mock tokenizers.

    Returns:
      (input_ids, labels, supervised_utf8_bytes)
    """
    if not spans:
        return [], [], 0

    full_parts: List[str] = []
    supervised_intervals: List[Tuple[int, int]] = []
    supervised_bytes = 0
    cursor = 0
    for text, is_sup in spans:
        if not text:
            continue
        start = cursor
        end = cursor + len(text)
        full_parts.append(text)
        if is_sup:
            supervised_intervals.append((start, end))
            supervised_bytes += len(text.encode("utf-8"))
        cursor = end

    full_text = "".join(full_parts)
    if not full_text:
        return [], [], 0

    use_fast_offsets = bool(getattr(tokenizer, "is_fast", False))
    if use_fast_offsets:
        try:
            enc = tokenizer(
                full_text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                return_attention_mask=False,
            )
            input_ids = [int(t) for t in enc["input_ids"]]
            offsets = enc["offset_mapping"]
            labels: List[int] = []
            iv_idx = 0
            n_iv = len(supervised_intervals)
            for tok_id, (tok_s, tok_e) in zip(input_ids, offsets):
                if tok_e <= tok_s:
                    labels.append(IGNORE_INDEX)
                    continue
                while iv_idx < n_iv and supervised_intervals[iv_idx][1] <= tok_s:
                    iv_idx += 1
                is_tok_sup = False
                if iv_idx < n_iv:
                    iv_s, iv_e = supervised_intervals[iv_idx]
                    # Compute overlap strictly inside supervised span; a token whose end
                    # falls inside a TRUMP span (or spans over it) is supervised.
                    overlap = min(tok_e, iv_e) - max(tok_s, iv_s)
                    if overlap > 0 and tok_e <= iv_e:
                        is_tok_sup = True
                    elif overlap > 0 and overlap >= (tok_e - tok_s) / 2.0:
                        is_tok_sup = True
                labels.append(tok_id if is_tok_sup else IGNORE_INDEX)

            if eos_token_id is not None:
                input_ids.append(int(eos_token_id))
                labels.append(int(eos_token_id) if supervise_eos else IGNORE_INDEX)
            return input_ids, labels, supervised_bytes
        except Exception:
            # Fall back to span-by-span tokenization if tokenizer lacks offset mapping
            pass

    # Fallback path (slow or test mock tokenizers)
    input_ids_fb: List[int] = []
    labels_fb: List[int] = []
    for text, is_sup in spans:
        if not text:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        ids = [int(t) for t in ids]
        input_ids_fb.extend(ids)
        if is_sup:
            labels_fb.extend(ids)
        else:
            labels_fb.extend([IGNORE_INDEX] * len(ids))

    if eos_token_id is not None:
        input_ids_fb.append(int(eos_token_id))
        labels_fb.append(int(eos_token_id) if supervise_eos else IGNORE_INDEX)
    return input_ids_fb, labels_fb, supervised_bytes


def chunk_speech_tokens(
    *,
    sample_id: str,
    doc_id: str,
    header_ids: Sequence[int],
    body_ids: Sequence[int],
    body_labels: Sequence[int],
    recency_weight: float,
    max_seq_len: int,
    overlap_tokens: int = 256,
    max_header_tokens: Optional[int] = None,
    total_supervised_bytes: int = 0,
) -> List[TokenizedChunk]:
    """Slice a long speech into context-preserving windows without double-counting loss.

    - Preserves loss-masked `header_ids` at the front of every chunk (truncating header
      tail cleanly if it exceeds `max_header_tokens`).
    - Continuation chunks include `overlap_tokens` of preceding transcript context with
      `labels = -100` so every TRUMP token contributes to training loss AT MOST ONCE.
    - Drops chunks with zero supervised tokens.
    """
    if max_seq_len < 32:
        raise ValueError(f"max_seq_len must be >= 32, got {max_seq_len}")
    if len(body_ids) != len(body_labels):
        raise ValueError("body_ids and body_labels must have identical lengths")

    # Last-resort limit only: `prepare_speech_chunks` already drops the OLDEST posts to fit the cap.
    hdr = list(header_ids[: resolve_header_cap(max_seq_len, max_header_tokens)])
    hdr_labels = [IGNORE_INDEX] * len(hdr)

    body_budget = max_seq_len - len(hdr)
    if body_budget <= 0:
        return []

    total_sup_tokens = sum(1 for lbl in body_labels if lbl != IGNORE_INDEX)
    if total_sup_tokens == 0:
        return []

    eff_overlap = max(0, min(overlap_tokens, body_budget // 2))
    stride = max(1, body_budget - eff_overlap)

    chunks: List[TokenizedChunk] = []
    n_body = len(body_ids)
    start = 0
    chunk_idx = 0

    while start < n_body:
        end = min(start + body_budget, n_body)
        sub_ids = list(body_ids[start:end])
        sub_labels = list(body_labels[start:end])

        # Mask overlap prefix on continuation chunks so no token is ever double-counted
        if chunk_idx > 0 and eff_overlap > 0:
            mask_len = min(eff_overlap, len(sub_labels))
            for i in range(mask_len):
                sub_labels[i] = IGNORE_INDEX

        sup_count = sum(1 for lbl in sub_labels if lbl != IGNORE_INDEX)
        if sup_count > 0:
            approx_bytes = (
                int(round(total_supervised_bytes * (sup_count / total_sup_tokens)))
                if total_supervised_bytes > 0
                else 0
            )
            full_ids = hdr + sub_ids
            full_labels = hdr_labels + sub_labels
            chunks.append(
                TokenizedChunk(
                    sample_id=sample_id,
                    doc_id=doc_id,
                    chunk_index=chunk_idx,
                    input_ids=full_ids,
                    labels=full_labels,
                    recency_weight=float(recency_weight),
                    supervised_tokens=sup_count,
                    supervised_utf8_bytes=approx_bytes,
                )
            )
        chunk_idx += 1
        if end >= n_body:
            break
        start += stride

    return chunks


def pack_tokenized_chunks(
    chunks: Sequence[TokenizedChunk],
    *,
    max_seq_len: int,
    eos_token_id: int,
) -> List[TokenizedChunk]:
    """First-Fit Decreasing (FFD) sequence packing with per-doc position_ids reset.

    Each packed sequence preserves:
      - `position_ids`: resets to 0..len(doc)-1 for every document inside the bin.
      - `token_weights`: exact per-token recency_weight matching its source document.
      - `doc_boundaries`: cumulative start offsets `[0, L1, L1+L2, ...]` for boundary tracking.
      - Cross-document isolation on labels: first token of every subsequent document in a bin
        has `labels = -100` so shifting logits NEVER predicts doc k+1's first token from doc k.
    """
    if not chunks:
        return []

    indexed = sorted(enumerate(chunks), key=lambda kv: len(kv[1].input_ids), reverse=True)
    bins: List[List[TokenizedChunk]] = []
    bin_lengths: List[int] = []

    for _, ch in indexed:
        seq_len = len(ch.input_ids)
        if seq_len > max_seq_len:
            ch = TokenizedChunk(
                sample_id=ch.sample_id,
                doc_id=ch.doc_id,
                chunk_index=ch.chunk_index,
                input_ids=ch.input_ids[:max_seq_len],
                labels=ch.labels[:max_seq_len],
                recency_weight=ch.recency_weight,
                supervised_tokens=sum(1 for x in ch.labels[:max_seq_len] if x != IGNORE_INDEX),
                supervised_utf8_bytes=ch.supervised_utf8_bytes,
            )
            seq_len = len(ch.input_ids)

        placed = False
        for b_idx, cur_len in enumerate(bin_lengths):
            # Reserve 1 separator EOS token between packed documents if needed
            extra = 1 if (cur_len > 0 and bins[b_idx][-1].input_ids[-1] != eos_token_id) else 0
            if cur_len + extra + seq_len <= max_seq_len:
                bins[b_idx].append(ch)
                bin_lengths[b_idx] = cur_len + extra + seq_len
                placed = True
                break
        if not placed:
            bins.append([ch])
            bin_lengths.append(seq_len)

    packed: List[TokenizedChunk] = []
    for p_idx, group in enumerate(bins):
        p_ids: List[int] = []
        p_labels: List[int] = []
        p_pos: List[int] = []
        p_weights: List[float] = []
        boundaries: List[int] = [0]
        total_sup = 0
        total_bytes = 0

        for d_idx, ch in enumerate(group):
            if d_idx > 0 and p_ids and p_ids[-1] != eos_token_id:
                p_ids.append(int(eos_token_id))
                p_labels.append(IGNORE_INDEX)
                p_pos.append(p_pos[-1] + 1)
                p_weights.append(0.0)
                boundaries[-1] = len(p_ids)

            doc_ids = list(ch.input_ids)
            doc_labels = list(ch.labels)
            if d_idx > 0 and doc_labels:
                # Guarantee zero cross-document label prediction across boundary
                doc_labels[0] = IGNORE_INDEX

            doc_len = len(doc_ids)
            p_ids.extend(doc_ids)
            p_labels.extend(doc_labels)
            p_pos.extend(range(doc_len))
            p_weights.extend([float(ch.recency_weight)] * doc_len)
            boundaries.append(len(p_ids))
            total_sup += sum(1 for x in doc_labels if x != IGNORE_INDEX)
            total_bytes += ch.supervised_utf8_bytes

        mean_w = (
            sum(ch.recency_weight * max(1, ch.supervised_tokens) for ch in group)
            / max(1, sum(max(1, ch.supervised_tokens) for ch in group))
        )
        packed.append(
            TokenizedChunk(
                sample_id=f"packed_{p_idx}",
                doc_id=",".join(ch.doc_id for ch in group[:3]),
                chunk_index=p_idx,
                input_ids=p_ids,
                labels=p_labels,
                recency_weight=float(mean_w),
                supervised_tokens=total_sup,
                supervised_utf8_bytes=total_bytes,
                position_ids=p_pos,
                token_weights=p_weights,
                doc_boundaries=boundaries,
            )
        )

    return packed


def normalize_recency_weights(chunks: Sequence[TokenizedChunk]) -> None:
    """Normalize recency weights in-place so mean active weight == 1.0."""
    if not chunks:
        return
    total_tok = sum(max(1, c.supervised_tokens) for c in chunks)
    weighted_tok = sum(max(0.0, c.recency_weight) * max(1, c.supervised_tokens) for c in chunks)
    mean_w = weighted_tok / max(1, total_tok)
    if mean_w <= 1e-12:
        return
    inv = 1.0 / mean_w
    for ch in chunks:
        ch.recency_weight = float(ch.recency_weight * inv)
        if ch.token_weights is not None:
            ch.token_weights = [float(w * inv) for w in ch.token_weights]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def subsample_records(
    records: Sequence[Dict[str, Any]],
    fraction: float,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministic seeded subsampling (supports --data-fraction 0.1 mini-SFT checks)."""
    if fraction >= 1.0 or not records:
        return list(records)
    if fraction <= 0.0:
        raise ValueError(f"data_fraction must be in (0, 1], got {fraction}")
    n_keep = max(1, int(round(len(records) * fraction)))
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(len(records)), n_keep))
    return [records[i] for i in indices]


def build_lm_target_regex(lm_leaf_names: Sequence[str]) -> str:
    """Build a PEFT full-match regex matching ONLY language-model linear modules.

    Explicitly excludes every vision/multimodal path via negative lookahead so LoRA
    can NEVER attach to Qwen3.5's frozen vision encoder even if leaf names collide.
    """
    vision_union = "|".join(re.escape(p) for p in VISION_MODULE_PATTERNS)
    leaf_union = "|".join(re.escape(n) for n in sorted(set(lm_leaf_names)))
    return rf"^(?!.*(?:{vision_union})).*(?:^|\.)(?:{leaf_union})$"


# ---------------------------------------------------------------------------
# PyTorch / HuggingFace / PEFT Training Stack (guarded imports)
# ---------------------------------------------------------------------------


def _require_gpu_stack() -> Tuple[Any, Any, Any]:
    """Lazily import torch, transformers, and peft so CPU utilities remain importable."""
    try:
        import peft
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "PyTorch, transformers (>=5.0), and peft are required for model training. "
            "Run training on Google Colab G4 (see notebooks/01_train_sft_qwen35.ipynb)."
        ) from exc
    return torch, transformers, peft


def inspect_cuda_environment(torch_mod: Any) -> Dict[str, Any]:
    """Log GPU name, VRAM, compute capability, and sm_120 Blackwell readiness."""
    info: Dict[str, Any] = {
        "cuda_available": bool(torch_mod.cuda.is_available()),
        "torch_version": getattr(torch_mod, "__version__", "unknown"),
        "cuda_version": getattr(torch_mod.version, "cuda", None),
    }
    if torch_mod.cuda.is_available():
        props = torch_mod.cuda.get_device_properties(0)
        cap = torch_mod.cuda.get_device_capability(0)
        arch_list = (
            list(torch_mod.cuda.get_arch_list())
            if hasattr(torch_mod.cuda, "get_arch_list")
            else []
        )
        info.update(
            {
                "device_name": props.name,
                "total_vram_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"sm_{cap[0]}{cap[1]}",
                "arch_list": arch_list,
                "bf16_supported": bool(torch_mod.cuda.is_bf16_supported()),
            }
        )
        if cap[0] >= 12 and not any("120" in a or "12" in a for a in arch_list):
            logger.warning(
                "Blackwell GPU (%s, sm_%d%d) detected, but torch arch_list=%s may lack native sm_120!",
                props.name,
                cap[0],
                cap[1],
                arch_list,
            )
    return info


def _dtype_kwarg(from_pretrained_fn: Callable[..., Any], dtype_val: Any) -> Dict[str, Any]:
    """Use `dtype=` on transformers v5+ or `torch_dtype=` on older versions seamlessly."""
    try:
        sig = inspect.signature(from_pretrained_fn)
        if "dtype" in sig.parameters:
            return {"dtype": dtype_val}
    except (TypeError, ValueError):
        pass
    return {"torch_dtype": dtype_val}


def load_qwen35_tokenizer(model_id: str, trust_remote_code: bool = False) -> Any:
    """Load Qwen3.5 tokenizer cleanly (falling back to AutoProcessor.tokenizer if needed)."""
    _, transformers, _ = _require_gpu_stack()
    try:
        tok = transformers.AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
        )
    except Exception:
        proc = transformers.AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=trust_remote_code,
        )
        tok = proc.tokenizer
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    return tok


def maybe_apply_liger_kernel(use_liger: str = "auto") -> Dict[str, Any]:
    """Detect and optionally enable Liger-Kernel fused ops for Qwen3.5."""
    status: Dict[str, Any] = {
        "requested": use_liger,
        "liger_available": False,
        "patched_model_ops": False,
        "fused_linear_ce_cls": None,
    }
    if use_liger == "off":
        return status

    try:
        import liger_kernel.transformers as liger_tf  # type: ignore

        status["liger_available"] = True
        if hasattr(liger_tf, "LigerFusedLinearCrossEntropyLoss"):
            status["fused_linear_ce_cls"] = liger_tf.LigerFusedLinearCrossEntropyLoss
        for fn_name in (
            "apply_liger_kernel_to_qwen3_5",
            "apply_liger_kernel_to_qwen3",
        ):
            patch_fn = getattr(liger_tf, fn_name, None)
            if patch_fn is not None:
                # Patch RMSNorm/RoPE/SwiGLU; we handle weighted chunked/fused CE explicitly
                sig = inspect.signature(patch_fn)
                kwargs: Dict[str, Any] = {}
                if "fused_linear_cross_entropy" in sig.parameters:
                    kwargs["fused_linear_cross_entropy"] = False
                if "cross_entropy" in sig.parameters:
                    kwargs["cross_entropy"] = False
                patch_fn(**kwargs)
                status["patched_model_ops"] = True
                logger.info("Applied Liger Kernel optimizations via %s(%s)", fn_name, kwargs)
                break
    except ImportError:
        if use_liger == "on":
            logger.warning(
                "Liger Kernel requested (--use-liger on) but not installed; "
                "falling back to memory-safe Chunked Linear Cross-Entropy."
            )
    except Exception as exc:
        logger.warning("Liger Kernel patch skipped (%s); using Chunked Linear Cross-Entropy.", exc)

    return status


def load_qwen35_for_text_sft(
    model_id: str,
    *,
    precision: str = "bf16",
    attn_implementation: str = "sdpa",
    trust_remote_code: bool = False,
) -> Any:
    """Load Qwen3.5 safely for text-only BF16 LoRA (or opt-in 4-bit with warning)."""
    torch, transformers, _ = _require_gpu_stack()

    load_kwargs: Dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if attn_implementation and attn_implementation != "auto":
        load_kwargs["attn_implementation"] = attn_implementation

    if precision == "bf16":
        if torch.cuda.is_available():
            load_kwargs["device_map"] = {"": 0}
        dtype_val = torch.bfloat16
    elif precision == "4bit":
        logger.warning(
            "WARNING: --precision 4bit requested for %s. Qwen3.5 uses Gated DeltaNet recurrent "
            "linear-attention layers that suffer quantization discrepancy in 4-bit NF4. "
            "Full 16-bit BF16 LoRA (--precision bf16) is strongly recommended on Colab G4 (96 GB).",
            model_id,
        )
        bnb_kwargs: Dict[str, Any] = {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": torch.bfloat16,
        }
        try:
            bnb_sig = inspect.signature(transformers.BitsAndBytesConfig.__init__)
            if "llm_int8_skip_modules" in bnb_sig.parameters:
                bnb_kwargs["llm_int8_skip_modules"] = [
                    "visual",
                    "vision_tower",
                    "merger",
                    "lm_head",
                ]
        except (TypeError, ValueError):
            pass
        bnb_cfg = transformers.BitsAndBytesConfig(**bnb_kwargs)
        load_kwargs["quantization_config"] = bnb_cfg
        load_kwargs["device_map"] = {"": 0} if torch.cuda.is_available() else "auto"
        dtype_val = torch.bfloat16
    else:
        raise ValueError(f"Unsupported precision={precision!r}; choose 'bf16' or '4bit'.")

    # Prefer AutoModelForCausalLM if supported; seamlessly fall back to
    # AutoModelForImageTextToText for early-fusion multimodal Qwen3.5 configs.
    loaders: List[Tuple[str, Any]] = []
    if hasattr(transformers, "AutoModelForCausalLM"):
        loaders.append(("AutoModelForCausalLM", transformers.AutoModelForCausalLM))
    if hasattr(transformers, "AutoModelForImageTextToText"):
        loaders.append(("AutoModelForImageTextToText", transformers.AutoModelForImageTextToText))
    elif hasattr(transformers, "AutoModelForVision2Seq"):
        loaders.append(("AutoModelForVision2Seq", transformers.AutoModelForVision2Seq))

    last_err: Optional[Exception] = None
    model = None
    for loader_name, loader_cls in loaders:
        try:
            call_kwargs = dict(load_kwargs)
            call_kwargs.update(_dtype_kwarg(loader_cls.from_pretrained, dtype_val))
            logger.info("Loading %s via %s (precision=%s)...", model_id, loader_name, precision)
            model = loader_cls.from_pretrained(model_id, **call_kwargs)
            logger.info("Successfully loaded %s with %s", model_id, type(model).__name__)
            break
        except (ValueError, KeyError, OSError) as exc:
            last_err = exc
            logger.info("%s did not match %s (%s); trying next loader...", loader_name, model_id, exc)

    if model is None:
        raise RuntimeError(f"Failed to load {model_id}: {last_err}") from last_err

    # Disable KV cache during training (required for gradient checkpointing)
    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config") and model.config.text_config is not None:
            model.config.text_config.use_cache = False

    # Enforce non-thinking default in generation_config if present
    if getattr(model, "generation_config", None) is not None:
        if hasattr(model.generation_config, "enable_thinking"):
            model.generation_config.enable_thinking = False

    return model


_LIGER_CE_MODE_LOGGED: bool = False


def freeze_vision_modules(model: Any, *, offload_to_cpu: bool = True) -> int:
    """Strictly freeze all base parameters, set vision submodules to eval, and offload vision to CPU."""
    for param in model.parameters():
        param.requires_grad = False

    vision_param_count = 0
    for name, module in model.named_modules():
        lower_name = name.lower()
        if any(pat in lower_name for pat in VISION_MODULE_PATTERNS):
            module.eval()
            for p in module.parameters(recurse=False):
                p.requires_grad = False
                vision_param_count += p.numel()

    if offload_to_cpu and vision_param_count > 0:
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        inner = getattr(base, "model", base)
        for attr in ("visual", "vision_tower", "vision_encoder"):
            vmod = getattr(inner, attr, None)
            if vmod is not None and hasattr(vmod, "to"):
                try:
                    vmod.to("cpu")
                    logger.info(
                        "Offloaded frozen %s (%d params) to CPU for text-only training.",
                        attr,
                        vision_param_count,
                    )
                except Exception as exc:
                    logger.debug("Could not offload %s to CPU: %s", attr, exc)

    logger.info("Frozen base model (vision encoder params strictly frozen: %d)", vision_param_count)
    return vision_param_count


def discover_lm_lora_targets(model: Any) -> Tuple[List[str], str]:
    """Inspect model modules dynamically and return (lm_leaf_names, safe_target_regex).

    Matches attention, Gated DeltaNet, and MLP nn.Linear modules ONLY inside the language
    model backbone—never inside vision/multimodal encoders or lm_head.
    """
    torch, _, _ = _require_gpu_stack()
    discovered_known: set[str] = set()
    discovered_any_lm: set[str] = set()

    for full_name, module in model.named_modules():
        if not full_name:
            continue
        lower = full_name.lower()
        if any(pat in lower for pat in VISION_MODULE_PATTERNS):
            continue
        # Match standard nn.Linear as well as bitsandbytes Linear4bit
        is_linear = isinstance(module, torch.nn.Linear) or (
            "linear" in type(module).__name__.lower() and hasattr(module, "weight")
        )
        if not is_linear:
            continue
        leaf = full_name.split(".")[-1]
        if leaf in EXCLUDED_LM_LEAF_NAMES:
            continue
        discovered_any_lm.add(leaf)
        if leaf in KNOWN_LM_LINEAR_NAMES:
            discovered_known.add(leaf)

    chosen = sorted(discovered_known) if discovered_known else sorted(discovered_any_lm)
    if not chosen:
        raise RuntimeError("Could not discover any language-model linear layers for LoRA!")

    regex = build_lm_target_regex(chosen)
    logger.info("Discovered LM LoRA leaf projections: %s", chosen)
    return chosen, regex


def attach_lm_lora(
    model: Any,
    *,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float = 0.05,
    precision: str = "bf16",
    gradient_checkpointing: bool = True,
) -> Tuple[Any, Dict[str, Any]]:
    """Freeze vision tower, enable gradient checkpointing, attach LM-only LoRA, and audit."""
    _, _, peft = _require_gpu_stack()

    freeze_vision_modules(model)

    if precision == "4bit":
        # Keep non-quantized embeddings, lm_head, and RMSNorms in BF16 (avoiding +5GB FP32 bloat
        # from peft.prepare_model_for_kbit_training) while enabling gradient checkpointing cleanly.
        for p in model.parameters():
            p.requires_grad_(False)
        if gradient_checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
    elif gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    lm_leaves, target_regex = discover_lm_lora_targets(model)
    lora_cfg = peft.LoraConfig(
        task_type=peft.TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        target_modules=target_regex,
    )
    peft_model = peft.get_peft_model(model, lora_cfg)

    # Strict post-attachment audit: guarantee ZERO trainable parameters in vision encoder!
    audit = audit_trainable_parameters(peft_model)
    if audit["vision_trainable_params"] > 0:
        raise RuntimeError(
            f"SAFETY VIOLATION: {audit['vision_trainable_params']} vision parameters became trainable!"
        )
    if audit["trainable_params"] == 0:
        raise RuntimeError("No LoRA parameters were attached (trainable_params == 0)!")

    audit["target_leaves"] = lm_leaves
    audit["target_regex"] = target_regex
    logger.info(
        "LoRA audit PASSED | trainable=%s / total=%s (%.3f%%) | vision_trainable=0 | adapted_types=%s",
        f"{audit['trainable_params']:,}",
        f"{audit['total_params']:,}",
        audit["trainable_pct"],
        audit["adapted_leaf_counts"],
    )
    return peft_model, audit


def audit_trainable_parameters(model: Any) -> Dict[str, Any]:
    """Verify exact trainable/frozen parameter counts and confirm zero vision leakage."""
    trainable = 0
    total = 0
    vision_trainable = 0
    adapted_leaf_counts: Dict[str, int] = {}

    for name, param in model.named_parameters():
        n = param.numel()
        total += n
        if param.requires_grad:
            trainable += n
            lower = name.lower()
            if any(pat in lower for pat in VISION_MODULE_PATTERNS):
                vision_trainable += n
            parts = name.split(".")
            # Extract parent linear projection name before lora_A / lora_B
            proj_name = "other"
            for i, p in enumerate(parts):
                if p.startswith("lora_") and i > 0:
                    proj_name = parts[i - 1]
                    break
            adapted_leaf_counts[proj_name] = adapted_leaf_counts.get(proj_name, 0) + 1

    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100.0 * trainable / max(1, total), 4),
        "vision_trainable_params": vision_trainable,
        "adapted_leaf_counts": adapted_leaf_counts,
    }


# ---------------------------------------------------------------------------
# Memory-safe Chunked / Liger Weighted Cross-Entropy (248K Vocab Safe)
# ---------------------------------------------------------------------------


def _resolve_text_backbone_and_lm_head(model: Any) -> Tuple[Optional[Any], Optional[Any]]:
    """Resolve (text_backbone, lm_head) through PEFT / Qwen3.5 multimodal wrappers.

    Running `text_backbone(input_ids=..., attention_mask=..., position_ids=...)` executes
    all LoRA adapters in-place without materializing full `[B, T, 248320]` FP32 logits.
    """
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    lm_head = base.get_output_embeddings() if hasattr(base, "get_output_embeddings") else getattr(base, "lm_head", None)
    if lm_head is None:
        return None, None

    inner = getattr(base, "model", None)
    if inner is None:
        return None, None

    # Early-fusion multimodal Qwen3_5ForConditionalGeneration -> base.model.language_model
    if hasattr(inner, "language_model") and inner.language_model is not None:
        return inner.language_model, lm_head
    return inner, lm_head


def compute_chunked_weighted_ce_loss(
    model: Any,
    input_ids: Any,
    attention_mask: Any,
    labels: Any,
    token_weights: Optional[Any] = None,
    position_ids: Optional[Any] = None,
    *,
    ce_chunk_size: int = 512,
    fused_linear_ce_cls: Optional[Any] = None,
) -> Tuple[Any, float, int]:
    """Compute exact (optionally recency-weighted) causal LM cross-entropy without 248K logit OOM.

    Key optimization: filters out all `labels == -100` positions (context_header + OTHER turns)
    BEFORE calling `lm_head`, then evaluates `lm_head + F.cross_entropy` in chunks of
    `ce_chunk_size` tokens (using checkpointed chunked projection or Liger FusedLinearCE).

    Returns:
      (scalar_loss_tensor, unweighted_nll_sum_float, n_active_tokens)
    """
    torch, _, _ = _require_gpu_stack()
    F = torch.nn.functional

    backbone, lm_head = _resolve_text_backbone_and_lm_head(model)

    if backbone is not None and lm_head is not None:
        bb_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
        }
        if position_ids is not None:
            bb_kwargs["position_ids"] = position_ids
        outputs = backbone(**bb_kwargs)
        hidden = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

        # Standard causal shift: hidden[:, :-1] predicts labels[:, 1:]
        shift_hidden = hidden[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        flat_hidden = shift_hidden.view(-1, shift_hidden.size(-1))
        flat_labels = shift_labels.view(-1)

        active_mask = flat_labels != IGNORE_INDEX
        n_active = int(active_mask.sum().item())
        if n_active == 0:
            zero = hidden.sum() * 0.0
            return zero, 0.0, 0

        active_hidden = flat_hidden[active_mask]
        active_labels = flat_labels[active_mask]

        if token_weights is not None:
            shift_w = token_weights[:, 1:].contiguous().view(-1)
            active_weights = shift_w[active_mask].float()
        else:
            active_weights = None

        # Fast path: Liger FusedLinearCrossEntropyLoss (unweighted OR per-token weighted via reduction="none")
        global _LIGER_CE_MODE_LOGGED
        if fused_linear_ce_cls is not None:
            bias = getattr(lm_head, "bias", None)
            w_lm = lm_head.weight
            h_lm = active_hidden if active_hidden.dtype == w_lm.dtype else active_hidden.to(w_lm.dtype)
            if active_weights is None:
                try:
                    flce = fused_linear_ce_cls(ignore_index=IGNORE_INDEX, reduction="mean")
                    loss = flce(w_lm, h_lm, active_labels, bias)
                    if not _LIGER_CE_MODE_LOGGED:
                        logger.info("Cross-entropy backend: LigerFusedLinearCrossEntropyLoss (reduction='mean', dtype=%s)", w_lm.dtype)
                        _LIGER_CE_MODE_LOGGED = True
                    return loss, float(loss.detach().item()) * n_active, n_active
                except Exception as exc:
                    if not _LIGER_CE_MODE_LOGGED:
                        logger.info("LigerFusedLinearCE (mean) fallback to ChunkedLinearCE: %s", exc)
                        _LIGER_CE_MODE_LOGGED = True
            else:
                try:
                    flce = fused_linear_ce_cls(ignore_index=IGNORE_INDEX, reduction="none")
                    per_tok = flce(w_lm, h_lm, active_labels, bias)
                    unweighted_nll_sum = float(per_tok.detach().sum().item())
                    weight_denom = max(float(active_weights.sum().item()), 1e-8)
                    loss = (per_tok.float() * active_weights).sum() / weight_denom
                    if not _LIGER_CE_MODE_LOGGED:
                        logger.info("Cross-entropy backend: LigerFusedLinearCrossEntropyLoss (reduction='none', recency-weighted, dtype=%s)", w_lm.dtype)
                        _LIGER_CE_MODE_LOGGED = True
                    return loss, unweighted_nll_sum, n_active
                except Exception as exc:
                    if not _LIGER_CE_MODE_LOGGED:
                        logger.info("LigerFusedLinearCE (none) fallback to ChunkedLinearCE: %s", exc)
                        _LIGER_CE_MODE_LOGGED = True

        if not _LIGER_CE_MODE_LOGGED:
            logger.info("Cross-entropy backend: Checkpointed ChunkedLinearCE (chunk_size=%d)", ce_chunk_size)
            _LIGER_CE_MODE_LOGGED = True

        # Memory-safe chunked linear CE (peak logit mem ~ chunk_size * 248320 * 4B = 0.5 GB)
        weight_mat = lm_head.weight
        bias_vec = getattr(lm_head, "bias", None)

        def _chunk_ce(h_chunk: Any, y_chunk: Any) -> Any:
            logits_chunk = F.linear(h_chunk, weight_mat, bias_vec).float()
            return F.cross_entropy(logits_chunk, y_chunk, reduction="none")

        weighted_loss_sum = active_hidden.new_zeros((), dtype=torch.float32)
        unweighted_nll_sum = 0.0
        weight_denom = (
            float(active_weights.sum().item())
            if active_weights is not None
            else float(n_active)
        )
        weight_denom = max(weight_denom, 1e-8)

        for start in range(0, n_active, ce_chunk_size):
            end = min(start + ce_chunk_size, n_active)
            h_ch = active_hidden[start:end]
            y_ch = active_labels[start:end]
            if torch.is_grad_enabled() and h_ch.requires_grad:
                per_tok_nll = torch.utils.checkpoint.checkpoint(
                    _chunk_ce, h_ch, y_ch, use_reentrant=False
                )
            else:
                per_tok_nll = _chunk_ce(h_ch, y_ch)

            unweighted_nll_sum += float(per_tok_nll.detach().sum().item())
            if active_weights is not None:
                w_ch = active_weights[start:end]
                weighted_loss_sum = weighted_loss_sum + (per_tok_nll * w_ch).sum()
            else:
                weighted_loss_sum = weighted_loss_sum + per_tok_nll.sum()

        loss = weighted_loss_sum / weight_denom
        return loss, unweighted_nll_sum, n_active

    # Generic fallback if backbone/lm_head could not be separated
    fwd_kwargs: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "use_cache": False,
    }
    if position_ids is not None:
        fwd_kwargs["position_ids"] = position_ids
    outputs = model(**fwd_kwargs)
    logits = outputs.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    flat_logits = logits.view(-1, logits.size(-1))
    flat_labels = shift_labels.view(-1)
    active_mask = flat_labels != IGNORE_INDEX
    n_active = int(active_mask.sum().item())
    if n_active == 0:
        return logits.sum() * 0.0, 0.0, 0

    per_tok = F.cross_entropy(flat_logits[active_mask].float(), flat_labels[active_mask], reduction="none")
    unweighted_nll_sum = float(per_tok.detach().sum().item())
    if token_weights is not None:
        w = token_weights[:, 1:].contiguous().view(-1)[active_mask].float()
        loss = (per_tok * w).sum() / w.sum().clamp_min(1e-8)
    else:
        loss = per_tok.mean()
    return loss, unweighted_nll_sum, n_active


# ---------------------------------------------------------------------------
# Dataset preparation, Length-Bucketed Batching, and Collation
# ---------------------------------------------------------------------------


def prepare_speech_chunks(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int = 4096,
    overlap_tokens: int = 256,
    max_header_tokens: Optional[int] = None,
    post_dropout: float = 0.0,
    seed: int = 42,
    pack: bool = False,
    normalize_weights: bool = True,
) -> List[TokenizedChunk]:
    """Tokenize canonical SFT speech records into loss-masked chunks (optionally packed)."""
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 0
    rng = random.Random(seed)
    all_chunks: List[TokenizedChunk] = []
    posts_dropped_count = 0
    header_trimmed_count = 0
    header_cap = resolve_header_cap(max_seq_len, max_header_tokens)

    for idx, rec in enumerate(records):
        sample_id = str(rec.get("sample_id") or f"sample_{idx}")
        doc_id = str(rec.get("doc_id") or sample_id)
        recency_w = float(rec.get("recency_weight", 1.0))

        do_drop = (post_dropout > 0.0) and (rng.random() < post_dropout)
        if do_drop:
            posts_dropped_count += 1
        header_text, body_spans = build_speech_spans(rec, drop_posts=do_drop)
        if not body_spans:
            continue

        fitted_header = fit_header_to_budget(tokenizer, header_text, header_cap)
        header_trimmed_count += int(fitted_header != header_text)
        header_ids = [int(t) for t in tokenizer.encode(fitted_header, add_special_tokens=False)]
        body_ids, body_labels, sup_bytes = tokenize_spans_with_exact_mask(
            tokenizer,
            body_spans,
            eos_token_id=eos_id,
            supervise_eos=False,
        )
        chunks = chunk_speech_tokens(
            sample_id=sample_id,
            doc_id=doc_id,
            header_ids=header_ids,
            body_ids=body_ids,
            body_labels=body_labels,
            recency_weight=recency_w,
            max_seq_len=max_seq_len,
            overlap_tokens=overlap_tokens,
            max_header_tokens=max_header_tokens,
            total_supervised_bytes=sup_bytes,
        )
        all_chunks.extend(chunks)

    if header_trimmed_count:
        logger.info(
            "Dropped the oldest posts from %d/%d headers to fit max_header_tokens=%d",
            header_trimmed_count,
            len(records),
            header_cap,
        )
    if post_dropout > 0.0:
        logger.info(
            "Applied post_dropout=%.2f -> dropped [RECENT_POSTS] on %d/%d records",
            post_dropout,
            posts_dropped_count,
            len(records),
        )

    if normalize_weights:
        normalize_recency_weights(all_chunks)

    if pack:
        logger.info(
            "Packing %d speech chunks into bins of max_seq_len=%d "
            "(Note: length-bucketed batching without --pack guarantees strict zero "
            "DeltaNet recurrent state bleed across documents).",
            len(all_chunks),
            max_seq_len,
        )
        all_chunks = pack_tokenized_chunks(
            all_chunks,
            max_seq_len=max_seq_len,
            eos_token_id=eos_id,
        )

    return all_chunks


def prepare_keyword_chunks(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any,
    *,
    max_seq_len: int = 2048,
) -> List[TokenizedChunk]:
    """Tokenize canonical keyword_tasks records into Yes/No supervised chunks."""
    chunks: List[TokenizedChunk] = []
    for idx, rec in enumerate(records):
        prompt = format_keyword_sft_prompt(rec)
        answer_str = "Yes" if int(rec.get("label", 0)) == 1 else "No"

        prompt_ids = [int(t) for t in tokenizer.encode(prompt, add_special_tokens=False)]
        ans_ids = [int(t) for t in tokenizer.encode(answer_str, add_special_tokens=False)]
        if not ans_ids:
            continue
        # Truncate prompt from the middle/prefix side if exceeding budget, keeping the question tail
        max_prompt = max_seq_len - len(ans_ids)
        if len(prompt_ids) > max_prompt:
            keep_head = max_prompt // 3
            keep_tail = max_prompt - keep_head
            prompt_ids = prompt_ids[:keep_head] + prompt_ids[-keep_tail:]

        full_ids = prompt_ids + ans_ids
        full_labels = [IGNORE_INDEX] * len(prompt_ids) + ans_ids
        chunks.append(
            TokenizedChunk(
                sample_id=str(rec.get("task_id") or f"kw_{idx}"),
                doc_id=str(rec.get("doc_id") or f"doc_{idx}"),
                chunk_index=0,
                input_ids=full_ids,
                labels=full_labels,
                recency_weight=1.0,
                supervised_tokens=len(ans_ids),
                supervised_utf8_bytes=len(answer_str.encode("utf-8")),
            )
        )
    return chunks


def make_length_bucketed_batches(
    chunks: Sequence[TokenizedChunk],
    batch_size: int,
    *,
    shuffle: bool = True,
    seed: int = 42,
    bucket_mult: int = 32,
) -> List[List[int]]:
    """Group similar-length chunks into mini-batches to minimize padding with ZERO doc bleed."""
    n = len(chunks)
    if n == 0:
        return []
    indices = list(range(n))
    rng = random.Random(seed)
    if shuffle:
        # Sort by noisy length so epochs vary while keeping batches tight in length
        lengths = [len(c.input_ids) for c in chunks]
        max_l = max(1, max(lengths))
        noise_scale = 0.08 * max_l
        indices.sort(key=lambda i: lengths[i] + rng.uniform(-noise_scale, noise_scale))
    else:
        indices.sort(key=lambda i: len(chunks[i].input_ids))

    # Slice into mega-batches, then form mini-batches and shuffle batch order
    batches: List[List[int]] = []
    mega_size = max(batch_size, batch_size * bucket_mult)
    for start in range(0, n, mega_size):
        mega = indices[start : start + mega_size]
        mega.sort(key=lambda i: len(chunks[i].input_ids))
        for b_start in range(0, len(mega), batch_size):
            batches.append(mega[b_start : b_start + batch_size])

    if shuffle:
        rng.shuffle(batches)
    return batches


def collate_chunks(
    batch_chunks: Sequence[TokenizedChunk],
    *,
    pad_token_id: int,
    use_recency_weights: bool,
    pad_to_multiple_of: int = 8,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Pad a mini-batch of TokenizedChunks cleanly to a multiple of 8."""
    torch, _, _ = _require_gpu_stack()

    max_len = max(len(c.input_ids) for c in batch_chunks)
    if pad_to_multiple_of > 1:
        max_len = int(math.ceil(max_len / pad_to_multiple_of) * pad_to_multiple_of)

    bs = len(batch_chunks)
    input_ids = torch.full((bs, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), IGNORE_INDEX, dtype=torch.long)
    has_custom_pos = any(c.position_ids is not None for c in batch_chunks)
    position_ids = torch.zeros((bs, max_len), dtype=torch.long) if has_custom_pos else None
    token_weights = torch.zeros((bs, max_len), dtype=torch.float32) if use_recency_weights else None

    for i, ch in enumerate(batch_chunks):
        L = len(ch.input_ids)
        input_ids[i, :L] = torch.tensor(ch.input_ids, dtype=torch.long)
        attention_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(ch.labels, dtype=torch.long)
        if position_ids is not None:
            pos = ch.position_ids if ch.position_ids is not None else list(range(L))
            position_ids[i, :L] = torch.tensor(pos, dtype=torch.long)
        if token_weights is not None:
            if ch.token_weights is not None:
                token_weights[i, :L] = torch.tensor(ch.token_weights, dtype=torch.float32)
            else:
                token_weights[i, :L] = float(ch.recency_weight)

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "position_ids": position_ids,
        "token_weights": token_weights,
        "total_tokens": sum(len(c.input_ids) for c in batch_chunks),
        "supervised_tokens": sum(c.supervised_tokens for c in batch_chunks),
        "supervised_utf8_bytes": sum(c.supervised_utf8_bytes for c in batch_chunks),
    }
    if device is not None:
        for k in ("input_ids", "attention_mask", "labels", "position_ids", "token_weights"):
            if batch[k] is not None:
                batch[k] = batch[k].to(device, non_blocking=True)
    return batch


# ---------------------------------------------------------------------------
# Checkpoint Save / Resume & Evaluation Loops
# ---------------------------------------------------------------------------


def find_latest_checkpoint(output_dir: Path) -> Optional[Path]:
    """Locate the highest-step valid checkpoint-* directory inside output_dir."""
    if not output_dir.exists():
        return None
    candidates: List[Tuple[int, Path]] = []
    for child in output_dir.iterdir():
        if not child.is_dir():
            continue
        m = re.fullmatch(r"checkpoint-(\d+)", child.name)
        if m and (child / "adapter_config.json").exists():
            candidates.append((int(m.group(1)), child))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def save_training_checkpoint(
    *,
    output_dir: Path,
    step: int,
    model: Any,
    tokenizer: Any,
    optimizer: Any,
    scheduler: Any,
    state: Dict[str, Any],
    save_total_limit: int = 3,
) -> Path:
    """Save PEFT LoRA adapter + optimizer/scheduler/trainer state cleanly to Drive/disk."""
    torch, _, _ = _require_gpu_stack()
    ckpt_dir = output_dir / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(ckpt_dir))
    tokenizer.save_pretrained(str(ckpt_dir))
    torch.save(
        {
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "global_step": step,
            "epoch": state["epoch"],
            "batch_idx": state["batch_idx"],
            "best_val_loss": state.get("best_val_loss"),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        ckpt_dir / "training_state.pt",
    )
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    logger.info("Saved checkpoint to %s (step=%d)", ckpt_dir, step)

    # Prune oldest checkpoints beyond save_total_limit
    if save_total_limit > 0:
        all_ckpts: List[Tuple[int, Path]] = []
        for child in output_dir.iterdir():
            if child.is_dir():
                m = re.fullmatch(r"checkpoint-(\d+)", child.name)
                if m:
                    all_ckpts.append((int(m.group(1)), child))
        all_ckpts.sort(key=lambda x: x[0])
        while len(all_ckpts) > save_total_limit:
            _, old_dir = all_ckpts.pop(0)
            shutil.rmtree(old_dir, ignore_errors=True)
            logger.info("Pruned old checkpoint %s", old_dir)

    return ckpt_dir


def evaluate_speech_validation(
    model: Any,
    val_chunks: Sequence[TokenizedChunk],
    *,
    pad_token_id: int,
    batch_size: int,
    ce_chunk_size: int,
    device: Any,
    max_val_chunks: Optional[int] = None,
) -> Dict[str, Any]:
    """Evaluate unweighted Trump-only NLL, perplexity, and tokenizer-agnostic Bits-per-Byte."""
    torch, _, _ = _require_gpu_stack()
    eval_slice = list(val_chunks[:max_val_chunks]) if max_val_chunks else list(val_chunks)
    if not eval_slice:
        return {"val_loss": float("nan"), "val_ppl": float("nan"), "val_bpb": float("nan")}

    model.eval()
    batches = make_length_bucketed_batches(eval_slice, batch_size=batch_size, shuffle=False)
    total_nll = 0.0
    total_tokens = 0
    total_bytes = 0

    with torch.no_grad():
        for idx_list in batches:
            batch_chunks = [eval_slice[i] for i in idx_list]
            batch = collate_chunks(
                batch_chunks,
                pad_token_id=pad_token_id,
                use_recency_weights=False,
                device=device,
            )
            _, nll_sum, n_active = compute_chunked_weighted_ce_loss(
                model,
                batch["input_ids"],
                batch["attention_mask"],
                batch["labels"],
                token_weights=None,
                position_ids=batch["position_ids"],
                ce_chunk_size=ce_chunk_size,
            )
            total_nll += nll_sum
            total_tokens += n_active
            total_bytes += int(batch["supervised_utf8_bytes"])

    model.train()
    mean_nll = total_nll / max(1, total_tokens)
    ppl = math.exp(min(mean_nll, 20.0))
    bpb = (total_nll / (total_bytes * math.log(2.0))) if total_bytes > 0 else float("nan")
    return {
        "val_loss": round(mean_nll, 5),
        "val_ppl": round(ppl, 4),
        "val_bpb": round(bpb, 5),
        "val_supervised_tokens": total_tokens,
        "val_supervised_bytes": total_bytes,
    }


def evaluate_keyword_validation(
    model: Any,
    tokenizer: Any,
    val_records: Sequence[Mapping[str, Any]],
    *,
    max_seq_len: int,
    device: Any,
    max_eval_records: Optional[int] = None,
) -> Dict[str, Any]:
    """Score Yes/No log-odds on keyword_tasks_val and compute Brier, Log Loss, ECE, PR-AUC."""
    torch, _, _ = _require_gpu_stack()
    eval_recs = list(val_records[:max_eval_records]) if max_eval_records else list(val_records)
    if not eval_recs:
        return {}

    yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    no_ids = tokenizer.encode("No", add_special_tokens=False)
    yes_id, no_id = int(yes_ids[0]), int(no_ids[0])

    model.eval()
    logits_diff: List[float] = []
    labels: List[int] = []

    with torch.no_grad():
        for rec in eval_recs:
            prompt = format_keyword_sft_prompt(rec)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) > max_seq_len:
                head = max_seq_len // 3
                tail = max_seq_len - head
                ids = ids[:head] + ids[-tail:]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            out = model(input_ids=inp, use_cache=False)
            last_logits = out.logits[0, -1, :].float()
            diff = float((last_logits[yes_id] - last_logits[no_id]).item())
            logits_diff.append(diff)
            labels.append(int(rec["label"]))

    model.train()
    probs = logit_to_prob(logits_diff)
    metrics = evaluate_calibration_metrics(labels, probs)
    metrics.pop("reliability_bins", None)
    return metrics


# ---------------------------------------------------------------------------
# Main Trainer Entry Point
# ---------------------------------------------------------------------------


@dataclass
class SFTConfig:
    model_key: str = "9b"
    model_id: Optional[str] = None
    task: str = "speech_sft"  # speech_sft | keyword_sft
    precision: str = "bf16"  # bf16 | 4bit
    train_path: Optional[Path] = None
    val_path: Optional[Path] = None
    output_dir: Optional[Path] = None
    max_seq_len: int = 4096
    overlap_tokens: int = 256
    max_header_tokens: Optional[int] = None
    post_dropout: float = 0.0
    pack: bool = False
    recency_weighting: bool = True
    epochs: int = 1
    batch_size: Optional[int] = None
    grad_accum: Optional[int] = None
    lr: Optional[float] = None
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    max_grad_norm: float = 1.0
    lora_r: Optional[int] = None
    lora_alpha: Optional[int] = None
    lora_dropout: float = 0.05
    init_adapter: Optional[str] = None
    ce_chunk_size: int = 512
    use_liger: str = "auto"  # auto | on | off
    attn_implementation: str = "sdpa"
    gradient_checkpointing: bool = True
    save_steps: int = 250
    eval_steps: int = 250
    logging_steps: int = 10
    save_total_limit: int = 3
    max_val_chunks: Optional[int] = None
    resume_from_checkpoint: str = "auto"  # auto | none | /path/to/checkpoint
    data_fraction: float = 1.0
    benchmark_steps: int = 0
    cu_per_hour: float = 9.5
    seed: int = 42
    trust_remote_code: bool = False


def run_sft_training(cfg: SFTConfig) -> Dict[str, Any]:
    """Execute BF16/4-bit LoRA SFT (or --benchmark-steps dry run) for Qwen3.5."""
    torch, transformers, peft = _require_gpu_stack()

    # Silence repetitive kernels-community INFO spam during Qwen3.5 forward passes
    for _noisy in ("kernels", "kernels.utils", "kernels.layer", "httpx", "huggingface_hub.utils._http"):
        logging.getLogger(_noisy).setLevel(logging.WARNING)

    if cfg.model_key not in QWEN35_MODELS:
        raise ValueError(f"Unknown --model {cfg.model_key!r}; expected one of {list(QWEN35_MODELS)}")
    spec = QWEN35_MODELS[cfg.model_key]
    model_id = cfg.model_id or spec.hf_id

    paths = ProjectPaths()
    paths.ensure_dirs()
    if cfg.task == "speech_sft":
        train_path = cfg.train_path or paths.sft_train_path
        val_path = cfg.val_path or paths.sft_val_path
        default_out = paths.checkpoints_dir / f"qwen35_{cfg.model_key}_sft"
    elif cfg.task == "keyword_sft":
        train_path = cfg.train_path or paths.keyword_tasks_train_path
        val_path = cfg.val_path or paths.keyword_tasks_val_path
        default_out = paths.checkpoints_dir / f"qwen35_{cfg.model_key}_keyword_sft"
    else:
        raise ValueError(f"Unsupported --task {cfg.task!r}")

    output_dir = cfg.output_dir or default_out
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_size = cfg.batch_size if cfg.batch_size is not None else spec.default_batch_size
    grad_accum = cfg.grad_accum if cfg.grad_accum is not None else spec.default_grad_accum
    lr = cfg.lr if cfg.lr is not None else spec.default_lr
    lora_r = cfg.lora_r if cfg.lora_r is not None else spec.default_lora_r
    lora_alpha = cfg.lora_alpha if cfg.lora_alpha is not None else spec.default_lora_alpha

    # Reproducibility & TF32 speed on Blackwell G4
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    cuda_info = inspect_cuda_environment(torch)
    logger.info("Hardware environment: %s", json.dumps(cuda_info))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # Apply Liger Kernel before loading model if enabled
    liger_status = maybe_apply_liger_kernel(cfg.use_liger)

    # Load tokenizer & tokenize dataset
    tokenizer = load_qwen35_tokenizer(model_id, trust_remote_code=cfg.trust_remote_code)
    pad_token_id = int(tokenizer.pad_token_id)

    raw_train = read_jsonl(train_path)
    raw_train = subsample_records(raw_train, cfg.data_fraction, seed=cfg.seed)
    raw_val = read_jsonl(val_path) if val_path.exists() else []
    logger.info(
        "Loaded %d train records (fraction=%.3f) and %d val records from %s",
        len(raw_train),
        cfg.data_fraction,
        len(raw_val),
        train_path.parent,
    )

    if cfg.task == "speech_sft":
        train_chunks = prepare_speech_chunks(
            raw_train,
            tokenizer,
            max_seq_len=cfg.max_seq_len,
            overlap_tokens=cfg.overlap_tokens,
            max_header_tokens=cfg.max_header_tokens,
            post_dropout=cfg.post_dropout,
            seed=cfg.seed,
            pack=cfg.pack,
            normalize_weights=True,
        )
        val_chunks = prepare_speech_chunks(
            raw_val,
            tokenizer,
            max_seq_len=cfg.max_seq_len,
            overlap_tokens=cfg.overlap_tokens,
            max_header_tokens=cfg.max_header_tokens,
            post_dropout=0.0,
            seed=cfg.seed,
            pack=False,
            normalize_weights=False,
        )
    else:
        train_chunks = prepare_keyword_chunks(raw_train, tokenizer, max_seq_len=cfg.max_seq_len)
        val_chunks = []

    if not train_chunks:
        raise RuntimeError(f"Zero valid training chunks produced from {train_path}")

    total_train_toks = sum(len(c.input_ids) for c in train_chunks)
    total_sup_toks = sum(c.supervised_tokens for c in train_chunks)
    logger.info(
        "Prepared %d train chunks | total_tokens=%s | supervised_tokens=%s (%.1f%%)",
        len(train_chunks),
        f"{total_train_toks:,}",
        f"{total_sup_toks:,}",
        100.0 * total_sup_toks / max(1, total_train_toks),
    )

    # Load base Qwen3.5 model & attach LM-only LoRA (or resume existing adapter)
    base_model = load_qwen35_for_text_sft(
        model_id,
        precision=cfg.precision,
        attn_implementation=cfg.attn_implementation,
        trust_remote_code=cfg.trust_remote_code,
    )

    resume_dir: Optional[Path] = None
    if cfg.resume_from_checkpoint == "auto":
        resume_dir = find_latest_checkpoint(output_dir)
    elif cfg.resume_from_checkpoint and cfg.resume_from_checkpoint.lower() != "none":
        resume_dir = Path(cfg.resume_from_checkpoint)

    if resume_dir is not None and resume_dir.exists() and cfg.benchmark_steps <= 0:
        logger.info("Resuming PEFT LoRA adapter from %s", resume_dir)
        freeze_vision_modules(base_model)
        if cfg.gradient_checkpointing:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
        model = peft.PeftModel.from_pretrained(base_model, str(resume_dir), is_trainable=True)
        lora_audit = audit_trainable_parameters(model)
        if lora_audit["vision_trainable_params"] > 0:
            raise RuntimeError("Resumed adapter has trainable vision parameters!")
    elif cfg.init_adapter and Path(cfg.init_adapter).exists() and cfg.benchmark_steps <= 0:
        logger.info("Initializing trainable LoRA adapter from --init-adapter %s", cfg.init_adapter)
        freeze_vision_modules(base_model)
        if cfg.precision == "4bit":
            for p in base_model.parameters():
                p.requires_grad_(False)
        if cfg.gradient_checkpointing:
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
        model = peft.PeftModel.from_pretrained(base_model, str(cfg.init_adapter), is_trainable=True)
        lora_audit = audit_trainable_parameters(model)
        if lora_audit["vision_trainable_params"] > 0:
            raise RuntimeError("Init adapter has trainable vision parameters!")
    else:
        model, lora_audit = attach_lm_lora(
            base_model,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=cfg.lora_dropout,
            precision=cfg.precision,
            gradient_checkpointing=cfg.gradient_checkpointing,
        )

    # Compute optimizer schedule
    micro_batches_per_epoch = int(math.ceil(len(train_chunks) / batch_size))
    steps_per_epoch = max(1, int(math.ceil(micro_batches_per_epoch / grad_accum)))
    total_optim_steps = steps_per_epoch * cfg.epochs
    warmup_steps = max(1, int(round(total_optim_steps * cfg.warmup_ratio)))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    adam_kwargs: Dict[str, Any] = {"lr": lr, "weight_decay": cfg.weight_decay, "betas": (0.9, 0.95)}
    if torch.cuda.is_available():
        adam_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(trainable_params, **adam_kwargs)
    except (TypeError, RuntimeError):
        adam_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(trainable_params, **adam_kwargs)

    total_sched_steps = max(total_optim_steps, cfg.benchmark_steps + 10)
    min_ratio = max(0.0, min(1.0, float(cfg.min_lr_ratio)))

    def _lr_lambda(cur_step: int) -> float:
        if cur_step < warmup_steps:
            return float(cur_step + 1) / float(max(1, warmup_steps))
        progress = float(cur_step - warmup_steps) / float(max(1, total_sched_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    global_step = 0
    start_epoch = 0
    resume_batch_idx = 0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []

    if resume_dir is not None and (resume_dir / "training_state.pt").exists() and cfg.benchmark_steps <= 0:
        ckpt_state = torch.load(resume_dir / "training_state.pt", map_location="cpu", weights_only=False)
        optimizer.load_state_dict(ckpt_state["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt_state["scheduler_state_dict"])
        global_step = int(ckpt_state.get("global_step", 0))
        start_epoch = int(ckpt_state.get("epoch", 0))
        resume_batch_idx = int(ckpt_state.get("batch_idx", 0))
        if ckpt_state.get("best_val_loss") is not None:
            best_val_loss = float(ckpt_state["best_val_loss"])
        logger.info(
            "Restored optimizer/scheduler state: global_step=%d, epoch=%d, batch_idx=%d",
            global_step,
            start_epoch,
            resume_batch_idx,
        )

    # Save run configuration for reproducibility
    run_meta = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in dataclasses.asdict(cfg).items()},
        "resolved": {
            "model_id": model_id,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "effective_batch_size": batch_size * grad_accum,
            "lr": lr,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "steps_per_epoch": steps_per_epoch,
            "total_optim_steps": total_optim_steps,
            "warmup_steps": warmup_steps,
        },
        "cuda_info": cuda_info,
        "lora_audit": lora_audit,
        "liger_patched": liger_status["patched_model_ops"],
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Benchmark Dry-Run Mode (--benchmark-steps N)
    # ------------------------------------------------------------------
    if cfg.benchmark_steps > 0:
        return _run_benchmark_dry_run(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            train_chunks=train_chunks,
            pad_token_id=pad_token_id,
            batch_size=batch_size,
            grad_accum=grad_accum,
            steps_per_epoch=steps_per_epoch,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            fused_linear_ce_cls=liger_status["fused_linear_ce_cls"],
            model_id=model_id,
        )

    # ------------------------------------------------------------------
    # Full Training Loop
    # ------------------------------------------------------------------
    model.train()
    use_recency = cfg.recency_weighting and cfg.task == "speech_sft"
    fused_cls = liger_status["fused_linear_ce_cls"]
    train_start_time = time.perf_counter()

    def _micro_active_weight(chunks_in_micro: Sequence[TokenizedChunk]) -> float:
        w_sum = 0.0
        for ch in chunks_in_micro:
            if len(ch.labels) < 2:
                continue
            if use_recency:
                if ch.token_weights is not None:
                    w_sum += sum(
                        float(w)
                        for lbl, w in zip(ch.labels[1:], ch.token_weights[1:])
                        if lbl != IGNORE_INDEX
                    )
                else:
                    n_act = sum(1 for lbl in ch.labels[1:] if lbl != IGNORE_INDEX)
                    w_sum += float(n_act) * float(ch.recency_weight)
            else:
                w_sum += float(sum(1 for lbl in ch.labels[1:] if lbl != IGNORE_INDEX))
        return w_sum

    for epoch in range(start_epoch, cfg.epochs):
        batches = make_length_bucketed_batches(
            train_chunks,
            batch_size=batch_size,
            shuffle=True,
            seed=cfg.seed + epoch,
        )
        optimizer.zero_grad(set_to_none=True)
        accum_weighted_loss = 0.0
        accum_weight_denom = 0.0
        accum_nll = 0.0
        accum_sup_toks = 0
        accum_total_toks = 0
        micro_count = 0
        step_weight_denom = 0.0
        step_t0 = time.perf_counter()

        for b_idx, idx_list in enumerate(batches):
            if epoch == start_epoch and b_idx < resume_batch_idx:
                continue

            if micro_count == 0:
                # Exact step-level active weight denominator across all grad_accum micro-batches
                # prevents short-document batches (e.g. daily tweets) from being overweighted!
                win_end = min(b_idx + grad_accum, len(batches))
                step_weight_denom = sum(
                    _micro_active_weight([train_chunks[i] for i in batches[j]])
                    for j in range(b_idx, win_end)
                )
                step_weight_denom = max(step_weight_denom, 1e-8)

            batch_chunks = [train_chunks[i] for i in idx_list]
            micro_w = _micro_active_weight(batch_chunks)
            batch = collate_chunks(
                batch_chunks,
                pad_token_id=pad_token_id,
                use_recency_weights=use_recency,
                device=device,
            )

            with torch.amp.autocast(
                device_type="cuda" if torch.cuda.is_available() else "cpu",
                dtype=torch.bfloat16,
                enabled=torch.cuda.is_available(),
            ):
                loss, nll_sum, n_active = compute_chunked_weighted_ce_loss(
                    model,
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["labels"],
                    token_weights=batch["token_weights"],
                    position_ids=batch["position_ids"],
                    ce_chunk_size=cfg.ce_chunk_size,
                    fused_linear_ce_cls=fused_cls,
                )

            if n_active > 0 and micro_w > 0.0:
                scaled_loss = loss * (micro_w / step_weight_denom)
                scaled_loss.backward()
                accum_weighted_loss += float(loss.detach().item()) * micro_w
                accum_weight_denom += micro_w

            accum_nll += nll_sum
            accum_sup_toks += n_active
            accum_total_toks += int(batch["total_tokens"])
            micro_count += 1

            is_last_batch = b_idx == len(batches) - 1
            if micro_count < grad_accum and not is_last_batch:
                continue

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm).item()
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            step_dt = max(1e-6, time.perf_counter() - step_t0)
            avg_step_loss = accum_weighted_loss / max(accum_weight_denom, 1e-8)
            unweighted_step_nll = accum_nll / max(1, accum_sup_toks)
            tok_per_sec = accum_total_toks / step_dt
            vram_gb = (
                torch.cuda.max_memory_allocated() / (1024**3)
                if torch.cuda.is_available()
                else 0.0
            )

            if global_step % cfg.logging_steps == 0 or global_step == 1:
                cur_lr = scheduler.get_last_lr()[0]
                rec_log = {
                    "step": global_step,
                    "epoch": round(epoch + (b_idx + 1) / len(batches), 4),
                    "loss": round(avg_step_loss, 5),
                    "unweighted_nll": round(unweighted_step_nll, 5),
                    "lr": cur_lr,
                    "grad_norm": round(grad_norm, 4),
                    "sec_per_step": round(step_dt, 3),
                    "tok_per_sec": round(tok_per_sec, 1),
                    "peak_vram_gb": round(vram_gb, 2),
                }
                history.append(rec_log)
                logger.info(
                    "step %d/%d | loss=%.4f | nll=%.4f | lr=%.2e | gnorm=%.2f | %.2fs/step | %.0f tok/s | VRAM=%.1fGB",
                    global_step,
                    total_optim_steps,
                    avg_step_loss,
                    unweighted_step_nll,
                    cur_lr,
                    grad_norm,
                    step_dt,
                    tok_per_sec,
                    vram_gb,
                )

            # Periodic validation
            if cfg.eval_steps > 0 and global_step % cfg.eval_steps == 0:
                val_metrics = _run_validation_step(
                    cfg=cfg,
                    model=model,
                    tokenizer=tokenizer,
                    val_chunks=val_chunks,
                    raw_val=raw_val,
                    pad_token_id=pad_token_id,
                    batch_size=batch_size,
                    device=device,
                )
                if val_metrics:
                    logger.info("Validation @ step %d: %s", global_step, json.dumps(val_metrics))
                    history.append({"step": global_step, "eval": val_metrics})
                    metric_key = "val_loss" if cfg.task == "speech_sft" else "log_loss"
                    cur_val = val_metrics.get(metric_key)
                    if cur_val is not None and cur_val < best_val_loss:
                        best_val_loss = float(cur_val)
                        best_dir = output_dir / "best_adapter"
                        best_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(str(best_dir))
                        tokenizer.save_pretrained(str(best_dir))
                        logger.info("Updated best_adapter (val %s=%.5f)", metric_key, best_val_loss)

            # Periodic checkpointing to Google Drive / disk
            if cfg.save_steps > 0 and global_step % cfg.save_steps == 0:
                save_training_checkpoint(
                    output_dir=output_dir,
                    step=global_step,
                    model=model,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    state={
                        "global_step": global_step,
                        "epoch": epoch,
                        "batch_idx": b_idx + 1,
                        "best_val_loss": best_val_loss,
                        "history_tail": history[-20:],
                    },
                    save_total_limit=cfg.save_total_limit,
                )

            accum_weighted_loss = 0.0
            accum_weight_denom = 0.0
            accum_nll = 0.0
            accum_sup_toks = 0
            accum_total_toks = 0
            micro_count = 0
            step_weight_denom = 0.0
            step_t0 = time.perf_counter()

        resume_batch_idx = 0

    # Final validation & adapter export
    final_val = _run_validation_step(
        cfg=cfg,
        model=model,
        tokenizer=tokenizer,
        val_chunks=val_chunks,
        raw_val=raw_val,
        pad_token_id=pad_token_id,
        batch_size=batch_size,
        device=device,
    )
    final_dir = output_dir / "final_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    elapsed_hr = (time.perf_counter() - train_start_time) / 3600.0
    summary = {
        "model_key": cfg.model_key,
        "model_id": model_id,
        "task": cfg.task,
        "precision": cfg.precision,
        "global_steps": global_step,
        "elapsed_hours": round(elapsed_hr, 4),
        "estimated_colab_cus": round(elapsed_hr * cfg.cu_per_hour, 2),
        "peak_vram_gb": round(
            torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0,
            2,
        ),
        "best_val_loss": best_val_loss if math.isfinite(best_val_loss) else None,
        "final_val": final_val,
        "final_adapter_dir": str(final_dir),
    }
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "training_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("Training complete! Summary: %s", json.dumps(summary, indent=2))
    return summary


def _run_validation_step(
    *,
    cfg: SFTConfig,
    model: Any,
    tokenizer: Any,
    val_chunks: Sequence[TokenizedChunk],
    raw_val: Sequence[Mapping[str, Any]],
    pad_token_id: int,
    batch_size: int,
    device: Any,
) -> Dict[str, Any]:
    if cfg.task == "speech_sft" and val_chunks:
        return evaluate_speech_validation(
            model,
            val_chunks,
            pad_token_id=pad_token_id,
            batch_size=batch_size,
            ce_chunk_size=cfg.ce_chunk_size,
            device=device,
            max_val_chunks=cfg.max_val_chunks,
        )
    if cfg.task == "keyword_sft" and raw_val:
        return evaluate_keyword_validation(
            model,
            tokenizer,
            raw_val,
            max_seq_len=cfg.max_seq_len,
            device=device,
            max_eval_records=cfg.max_val_chunks,
        )
    return {}


def _run_benchmark_dry_run(
    *,
    model: Any,
    optimizer: Any,
    scheduler: Any,
    train_chunks: Sequence[TokenizedChunk],
    pad_token_id: int,
    batch_size: int,
    grad_accum: int,
    steps_per_epoch: int,
    cfg: SFTConfig,
    device: Any,
    output_dir: Path,
    fused_linear_ce_cls: Optional[Any],
    model_id: str,
) -> Dict[str, Any]:
    """Run --benchmark-steps N dry-run timing exact sec/step, VRAM, and projected Colab CUs."""
    torch, _, _ = _require_gpu_stack()
    model.train()
    use_recency = cfg.recency_weighting and cfg.task == "speech_sft"
    fused_cls = fused_linear_ce_cls
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    gpu_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "CPU"
    )

    batches = make_length_bucketed_batches(train_chunks, batch_size=batch_size, shuffle=True, seed=cfg.seed)
    warmup_steps = min(5, max(1, cfg.benchmark_steps // 10))
    total_bench_steps = cfg.benchmark_steps

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    timed_steps = 0
    timed_sec = 0.0
    timed_total_toks = 0
    timed_sup_toks = 0
    timed_loss_sum = 0.0
    batch_cursor = 0

    logger.info(
        "Running %d-step %s benchmark dry-run (warmup=%d steps, precision=%s, max_seq_len=%d, batch_size=%d, grad_accum=%d)...",
        total_bench_steps,
        gpu_name,
        warmup_steps,
        cfg.precision,
        cfg.max_seq_len,
        batch_size,
        grad_accum,
    )

    for step in range(total_bench_steps):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        optimizer.zero_grad(set_to_none=True)
        step_toks = 0
        step_sup = 0
        step_loss = 0.0
        for _ in range(grad_accum):
            idx_list = batches[batch_cursor % len(batches)]
            batch_cursor += 1
            batch_chunks = [train_chunks[i] for i in idx_list]
            batch = collate_chunks(
                batch_chunks,
                pad_token_id=pad_token_id,
                use_recency_weights=use_recency,
                device=device,
            )
            with torch.amp.autocast(
                device_type="cuda" if torch.cuda.is_available() else "cpu",
                dtype=torch.bfloat16,
                enabled=torch.cuda.is_available(),
            ):
                loss, _, n_active = compute_chunked_weighted_ce_loss(
                    model,
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["labels"],
                    token_weights=batch["token_weights"],
                    position_ids=batch["position_ids"],
                    ce_chunk_size=cfg.ce_chunk_size,
                    fused_linear_ce_cls=fused_cls,
                )
            (loss / grad_accum).backward()
            step_loss += float(loss.detach().item())
            step_toks += int(batch["total_tokens"])
            step_sup += n_active

        torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
        optimizer.step()
        scheduler.step()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        if step >= warmup_steps:
            timed_steps += 1
            timed_sec += dt
            timed_total_toks += step_toks
            timed_sup_toks += step_sup
            timed_loss_sum += step_loss / max(1, grad_accum)

    sec_per_step = timed_sec / max(1, timed_steps)
    tok_per_sec = timed_total_toks / max(1e-6, timed_sec)
    sup_tok_per_sec = timed_sup_toks / max(1e-6, timed_sec)
    toks_per_step = timed_total_toks / max(1, timed_steps)
    sup_toks_per_step = timed_sup_toks / max(1, timed_steps)
    peak_alloc_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    peak_res_gb = (
        torch.cuda.max_memory_reserved() / (1024**3) if torch.cuda.is_available() else 0.0
    )
    projected_hours = (sec_per_step * steps_per_epoch) / 3600.0
    projected_cus = projected_hours * cfg.cu_per_hour

    report = {
        "mode": "benchmark_dry_run",
        "gpu_name": gpu_name,
        "model_key": cfg.model_key,
        "model_id": model_id,
        "precision": cfg.precision,
        "max_seq_len": cfg.max_seq_len,
        "overlap_tokens": cfg.overlap_tokens,
        "pack": cfg.pack,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "benchmark_steps": total_bench_steps,
        "timed_steps": timed_steps,
        "sec_per_step": round(sec_per_step, 4),
        "tokens_per_step": round(toks_per_step, 1),
        "supervised_tokens_per_step": round(sup_toks_per_step, 1),
        "tokens_per_sec": round(tok_per_sec, 1),
        "supervised_tokens_per_sec": round(sup_tok_per_sec, 1),
        "mean_timed_loss": round(timed_loss_sum / max(1, timed_steps), 4),
        "peak_vram_allocated_gb": round(peak_alloc_gb, 2),
        "peak_vram_reserved_gb": round(peak_res_gb, 2),
        "steps_per_epoch": steps_per_epoch,
        "projected_hours_1_epoch": round(projected_hours, 3),
        "cu_per_hour_assumed": cfg.cu_per_hour,
        "projected_colab_cus_1_epoch": round(projected_cus, 2),
    }
    report_path = output_dir / "benchmark_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("=== %s BENCHMARK REPORT ===\n%s", gpu_name, json.dumps(report, indent=2))
    return report


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BF16 LoRA SFT Trainer for Qwen3.5 (4B / 9B / 27B) on Colab G4."
    )
    parser.add_argument("--model", dest="model_key", choices=list(QWEN35_MODELS.keys()), default="9b")
    parser.add_argument("--model-id", type=str, default=None, help="Optional HF model ID override.")
    parser.add_argument(
        "--task",
        choices=["speech_sft", "keyword_sft"],
        default="speech_sft",
        help="speech_sft (next-token speaker SFT) or keyword_sft (Yes/No keyword adapter).",
    )
    parser.add_argument(
        "--precision",
        choices=["bf16", "4bit"],
        default="bf16",
        help="Default bf16 (recommended for Qwen3.5 Gated DeltaNet); 4bit emits warning.",
    )
    parser.add_argument("--train-path", type=Path, default=None)
    parser.add_argument("--val-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--overlap-tokens", type=int, default=256)
    parser.add_argument("--max-header-tokens", type=int, default=None)
    parser.add_argument("--post-dropout", type=float, default=0.0, help="Fraction of train docs with [RECENT_POSTS] dropped.")
    parser.add_argument("--pack", action="store_true", help="Enable FFD sequence packing.")
    parser.add_argument(
        "--recency-weighting",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply per-sample recency_weight to token cross-entropy loss.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Cosine decay floor fraction of peak LR (default 0.10).")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--lora-alpha", type=int, default=None)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--init-adapter", type=str, default=None, help="Optional LoRA adapter to continue/initialize from.")
    parser.add_argument("--ce-chunk-size", type=int, default=512)
    parser.add_argument("--use-liger", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--attn-implementation", type=str, default="sdpa")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save-steps", type=int, default=250)
    parser.add_argument("--eval-steps", type=int, default=250)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--max-val-chunks", type=int, default=None)
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default="auto",
        help="'auto', 'none', or explicit checkpoint directory path.",
    )
    parser.add_argument(
        "--data-fraction",
        type=float,
        default=1.0,
        help="Fraction of training records to use (e.g. 0.1 for mini-SFT diagnostic).",
    )
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=0,
        help="If > 0, run N-step timing/VRAM/CU benchmark dry-run and exit.",
    )
    parser.add_argument("--cu-per-hour", type=float, default=9.5, help="Colab G4 CU/hr estimate.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args(argv)
    cfg = SFTConfig(**vars(args))
    run_sft_training(cfg)


if __name__ == "__main__":
    main()
