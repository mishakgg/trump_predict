"""Incremental speech replay evaluation harness (PyTorch/PEFT & vLLM).

Evaluates local open-weight models (Qwen3.5-4B / 9B / 27B base or BF16 LoRA) across
canonical replay progress fractions ``REPLAY_FRACTIONS = [0.0, 0.25, 0.50, 0.75]``:
  1. Single teacher-forced forward pass per speech computing exact token Log-Loss,
     tokenizer-agnostic Bits-per-Byte (BPB), Perplexity, and Next-Word Top-1 / Top-5
     strictly on ``"TRUMP"`` spoken turns (excluding loss-masked ``context_header``,
     retrieved context blocks, speaker tags, and ``"OTHER"`` turns).
  2. Incremental keyword-mention probability evaluation via Yes/No first-token
     log-odds (``sigmoid(log P("Yes") - log P("No"))``, non-thinking mode) OR
     structured JSON probability extraction, with ``vLLM`` automatic prefix caching
     across all keywords sharing a ``(speech, progress_frac)`` prefix.
  3. Wall-clock latency (ms/query, p50/p95) and throughput (tokens/sec) tracking,
     writing standardized JSON reports to ``outputs/eval/``.

All heavy GPU dependencies (``torch``, ``transformers``, ``peft``, ``vllm``) are lazily
imported so pure-Python helpers and mock-scorer tests run cleanly on CPU-only machines.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from slf.config import ProjectPaths, REPLAY_FRACTIONS
from slf.eval.metrics import (
    bits_per_byte,
    evaluate_keyword_predictions,
    normalize_word,
    perplexity_from_nll,
    sanitize_for_json,
    stratify_by_genre,
    stratify_by_progress,
)

logger = logging.getLogger(__name__)

YES_SURFACE_FORMS: Tuple[str, ...] = ("Yes", "yes", "YES", " Yes", " yes", " YES")
NO_SURFACE_FORMS: Tuple[str, ...] = ("No", "no", "NO", " No", " no", " NO")
_PROB_FLOAT_RE = re.compile(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b")


def _extract_trump_text(record: Mapping[str, Any]) -> str:
    direct = record.get("trump_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    turns = record.get("turns") or []
    parts = [
        str(t.get("text", "")).strip()
        for t in turns
        if str(t.get("speaker", "")).strip().upper() == "TRUMP"
        and str(t.get("text", "")).strip()
    ]
    return "\n".join(parts)


def _extract_probability_from_json_text(raw_text: str, default_prob: float = 0.5) -> float:
    text = (raw_text or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                for key in ("probability", "prob", "p", "score"):
                    if key in obj:
                        val = float(obj[key])
                        if 1.0 < val <= 100.0:
                            val /= 100.0
                        return float(max(0.0, min(1.0, val)))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    m = _PROB_FLOAT_RE.search(text)
    if m:
        return float(max(0.0, min(1.0, float(m.group(1)))))
    return float(default_prob)


@dataclass(frozen=True)
class TextSegment:
    """A contiguous text span with an explicit loss-masking flag."""

    text: str
    role: str  # "CONTEXT" | "RETRIEVED" | "SPEAKER_TAG" | "OTHER" | "TRUMP"
    is_scored: bool


@dataclass
class SpeechScoreResult:
    """Teacher-forced scoring summary for a single speech."""

    doc_id: str
    genre: str
    n_scored_tokens: int
    n_total_tokens: int
    scored_utf8_bytes: int
    total_nll_nats: float
    top1_hits: int
    top5_hits: int
    n_word_positions: int
    word_top1_hits: int
    word_top5_hits: int
    latency_ms: float
    quarter_nll_nats: Dict[str, float] = field(default_factory=dict)
    quarter_tokens: Dict[str, int] = field(default_factory=dict)

    @property
    def bpb(self) -> Optional[float]:
        if self.scored_utf8_bytes <= 0:
            return None
        return bits_per_byte(self.total_nll_nats, self.scored_utf8_bytes)

    @property
    def perplexity(self) -> Optional[float]:
        if self.n_scored_tokens <= 0:
            return None
        return perplexity_from_nll(self.total_nll_nats, self.n_scored_tokens)


class LatencyTracker:
    """Tracks per-query latency (ms) and throughput (tokens/sec)."""

    def __init__(self) -> None:
        self.latencies_ms: List[float] = []
        self.total_tokens: int = 0
        self.total_elapsed_sec: float = 0.0

    def record(self, elapsed_sec: float, n_tokens: int) -> None:
        sec = max(0.0, float(elapsed_sec))
        self.latencies_ms.append(sec * 1000.0)
        self.total_elapsed_sec += sec
        self.total_tokens += max(0, int(n_tokens))

    def summary(self) -> Dict[str, Any]:
        if not self.latencies_ms:
            return {
                "total_queries": 0,
                "total_tokens": 0,
                "total_elapsed_sec": 0.0,
                "mean_latency_ms": 0.0,
                "p50_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "tokens_per_sec": 0.0,
            }
        arr = np.asarray(self.latencies_ms, dtype=np.float64)
        tps = (
            float(self.total_tokens / self.total_elapsed_sec)
            if self.total_elapsed_sec > 0.0
            else 0.0
        )
        return {
            "total_queries": int(len(arr)),
            "total_tokens": int(self.total_tokens),
            "total_elapsed_sec": float(self.total_elapsed_sec),
            "mean_latency_ms": float(np.mean(arr)),
            "p50_latency_ms": float(np.percentile(arr, 50)),
            "p95_latency_ms": float(np.percentile(arr, 95)),
            "tokens_per_sec": tps,
        }


# ---------------------------------------------------------------------------
# Pure-Python Replay & Masking Helpers (tested locally without torch/vllm)
# ---------------------------------------------------------------------------


def logsumexp(values: Sequence[float]) -> float:
    """Numerically stable log-sum-exp over a non-empty sequence of log probabilities."""
    if not values:
        return -float("inf")
    m = max(values)
    if not math.isfinite(m):
        return m
    return m + math.log(sum(math.exp(v - m) for v in values))


def log_odds_to_prob(logp_yes: float, logp_no: float) -> float:
    """Convert ``log P(Yes)`` and ``log P(No)`` to calibrated ``P(Yes | {Yes, No})``."""
    if not math.isfinite(logp_yes) and not math.isfinite(logp_no):
        return 0.5
    if not math.isfinite(logp_yes):
        return 0.0
    if not math.isfinite(logp_no):
        return 1.0
    diff = float(logp_yes - logp_no)
    if diff >= 0.0:
        z = math.exp(-min(diff, 700.0))
        return float(1.0 / (1.0 + z))
    z = math.exp(max(diff, -700.0))
    return float(z / (1.0 + z))


def build_speech_segments(
    record: Mapping[str, Any],
    *,
    include_context: bool = True,
    retrieved_context: Optional[str] = None,
) -> List[TextSegment]:
    """Decompose a canonical speech record into explicitly loss-masked segments.

    ONLY ``"TRUMP"`` turn body text has ``is_scored=True``.
    ``context_header``, ``retrieved_context``, speaker tags, and ``"OTHER"`` turns
    always have ``is_scored=False``.
    """
    segments: List[TextSegment] = []

    if include_context:
        ctx = str(record.get("context_header") or "").strip()
        if ctx:
            segments.append(TextSegment(text=ctx + "\n\n", role="CONTEXT", is_scored=False))

    if retrieved_context and retrieved_context.strip():
        segments.append(
            TextSegment(
                text=retrieved_context.strip() + "\n\n",
                role="RETRIEVED",
                is_scored=False,
            )
        )

    turns = record.get("turns") or []
    has_valid_turns = any(str(t.get("text", "")).strip() for t in turns)

    if has_valid_turns:
        for idx, turn in enumerate(turns):
            body = str(turn.get("text", "")).strip()
            if not body:
                continue
            speaker = str(turn.get("speaker", "OTHER")).strip().upper()
            prefix = f"\n[{speaker}]: " if idx > 0 else f"[{speaker}]: "
            segments.append(TextSegment(text=prefix, role="SPEAKER_TAG", is_scored=False))
            is_trump = speaker == "TRUMP"
            segments.append(
                TextSegment(
                    text=body,
                    role="TRUMP" if is_trump else "OTHER",
                    is_scored=is_trump,
                )
            )
    else:
        trump_text = _extract_trump_text(record)
        if trump_text:
            segments.append(TextSegment(text="[TRUMP]: ", role="SPEAKER_TAG", is_scored=False))
            segments.append(TextSegment(text=trump_text, role="TRUMP", is_scored=True))

    return segments


def slice_speech_prefix(text: str, progress_frac: float) -> Tuple[str, str]:
    """Split speech text cleanly on word boundaries at ``progress_frac in [0, 1]``."""
    if not (0.0 <= progress_frac <= 1.0):
        raise ValueError(f"progress_frac must be in [0, 1], got {progress_frac}")
    words = (text or "").split()
    if not words or progress_frac == 0.0:
        return "", " ".join(words)
    if progress_frac == 1.0:
        return " ".join(words), ""
    cut = int(round(len(words) * progress_frac))
    cut = max(0, min(len(words), cut))
    return " ".join(words[:cut]), " ".join(words[cut:])


def format_keyword_yesno_prompt(
    context_header: str,
    prefix_text: str,
    keyword: str,
    aliases: Optional[Sequence[str]] = None,
    progress_frac: float = 0.0,
    retrieved_context: Optional[str] = None,
    max_prefix_chars: int = 4000,
    scoring_mode: str = "yes_no_logodds",
) -> str:
    """Build a prefix-cache-friendly keyword forecasting prompt (non-thinking mode).

    Places shared context + speech prefix FIRST so vLLM automatic prefix caching
    reuses the entire KV cache across all keywords queried at ``(speech, progress_frac)``.
    """
    sections: List[str] = []
    if context_header and context_header.strip():
        sections.append(context_header.strip())
    if retrieved_context and retrieved_context.strip():
        sections.append(retrieved_context.strip())

    pct = int(round(float(progress_frac) * 100))
    trimmed_prefix = (
        prefix_text[-max_prefix_chars:]
        if prefix_text and len(prefix_text) > max_prefix_chars
        else (prefix_text or "")
    )
    prefix_body = trimmed_prefix.strip() if trimmed_prefix.strip() else "<SPEECH_NOT_STARTED_YET>"
    sections.append(f"[SPEECH_PREFIX_AT_{pct}%]\n{prefix_body}")

    alias_list = [str(a).strip() for a in (aliases or []) if str(a).strip()]
    alias_note = f" (or aliases: {', '.join(alias_list)})" if alias_list else ""

    if scoring_mode == "json":
        question = (
            f'Question: What is the calibrated probability (0.00 to 1.00) that Donald Trump '
            f'mentions "{keyword}"{alias_note} in the remainder of this speech?\n'
            'Respond ONLY with JSON: {"probability": 0.xx}\nJSON:'
        )
    else:
        question = (
            f'Question: Will Donald Trump mention "{keyword}"{alias_note} in the remainder '
            f"of this speech (after the {pct}% mark)? Answer strictly Yes or No.\n"
            "Answer:"
        )

    sections.append(question)
    return "\n\n".join(sections)


def align_tokens_to_segments(
    tokenizer: Any,
    segments: Sequence[TextSegment],
) -> Tuple[List[int], List[bool], int, str]:
    """Tokenize segments and produce an exact per-token ``scored_mask`` aligned to TRUMP text."""
    full_text = "".join(seg.text for seg in segments)
    scored_text = "".join(seg.text for seg in segments if seg.is_scored)
    scored_utf8_bytes = len(scored_text.encode("utf-8"))

    if not full_text:
        return [], [], 0, ""

    # Build character-level scored spans
    scored_spans: List[Tuple[int, int]] = []
    cursor = 0
    for seg in segments:
        end = cursor + len(seg.text)
        if seg.is_scored and end > cursor:
            scored_spans.append((cursor, end))
        cursor = end

    # Fast tokenizer path with exact character offsets
    if getattr(tokenizer, "is_fast", False):
        enc = tokenizer(
            full_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        input_ids: List[int] = list(enc["input_ids"])
        offsets: List[Tuple[int, int]] = list(enc["offset_mapping"])
        scored_mask: List[bool] = []
        span_idx = 0
        for tok_start, tok_end in offsets:
            if tok_end <= tok_start:
                scored_mask.append(False)
                continue
            mid = (tok_start + tok_end) // 2
            while span_idx < len(scored_spans) and scored_spans[span_idx][1] <= mid:
                span_idx += 1
            in_scored = (
                span_idx < len(scored_spans)
                and scored_spans[span_idx][0] <= mid < scored_spans[span_idx][1]
            )
            scored_mask.append(in_scored)
        return input_ids, scored_mask, scored_utf8_bytes, scored_text

    # Slow tokenizer fallback: segment-by-segment encoding
    input_ids = []
    scored_mask = []
    for seg in segments:
        ids = tokenizer.encode(seg.text, add_special_tokens=False)
        input_ids.extend(ids)
        scored_mask.extend([seg.is_scored] * len(ids))
    return input_ids, scored_mask, scored_utf8_bytes, scored_text


def _is_word_start_piece(decoded_piece: str) -> bool:
    """Heuristic check for whether a BPE/SentencePiece token begins a new word."""
    if not decoded_piece:
        return False
    stripped = decoded_piece.lstrip(" \t\n\r\u2581\u0120")
    if not stripped:
        return False
    starts_with_sep = len(stripped) < len(decoded_piece)
    return starts_with_sep and stripped[0].isalnum()


def _bucket_quarter_nlls(scored_nlls: Sequence[float]) -> Tuple[Dict[str, float], Dict[str, int]]:
    """Aggregate per-token NLLs into 4 speech progress quarters (0-25%, 25-50%, 50-75%, 75-100%)."""
    q_nll = {"0.00-0.25": 0.0, "0.25-0.50": 0.0, "0.50-0.75": 0.0, "0.75-1.00": 0.0}
    q_tok = {"0.00-0.25": 0, "0.25-0.50": 0, "0.50-0.75": 0, "0.75-1.00": 0}
    n = len(scored_nlls)
    if n == 0:
        return q_nll, q_tok
    keys = ("0.00-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.00")
    for idx, val in enumerate(scored_nlls):
        q = min(3, int((idx / n) * 4))
        k = keys[q]
        q_nll[k] += float(val)
        q_tok[k] += 1
    return q_nll, q_tok


# ---------------------------------------------------------------------------
# Scorer Interface & Local Backends (Torch/PEFT + vLLM)
# ---------------------------------------------------------------------------


class ReplayScorer(ABC):
    """Abstract model backend for teacher-forced speech scoring and keyword forecasting."""

    model_name: str

    @abstractmethod
    def score_speech(
        self,
        record: Mapping[str, Any],
        *,
        include_context: bool = True,
        retrieved_context: Optional[str] = None,
    ) -> SpeechScoreResult:
        """Run a single teacher-forced pass over ``record`` scoring strictly TRUMP turns."""

    @abstractmethod
    def score_keywords_batch(
        self,
        prompts: Sequence[str],
        *,
        scoring_mode: str = "yes_no_logodds",
    ) -> Tuple[List[float], List[float], int]:
        """Score a batch of keyword prompts.

        Returns:
            ``(probabilities, per_query_latencies_ms, total_tokens_processed)``
        """

    def close(self) -> None:
        """Optional cleanup hook to release GPU VRAM between diagnostic models."""


def _resolve_yes_no_token_ids(tokenizer: Any) -> Tuple[List[int], List[int]]:
    yes_ids: set[int] = set()
    no_ids: set[int] = set()
    for s in YES_SURFACE_FORMS:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids.add(int(ids[0]))
    for s in NO_SURFACE_FORMS:
        ids = tokenizer.encode(s, add_special_tokens=False)
        if len(ids) == 1:
            no_ids.add(int(ids[0]))
    if not yes_ids or not no_ids:
        raise RuntimeError(
            f"Failed to resolve single-token Yes/No IDs (yes={yes_ids}, no={no_ids})"
        )
    return sorted(yes_ids), sorted(no_ids)


class TorchReplayScorer(ReplayScorer):
    """Local PyTorch / Transformers / PEFT BF16 scorer (non-thinking mode, vision frozen)."""

    def __init__(
        self,
        model_id: str,
        *,
        adapter_path: Optional[str] = None,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        max_seq_len: int = 8192,
        stride: int = 2048,
        trust_remote_code: bool = True,
    ) -> None:
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PyTorch and transformers are required for TorchReplayScorer (Colab GPU)."
            ) from exc

        self._torch = torch
        self.model_name = model_id if not adapter_path else f"{model_id}+lora:{Path(adapter_path).name}"
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.max_seq_len = int(max_seq_len)
        self.stride = int(stride)

        torch_dtype = getattr(torch, dtype, torch.bfloat16)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code
        )
        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=torch_dtype,
                device_map=device_map,
                trust_remote_code=trust_remote_code,
            )

        # Freeze vision tower if present on multimodal Qwen3.5 weights
        for name, param in model.named_parameters():
            if any(k in name.lower() for k in ("visual", "vision", "merger")):
                param.requires_grad_(False)

        if adapter_path:
            try:
                from peft import PeftModel  # type: ignore
            except ImportError as exc:
                raise ImportError("Install `peft` to load LoRA adapters.") from exc
            model = PeftModel.from_pretrained(model, adapter_path)

        model.eval()
        self.model = model
        self.yes_ids, self.no_ids = _resolve_yes_no_token_ids(self.tokenizer)

    def _model_device(self) -> Any:
        return next(self.model.parameters()).device

    def _get_backbone_and_lm_head(self) -> Tuple[Optional[Any], Optional[Any]]:
        """Return (backbone_module, lm_head_module) to enable chunked vocab projection."""
        try:
            lm_head = self.model.get_output_embeddings()
            if lm_head is None:
                return None, None
            # Handle plain HF causal LM or PeftModel wrapping a causal LM
            unwrapped = self.model
            if hasattr(unwrapped, "base_model") and hasattr(unwrapped.base_model, "model"):
                unwrapped = unwrapped.base_model.model
            backbone = getattr(unwrapped, "model", None)
            if backbone is None:
                return None, None
            # For multimodal Qwen3.5 wrappers, language_model holds the text-only backbone
            if hasattr(backbone, "language_model"):
                backbone = backbone.language_model
            return backbone, lm_head
        except Exception:
            return None, None

    def score_speech(
        self,
        record: Mapping[str, Any],
        *,
        include_context: bool = True,
        retrieved_context: Optional[str] = None,
        logit_chunk_size: int = 256,
    ) -> SpeechScoreResult:
        torch = self._torch
        F = torch.nn.functional

        t0 = time.perf_counter()
        segments = build_speech_segments(
            record,
            include_context=include_context,
            retrieved_context=retrieved_context,
        )
        input_ids, scored_mask, scored_utf8_bytes, _ = align_tokens_to_segments(
            self.tokenizer, segments
        )
        doc_id = str(record.get("doc_id", ""))
        genre = str(record.get("genre", ""))

        if len(input_ids) < 2 or not any(scored_mask[1:]):
            return SpeechScoreResult(
                doc_id=doc_id,
                genre=genre,
                n_scored_tokens=0,
                n_total_tokens=len(input_ids),
                scored_utf8_bytes=scored_utf8_bytes,
                total_nll_nats=0.0,
                top1_hits=0,
                top5_hits=0,
                n_word_positions=0,
                word_top1_hits=0,
                word_top5_hits=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        device = self._model_device()
        backbone, lm_head = self._get_backbone_and_lm_head()
        n_total = len(input_ids)
        scored_nlls: List[float] = []
        top1_hits = 0
        top5_hits = 0
        n_word_positions = 0
        word_top1_hits = 0
        word_top5_hits = 0

        # Single forward pass when n_total <= max_seq_len; sliding window otherwise.
        prev_end = 0
        start = 0
        with torch.inference_mode():
            while start < n_total:
                end = min(start + self.max_seq_len, n_total)
                window_ids = torch.tensor(
                    [input_ids[start:end]], dtype=torch.long, device=device
                )
                shift_targets = window_ids[0, 1:]
                local_begin = max(0, prev_end - start - 1) if prev_end > 0 else 0
                seq_len_shift = int(shift_targets.shape[0])

                nll_cpu: List[float] = []
                top5_cpu: List[List[int]] = []

                # Chunked lm_head projection avoids materializing [W, 248320] logits (~5.7 GiB in BF16+FP32)
                used_chunked_hidden = False
                if backbone is not None and lm_head is not None:
                    try:
                        out = backbone(input_ids=window_ids, use_cache=False)
                        hidden = out[0] if isinstance(out, tuple) else out.last_hidden_state
                        shift_hidden = hidden[0, :-1, :]  # [W-1, H]
                        del out, hidden
                        for c0 in range(0, seq_len_shift, logit_chunk_size):
                            c1 = min(c0 + logit_chunk_size, seq_len_shift)
                            chunk_logits = lm_head(shift_hidden[c0:c1])
                            chunk_nll = F.cross_entropy(
                                chunk_logits.float(), shift_targets[c0:c1], reduction="none"
                            )
                            chunk_top5 = torch.topk(chunk_logits, k=5, dim=-1).indices
                            nll_cpu.extend(chunk_nll.detach().cpu().tolist())
                            top5_cpu.extend(chunk_top5.detach().cpu().tolist())
                            del chunk_logits, chunk_nll, chunk_top5
                        del shift_hidden
                        used_chunked_hidden = True
                    except Exception:
                        nll_cpu.clear()
                        top5_cpu.clear()
                        used_chunked_hidden = False

                if not used_chunked_hidden:
                    logits = self.model(input_ids=window_ids, use_cache=False).logits[0]
                    shift_logits = logits[:-1, :]
                    for c0 in range(0, seq_len_shift, logit_chunk_size):
                        c1 = min(c0 + logit_chunk_size, seq_len_shift)
                        chunk_logits = shift_logits[c0:c1]
                        chunk_nll = F.cross_entropy(
                            chunk_logits.float(), shift_targets[c0:c1], reduction="none"
                        )
                        chunk_top5 = torch.topk(chunk_logits, k=5, dim=-1).indices
                        nll_cpu.extend(chunk_nll.detach().cpu().tolist())
                        top5_cpu.extend(chunk_top5.detach().cpu().tolist())
                        del chunk_nll, chunk_top5
                    del logits, shift_logits

                targ_cpu = shift_targets.detach().cpu().tolist()
                del window_ids, shift_targets

                for local_pos in range(local_begin, len(targ_cpu)):
                    global_target_idx = start + local_pos + 1
                    if not scored_mask[global_target_idx]:
                        continue
                    t_id = int(targ_cpu[local_pos])
                    cand5 = top5_cpu[local_pos]
                    scored_nlls.append(float(nll_cpu[local_pos]))
                    if t_id == cand5[0]:
                        top1_hits += 1
                        top5_hits += 1
                    elif t_id in cand5:
                        top5_hits += 1

                    piece = self.tokenizer.decode([t_id], skip_special_tokens=True)
                    if _is_word_start_piece(piece):
                        target_w = normalize_word(piece)
                        if target_w:
                            n_word_positions += 1
                            cand_words = [
                                normalize_word(
                                    self.tokenizer.decode([cid], skip_special_tokens=True)
                                )
                                for cid in cand5
                            ]
                            if cand_words and cand_words[0] == target_w:
                                word_top1_hits += 1
                                word_top5_hits += 1
                            elif target_w in cand_words:
                                word_top5_hits += 1

                prev_end = end
                if end == n_total:
                    break
                start = max(start + 1, end - self.stride)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        q_nll, q_tok = _bucket_quarter_nlls(scored_nlls)

        return SpeechScoreResult(
            doc_id=doc_id,
            genre=genre,
            n_scored_tokens=len(scored_nlls),
            n_total_tokens=n_total,
            scored_utf8_bytes=scored_utf8_bytes,
            total_nll_nats=float(sum(scored_nlls)),
            top1_hits=top1_hits,
            top5_hits=top5_hits,
            n_word_positions=n_word_positions,
            word_top1_hits=word_top1_hits,
            word_top5_hits=word_top5_hits,
            latency_ms=latency_ms,
            quarter_nll_nats=q_nll,
            quarter_tokens=q_tok,
        )

    def score_keywords_batch(
        self,
        prompts: Sequence[str],
        *,
        scoring_mode: str = "yes_no_logodds",
    ) -> Tuple[List[float], List[float], int]:
        torch = self._torch
        F = torch.nn.functional
        device = self._model_device()

        probs: List[float] = []
        latencies_ms: List[float] = []
        total_tokens = 0

        with torch.inference_mode():
            for prompt in prompts:
                t0 = time.perf_counter()
                enc = self.tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_seq_len - 16,
                )
                input_ids = enc["input_ids"].to(device)
                total_tokens += int(input_ids.shape[1])

                if scoring_mode == "json":
                    gen = self.model.generate(
                        input_ids=input_ids,
                        max_new_tokens=48,
                        do_sample=False,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
                    new_tokens = gen[0, input_ids.shape[1] :]
                    total_tokens += int(new_tokens.shape[0])
                    text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                    prob = _extract_probability_from_json_text(text, default_prob=0.5)
                else:
                    try:
                        logits = self.model(
                            input_ids=input_ids,
                            use_cache=False,
                            logits_to_keep=1,
                        ).logits[0, -1, :].float()
                    except TypeError:
                        logits = self.model(
                            input_ids=input_ids,
                            use_cache=False,
                        ).logits[0, -1, :].float()
                    log_probs = F.log_softmax(logits, dim=-1)
                    yes_lp = logsumexp([float(log_probs[i].item()) for i in self.yes_ids])
                    no_lp = logsumexp([float(log_probs[i].item()) for i in self.no_ids])
                    prob = log_odds_to_prob(yes_lp, no_lp)
                    del logits, log_probs

                probs.append(prob)
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        return probs, latencies_ms, total_tokens

    def close(self) -> None:
        import gc

        del self.model
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()


class VLLMReplayScorer(ReplayScorer):
    """High-throughput vLLM scorer with ``prompt_logprobs`` & automatic prefix caching."""

    def __init__(
        self,
        model_id: str,
        *,
        lora_path: Optional[str] = None,
        dtype: str = "bfloat16",
        max_model_len: int = 8192,
        gpu_memory_utilization: float = 0.88,
        tensor_parallel_size: int = 1,
        trust_remote_code: bool = True,
    ) -> None:
        try:
            from vllm import LLM, SamplingParams  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "vLLM is required for VLLMReplayScorer (install on Colab GPU)."
            ) from exc

        self._SamplingParams = SamplingParams
        self.model_id = model_id
        self.lora_path = lora_path
        self.model_name = model_id if not lora_path else f"{model_id}+lora:{Path(lora_path).name}"
        self.max_model_len = int(max_model_len)

        llm_kwargs: Dict[str, Any] = {
            "model": model_id,
            "dtype": dtype,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "tensor_parallel_size": tensor_parallel_size,
            "trust_remote_code": trust_remote_code,
            "enable_prefix_caching": True,
        }
        if lora_path:
            llm_kwargs["enable_lora"] = True

        self.llm = LLM(**llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()
        self.yes_ids, self.no_ids = _resolve_yes_no_token_ids(self.tokenizer)
        self._lora_request: Any = None
        if lora_path:
            from vllm.lora.request import LoRARequest  # type: ignore

            self._lora_request = LoRARequest("slf_lora", 1, str(lora_path))

    def score_speech(
        self,
        record: Mapping[str, Any],
        *,
        include_context: bool = True,
        retrieved_context: Optional[str] = None,
    ) -> SpeechScoreResult:
        t0 = time.perf_counter()
        segments = build_speech_segments(
            record,
            include_context=include_context,
            retrieved_context=retrieved_context,
        )
        input_ids, scored_mask, scored_utf8_bytes, _ = align_tokens_to_segments(
            self.tokenizer, segments
        )
        doc_id = str(record.get("doc_id", ""))
        genre = str(record.get("genre", ""))

        # Truncate to max_model_len - 2 while keeping exact scored UTF-8 bytes honest
        if len(input_ids) > self.max_model_len - 2:
            input_ids = input_ids[: self.max_model_len - 2]
            scored_mask = scored_mask[: self.max_model_len - 2]
            scored_ids = [tid for tid, m in zip(input_ids, scored_mask) if m]
            scored_utf8_bytes = len(
                self.tokenizer.decode(scored_ids, skip_special_tokens=True).encode("utf-8")
            )

        if len(input_ids) < 2 or not any(scored_mask[1:]):
            return SpeechScoreResult(
                doc_id=doc_id,
                genre=genre,
                n_scored_tokens=0,
                n_total_tokens=len(input_ids),
                scored_utf8_bytes=scored_utf8_bytes,
                total_nll_nats=0.0,
                top1_hits=0,
                top5_hits=0,
                n_word_positions=0,
                word_top1_hits=0,
                word_top5_hits=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        params = self._SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=5)
        outputs = self.llm.generate(
            prompts=[{"prompt_token_ids": input_ids}],
            sampling_params=params,
            lora_request=self._lora_request,
            use_tqdm=False,
        )
        prompt_lps = outputs[0].prompt_logprobs or []

        scored_nlls: List[float] = []
        top1_hits = 0
        top5_hits = 0
        n_word_positions = 0
        word_top1_hits = 0
        word_top5_hits = 0

        for pos in range(1, min(len(input_ids), len(prompt_lps))):
            if not scored_mask[pos]:
                continue
            lp_dict = prompt_lps[pos]
            if not lp_dict:
                continue
            t_id = int(input_ids[pos])
            target_entry = lp_dict.get(t_id)
            if target_entry is None:
                continue
            lp_val = float(getattr(target_entry, "logprob", target_entry))
            scored_nlls.append(-lp_val)

            ranked_ids = [
                int(tok_id)
                for tok_id, _ in sorted(
                    lp_dict.items(),
                    key=lambda kv: float(getattr(kv[1], "logprob", kv[1])),
                    reverse=True,
                )[:5]
            ]
            if ranked_ids:
                if t_id == ranked_ids[0]:
                    top1_hits += 1
                    top5_hits += 1
                elif t_id in ranked_ids:
                    top5_hits += 1

            piece = self.tokenizer.decode([t_id], skip_special_tokens=True)
            if _is_word_start_piece(piece):
                target_w = normalize_word(piece)
                if target_w:
                    n_word_positions += 1
                    cand_words = [
                        normalize_word(self.tokenizer.decode([cid], skip_special_tokens=True))
                        for cid in ranked_ids
                    ]
                    if cand_words and cand_words[0] == target_w:
                        word_top1_hits += 1
                        word_top5_hits += 1
                    elif target_w in cand_words:
                        word_top5_hits += 1

        latency_ms = (time.perf_counter() - t0) * 1000.0
        q_nll, q_tok = _bucket_quarter_nlls(scored_nlls)

        return SpeechScoreResult(
            doc_id=doc_id,
            genre=genre,
            n_scored_tokens=len(scored_nlls),
            n_total_tokens=len(input_ids),
            scored_utf8_bytes=scored_utf8_bytes,
            total_nll_nats=float(sum(scored_nlls)),
            top1_hits=top1_hits,
            top5_hits=top5_hits,
            n_word_positions=n_word_positions,
            word_top1_hits=word_top1_hits,
            word_top5_hits=word_top5_hits,
            latency_ms=latency_ms,
            quarter_nll_nats=q_nll,
            quarter_tokens=q_tok,
        )

    def score_keywords_batch(
        self,
        prompts: Sequence[str],
        *,
        scoring_mode: str = "yes_no_logodds",
    ) -> Tuple[List[float], List[float], int]:
        if not prompts:
            return [], [], 0

        t0 = time.perf_counter()
        if scoring_mode == "json":
            params = self._SamplingParams(max_tokens=48, temperature=0.0)
        else:
            params = self._SamplingParams(max_tokens=1, temperature=0.0, logprobs=20)

        outputs = self.llm.generate(
            prompts=list(prompts),
            sampling_params=params,
            lora_request=self._lora_request,
            use_tqdm=False,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_query_ms = total_ms / max(len(prompts), 1)

        probs: List[float] = []
        total_tokens = 0
        for out in outputs:
            total_tokens += len(out.prompt_token_ids or [])
            comp = out.outputs[0]
            total_tokens += len(comp.token_ids or [])
            if scoring_mode == "json":
                p = _extract_probability_from_json_text(comp.text, default_prob=0.5)
                probs.append(p)
            else:
                lp_step = comp.logprobs[0] if comp.logprobs else {}
                yes_lps = [
                    float(getattr(lp_step[i], "logprob", lp_step[i]))
                    for i in self.yes_ids
                    if i in lp_step
                ]
                no_lps = [
                    float(getattr(lp_step[i], "logprob", lp_step[i]))
                    for i in self.no_ids
                    if i in lp_step
                ]
                yes_lp = logsumexp(yes_lps) if yes_lps else -30.0
                no_lp = logsumexp(no_lps) if no_lps else -30.0
                probs.append(log_odds_to_prob(yes_lp, no_lp))

        return probs, [per_query_ms] * len(prompts), total_tokens

    def close(self) -> None:
        import gc

        del self.llm
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


# ---------------------------------------------------------------------------
# Incremental Replay Orchestrator
# ---------------------------------------------------------------------------


def aggregate_speech_scores(results: Sequence[SpeechScoreResult]) -> Dict[str, Any]:
    """Aggregate per-speech teacher-forced stats into corpus-level metrics."""
    n_speeches = len(results)
    if n_speeches == 0:
        return {"n": 0}

    tot_nll = sum(r.total_nll_nats for r in results)
    tot_tok = sum(r.n_scored_tokens for r in results)
    tot_bytes = sum(r.scored_utf8_bytes for r in results)
    tot_t1 = sum(r.top1_hits for r in results)
    tot_t5 = sum(r.top5_hits for r in results)
    tot_wpos = sum(r.n_word_positions for r in results)
    tot_wt1 = sum(r.word_top1_hits for r in results)
    tot_wt5 = sum(r.word_top5_hits for r in results)

    return {
        "n": n_speeches,
        "n_speeches": n_speeches,
        "n_scored_tokens": tot_tok,
        "scored_utf8_bytes": tot_bytes,
        "token_log_loss": float(tot_nll / tot_tok) if tot_tok > 0 else None,
        "perplexity": perplexity_from_nll(tot_nll, tot_tok) if tot_tok > 0 else None,
        "bits_per_byte": bits_per_byte(tot_nll, tot_bytes) if tot_bytes > 0 else None,
        "next_token_top1": float(tot_t1 / tot_tok) if tot_tok > 0 else None,
        "next_token_top5": float(tot_t5 / tot_tok) if tot_tok > 0 else None,
        "next_word_top1": float(tot_wt1 / tot_wpos) if tot_wpos > 0 else (
            float(tot_t1 / tot_tok) if tot_tok > 0 else None
        ),
        "next_word_top5": float(tot_wt5 / tot_wpos) if tot_wpos > 0 else (
            float(tot_t5 / tot_tok) if tot_tok > 0 else None
        ),
    }


class IncrementalReplayHarness:
    """Orchestrates speech BPB/Top-K replay and incremental keyword evaluation."""

    def __init__(
        self,
        scorer: ReplayScorer,
        replay_fractions: Sequence[float] = tuple(REPLAY_FRACTIONS),
        scoring_mode: str = "yes_no_logodds",
    ) -> None:
        self.scorer = scorer
        self.replay_fractions = [float(f) for f in replay_fractions]
        self.scoring_mode = scoring_mode

    def evaluate_speeches(
        self,
        speeches: Sequence[Mapping[str, Any]],
        *,
        include_context: bool = True,
        retrieved_contexts: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        """Run teacher-forced single-pass scoring over speeches with genre stratification."""
        tracker = LatencyTracker()
        rows: List[Dict[str, Any]] = []

        for rec in speeches:
            doc_id = str(rec.get("doc_id", ""))
            rc = retrieved_contexts.get(doc_id) if retrieved_contexts else None
            res = self.scorer.score_speech(
                rec, include_context=include_context, retrieved_context=rc
            )
            tracker.record(res.latency_ms / 1000.0, res.n_total_tokens)
            rows.append({"genre": res.genre, "result": res})

        def _metric_fn(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            return aggregate_speech_scores([r["result"] for r in subset])

        return {
            "model": self.scorer.model_name,
            "include_context": include_context,
            "by_genre": stratify_by_genre(rows, _metric_fn, genre_key="genre"),
            "performance": tracker.summary(),
        }

    def evaluate_keywords(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        retrieved_contexts: Optional[Mapping[str, str]] = None,
        batch_by_prefix: bool = True,
        include_bins: bool = True,
    ) -> Dict[str, Any]:
        """Evaluate keyword-mention probabilities across canonical replay fractions.

        Groups queries by ``(doc_id, progress_frac)`` when ``batch_by_prefix=True`` to
        maximize vLLM prefix-cache hits.
        """
        allowed = {round(f, 4) for f in self.replay_fractions}
        filtered = [
            t
            for t in tasks
            if not allowed or round(float(t.get("progress_frac", 0.0)), 4) in allowed
        ]
        if not filtered:
            return {"status": "empty", "n": 0}

        # Group by (doc_id, progress_frac) for vLLM prefix caching efficiency
        groups: Dict[Tuple[str, float], List[Mapping[str, Any]]] = {}
        if batch_by_prefix:
            for t in filtered:
                key = (str(t.get("doc_id", "")), float(t.get("progress_frac", 0.0)))
                groups.setdefault(key, []).append(t)
        else:
            groups[("all", 0.0)] = list(filtered)

        tracker = LatencyTracker()
        enriched: List[Dict[str, Any]] = []

        for _, group_tasks in groups.items():
            prompts: List[str] = []
            for t in group_tasks:
                tid = str(t.get("task_id", ""))
                doc_id = str(t.get("doc_id", ""))
                rc = None
                if retrieved_contexts:
                    rc = retrieved_contexts.get(tid) or retrieved_contexts.get(doc_id)
                prompts.append(
                    format_keyword_yesno_prompt(
                        context_header=str(t.get("context_header") or ""),
                        prefix_text=str(t.get("prefix_text") or ""),
                        keyword=str(t.get("keyword") or ""),
                        aliases=t.get("aliases") or [],
                        progress_frac=float(t.get("progress_frac", 0.0)),
                        retrieved_context=rc,
                        scoring_mode=self.scoring_mode,
                    )
                )

            probs, lats_ms, tok_count = self.scorer.score_keywords_batch(
                prompts, scoring_mode=self.scoring_mode
            )
            batch_sec = sum(lats_ms) / 1000.0
            # Record per-query latency distribution while preserving exact aggregate throughput
            per_tok = tok_count // max(len(lats_ms), 1)
            rem_tok = tok_count - per_tok * len(lats_ms)
            for idx, lat_ms in enumerate(lats_ms):
                tracker.record(lat_ms / 1000.0, per_tok + (rem_tok if idx == 0 else 0))

            for t, p in zip(group_tasks, probs):
                enriched.append(
                    {
                        "task_id": t.get("task_id", ""),
                        "doc_id": t.get("doc_id", ""),
                        "genre": t.get("genre", ""),
                        "progress_frac": float(t.get("progress_frac", 0.0)),
                        "prob": float(np.clip(p, 0.0, 1.0)),
                        "label": int(t["label"]),
                    }
                )

        def _metric_fn(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            return evaluate_keyword_predictions(
                probs=[r["prob"] for r in subset],
                labels=[r["label"] for r in subset],
                include_bins=include_bins,
            )

        return {
            "model": self.scorer.model_name,
            "scoring_mode": self.scoring_mode,
            "replay_fractions": self.replay_fractions,
            "by_genre": stratify_by_genre(enriched, _metric_fn, genre_key="genre"),
            "by_progress": stratify_by_progress(
                enriched, _metric_fn, progress_key="progress_frac"
            ),
            "performance": tracker.summary(),
        }

    def run_full_replay(
        self,
        speeches: Sequence[Mapping[str, Any]],
        keyword_tasks: Sequence[Mapping[str, Any]],
        *,
        run_name: str,
        output_dir: Optional[Path] = None,
        include_context: bool = True,
        retrieved_contexts: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, Any]:
        """Run speech + incremental keyword replay and save standardized JSON report."""
        out_dir = output_dir or ProjectPaths().eval_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        report = {
            "run_name": run_name,
            "model": self.scorer.model_name,
            "replay_fractions": self.replay_fractions,
            "speech_eval": self.evaluate_speeches(
                speeches,
                include_context=include_context,
                retrieved_contexts=retrieved_contexts,
            )
            if speeches
            else {"status": "empty"},
            "keyword_eval": self.evaluate_keywords(
                keyword_tasks,
                retrieved_contexts=retrieved_contexts,
            )
            if keyword_tasks
            else {"status": "empty"},
        }

        out_path = out_dir / f"{run_name}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(sanitize_for_json(report), f, indent=2)

        return report
