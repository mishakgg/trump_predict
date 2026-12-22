"""Stage 2 Reinforcement Learning for Speaker-Specific Language Forecasting (Arm 4).

Implements two complementary RL modes on a single 96 GB Colab G4 GPU:

  Mode 1 (`--mode context_selector`) — Context-Selection RL vs. Frozen Forecaster:
    Keeps the SFT forecaster (`Qwen3.5-9B` SFT) 100% FROZEN as the reward evaluator.
    Trains a lightweight contextual Plackett-Luce neural policy to select top-k retrieved
    historical speeches/posts (strictly enforcing t_context < t_speech_start UTC) that
    maximize the frozen forecaster's held-out log-likelihood or negative Brier score,
    evaluated head-to-head against Arm 2 (no retrieval) and Arm 3 (standard BM25/recency).

  Mode 2 (`--mode brier_dr_grpo`) — Proper-Scoring Dr. GRPO for Calibrated Forecasting:
    Merges the SFT LoRA adapter into the base model (forming the exact frozen reference
    policy pi_ref) and trains a fresh LM-only RL LoRA adapter on top—sharing weights so
    reference KL passes require ZERO duplicate model VRAM (`with model.disable_adapter()`).
    Optimizes strictly proper negative Brier score R(p, y) = -(p - y)^2 using Dr. GRPO
    centered group advantages A_i = R_i - mean(R) WITHOUT per-question std-deviation
    division (preventing GRPO overconfidence collapse) and constant max-length scaling
    (eliminating response-length bias).

Pure-Python reward, advantage, parser, and candidate-feature helpers have ZERO GPU
dependencies and can be unit-tested cleanly on CPU.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from slf.config import QWEN35_MODELS, ProjectPaths
from slf.training.calibration import (
    brier_score,
    evaluate_calibration_metrics,
    logit_to_prob,
    prob_to_logit,
)
from slf.training.sft_lora import (
    attach_lm_lora,
    audit_trainable_parameters,
    format_keyword_sft_prompt,
    freeze_vision_modules,
    inspect_cuda_environment,
    load_qwen35_for_text_sft,
    load_qwen35_tokenizer,
    read_jsonl,
)

logger = logging.getLogger(__name__)

# Strict regex for the canonical output format: `PROBABILITY: 0.73`
_STRICT_PROB_RE = re.compile(
    r"PROBABILITY\s*:\s*([01](?:\.\d+)?|\.\d+)\b",
    flags=re.IGNORECASE,
)
_PERCENT_PROB_RE = re.compile(
    r"PROBABILITY\s*:\s*(\d{1,3}(?:\.\d+)?)\s*%",
    flags=re.IGNORECASE,
)
_FALLBACK_FLOAT_RE = re.compile(
    r"(?:probability|prob|p)\s*(?:=|:|is)\s*([01](?:\.\d+)?|\.\d+)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Pure-Python Dr. GRPO Reward, Advantage & Output Parsing (CPU Unit-Testable)
# ---------------------------------------------------------------------------


def parse_probability_output(
    text: str,
    *,
    allow_percent_fallback: bool = True,
) -> Tuple[Optional[float], bool]:
    """Extract forecasted probability from a model completion.

    Searches for the LAST occurrence of `PROBABILITY: 0.XX` (so reasoning tokens earlier
    in the completion never shadow the final answer).

    Returns:
      (prob_in_0_1_or_None, strict_format_ok)
    """
    if not text:
        return None, False

    strict_matches = list(_STRICT_PROB_RE.finditer(text))
    if strict_matches:
        raw = float(strict_matches[-1].group(1))
        if 0.0 <= raw <= 1.0:
            return raw, True

    if allow_percent_fallback:
        pct_matches = list(_PERCENT_PROB_RE.finditer(text))
        if pct_matches:
            pct = float(pct_matches[-1].group(1))
            if 0.0 <= pct <= 100.0:
                return max(0.0, min(1.0, pct / 100.0)), False

        fb_matches = list(_FALLBACK_FLOAT_RE.finditer(text))
        if fb_matches:
            raw = float(fb_matches[-1].group(1))
            if 0.0 <= raw <= 1.0:
                return raw, False

    return None, False


def compute_brier_reward(
    prob: Optional[float],
    label: int,
    *,
    strict_format: bool = True,
    non_strict_penalty: float = 0.05,
    invalid_penalty: float = -1.25,
) -> float:
    """Strictly proper negative Brier score reward R(p, y) = -(p - y)^2.

    - Strictly proper for all validly formatted predictions (`strict_format=True`),
      maximizing expected reward uniquely when p == P(Y = 1 | context).
    - Small non-strict penalty when parsed via fallback regex (e.g. percentage).
    - `invalid_penalty` (< -1.0, worse than worst valid Brier reward) when unparseable.
    """
    y = float(int(label))
    if y not in (0.0, 1.0):
        raise ValueError(f"Binary label must be 0 or 1, got {label!r}")
    if prob is None or not math.isfinite(prob):
        return float(invalid_penalty)
    p = max(0.0, min(1.0, float(prob)))
    reward = -((p - y) ** 2)
    if not strict_format:
        reward -= float(non_strict_penalty)
    return float(reward)


def compute_dr_grpo_advantages(
    rewards: Sequence[float],
    *,
    clip_range: Optional[float] = None,
) -> List[float]:
    """Compute unbiased Dr. GRPO group-relative advantages WITHOUT std-dev division.

        A_i = R_i - mean(R_1, ..., R_G)

    Crucial for calibrated forecasting: standard GRPO divides by std(R), which explodes
    advantage magnitude on low-variance / high-confidence questions and drives forecasted
    probabilities to 0/1 (overconfidence collapse). Omitting std normalization preserves
    proper scoring rule gradients.
    """
    if not rewards:
        return []
    r_arr = [float(r) for r in rewards]
    mean_r = sum(r_arr) / len(r_arr)
    advs = [r - mean_r for r in r_arr]
    if clip_range is not None:
        c = abs(float(clip_range))
        advs = [max(-c, min(c, a)) for a in advs]
    return advs


def format_brier_rl_prompt(record: Mapping[str, Any]) -> str:
    """Prompt template for Mode 2 (Brier-reward Dr. GRPO) capped-reasoning forecasting."""
    header = str(record.get("context_header") or "").strip()
    prefix = str(record.get("prefix_text") or "").strip()
    keyword = str(record.get("keyword") or "").strip()
    aliases = record.get("aliases") or []
    progress_frac = float(record.get("progress_frac", 0.0))
    mentioned_prefix = bool(record.get("mentioned_in_prefix", False))
    mentioned_posts = bool(record.get("mentioned_in_recent_posts", False))
    base_rate = float(record.get("historical_base_rate", 0.5))

    alias_str = f" (or aliases: {', '.join(str(a) for a in aliases)})" if aliases else ""
    parts: List[str] = [
        "You are a calibrated forecasting model predicting whether Donald Trump will mention "
        "a target term in the remainder of an ongoing public speech or appearance.",
    ]
    if header:
        parts.append(header)
    parts.append(
        f"<FORECAST_TASK>\n"
        f"Speech progress elapsed: {progress_frac * 100:.0f}%\n"
        f"Target keyword: {keyword}{alias_str}\n"
        f"Mentioned earlier in speech prefix: {'Yes' if mentioned_prefix else 'No'}\n"
        f"Mentioned in pre-speech social posts (72h): {'Yes' if mentioned_posts else 'No'}\n"
        f"Historical mention base rate: {base_rate:.3f}\n"
        f"</FORECAST_TASK>"
    )
    if prefix:
        # Keep the most informative tail of the prefix if very long
        prefix_trimmed = prefix[-3000:] if len(prefix) > 3000 else prefix
        parts.append(f"<SPEECH_PREFIX>\n{prefix_trimmed}\n</SPEECH_PREFIX>")
    parts.append(
        f'Briefly assess (in <=3 concise sentences) the likelihood that Donald Trump will say '
        f'"{keyword}"{alias_str} in the remaining {max(0.0, (1.0 - progress_frac) * 100):.0f}% of the speech. '
        f"End your response on its own line with exactly:\n"
        f"PROBABILITY: 0.XX"
    )
    return "\n\n".join(parts) + "\n\nReasoning: "


# ---------------------------------------------------------------------------
# Pure-Python Candidate Retrieval Features & Strict UTC Leakage Guard (Mode 1)
# ---------------------------------------------------------------------------


_WORD_RE = re.compile(r"[a-z0-9]+")


def _parse_utc(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    s = str(ts).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        try:
            dt = datetime.strptime(s[:10], "%Y-%m-%d").replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            return None


def _tokenize_simple(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


@dataclass
class ContextCandidate:
    """Candidate historical speech snippet or social post eligible for retrieval."""

    cand_id: str
    timestamp_utc: str
    epoch_sec: float
    genre: str
    location: str
    source_type: str  # "speech" | "social"
    text: str


CONTEXT_FEATURE_DIM: int = 8


def extract_candidate_features(
    query: Mapping[str, Any],
    candidates: Sequence[ContextCandidate],
) -> np.ndarray:
    """Compute interpretable 8-dim feature matrix [M, 8] for contextual selection policy.

    Features per candidate:
      0: lexical BM25-style overlap score with query header/prefix/keyword
      1: short-lag recency exp(-delta_days / 14)
      2: medium-lag recency exp(-delta_days / 180)
      3: exact genre match indicator (0/1)
      4: location token Jaccard overlap
      5: explicit target keyword / alias hit in candidate text (0/1)
      6: source_type == "social" indicator (0/1)
      7: normalized log character length
    """
    M = len(candidates)
    if M == 0:
        return np.zeros((0, CONTEXT_FEATURE_DIM), dtype=np.float32)

    q_ts = _parse_utc(query.get("speech_timestamp_utc") or query.get("speech_date")) or 0.0
    q_genre = str(query.get("genre") or "").strip().lower()
    q_loc_toks = set(_tokenize_simple(str(query.get("location") or "")))
    q_keyword = str(query.get("keyword") or "").strip().lower()
    q_aliases = [str(a).strip().lower() for a in (query.get("aliases") or []) if str(a).strip()]
    q_terms = [t for t in ([q_keyword] + q_aliases) if t]

    q_text = " ".join(
        [
            str(query.get("title") or ""),
            str(query.get("location") or ""),
            str(query.get("context_header") or "")[:600],
            str(query.get("prefix_text") or "")[-600:],
            q_keyword,
        ]
    )
    q_toks = set(_tokenize_simple(q_text))

    # Compute document frequencies across candidate pool for BM25-style IDF weighting
    cand_tok_lists = [_tokenize_simple(c.text) for c in candidates]
    avg_dl = max(1.0, sum(len(tl) for tl in cand_tok_lists) / M)
    df: Dict[str, int] = {}
    for tl in cand_tok_lists:
        for w in set(tl):
            if w in q_toks:
                df[w] = df.get(w, 0) + 1

    feats = np.zeros((M, CONTEXT_FEATURE_DIM), dtype=np.float32)
    k1, b = 1.5, 0.75

    bm25_raw = np.zeros(M, dtype=np.float64)
    for i, (cand, tl) in enumerate(zip(candidates, cand_tok_lists)):
        dl = max(1, len(tl))
        tf_counts: Dict[str, int] = {}
        for w in tl:
            if w in q_toks:
                tf_counts[w] = tf_counts.get(w, 0) + 1
        score = 0.0
        for w, tf in tf_counts.items():
            idf = math.log(1.0 + (M - df.get(w, 0) + 0.5) / (df.get(w, 0) + 0.5))
            score += idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_dl)))
        bm25_raw[i] = score

        delta_days = max(0.0, (q_ts - cand.epoch_sec) / 86400.0) if q_ts > 0 and cand.epoch_sec > 0 else 365.0
        rec_short = math.exp(-delta_days / 14.0)
        rec_med = math.exp(-delta_days / 180.0)
        genre_match = 1.0 if (q_genre and cand.genre.lower() == q_genre) else 0.0
        c_loc_toks = set(_tokenize_simple(cand.location))
        loc_jacc = (
            len(q_loc_toks & c_loc_toks) / len(q_loc_toks | c_loc_toks)
            if (q_loc_toks and c_loc_toks)
            else 0.0
        )
        c_lower = cand.text.lower()
        kw_hit = 1.0 if any(term in c_lower for term in q_terms) else 0.0
        is_social = 1.0 if cand.source_type == "social" else 0.0
        len_norm = min(1.0, math.log1p(len(cand.text)) / 8.0)

        feats[i, 1] = rec_short
        feats[i, 2] = rec_med
        feats[i, 3] = genre_match
        feats[i, 4] = loc_jacc
        feats[i, 5] = kw_hit
        feats[i, 6] = is_social
        feats[i, 7] = len_norm

    max_bm25 = float(np.max(bm25_raw)) if M > 0 else 1.0
    if max_bm25 > 1e-9:
        feats[:, 0] = (bm25_raw / max_bm25).astype(np.float32)

    return feats


def heuristic_retrieval_scores(features: np.ndarray) -> np.ndarray:
    """Standard non-RL Arm 3 retrieval prior combining BM25, recency, genre, and keyword hit."""
    weights = np.array([1.2, 0.8, 0.4, 0.35, 0.25, 0.9, 0.2, 0.05], dtype=np.float32)
    return features @ weights


def build_candidate_pool_from_speeches(
    speech_records: Sequence[Mapping[str, Any]],
    snippet_chars: int = 500,
) -> List[ContextCandidate]:
    """Construct a timestamped pool of historical speech snippets for retrieval."""
    pool: List[ContextCandidate] = []
    for idx, rec in enumerate(speech_records):
        ts = str(rec.get("speech_timestamp_utc") or rec.get("speech_date") or "")
        epoch = _parse_utc(ts)
        if epoch is None:
            continue
        text = str(rec.get("trump_text") or "").strip()
        if not text and rec.get("turns"):
            text = " ".join(
                str(t.get("text") or "")
                for t in rec["turns"]
                if str(t.get("speaker", "")).upper() == "TRUMP"
            ).strip()
        if not text:
            continue
        pool.append(
            ContextCandidate(
                cand_id=str(rec.get("doc_id") or rec.get("sample_id") or f"cand_{idx}"),
                timestamp_utc=ts,
                epoch_sec=epoch,
                genre=str(rec.get("genre") or "unknown"),
                location=str(rec.get("location") or ""),
                source_type="speech",
                text=text[:snippet_chars],
            )
        )
    pool.sort(key=lambda c: c.epoch_sec)
    return pool


def filter_leak_free_candidates(
    query: Mapping[str, Any],
    pool: Sequence[ContextCandidate],
    *,
    max_candidates: int = 24,
) -> List[ContextCandidate]:
    """Return up to `max_candidates` strictly pre-speech items (t_cand < t_speech UTC)."""
    q_ts = _parse_utc(query.get("speech_timestamp_utc") or query.get("speech_date"))
    q_doc = str(query.get("doc_id") or "")
    if q_ts is None:
        return []
    eligible = [c for c in pool if c.epoch_sec < q_ts and c.cand_id != q_doc]
    if len(eligible) <= max_candidates:
        return eligible
    # Keep a balanced candidate pool: half most-recent + half highest BM25 from earlier history
    half = max_candidates // 2
    recent = eligible[-half:]
    recent_ids = {c.cand_id for c in recent}
    older = [c for c in eligible[:-half] if c.cand_id not in recent_ids]
    if not older:
        return recent
    feats = extract_candidate_features(query, older)
    scores = heuristic_retrieval_scores(feats)
    top_idx = np.argsort(-scores)[: max_candidates - len(recent)]
    selected = recent + [older[int(i)] for i in top_idx]
    return selected


def format_selected_context_block(selected: Sequence[ContextCandidate]) -> str:
    """Format selected historical context candidates for prepending to the forecaster prompt."""
    if not selected:
        return ""
    lines = ["<RETRIEVED_HISTORICAL_CONTEXT>"]
    for rank, cand in enumerate(selected, start=1):
        lines.append(
            f"[{rank}] ({cand.timestamp_utc[:10]} | {cand.genre} | {cand.location}): {cand.text}"
        )
    lines.append("</RETRIEVED_HISTORICAL_CONTEXT>")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Guarded PyTorch / Transformers / PEFT RL Implementations
# ---------------------------------------------------------------------------


def _require_rl_stack() -> Tuple[Any, Any, Any]:
    try:
        import peft
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "PyTorch, transformers (>=5.0), and peft are required for Stage 2 RL training. "
            "Run on Google Colab G4 (see notebooks/03_rl_context_and_brier.ipynb)."
        ) from exc
    return torch, transformers, peft


def _load_frozen_sft_forecaster(
    model_id: str,
    sft_adapter_dir: Optional[Path],
    *,
    precision: str = "bf16",
    merge_adapter: bool = True,
) -> Tuple[Any, Any]:
    """Load Qwen3.5 SFT model (+ optional adapter), optionally merging into base weights."""
    _, _, peft = _require_rl_stack()
    tokenizer = load_qwen35_tokenizer(model_id)
    base_model = load_qwen35_for_text_sft(model_id, precision=precision)
    freeze_vision_modules(base_model)

    if sft_adapter_dir is not None and sft_adapter_dir.exists():
        logger.info("Loading SFT LoRA adapter from %s...", sft_adapter_dir)
        model = peft.PeftModel.from_pretrained(base_model, str(sft_adapter_dir), is_trainable=False)
        if merge_adapter and precision == "bf16":
            logger.info("Merging SFT LoRA into BF16 base weights (zero-VRAM reference policy)...")
            model = model.merge_and_unload()
    else:
        logger.warning("No SFT adapter provided/found at %s; using base model %s.", sft_adapter_dir, model_id)
        model = base_model

    for p in model.parameters():
        p.requires_grad = False
    model.eval()
    return model, tokenizer


# ---------------------------------------------------------------------------
# Mode 1: Context-Selection RL Policy (Arm 4 vs Arm 3)
# ---------------------------------------------------------------------------


def _build_context_selector_policy(torch: Any, feature_dim: int = CONTEXT_FEATURE_DIM, hidden_dim: int = 64) -> Any:
    """Create a lightweight residual MLP context scorer initialized near Arm 3 heuristic."""
    nn = torch.nn

    class MLPContextSelector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 1),
            )
            self.prior_weight = nn.Parameter(
                torch.tensor([1.2, 0.8, 0.4, 0.35, 0.25, 0.9, 0.2, 0.05], dtype=torch.float32)
            )
            # Zero-init residual final layer so step 0 matches Arm 3 heuristic smoothly
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

        def forward(self, x: Any) -> Any:
            return (x @ self.prior_weight) + self.net(x).squeeze(-1)

    return MLPContextSelector()


def _plackett_luce_sample(
    torch: Any,
    logits: Any,
    k: int,
    *,
    temperature: float = 1.0,
) -> Tuple[List[int], Any, Any]:
    """Differentiable Plackett-Luce sampling of k distinct indices without replacement.

    Returns:
      (chosen_indices, sum_log_prob_tensor, mean_step_entropy_tensor)
    """
    F = torch.nn.functional
    m = logits.shape[0]
    k_eff = min(k, m)
    masked_logits = logits / max(1e-4, temperature)
    chosen: List[int] = []
    log_prob = logits.new_zeros(())
    ent_sum = logits.new_zeros(())
    mask = torch.zeros(m, dtype=torch.bool, device=logits.device)

    for _ in range(k_eff):
        cur = masked_logits.masked_fill(mask, -1e9)
        probs = F.softmax(cur, dim=-1)
        log_probs = F.log_softmax(cur, dim=-1)
        ent_sum = ent_sum - (probs * log_probs.clamp_min(-100.0)).sum()

        idx = int(torch.multinomial(probs, num_samples=1).item())
        chosen.append(idx)
        log_prob = log_prob + log_probs[idx]
        mask = mask.clone()
        mask[idx] = True

    return chosen, log_prob, ent_sum / max(1, k_eff)


def _score_keyword_with_frozen_forecaster(
    torch: Any,
    forecaster: Any,
    tokenizer: Any,
    task: Mapping[str, Any],
    extra_context: str,
    *,
    yes_id: int,
    no_id: int,
    max_seq_len: int,
    device: Any,
) -> float:
    """Evaluate frozen SFT forecaster's P(Yes) for a keyword task given selected context."""
    augmented = dict(task)
    base_hdr = str(task.get("context_header") or "").strip()
    augmented["context_header"] = f"{base_hdr}\n\n{extra_context}".strip() if extra_context else base_hdr
    prompt = format_keyword_sft_prompt(augmented)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) > max_seq_len:
        head = max_seq_len // 3
        tail = max_seq_len - head
        ids = ids[:head] + ids[-tail:]

    with torch.no_grad():
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = forecaster(input_ids=inp, use_cache=False)
        last_logits = out.logits[0, -1, :].float()
        logit_diff = float((last_logits[yes_id] - last_logits[no_id]).item())
    return float(logit_to_prob([logit_diff])[0])


@dataclass
class ContextSelectorConfig:
    model_key: str = "9b"
    model_id: Optional[str] = None
    sft_adapter_dir: Optional[Path] = None
    precision: str = "bf16"
    pool_speeches_path: Optional[Path] = None
    train_tasks_path: Optional[Path] = None
    val_tasks_path: Optional[Path] = None
    test_tasks_path: Optional[Path] = None
    output_dir: Optional[Path] = None
    top_k: int = 3
    max_candidates: int = 20
    group_size: int = 4
    epochs: int = 2
    max_steps: int = 200
    lr: float = 3e-3
    entropy_coef: float = 0.02
    temperature: float = 1.0
    max_seq_len: int = 2048
    max_eval_tasks: int = 120
    seed: int = 42


def run_context_selector_rl(cfg: ContextSelectorConfig) -> Dict[str, Any]:
    """Train & evaluate Mode 1: RL Context Selector against Frozen 9B SFT Forecaster."""
    torch, _, _ = _require_rl_stack()
    paths = ProjectPaths()
    paths.ensure_dirs()

    spec = QWEN35_MODELS[cfg.model_key]
    model_id = cfg.model_id or spec.hf_id
    output_dir = cfg.output_dir or (paths.checkpoints_dir / f"qwen35_{cfg.model_key}_rl_context_selector")
    output_dir.mkdir(parents=True, exist_ok=True)

    pool_path = cfg.pool_speeches_path or paths.sft_train_path
    train_path = cfg.train_tasks_path or paths.keyword_tasks_train_path
    val_path = cfg.val_tasks_path or paths.keyword_tasks_val_path
    test_path = cfg.test_tasks_path or paths.keyword_tasks_test_path

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Mode 1 Context-Selection RL | hardware=%s", json.dumps(inspect_cuda_environment(torch)))

    # 1. Load frozen SFT forecaster
    forecaster, tokenizer = _load_frozen_sft_forecaster(
        model_id,
        cfg.sft_adapter_dir,
        precision=cfg.precision,
        merge_adapter=True,
    )
    yes_id = int(tokenizer.encode("Yes", add_special_tokens=False)[0])
    no_id = int(tokenizer.encode("No", add_special_tokens=False)[0])

    # 2. Build strict pre-speech candidate pool
    speech_records = read_jsonl(pool_path)
    if val_path.exists() and (paths.sft_val_path.exists()):
        speech_records.extend(read_jsonl(paths.sft_val_path))
    candidate_pool = build_candidate_pool_from_speeches(speech_records)
    train_tasks = read_jsonl(train_path)
    val_tasks = read_jsonl(val_path) if val_path.exists() else []
    test_tasks = read_jsonl(test_path) if test_path.exists() else []
    logger.info(
        "Loaded candidate_pool=%d speeches | train_tasks=%d | val_tasks=%d | test_tasks=%d",
        len(candidate_pool),
        len(train_tasks),
        len(val_tasks),
        len(test_tasks),
    )

    # 3. Initialize contextual Plackett-Luce policy
    policy = _build_context_selector_policy(torch).to(device)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=1e-4)

    # 4. Group-relative Dr. GRPO policy gradient training against frozen forecaster
    step = 0
    train_history: List[Dict[str, Any]] = []
    rng = random.Random(cfg.seed)

    for epoch in range(cfg.epochs):
        order = list(range(len(train_tasks)))
        rng.shuffle(order)

        for idx in order:
            if step >= cfg.max_steps:
                break
            task = train_tasks[idx]
            cands = filter_leak_free_candidates(task, candidate_pool, max_candidates=cfg.max_candidates)
            if len(cands) <= cfg.top_k:
                continue

            feats_np = extract_candidate_features(task, cands)
            feats_t = torch.tensor(feats_np, dtype=torch.float32, device=device)

            # Arm 3 baseline score on this task for variance-reduced relative reward
            h_scores = heuristic_retrieval_scores(feats_np)
            h_top = [int(i) for i in np.argsort(-h_scores)[: cfg.top_k]]
            h_ctx = format_selected_context_block([cands[i] for i in h_top])
            p_arm3 = _score_keyword_with_frozen_forecaster(
                torch, forecaster, tokenizer, task, h_ctx,
                yes_id=yes_id, no_id=no_id, max_seq_len=cfg.max_seq_len, device=device,
            )
            r_arm3 = compute_brier_reward(p_arm3, int(task["label"]))

            logits = policy(feats_t)
            group_log_probs: List[Any] = []
            group_entropies: List[Any] = []
            group_rewards: List[float] = []

            for _ in range(cfg.group_size):
                chosen_idx, lp, ent = _plackett_luce_sample(
                    torch, logits, cfg.top_k, temperature=cfg.temperature
                )
                sel_ctx = format_selected_context_block([cands[i] for i in chosen_idx])
                p_sel = _score_keyword_with_frozen_forecaster(
                    torch, forecaster, tokenizer, task, sel_ctx,
                    yes_id=yes_id, no_id=no_id, max_seq_len=cfg.max_seq_len, device=device,
                )
                r_sel = compute_brier_reward(p_sel, int(task["label"]))
                group_rewards.append(r_sel - r_arm3)
                group_log_probs.append(lp)
                group_entropies.append(ent)

            # Dr. GRPO unbiased advantages (NO std-dev division)
            advs = compute_dr_grpo_advantages(group_rewards)
            pg_loss = logits.new_zeros(())
            ent_mean = logits.new_zeros(())
            for lp, ent, adv in zip(group_log_probs, group_entropies, advs):
                pg_loss = pg_loss - lp * float(adv)
                ent_mean = ent_mean + ent
            loss = (pg_loss / cfg.group_size) - cfg.entropy_coef * (ent_mean / cfg.group_size)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()

            step += 1
            mean_rel = sum(group_rewards) / len(group_rewards)
            if step % 10 == 0 or step == 1:
                rec = {
                    "step": step,
                    "epoch": epoch,
                    "loss": round(float(loss.item()), 5),
                    "mean_reward_gain_vs_arm3": round(mean_rel, 5),
                }
                train_history.append(rec)
                logger.info(
                    "ContextRL step %d/%d | loss=%.4f | delta_brier_reward_vs_Arm3=%+.5f",
                    step,
                    cfg.max_steps,
                    rec["loss"],
                    rec["mean_reward_gain_vs_arm3"],
                )

        if step >= cfg.max_steps:
            break

    # 5. Head-to-head evaluation: Arm 2 (No Retrieval) vs Arm 3 (BM25/Heuristic) vs Arm 4 (RL Selector)
    eval_split_name = "test" if test_tasks else "val"
    eval_tasks = (test_tasks or val_tasks)[: cfg.max_eval_tasks]
    eval_results = _evaluate_context_arms(
        torch=torch,
        forecaster=forecaster,
        tokenizer=tokenizer,
        policy=policy,
        eval_tasks=eval_tasks,
        candidate_pool=candidate_pool,
        top_k=cfg.top_k,
        max_candidates=cfg.max_candidates,
        yes_id=yes_id,
        no_id=no_id,
        max_seq_len=cfg.max_seq_len,
        device=device,
    )

    torch.save(
        {
            "policy_state_dict": policy.state_dict(),
            "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        },
        output_dir / "context_selector.pt",
    )
    summary = {
        "mode": "context_selector",
        "model_key": cfg.model_key,
        "model_id": model_id,
        "steps_trained": step,
        "eval_split": eval_split_name,
        "eval_comparison": eval_results,
        "train_history": train_history,
    }
    (output_dir / "context_selector_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Context-Selection RL evaluation (%s):\n%s", eval_split_name, json.dumps(eval_results, indent=2))
    return summary


def _evaluate_context_arms(
    *,
    torch: Any,
    forecaster: Any,
    tokenizer: Any,
    policy: Any,
    eval_tasks: Sequence[Mapping[str, Any]],
    candidate_pool: Sequence[ContextCandidate],
    top_k: int,
    max_candidates: int,
    yes_id: int,
    no_id: int,
    max_seq_len: int,
    device: Any,
) -> Dict[str, Any]:
    """Compare Arm 2 (No Retrieval), Arm 3 (BM25/Heuristic), and Arm 4 (RL Selector)."""
    policy.eval()
    y_true: List[int] = []
    probs_arm2: List[float] = []
    probs_arm3: List[float] = []
    probs_arm4: List[float] = []

    with torch.no_grad():
        for task in eval_tasks:
            cands = filter_leak_free_candidates(task, candidate_pool, max_candidates=max_candidates)
            if not cands:
                continue
            y_true.append(int(task["label"]))

            # Arm 2: no extra retrieved historical context
            p2 = _score_keyword_with_frozen_forecaster(
                torch, forecaster, tokenizer, task, "",
                yes_id=yes_id, no_id=no_id, max_seq_len=max_seq_len, device=device,
            )
            probs_arm2.append(p2)

            feats_np = extract_candidate_features(task, cands)
            # Arm 3: heuristic BM25 + recency top-k
            h_scores = heuristic_retrieval_scores(feats_np)
            h_top = [int(i) for i in np.argsort(-h_scores)[:top_k]]
            p3 = _score_keyword_with_frozen_forecaster(
                torch, forecaster, tokenizer, task,
                format_selected_context_block([cands[i] for i in h_top]),
                yes_id=yes_id, no_id=no_id, max_seq_len=max_seq_len, device=device,
            )
            probs_arm3.append(p3)

            # Arm 4: RL policy top-k
            feats_t = torch.tensor(feats_np, dtype=torch.float32, device=device)
            rl_scores = policy(feats_t).detach().cpu().numpy()
            rl_top = [int(i) for i in np.argsort(-rl_scores)[:top_k]]
            p4 = _score_keyword_with_frozen_forecaster(
                torch, forecaster, tokenizer, task,
                format_selected_context_block([cands[i] for i in rl_top]),
                yes_id=yes_id, no_id=no_id, max_seq_len=max_seq_len, device=device,
            )
            probs_arm4.append(p4)

    def _compact(probs: Sequence[float]) -> Dict[str, Any]:
        m = evaluate_calibration_metrics(y_true, probs)
        m.pop("reliability_bins", None)
        return m

    return {
        "arm2_no_retrieval": _compact(probs_arm2),
        "arm3_heuristic_retrieval": _compact(probs_arm3),
        "arm4_rl_context_selector": _compact(probs_arm4),
    }


# ---------------------------------------------------------------------------
# Mode 2: Proper-Scoring Brier-Reward Dr. GRPO (Shared-Weight Reference Policy)
# ---------------------------------------------------------------------------


def _selective_token_logprobs(
    torch: Any,
    model: Any,
    full_ids: Any,
    attention_mask: Any,
    prompt_len: int,
    *,
    chunk_size: int = 128,
) -> Any:
    """Compute exact per-token log-probabilities ONLY for generated completion tokens.

    Avoids materializing `[G, T, 248320]` FP32 logits by slicing the completion slice
    and evaluating `lm_head` + `log_softmax` in memory-safe chunks.
    """
    F = torch.nn.functional
    from slf.training.sft_lora import _resolve_text_backbone_and_lm_head

    backbone, lm_head = _resolve_text_backbone_and_lm_head(model)
    gen_targets = full_ids[:, prompt_len:]  # [G, L_gen]
    G, L_gen = gen_targets.shape
    if L_gen == 0:
        return full_ids.new_zeros((G, 0), dtype=torch.float32)

    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        # Token at prompt_len + t is predicted by hidden state at prompt_len - 1 + t
        gen_hidden = hidden[:, prompt_len - 1 : prompt_len - 1 + L_gen, :]
        weight_mat = lm_head.weight
        bias_vec = getattr(lm_head, "bias", None)

        out_lps: List[Any] = []
        flat_h = gen_hidden.reshape(-1, gen_hidden.size(-1))
        flat_y = gen_targets.reshape(-1)
        for start in range(0, flat_y.size(0), chunk_size):
            end = min(start + chunk_size, flat_y.size(0))
            logits_ch = F.linear(flat_h[start:end], weight_mat, bias_vec).float()
            lse = torch.logsumexp(logits_ch, dim=-1)
            target_logits = logits_ch.gather(-1, flat_y[start:end].unsqueeze(-1)).squeeze(-1)
            out_lps.append(target_logits - lse)
        return torch.cat(out_lps, dim=0).view(G, L_gen)

    # Generic fallback
    outputs = model(input_ids=full_ids, attention_mask=attention_mask, use_cache=False)
    gen_logits = outputs.logits[:, prompt_len - 1 : prompt_len - 1 + L_gen, :].float()
    log_probs = F.log_softmax(gen_logits, dim=-1)
    return log_probs.gather(-1, gen_targets.unsqueeze(-1)).squeeze(-1)


def _schulman_k3_kl(torch: Any, logp: Any, ref_logp: Any) -> Any:
    """Unbiased non-negative Schulman K3 KL estimator: exp(ref - logp) - (ref - logp) - 1."""
    delta = (ref_logp - logp).clamp(-20.0, 20.0)
    return torch.exp(delta) - delta - 1.0


@dataclass
class BrierDrGRPOConfig:
    model_key: str = "9b"
    model_id: Optional[str] = None
    sft_adapter_dir: Optional[Path] = None
    precision: str = "bf16"
    train_tasks_path: Optional[Path] = None
    val_tasks_path: Optional[Path] = None
    output_dir: Optional[Path] = None
    group_size: int = 4
    max_new_tokens: int = 192
    max_prompt_tokens: int = 1536
    temperature: float = 0.8
    top_p: float = 0.95
    kl_beta: float = 0.04
    clip_eps: float = 0.2
    lr: float = 2e-5
    lora_r: int = 16
    lora_alpha: int = 32
    max_steps: int = 300
    save_steps: int = 50
    eval_steps: int = 50
    max_val_eval: int = 60
    seed: int = 42


def run_brier_dr_grpo(cfg: BrierDrGRPOConfig) -> Dict[str, Any]:
    """Train Mode 2: Proper-Scoring Brier-Reward Dr. GRPO on a single 96 GB G4 GPU."""
    torch, _, peft = _require_rl_stack()
    paths = ProjectPaths()
    paths.ensure_dirs()

    spec = QWEN35_MODELS[cfg.model_key]
    model_id = cfg.model_id or spec.hf_id
    output_dir = cfg.output_dir or (paths.checkpoints_dir / f"qwen35_{cfg.model_key}_brier_dr_grpo")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = cfg.train_tasks_path or paths.keyword_tasks_train_path
    val_path = cfg.val_tasks_path or paths.keyword_tasks_val_path

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    logger.info("Mode 2 Brier Dr. GRPO | hardware=%s", json.dumps(inspect_cuda_environment(torch)))

    # 1. Load & merge SFT adapter into frozen base weights (this IS pi_ref!),
    #    then attach a fresh LM-only RL LoRA adapter on top (zero duplicate VRAM!).
    base_sft_model, tokenizer = _load_frozen_sft_forecaster(
        model_id,
        cfg.sft_adapter_dir,
        precision=cfg.precision,
        merge_adapter=True,
    )
    tokenizer.padding_side = "left"
    model, lora_audit = attach_lm_lora(
        base_sft_model,
        lora_r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=0.0,
        precision=cfg.precision,
        gradient_checkpointing=True,
    )
    logger.info("Attached fresh RL LoRA on merged SFT reference policy: %s", json.dumps(lora_audit))

    train_tasks = read_jsonl(train_path)
    val_tasks = read_jsonl(val_path) if val_path.exists() else []
    if not train_tasks:
        raise RuntimeError(f"No training tasks found at {train_path}")

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=cfg.lr, weight_decay=0.01, betas=(0.9, 0.95))

    rng = random.Random(cfg.seed)
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    history: List[Dict[str, Any]] = []
    start_t = time.perf_counter()

    for step in range(1, cfg.max_steps + 1):
        task = train_tasks[rng.randrange(len(train_tasks))]
        label = int(task["label"])
        prompt = format_brier_rl_prompt(task)

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > cfg.max_prompt_tokens:
            head = cfg.max_prompt_tokens // 3
            tail = cfg.max_prompt_tokens - head
            prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]
        prompt_len = len(prompt_ids)

        # ---- Phase A: Sample G rollouts from current policy ----
        model.eval()
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = True
        with torch.no_grad():
            prompt_tensor = torch.tensor([prompt_ids] * cfg.group_size, dtype=torch.long, device=device)
            prompt_mask = torch.ones_like(prompt_tensor)
            gen_ids = model.generate(
                input_ids=prompt_tensor,
                attention_mask=prompt_mask,
                max_new_tokens=cfg.max_new_tokens,
                do_sample=True,
                temperature=cfg.temperature,
                top_p=cfg.top_p,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )

        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False

        # Score each rollout with strictly proper negative Brier score
        rewards: List[float] = []
        parsed_count = 0
        strict_count = 0
        comp_lens: List[int] = []
        full_attn = (gen_ids != pad_id).long()
        gen_only = gen_ids[:, prompt_len:]
        gen_mask = (gen_only != pad_id).float()

        for g in range(cfg.group_size):
            toks_g = gen_only[g].tolist()
            # Truncate mask cleanly after first EOS
            if eos_id in toks_g:
                eos_pos = toks_g.index(eos_id)
                toks_g = toks_g[: eos_pos + 1]
                if eos_pos + 1 < gen_mask.shape[1]:
                    gen_mask[g, eos_pos + 1 :] = 0.0
            comp_lens.append(len(toks_g))
            text_g = tokenizer.decode(toks_g, skip_special_tokens=True)
            prob_g, strict_g = parse_probability_output(text_g)
            if prob_g is not None:
                parsed_count += 1
            if strict_g:
                strict_count += 1
            rewards.append(compute_brier_reward(prob_g, label, strict_format=strict_g))

        # Dr. GRPO advantages: A_i = R_i - mean(R) (NO std-dev division!)
        advantages = compute_dr_grpo_advantages(rewards)
        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=device).unsqueeze(1)

        # ---- Phase B: Reference & old log-probs (zero extra model VRAM) ----
        with torch.no_grad():
            old_logp = _selective_token_logprobs(torch, model, gen_ids, full_attn, prompt_len)
            with model.disable_adapter():
                ref_logp = _selective_token_logprobs(torch, model, gen_ids, full_attn, prompt_len)

        # ---- Phase C: Dr. GRPO Policy Optimization Update ----
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type="cuda" if torch.cuda.is_available() else "cpu",
            dtype=torch.bfloat16,
            enabled=torch.cuda.is_available(),
        ):
            cur_logp = _selective_token_logprobs(torch, model, gen_ids, full_attn, prompt_len)
            ratio = torch.exp((cur_logp - old_logp).clamp(-10.0, 10.0))
            clipped_ratio = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)
            surr = torch.minimum(ratio * adv_tensor, clipped_ratio * adv_tensor)
            kl = _schulman_k3_kl(torch, cur_logp, ref_logp)

            # Dr. GRPO constant denominator (G * max_new_tokens) eliminates response-length bias
            per_tok_obj = (surr - cfg.kl_beta * kl) * gen_mask
            loss = -per_tok_obj.sum() / float(cfg.group_size * cfg.max_new_tokens)

        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
        optimizer.step()

        mean_reward = sum(rewards) / len(rewards)
        mean_kl = float(((kl * gen_mask).sum() / gen_mask.sum().clamp_min(1.0)).item())
        if step % 5 == 0 or step == 1:
            rec = {
                "step": step,
                "loss": round(float(loss.item()), 5),
                "mean_brier_reward": round(mean_reward, 5),
                "mean_kl": round(mean_kl, 5),
                "parse_rate": round(parsed_count / cfg.group_size, 3),
                "strict_format_rate": round(strict_count / cfg.group_size, 3),
                "mean_comp_tokens": round(sum(comp_lens) / len(comp_lens), 1),
                "grad_norm": round(grad_norm, 4),
            }
            history.append(rec)
            logger.info(
                "DrGRPO step %d/%d | R_brier=%.4f | KL=%.4f | fmt=%.0f%% | len=%.0f | loss=%.5f",
                step,
                cfg.max_steps,
                mean_reward,
                mean_kl,
                100.0 * rec["strict_format_rate"],
                rec["mean_comp_tokens"],
                rec["loss"],
            )

        if cfg.eval_steps > 0 and step % cfg.eval_steps == 0 and val_tasks:
            val_metrics = evaluate_brier_dr_grpo(
                torch, model, tokenizer, val_tasks[: cfg.max_val_eval],
                max_prompt_tokens=cfg.max_prompt_tokens,
                max_new_tokens=cfg.max_new_tokens,
                device=device,
            )
            history.append({"step": step, "val": val_metrics})
            logger.info("DrGRPO Val @ step %d: %s", step, json.dumps(val_metrics))

        if cfg.save_steps > 0 and step % cfg.save_steps == 0:
            ckpt_dir = output_dir / f"checkpoint-{step}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            tokenizer.save_pretrained(str(ckpt_dir))
            logger.info("Saved Dr. GRPO RL LoRA checkpoint to %s", ckpt_dir)

    final_dir = output_dir / "final_rl_adapter"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    final_val = (
        evaluate_brier_dr_grpo(
            torch, model, tokenizer, val_tasks[: cfg.max_val_eval],
            max_prompt_tokens=cfg.max_prompt_tokens,
            max_new_tokens=cfg.max_new_tokens,
            device=device,
        )
        if val_tasks
        else {}
    )
    summary = {
        "mode": "brier_dr_grpo",
        "model_key": cfg.model_key,
        "model_id": model_id,
        "steps_trained": cfg.max_steps,
        "elapsed_hours": round((time.perf_counter() - start_t) / 3600.0, 4),
        "final_val": final_val,
        "final_rl_adapter_dir": str(final_dir),
    }
    (output_dir / "dr_grpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "dr_grpo_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    logger.info("Brier Dr. GRPO complete:\n%s", json.dumps(summary, indent=2))
    return summary


def evaluate_brier_dr_grpo(
    torch: Any,
    model: Any,
    tokenizer: Any,
    eval_tasks: Sequence[Mapping[str, Any]],
    *,
    max_prompt_tokens: int,
    max_new_tokens: int,
    device: Any,
) -> Dict[str, Any]:
    """Greedy-decode validation tasks and compute Brier, Log Loss, ECE & format compliance."""
    model.eval()
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = True

    y_true: List[int] = []
    probs: List[float] = []
    parsed = 0
    strict = 0
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    with torch.no_grad():
        for task in eval_tasks:
            prompt = format_brier_rl_prompt(task)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) > max_prompt_tokens:
                head = max_prompt_tokens // 3
                tail = max_prompt_tokens - head
                ids = ids[:head] + ids[-tail:]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            gen = model.generate(
                input_ids=inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
            text = tokenizer.decode(gen[0, len(ids) :].tolist(), skip_special_tokens=True)
            p, is_strict = parse_probability_output(text)
            if p is not None:
                parsed += 1
            if is_strict:
                strict += 1
            y_true.append(int(task["label"]))
            probs.append(p if p is not None else float(task.get("historical_base_rate", 0.5)))

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.train()

    metrics = evaluate_calibration_metrics(y_true, probs)
    metrics.pop("reliability_bins", None)
    metrics["parse_rate"] = round(parsed / max(1, len(eval_tasks)), 4)
    metrics["strict_format_rate"] = round(strict / max(1, len(eval_tasks)), 4)
    return metrics


# ---------------------------------------------------------------------------
# CLI Interface
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2 RL for Speaker-Specific Language Forecasting (Context Selector & Brier Dr. GRPO)."
    )
    parser.add_argument(
        "--mode",
        choices=["context_selector", "brier_dr_grpo"],
        required=True,
        help="RL mode: context_selector (Arm 4 vs Arm 3) or brier_dr_grpo (calibrated Brier RL).",
    )
    parser.add_argument("--model", dest="model_key", choices=list(QWEN35_MODELS.keys()), default="9b")
    parser.add_argument("--model-id", type=str, default=None)
    parser.add_argument("--sft-adapter-dir", type=Path, default=None)
    parser.add_argument("--precision", choices=["bf16", "4bit"], default="bf16")
    parser.add_argument("--pool-speeches-path", type=Path, default=None)
    parser.add_argument("--train-tasks-path", type=Path, default=None)
    parser.add_argument("--val-tasks-path", type=Path, default=None)
    parser.add_argument("--test-tasks-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-candidates", type=int, default=20)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--max-prompt-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument("--max-eval-tasks", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_arg_parser().parse_args(argv)

    if args.mode == "context_selector":
        cfg = ContextSelectorConfig(
            model_key=args.model_key,
            model_id=args.model_id,
            sft_adapter_dir=args.sft_adapter_dir,
            precision=args.precision,
            pool_speeches_path=args.pool_speeches_path,
            train_tasks_path=args.train_tasks_path,
            val_tasks_path=args.val_tasks_path,
            test_tasks_path=args.test_tasks_path,
            output_dir=args.output_dir,
            top_k=args.top_k,
            max_candidates=args.max_candidates,
            group_size=args.group_size,
            epochs=args.epochs,
            max_steps=args.max_steps,
            lr=args.lr if args.lr is not None else 3e-3,
            temperature=args.temperature,
            max_eval_tasks=args.max_eval_tasks,
            seed=args.seed,
        )
        run_context_selector_rl(cfg)
    else:
        cfg_rl = BrierDrGRPOConfig(
            model_key=args.model_key,
            model_id=args.model_id,
            sft_adapter_dir=args.sft_adapter_dir,
            precision=args.precision,
            train_tasks_path=args.train_tasks_path,
            val_tasks_path=args.val_tasks_path,
            output_dir=args.output_dir,
            group_size=args.group_size,
            max_new_tokens=args.max_new_tokens,
            max_prompt_tokens=args.max_prompt_tokens,
            temperature=args.temperature,
            kl_beta=args.kl_beta,
            clip_eps=args.clip_eps,
            lr=args.lr if args.lr is not None else 2e-5,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_steps=args.max_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            max_val_eval=args.max_eval_tasks,
            seed=args.seed,
        )
        run_brier_dr_grpo(cfg_rl)


if __name__ == "__main__":
    main()
