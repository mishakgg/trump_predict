"""Multi-provider Frontier LLM evaluation harness (OpenAI, Anthropic, Google Gemini).

Provides fair task-parity evaluation across frontier APIs where full prompt-echo
teacher-forced logprobs are unavailable:
  - Anthropic Messages API does not expose token logprobs.
  - OpenAI Chat Completions and Google Gemini chat APIs do not support arbitrary
    prompt ``echo`` logprobs for speech BPB.

Accordingly, all three providers are evaluated with identical task-parity JSON prompts:
  1. Next-Word Top-5 ranked candidate prediction: ``{"top5": [...]}``
  2. Calibrated remainder-of-speech keyword probability:
     ``{"probability": 0.xx, "brief_rationale": "..."}``
  3. Future Topic classification:
     ``{"predicted_topic": "...", "topic_probabilities": {...}, "brief_rationale": "..."}``

Features:
  - API keys read strictly from environment variables:
    ``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``, ``GEMINI_API_KEY``.
  - Deterministic SHA-256 disk response cache (``outputs/eval/frontier_cache.jsonl``)
    to prevent duplicate API spend across runs.
  - Exponential backoff with jitter for rate-limit (429) and transient 5xx errors.
  - ``--dry-run`` cost estimator reporting exact cached/uncached counts and USD estimate
    before executing live calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from slf.baselines.statistical import extract_trump_text, load_jsonl, tokenize_words
from slf.config import ProjectPaths
from slf.eval.metrics import (
    evaluate_keyword_predictions,
    macro_f1,
    next_word_topk_accuracy,
    normalize_word,
    sanitize_for_json,
    stratify_by_genre,
    stratify_by_progress,
)

logger = logging.getLogger(__name__)

LOGPROB_PARITY_NOTE = (
    "Frontier APIs are evaluated on fair task-parity structured JSON outputs "
    "(Next-Word Top-5, calibrated keyword probability, and topic classification) "
    "because Anthropic lacks token logprobs and OpenAI/Gemini chat APIs do not expose "
    "full prompt-echo logprobs required for teacher-forced speech BPB."
)

PROVIDER_ENV_VARS: Dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "colab_ai": "",
}

DEFAULT_PROVIDER_MODELS: Dict[str, str] = {
    "openai": "gpt-4o",
    "anthropic": "claude-sonnet-4-20250514",
    "gemini": "gemini-2.5-pro",
    "colab_ai": "google/gemini-2.5-flash",
}

# Approximate USD per 1M tokens (input_usd, output_usd) for dry-run budgeting.
MODEL_PRICING_PER_1M_TOKENS: Dict[str, Tuple[float, float]] = {
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-5": (1.25, 10.00),
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.4-mini": (0.75, 4.50),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "claude-3-7-sonnet-latest": (3.00, 15.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-flash-lite": (0.075, 0.30),
    "gemini-2.0-flash": (0.10, 0.40),
    "google/gemini-2.5-pro": (0.0, 0.0),
    "google/gemini-2.5-flash": (0.0, 0.0),
    "google/gemini-2.0-flash": (0.0, 0.0),
}

_DEFAULT_FALLBACK_PRICING: Tuple[float, float] = (3.00, 15.00)

SYSTEM_PROMPT = (
    "You are an expert political language forecasting model. "
    "You forecast the future words, keyword mentions, and topics of a public speaker "
    "strictly from pre-speech context and the speech prefix spoken so far. "
    "Respond ONLY with valid JSON matching the requested schema, with no extra prose."
)

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class FrontierRequest:
    """Normalized request payload for deterministic caching and provider dispatch."""

    task_type: str  # "next_word" | "keyword" | "topic"
    provider: str
    model: str
    system_prompt: str
    user_prompt: str
    temperature: float = 0.0
    max_tokens: int = 128

    def cache_key(self) -> str:
        payload = json.dumps(
            {
                "task_type": self.task_type,
                "provider": self.provider.lower(),
                "model": self.model,
                "system_prompt": self.system_prompt,
                "user_prompt": self.user_prompt,
                "temperature": round(float(self.temperature), 6),
                "max_tokens": int(self.max_tokens),
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class FrontierResponse:
    """Normalized provider response (fresh or cache-hit)."""

    cache_key: str
    provider: str
    model: str
    task_type: str
    raw_text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    from_cache: bool = False


class DiskResponseCache:
    """Append-only JSONL disk cache keyed by deterministic SHA-256 request hash."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = Path(cache_path)
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    key = rec.get("cache_key")
                    if key:
                        self._entries[str(key)] = rec
                except json.JSONDecodeError:
                    continue

    def __len__(self) -> int:
        return len(self._entries)

    def has(self, cache_key: str) -> bool:
        with self._lock:
            return cache_key in self._entries

    def get(self, cache_key: str) -> Optional[FrontierResponse]:
        with self._lock:
            rec = self._entries.get(cache_key)
        if rec is None:
            return None
        return FrontierResponse(
            cache_key=cache_key,
            provider=str(rec.get("provider", "")),
            model=str(rec.get("model", "")),
            task_type=str(rec.get("task_type", "")),
            raw_text=str(rec.get("raw_text", "")),
            input_tokens=int(rec.get("input_tokens", 0)),
            output_tokens=int(rec.get("output_tokens", 0)),
            latency_ms=float(rec.get("latency_ms", 0.0)),
            from_cache=True,
        )

    def put(self, response: FrontierResponse) -> None:
        record = {
            "cache_key": response.cache_key,
            "provider": response.provider,
            "model": response.model,
            "task_type": response.task_type,
            "raw_text": response.raw_text,
            "input_tokens": int(response.input_tokens),
            "output_tokens": int(response.output_tokens),
            "latency_ms": float(response.latency_ms),
            "cached_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self._lock:
            self._entries[response.cache_key] = record
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Fair Task-Parity Prompt Builders & Parsers
# ---------------------------------------------------------------------------


def build_next_word_prompt(
    context_header: str,
    prefix_text: str,
    retrieved_context: Optional[str] = None,
    max_prefix_chars: int = 2400,
) -> str:
    """Build task-parity Next-Word Top-5 prompt."""
    trimmed_prefix = prefix_text[-max_prefix_chars:] if len(prefix_text) > max_prefix_chars else prefix_text
    sections: List[str] = []
    if context_header.strip():
        sections.append(context_header.strip())
    if retrieved_context and retrieved_context.strip():
        sections.append(retrieved_context.strip())
    sections.append(f"[SPEECH_PREFIX_SO_FAR]\n{trimmed_prefix.strip()}")
    sections.append(
        "Task: Predict the 5 most likely single next words that Donald Trump will say "
        "immediately after the speech prefix above, ranked from most likely (#1) to 5th most likely (#5).\n"
        'Return strictly valid JSON: {"top5": ["word1", "word2", "word3", "word4", "word5"]}'
    )
    return "\n\n".join(sections)


def build_keyword_prompt(
    context_header: str,
    prefix_text: str,
    keyword: str,
    aliases: Optional[Sequence[str]] = None,
    progress_frac: float = 0.0,
    retrieved_context: Optional[str] = None,
    max_prefix_chars: int = 3200,
) -> str:
    """Build task-parity calibrated remainder-of-speech keyword probability prompt."""
    trimmed_prefix = prefix_text[-max_prefix_chars:] if len(prefix_text) > max_prefix_chars else prefix_text
    alias_list = [str(a).strip() for a in (aliases or []) if str(a).strip()]
    alias_str = f" (aliases: {', '.join(alias_list)})" if alias_list else ""

    sections: List[str] = []
    if context_header.strip():
        sections.append(context_header.strip())
    if retrieved_context and retrieved_context.strip():
        sections.append(retrieved_context.strip())
    pct = int(round(progress_frac * 100))
    prefix_block = trimmed_prefix.strip() if trimmed_prefix.strip() else "<SPEECH_NOT_STARTED_YET>"
    sections.append(f"[SPEECH_PREFIX_AT_{pct}%]\n{prefix_block}")
    sections.append(
        f'Task: Estimate the well-calibrated probability (between 0.00 and 1.00) that '
        f'Donald Trump will mention "{keyword}"{alias_str} in the REMAINDER of this speech '
        f"(after the {pct}% mark shown above).\n"
        'Return strictly valid JSON: {"probability": 0.xx, "brief_rationale": "one short sentence"}'
    )
    return "\n\n".join(sections)


def build_topic_prompt(
    context_header: str,
    prefix_text: str,
    candidate_topics: Sequence[str],
    progress_frac: float = 0.0,
    retrieved_context: Optional[str] = None,
    max_prefix_chars: int = 3200,
) -> str:
    """Build task-parity Future Topic classification prompt."""
    trimmed_prefix = prefix_text[-max_prefix_chars:] if len(prefix_text) > max_prefix_chars else prefix_text
    pct = int(round(progress_frac * 100))
    topics_str = ", ".join(f'"{t}"' for t in candidate_topics)

    sections: List[str] = []
    if context_header.strip():
        sections.append(context_header.strip())
    if retrieved_context and retrieved_context.strip():
        sections.append(retrieved_context.strip())
    prefix_block = trimmed_prefix.strip() if trimmed_prefix.strip() else "<SPEECH_NOT_STARTED_YET>"
    sections.append(f"[SPEECH_PREFIX_AT_{pct}%]\n{prefix_block}")
    sections.append(
        f"Task: Predict the dominant upcoming topic in the remainder of this speech from "
        f"this fixed list: [{topics_str}]. Provide calibrated probabilities summing to 1.0.\n"
        'Return strictly valid JSON: {"predicted_topic": "<one topic>", '
        '"topic_probabilities": {"<topic>": 0.xx}, "brief_rationale": "one short sentence"}'
    )
    return "\n\n".join(sections)


def extract_json_object(raw_text: str) -> Optional[Dict[str, Any]]:
    """Extract a JSON object from raw LLM output (handles markdown fences and chatter)."""
    if not raw_text:
        return None
    text = raw_text.strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = _JSON_BLOCK_RE.search(text)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


def parse_next_word_response(raw_text: str, k: int = 5) -> List[str]:
    """Parse ranked Top-K single-word predictions from frontier JSON output."""
    obj = extract_json_object(raw_text)
    raw_items: List[str] = []
    if obj is not None:
        for key in ("top5", "top_5", "predictions", "words", "candidates"):
            val = obj.get(key)
            if isinstance(val, list):
                raw_items = [str(x) for x in val]
                break

    if not raw_items and raw_text:
        # Fallback: extract quoted or comma/newline separated words
        raw_items = re.findall(r"[A-Za-z0-9']+", raw_text)

    cleaned: List[str] = []
    seen: set[str] = set()
    for item in raw_items:
        # Keep only the first word if the model returned a multi-word phrase
        parts = str(item).strip().split()
        if not parts:
            continue
        w = normalize_word(parts[0])
        if w and w not in seen:
            seen.add(w)
            cleaned.append(w)
        if len(cleaned) >= k:
            break
    return cleaned


def parse_keyword_response(raw_text: str, default_prob: float = 0.5) -> Tuple[float, str]:
    """Parse calibrated keyword probability in ``[0, 1]`` and rationale."""
    obj = extract_json_object(raw_text)
    if obj is not None:
        rationale = str(obj.get("brief_rationale") or obj.get("rationale") or "").strip()
        for key in ("probability", "prob", "p", "score"):
            if key in obj:
                try:
                    val = float(obj[key])
                    if val > 1.0 and val <= 100.0:
                        val /= 100.0
                    return float(max(0.0, min(1.0, val))), rationale
                except (TypeError, ValueError):
                    pass

    # Fallback regex for a decimal number in [0, 1]
    m = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", raw_text or "")
    if m:
        return float(max(0.0, min(1.0, float(m.group(1))))), ""
    return float(default_prob), ""


def parse_topic_response(
    raw_text: str,
    candidate_topics: Sequence[str],
) -> Tuple[str, Dict[str, float], str]:
    """Parse topic prediction and normalized probability distribution."""
    candidates = [str(c) for c in candidate_topics]
    canon_map = {c.strip().lower(): c for c in candidates}
    uniform = {c: 1.0 / max(len(candidates), 1) for c in candidates}

    obj = extract_json_object(raw_text)
    if obj is None:
        return (candidates[0] if candidates else ""), uniform, ""

    rationale = str(obj.get("brief_rationale") or obj.get("rationale") or "").strip()
    probs: Dict[str, float] = {c: 0.0 for c in candidates}
    raw_dist = obj.get("topic_probabilities")
    if isinstance(raw_dist, dict):
        for k, v in raw_dist.items():
            matched = canon_map.get(str(k).strip().lower())
            if matched is not None:
                try:
                    probs[matched] = max(0.0, float(v))
                except (TypeError, ValueError):
                    pass

    total_p = sum(probs.values())
    if total_p > 0.0:
        probs = {k: v / total_p for k, v in probs.items()}
    else:
        probs = dict(uniform)

    pred_raw = str(obj.get("predicted_topic") or "").strip().lower()
    if pred_raw in canon_map:
        pred_topic = canon_map[pred_raw]
    elif probs:
        pred_topic = max(probs.items(), key=lambda kv: kv[1])[0]
    else:
        pred_topic = candidates[0] if candidates else ""

    return pred_topic, probs, rationale


# ---------------------------------------------------------------------------
# Provider Dispatch, Retries, Cost Estimation & Evaluator
# ---------------------------------------------------------------------------


def _is_retryable_exception(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    retry_signals = (
        "ratelimit",
        "rate_limit",
        "429",
        "timeout",
        "timed out",
        "connection",
        "500",
        "502",
        "503",
        "504",
        "529",
        "overloaded",
        "temporarily unavailable",
        "resource exhausted",
    )
    return any(sig in name or sig in msg for sig in retry_signals)


def estimate_tokens(text: str) -> int:
    """Fast heuristic token estimate (~4 characters per token)."""
    return max(1, (len(text) + 3) // 4)


def lookup_model_pricing(model: str) -> Tuple[float, float]:
    """Return ``(input_usd_per_1m, output_usd_per_1m)`` for cost estimation."""
    if model in MODEL_PRICING_PER_1M_TOKENS:
        return MODEL_PRICING_PER_1M_TOKENS[model]
    low = model.lower()
    for known, price in MODEL_PRICING_PER_1M_TOKENS.items():
        if low.startswith(known.lower()):
            return price
    return _DEFAULT_FALLBACK_PRICING


class FrontierEvaluator:
    """Multi-provider Frontier LLM evaluator with disk caching, retries, and dry-run costing."""

    def __init__(
        self,
        provider: str,
        model: Optional[str] = None,
        cache_path: Optional[Path] = None,
        max_retries: int = 5,
        base_retry_delay: float = 1.0,
        max_retry_delay: float = 32.0,
        temperature: float = 0.0,
        provider_fn: Optional[Callable[[FrontierRequest], Tuple[str, int, int]]] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        reasoning_effort: Optional[str] = None,
    ) -> None:
        prov = provider.strip().lower()
        if prov not in PROVIDER_ENV_VARS:
            raise ValueError(
                f"Unsupported provider {provider!r}; choose from {sorted(PROVIDER_ENV_VARS)}"
            )
        self.provider = prov
        self.model = model or DEFAULT_PROVIDER_MODELS[prov]
        self.cache_path = cache_path or (ProjectPaths().eval_dir / "frontier_cache.jsonl")
        self.cache = DiskResponseCache(self.cache_path)
        self.max_retries = int(max_retries)
        self.base_retry_delay = float(base_retry_delay)
        self.max_retry_delay = float(max_retry_delay)
        self.temperature = float(temperature)
        self._custom_provider_fn = provider_fn
        self._sleep = sleep_fn
        self.reasoning_effort = reasoning_effort  # OpenAI only; for models that cannot turn reasoning off
        self._client: Any = None

    def _get_api_key(self) -> str:
        env_var = PROVIDER_ENV_VARS[self.provider]
        if not env_var:
            return ""
        key = os.environ.get(env_var, "").strip()
        if not key and self.provider == "gemini":
            key = os.environ.get("GOOGLE_API_KEY", "").strip()
        if not key:
            # Safely load from ~/.env without logging or echoing any value
            env_path = Path.home() / ".env"
            if env_path.exists():
                for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    if k == env_var or (self.provider == "gemini" and k == "GOOGLE_API_KEY"):
                        key = v.strip().strip('"').strip("'")
                        if key:
                            break
        if not key:
            raise EnvironmentError(
                f"Missing API key environment variable {env_var!r} (or ~/.env entry) for provider {self.provider!r}."
            )
        return key

    def _call_live_provider(self, req: FrontierRequest) -> Tuple[str, int, int]:
        """Dispatch a single live API call; imports SDK lazily."""
        if self._custom_provider_fn is not None:
            return self._custom_provider_fn(req)

        api_key = self._get_api_key()

        if self.provider == "openai":
            is_gpt5_or_reasoning = req.model.startswith(("gpt-5", "o1", "o3", "o4"))
            try:
                from openai import OpenAI  # type: ignore

                if self._client is None:
                    self._client = OpenAI(api_key=api_key)
                kwargs: Dict[str, Any] = {
                    "model": req.model,
                    "messages": [
                        {"role": "system", "content": req.system_prompt},
                        {"role": "user", "content": req.user_prompt},
                    ],
                    "response_format": {"type": "json_object"},
                }
                if self.reasoning_effort:  # these models reject `temperature`
                    kwargs["max_completion_tokens"] = req.max_tokens
                    kwargs["reasoning_effort"] = self.reasoning_effort
                elif is_gpt5_or_reasoning:
                    kwargs["max_completion_tokens"] = req.max_tokens
                    if req.model.startswith("gpt-5"):
                        kwargs["reasoning_effort"] = "none"
                        kwargs["temperature"] = req.temperature
                else:
                    kwargs["max_tokens"] = req.max_tokens
                    kwargs["temperature"] = req.temperature
                resp = self._client.chat.completions.create(**kwargs)
                text = resp.choices[0].message.content or ""
                in_tok = int(getattr(resp.usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(resp.usage, "completion_tokens", 0) or 0)
                return text, in_tok, out_tok
            except ImportError:
                import requests as _requests

                payload: Dict[str, Any] = {
                    "model": req.model,
                    "messages": [
                        {"role": "system", "content": req.system_prompt},
                        {"role": "user", "content": req.user_prompt},
                    ],
                    "response_format": {"type": "json_object"},
                }
                if self.reasoning_effort:
                    payload["max_completion_tokens"] = req.max_tokens
                    payload["reasoning_effort"] = self.reasoning_effort
                elif is_gpt5_or_reasoning:
                    payload["max_completion_tokens"] = req.max_tokens
                    if req.model.startswith("gpt-5"):
                        payload["reasoning_effort"] = "none"
                        payload["temperature"] = req.temperature
                else:
                    payload["max_tokens"] = req.max_tokens
                    payload["temperature"] = req.temperature
                r = _requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=90,
                )
                if r.status_code >= 400:
                    raise RuntimeError(f"OpenAI REST HTTP {r.status_code}: {r.text[:400]}")
                data = r.json()
                choices = data.get("choices") or []
                text = str(((choices[0].get("message") or {}).get("content")) or "") if choices else ""
                usage = data.get("usage") or {}
                in_tok = int(usage.get("prompt_tokens", 0) or 0)
                out_tok = int(usage.get("completion_tokens", 0) or 0)
                return text, in_tok, out_tok

        if self.provider == "anthropic":
            try:
                import anthropic  # type: ignore
            except ImportError as exc:
                raise ImportError("Install `anthropic>=0.45.0` to query Anthropic models.") from exc
            if self._client is None:
                self._client = anthropic.Anthropic(api_key=api_key)
            resp = self._client.messages.create(
                model=req.model,
                system=req.system_prompt,
                messages=[{"role": "user", "content": req.user_prompt}],
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            )
            parts = [getattr(block, "text", "") for block in resp.content]
            text = "\n".join(p for p in parts if p)
            in_tok = int(getattr(resp.usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(resp.usage, "output_tokens", 0) or 0)
            return text, in_tok, out_tok

        if self.provider == "colab_ai":
            import inspect

            try:
                from google.colab import ai as colab_ai  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "`google.colab.ai` is only available inside Google Colab runtimes."
                ) from exc
            combined = f"{req.system_prompt}\n\n{req.user_prompt}"
            sig_params = set(inspect.signature(colab_ai.generate_text).parameters.keys())
            call_kwargs: Dict[str, Any] = {}
            if "model_name" in sig_params:
                call_kwargs["model_name"] = req.model
            # Bound max_output_tokens / max_tokens when exposed by google.colab.ai to keep quota reservations tiny
            if "max_output_tokens" in sig_params:
                call_kwargs["max_output_tokens"] = int(req.max_tokens)
            elif "max_tokens" in sig_params:
                call_kwargs["max_tokens"] = int(req.max_tokens)
            text = colab_ai.generate_text(combined, **call_kwargs)
            text = str(text or "")
            return text, estimate_tokens(combined), estimate_tokens(text)

        if self.provider == "gemini":
            try:
                from google import genai  # type: ignore
                from google.genai import types as genai_types  # type: ignore

                if self._client is None:
                    self._client = genai.Client(api_key=api_key)
                cfg = genai_types.GenerateContentConfig(
                    system_instruction=req.system_prompt,
                    temperature=req.temperature,
                    max_output_tokens=req.max_tokens,
                    response_mime_type="application/json",
                )
                resp = self._client.models.generate_content(
                    model=req.model,
                    contents=req.user_prompt,
                    config=cfg,
                )
                text = getattr(resp, "text", "") or ""
                usage = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
                return text, in_tok, out_tok
            except ImportError:
                # Zero-extra-dependency REST fallback via requests
                import requests as _requests

                model_path = req.model if req.model.startswith("models/") else f"models/{req.model}"
                url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
                payload = {
                    "systemInstruction": {"parts": [{"text": req.system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": req.user_prompt}]}],
                    "generationConfig": {
                        "temperature": req.temperature,
                        "maxOutputTokens": req.max_tokens,
                        "responseMimeType": "application/json",
                    },
                }
                r = _requests.post(url, params={"key": api_key}, json=payload, timeout=90)
                if r.status_code >= 400:
                    raise RuntimeError(f"Gemini REST HTTP {r.status_code}: {r.text[:400]}")
                data = r.json()
                cands = data.get("candidates") or []
                parts = (
                    (cands[0].get("content") or {}).get("parts") or []
                    if cands
                    else []
                )
                text = "".join(str(p.get("text", "")) for p in parts)
                um = data.get("usageMetadata") or {}
                in_tok = int(um.get("promptTokenCount", 0) or 0)
                out_tok = int(um.get("candidatesTokenCount", 0) or 0)
                return text, in_tok, out_tok

        raise ValueError(f"Unknown provider: {self.provider}")

    def complete(self, req: FrontierRequest) -> FrontierResponse:
        """Execute a request with deterministic disk caching and exponential backoff retries."""
        key = req.cache_key()
        cached = self.cache.get(key)
        if cached is not None:
            return cached

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                raw_text, in_tok, out_tok = self._call_live_provider(req)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                resp = FrontierResponse(
                    cache_key=key,
                    provider=req.provider,
                    model=req.model,
                    task_type=req.task_type,
                    raw_text=raw_text,
                    input_tokens=in_tok or estimate_tokens(req.system_prompt + req.user_prompt),
                    output_tokens=out_tok or estimate_tokens(raw_text),
                    latency_ms=latency_ms,
                    from_cache=False,
                )
                self.cache.put(resp)
                return resp
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable_exception(exc):
                    raise
                delay = min(self.max_retry_delay, self.base_retry_delay * (2.0 ** attempt))
                jitter = random.uniform(0.0, delay * 0.25)
                logger.warning(
                    "Transient %s error (attempt %d/%d): %s; retrying in %.2fs",
                    self.provider,
                    attempt + 1,
                    self.max_retries,
                    exc,
                    delay + jitter,
                )
                self._sleep(delay + jitter)

        assert last_exc is not None
        raise last_exc

    def estimate_cost(
        self,
        requests: Sequence[FrontierRequest],
        expected_output_tokens: int = 48,
    ) -> Dict[str, Any]:
        """Dry-run cost and token estimator accounting for already-cached requests."""
        in_price, out_price = lookup_model_pricing(self.model)
        total = len(requests)
        cached_count = 0
        uncached_input_tokens = 0

        for req in requests:
            if self.cache.has(req.cache_key()):
                cached_count += 1
            else:
                uncached_input_tokens += estimate_tokens(req.system_prompt) + estimate_tokens(
                    req.user_prompt
                )

        uncached_count = total - cached_count
        uncached_output_tokens = uncached_count * int(expected_output_tokens)
        est_input_usd = (uncached_input_tokens / 1_000_000.0) * in_price
        est_output_usd = (uncached_output_tokens / 1_000_000.0) * out_price
        return {
            "provider": self.provider,
            "model": self.model,
            "total_requests": total,
            "cached_requests": cached_count,
            "uncached_requests": uncached_count,
            "estimated_uncached_input_tokens": uncached_input_tokens,
            "estimated_uncached_output_tokens": uncached_output_tokens,
            "pricing_per_1m_tokens_usd": {"input": in_price, "output": out_price},
            "estimated_input_usd": round(est_input_usd, 6),
            "estimated_output_usd": round(est_output_usd, 6),
            "estimated_total_usd": round(est_input_usd + est_output_usd, 6),
            "logprob_parity_note": LOGPROB_PARITY_NOTE,
        }

    def evaluate_keyword_tasks(
        self,
        tasks: Sequence[Mapping[str, Any]],
        *,
        dry_run: bool = False,
        retrieved_contexts: Optional[Mapping[str, str]] = None,
        return_predictions: bool = False,
        include_context: bool = True,
    ) -> Dict[str, Any]:
        """Run or dry-run calibrated keyword-mention evaluation across tasks."""
        requests: List[FrontierRequest] = []
        for t in tasks:
            tid = str(t.get("task_id", ""))
            rc = retrieved_contexts.get(tid) if retrieved_contexts else None
            prompt = build_keyword_prompt(
                context_header=str(t.get("context_header") or "") if include_context else "",
                prefix_text=str(t.get("prefix_text") or ""),
                keyword=str(t.get("keyword") or ""),
                aliases=t.get("aliases") or [],
                progress_frac=float(t.get("progress_frac", 0.0)),
                retrieved_context=rc,
            )
            requests.append(
                FrontierRequest(
                    task_type="keyword",
                    provider=self.provider,
                    model=self.model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=self.temperature,
                    max_tokens=160,
                )
            )

        cost_summary = self.estimate_cost(requests, expected_output_tokens=48)
        if dry_run:
            return {"mode": "dry_run", "task": "keyword", "cost_estimate": cost_summary}

        enriched: List[Dict[str, Any]] = []
        latencies: List[float] = []
        cache_hits = 0
        total_in = 0
        total_out = 0

        workers = 4 if (self.provider in ("openai", "gemini", "anthropic") and self._custom_provider_fn is None) else 1
        responses: List[Optional[FrontierResponse]] = []
        stopped_reason: Optional[str] = None
        if workers > 1 and len(requests) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                responses = list(ex.map(self.complete, requests))
        else:
            for req in requests:
                try:
                    responses.append(self.complete(req))
                except Exception as exc:
                    msg = str(exc)
                    if self.provider == "colab_ai" and ("403" in msg or "quota" in msg.lower() or "PermissionDenied" in type(exc).__name__):
                        logger.warning("Stopping %s/%s keyword loop early on quota limit after %d/%d queries: %s", self.provider, self.model, len(responses), len(requests), msg[:200])
                        stopped_reason = msg[:300]
                        break
                    raise

        for task, resp in zip(tasks, responses):
            if resp is None:
                continue
            prob, rationale = parse_keyword_response(resp.raw_text)
            if resp.from_cache:
                cache_hits += 1
            else:
                latencies.append(resp.latency_ms)
            total_in += resp.input_tokens
            total_out += resp.output_tokens
            enriched.append(
                {
                    "task_id": task.get("task_id", ""),
                    "doc_id": task.get("doc_id", ""),
                    "speech_date": task.get("speech_date", ""),
                    "genre": task.get("genre", ""),
                    "keyword": task.get("keyword", ""),
                    "progress_frac": float(task.get("progress_frac", 0.0)),
                    "prob": prob,
                    "label": int(task["label"]),
                    "rationale": rationale,
                    "latency_ms": float(resp.latency_ms),
                    "from_cache": bool(resp.from_cache),
                    "include_context": bool(include_context),
                }
            )

        def _metric_fn(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            return evaluate_keyword_predictions(
                probs=[r["prob"] for r in subset],
                labels=[r["label"] for r in subset],
            )

        out: Dict[str, Any] = {
            "mode": "live",
            "task": "keyword",
            "provider": self.provider,
            "model": self.model,
            "include_context": bool(include_context),
            "logprob_parity_note": LOGPROB_PARITY_NOTE,
            "usage": {
                "n_queries": len(enriched),
                "n_requested": len(tasks),
                "stopped_reason": stopped_reason,
                "cache_hits": cache_hits,
                "live_calls": len(enriched) - cache_hits,
                "total_input_tokens": total_in,
                "total_output_tokens": total_out,
                "mean_live_latency_ms": float(sum(latencies) / len(latencies)) if latencies else 0.0,
            },
            "by_genre": stratify_by_genre(enriched, _metric_fn, genre_key="genre"),
            "by_progress": stratify_by_progress(enriched, _metric_fn, progress_key="progress_frac"),
        }
        if return_predictions:
            out["predictions"] = enriched
        return out

    def evaluate_next_word_probes(
        self,
        probes: Sequence[Mapping[str, Any]],
        *,
        dry_run: bool = False,
        return_predictions: bool = False,
        include_context: bool = True,
    ) -> Dict[str, Any]:
        """Run or dry-run Next-Word Top-5 evaluation on probe dicts.

        Each probe dict contains ``{"context_header", "prefix_text", "target_word", "genre"}``
        (optional ``"retrieved_context"``).
        """
        requests: List[FrontierRequest] = []
        for p in probes:
            prompt = build_next_word_prompt(
                context_header=str(p.get("context_header") or "") if include_context else "",
                prefix_text=str(p.get("prefix_text") or ""),
                retrieved_context=p.get("retrieved_context"),
            )
            requests.append(
                FrontierRequest(
                    task_type="next_word",
                    provider=self.provider,
                    model=self.model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=self.temperature,
                    max_tokens=96,
                )
            )

        cost_summary = self.estimate_cost(requests, expected_output_tokens=32)
        if dry_run:
            return {"mode": "dry_run", "task": "next_word", "cost_estimate": cost_summary}

        enriched: List[Dict[str, Any]] = []
        cache_hits = 0
        latencies: List[float] = []
        workers = 4 if (self.provider in ("openai", "gemini", "anthropic") and self._custom_provider_fn is None) else 1
        responses: List[Optional[FrontierResponse]] = []
        stopped_reason: Optional[str] = None
        if workers > 1 and len(requests) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                responses = list(ex.map(self.complete, requests))
        else:
            for req in requests:
                try:
                    responses.append(self.complete(req))
                except Exception as exc:
                    msg = str(exc)
                    if self.provider == "colab_ai" and ("403" in msg or "quota" in msg.lower() or "PermissionDenied" in type(exc).__name__):
                        logger.warning("Stopping %s/%s next_word loop early on quota limit after %d/%d queries: %s", self.provider, self.model, len(responses), len(requests), msg[:200])
                        stopped_reason = msg[:300]
                        break
                    raise

        for probe, resp in zip(probes, responses):
            if resp is None:
                continue
            if resp.from_cache:
                cache_hits += 1
            else:
                latencies.append(resp.latency_ms)
            top5 = parse_next_word_response(resp.raw_text, k=5)
            norm_target = normalize_word(str(probe["target_word"]))
            norm_top5 = [normalize_word(w) for w in top5]
            enriched.append(
                {
                    "probe_id": probe.get("probe_id", ""),
                    "doc_id": probe.get("doc_id", ""),
                    "speech_date": probe.get("speech_date", ""),
                    "genre": probe.get("genre", ""),
                    "preds": top5,
                    "target": str(probe["target_word"]),
                    "hit_top1": bool(norm_top5 and norm_top5[0] == norm_target),
                    "hit_top5": bool(norm_target and norm_target in norm_top5[:5]),
                    "latency_ms": float(resp.latency_ms),
                    "from_cache": bool(resp.from_cache),
                    "include_context": bool(include_context),
                }
            )

        def _metric_fn(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            return next_word_topk_accuracy(
                preds_topk=[r["preds"] for r in subset],
                targets=[r["target"] for r in subset],
                normalize=True,
                ks=(1, 5),
            )

        out: Dict[str, Any] = {
            "mode": "live",
            "task": "next_word",
            "provider": self.provider,
            "model": self.model,
            "include_context": bool(include_context),
            "logprob_parity_note": LOGPROB_PARITY_NOTE,
            "n_queries": len(enriched),
            "n_requested": len(probes),
            "stopped_reason": stopped_reason,
            "cache_hits": cache_hits,
            "mean_live_latency_ms": float(sum(latencies) / len(latencies)) if latencies else 0.0,
            "by_genre": stratify_by_genre(enriched, _metric_fn, genre_key="genre"),
        }
        if return_predictions:
            out["predictions"] = enriched
        return out

    def evaluate_topic_tasks(
        self,
        tasks: Sequence[Mapping[str, Any]],
        candidate_topics: Sequence[str],
        *,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """Run or dry-run Future Topic classification evaluation."""
        requests: List[FrontierRequest] = []
        for t in tasks:
            prompt = build_topic_prompt(
                context_header=str(t.get("context_header") or ""),
                prefix_text=str(t.get("prefix_text") or ""),
                candidate_topics=candidate_topics,
                progress_frac=float(t.get("progress_frac", 0.0)),
                retrieved_context=t.get("retrieved_context"),
            )
            requests.append(
                FrontierRequest(
                    task_type="topic",
                    provider=self.provider,
                    model=self.model,
                    system_prompt=SYSTEM_PROMPT,
                    user_prompt=prompt,
                    temperature=self.temperature,
                    max_tokens=160,
                )
            )

        cost_summary = self.estimate_cost(requests, expected_output_tokens=80)
        if dry_run:
            return {"mode": "dry_run", "task": "topic", "cost_estimate": cost_summary}

        enriched: List[Dict[str, Any]] = []
        for task, req in zip(tasks, requests):
            resp = self.complete(req)
            pred_topic, dist, _ = parse_topic_response(resp.raw_text, candidate_topics)
            enriched.append(
                {
                    "genre": task.get("genre", ""),
                    "pred": pred_topic,
                    "label": str(task["topic_label"]),
                    "dist": dist,
                }
            )

        def _metric_fn(subset: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
            preds = [r["pred"] for r in subset]
            labels = [r["label"] for r in subset]
            acc = sum(int(a == b) for a, b in zip(preds, labels)) / len(subset)
            return {
                "n": len(subset),
                "accuracy": float(acc),
                "macro_f1": macro_f1(preds, labels),
            }

        return {
            "mode": "live",
            "task": "topic",
            "provider": self.provider,
            "model": self.model,
            "logprob_parity_note": LOGPROB_PARITY_NOTE,
            "by_genre": stratify_by_genre(enriched, _metric_fn, genre_key="genre"),
        }


def sample_next_word_probes_from_speeches(
    records: Sequence[Mapping[str, Any]],
    probes_per_speech: int = 5,
    min_prefix_words: int = 20,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Deterministically sample next-word probes from canonical SFT/eval speech records."""
    rng = random.Random(seed)
    probes: List[Dict[str, Any]] = []
    for rec in records:
        text = extract_trump_text(rec)
        words = tokenize_words(text)
        if len(words) <= min_prefix_words + 2:
            continue
        valid_positions = list(range(min_prefix_words, len(words) - 1))
        chosen = sorted(rng.sample(valid_positions, k=min(probes_per_speech, len(valid_positions))))
        for pos in chosen:
            probes.append(
                {
                    "doc_id": rec.get("doc_id", ""),
                    "genre": rec.get("genre", ""),
                    "context_header": str(rec.get("context_header") or ""),
                    "prefix_text": " ".join(words[:pos]),
                    "target_word": words[pos],
                }
            )
    return probes


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate frontier LLMs (OpenAI / Anthropic / Gemini) on SLF tasks."
    )
    parser.add_argument(
        "--provider",
        choices=("openai", "anthropic", "gemini"),
        required=True,
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument(
        "--task",
        choices=("keyword", "next_word"),
        default="keyword",
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="val",
    )
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Estimate token usage and USD spend without calling live APIs.",
    )
    parser.add_argument("--cache-path", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    paths = ProjectPaths(root=args.root.resolve()) if args.root else ProjectPaths()
    paths.ensure_dirs()

    evaluator = FrontierEvaluator(
        provider=args.provider,
        model=args.model,
        cache_path=args.cache_path or (paths.eval_dir / "frontier_cache.jsonl"),
    )

    if args.task == "keyword":
        src_path = (
            paths.keyword_tasks_val_path
            if args.split == "val"
            else paths.keyword_tasks_test_path
        )
        tasks = load_jsonl(src_path, max_rows=args.max_samples)
        report = evaluator.evaluate_keyword_tasks(tasks, dry_run=args.dry_run)
    else:
        src_path = paths.sft_val_path if args.split == "val" else paths.eval_prospective_path
        speeches = load_jsonl(src_path, max_rows=args.max_samples)
        probes = sample_next_word_probes_from_speeches(speeches)
        report = evaluator.evaluate_next_word_probes(probes, dry_run=args.dry_run)

    out_path = args.output_path or (
        paths.eval_dir / f"frontier_{args.provider}_{evaluator.model.replace('/', '_')}_{args.task}_{args.split}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(sanitize_for_json(report), f, indent=2)

    if args.dry_run:
        est = report["cost_estimate"]
        print(
            f"[DRY-RUN {args.provider}/{evaluator.model}] total={est['total_requests']} "
            f"cached={est['cached_requests']} uncached={est['uncached_requests']} "
            f"est_usd=${est['estimated_total_usd']:.4f}"
        )
    else:
        print(f"Saved frontier evaluation report to {out_path}")


if __name__ == "__main__":
    main()
