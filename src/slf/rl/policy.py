"""Step 5: Cross-encoder context-selection policy & exact Plackett-Luce Gumbel top-k sampler.

Matches `rl_pilot_plan.md` §4.2 and §4.3 verbatim:
  - Small cross-encoder scorer (`BAAI/bge-reranker-base`, ~278M params) taking
    `[DATE | LOC | GENRE] {last 512 tokens of prefix}` paired with `[{source} {age}d] {item_text}`
    and outputting a scalar logit `s_i` per candidate item.
  - Plackett-Luce sampling without replacement via Gumbel top-k + exact subset log-probability.
  - Group-relative advantage `A_j = (R_j - mean(R)) / (std(R) + 1e-6)` and entropy bonus `β_ent * H`.
  - Optional variable-k support for Run A4 (`λ > 0`) via an explicit learned `STOP` option.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pure-PyTorch / Pure-NumPy Plackett-Luce & GRPO Math (CPU Unit-Testable)
# ---------------------------------------------------------------------------


def compute_grpo_group_advantages(rewards: Sequence[float], eps: float = 1e-6) -> List[float]:
    """Compute group-relative GRPO advantages `A_j = (R_j - mean(R)) / (std(R) + eps)`."""
    if not rewards:
        return []
    arr = np.asarray(rewards, dtype=np.float64)
    mean_r = float(np.mean(arr))
    std_r = float(np.std(arr))
    if std_r < 1e-12:
        return [0.0 for _ in rewards]
    return [float((r - mean_r) / (std_r + eps)) for r in arr]


def sample_subset_plackett_luce(
    scores: Any,
    k: int,
    tau: float = 1.0,
) -> Any:
    """Sample k indices without replacement from Plackett-Luce via the Gumbel top-k trick."""
    import torch

    n = int(scores.shape[0])
    k_eff = min(int(k), n)
    if k_eff <= 0:
        return torch.empty((0,), dtype=torch.long, device=scores.device)
    u = torch.rand_like(scores, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6)
    g = -torch.log(-torch.log(u))
    order = torch.topk(scores.float() / float(tau) + g, k_eff).indices
    return order


def subset_logprob_plackett_luce(
    scores: Any,
    order: Any,
    tau: float = 1.0,
) -> Any:
    """Exact log-probability of ordered subset `order` drawn without replacement under Plackett-Luce."""
    import torch

    s = scores.float() / float(tau)
    logp = s.new_zeros(())
    mask = torch.zeros_like(s, dtype=torch.bool)
    for idx in order:
        idx_int = int(idx.item()) if hasattr(idx, "item") else int(idx)
        log_denom = torch.logsumexp(s.masked_fill(mask, -1e9), dim=0)
        logp = logp + s[idx_int] - log_denom
        mask = mask.clone()
        mask[idx_int] = True
    return logp


def policy_entropy(scores: Any, tau: float = 1.0) -> Any:
    """Shannon entropy H(softmax(scores / tau)) for collapse-prevention regularization."""
    import torch
    import torch.nn.functional as F

    logits = scores.float() / float(tau)
    log_p = F.log_softmax(logits, dim=-1)
    p = torch.exp(log_p)
    return -(p * log_p).sum(dim=-1)


def format_policy_query_text(state: Mapping[str, Any], max_prefix_words: int = 384) -> str:
    """Format `[metadata] [last ~512 tokens of prefix]` query string for cross-encoder."""
    date = str(state.get("speech_date") or "")
    loc = str(state.get("location") or "Unknown")
    genre = str(state.get("genre") or "SPEECH")
    pref = str(state.get("prefix_text") or "").strip()
    words = pref.split()
    if len(words) > max_prefix_words:
        pref = " ".join(words[-max_prefix_words:])
    return f"[DATE: {date} | GENRE: {genre} | LOC: {loc}]\n{pref}"


def format_policy_item_text(item: Mapping[str, Any]) -> str:
    """Format candidate item string with source type and age in days for cross-encoder."""
    src = str(item.get("source") or "social")
    age = item.get("age_days", "?")
    txt = str(item.get("text") or "").strip()
    return f"[{src} | age={age}d] {txt}"


# ---------------------------------------------------------------------------
# Cross-Encoder Scorer Module (PyTorch / Transformers, Lazy GPU Import)
# ---------------------------------------------------------------------------


class CrossEncoderContextPolicy:
    """Small cross-encoder (100-400M, e.g., BAAI/bge-reranker-base) scoring candidate items."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: Optional[str] = None,
        max_length: int = 512,
        enable_stop_token: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.max_length = int(max_length)
        self.enable_stop_token = bool(enable_stop_token)
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            ignore_mismatched_sizes=True,
        ).to(self.device)
        # Learnable stop logit for variable-k mode (Run A4, lambda > 0)
        self.stop_logit = torch.nn.Parameter(torch.tensor(0.0, device=self.device))

    def parameters(self) -> List[Any]:
        params = list(self.model.parameters())
        if self.enable_stop_token:
            params.append(self.stop_logit)
        return params

    def train(self) -> None:
        self.model.train()

    def eval(self) -> None:
        self.model.eval()

    def score_candidates(
        self,
        state: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        *,
        chunk_size: int = 32,
        grad: bool = True,
    ) -> Any:
        """Return 1D tensor `[M]` of scalar scores `s_i` for all candidate items."""
        import torch

        q_text = format_policy_query_text(state)
        item_texts = [format_policy_item_text(c) for c in candidates]
        n_items = len(item_texts)
        if n_items == 0:
            return torch.empty((0,), dtype=torch.float32, device=self.device)

        all_scores: List[Any] = []
        ctx = torch.enable_grad() if grad else torch.inference_mode()
        with ctx:
            for start in range(0, n_items, chunk_size):
                end = min(start + chunk_size, n_items)
                batch_q = [q_text] * (end - start)
                batch_d = item_texts[start:end]
                enc = self.tokenizer(
                    batch_q,
                    batch_d,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                with torch.amp.autocast(
                    device_type="cuda" if self.device.type == "cuda" else "cpu",
                    dtype=torch.bfloat16,
                    enabled=(self.device.type == "cuda"),
                ):
                    logits = self.model(**enc).logits.squeeze(-1).float()
                if logits.ndim == 0:
                    logits = logits.unsqueeze(0)
                all_scores.append(logits)

        return torch.cat(all_scores, dim=0)

    def select_topk(
        self,
        state: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        k: int,
    ) -> List[int]:
        """Deterministic inference-time top-k selection (or variable-k with stop threshold)."""
        import torch

        with torch.inference_mode():
            scores = self.score_candidates(state, candidates, grad=False)
            if self.enable_stop_token:
                keep = torch.where(scores > self.stop_logit)[0]
                if len(keep) == 0:
                    return []
                order = keep[torch.argsort(scores[keep], descending=True)][:k]
                return [int(i.item()) for i in order]
            k_eff = min(int(k), len(candidates))
            if k_eff <= 0:
                return []
            return [int(i.item()) for i in torch.topk(scores, k_eff).indices]

    def save(self, out_dir: Path) -> None:
        import torch

        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out_dir))
        self.tokenizer.save_pretrained(str(out_dir))
        meta = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "enable_stop_token": self.enable_stop_token,
            "stop_logit": float(self.stop_logit.detach().cpu().item()),
        }
        (out_dir / "policy_meta.json").write_text(
            __import__("json").dumps(meta, indent=2), encoding="utf-8"
        )
        torch.save({"stop_logit": self.stop_logit.detach().cpu()}, out_dir / "stop_logit.pt")

    @classmethod
    def load(cls, ckpt_dir: Path, device: Optional[str] = None) -> "CrossEncoderContextPolicy":
        import json
        import torch

        meta = json.loads((ckpt_dir / "policy_meta.json").read_text(encoding="utf-8"))
        obj = cls(
            model_name=str(ckpt_dir),
            device=device,
            max_length=int(meta.get("max_length", 512)),
            enable_stop_token=bool(meta.get("enable_stop_token", False)),
        )
        obj.model_name = str(meta.get("model_name", ckpt_dir))
        sl_path = ckpt_dir / "stop_logit.pt"
        if sl_path.exists():
            st = torch.load(sl_path, map_location=obj.device, weights_only=True)
            obj.stop_logit.data.copy_(st["stop_logit"].to(obj.device))
        return obj
