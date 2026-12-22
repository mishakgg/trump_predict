"""Arm A v2: Feature-Fused Cross-Encoder Policy with Hybrid Recency Anchoring & ListNet/GRPO support.

Key upgrades over Arm A v1 (`policy.py`):
  1. **14-dim Structured Feature Vector**: fuses explicit continuous/binary recency (`log1p(age)`,
     `age==1d`, `age<=3d`, `age<=7d`, `recency_rank`), 5-source one-hot (`truth_social`, `twitter`,
     `prior_speech_excerpt`, `dcpd_official`, `news_headline`), causal standardized social engagement
     (`engagement_z`), same-state match, dynamic per-checkpoint live-prefix BM25 overlap (`prefix_bm25_z`),
     and token length with the cross-encoder's within-state z-normalized semantic score `z_ce`.
  2. **Interaction Residual Head**: `score = alpha * z_ce + MLP([z_ce, f, z_ce * f[:10]])`, initialized
     near zero so step 0 starts at calibrated unit-variance `z_ce`, with a dedicated higher-LR parameter
     group (`head_parameters()`) alongside low-LR cross-encoder fine-tuning (`backbone_parameters()`).
  3. **Hybrid Recency-Anchored Residual Mode (`anchor_recent_k` in {0, 2, 4})**:
     Guarantees the `anchor_recent_k` freshest prior-day social posts are NEVER dropped on breaking-news
     days (eliminating v1's 2023-2025 regression) while RL optimizes the remaining `k - anchor_recent_k`
     slots for maximum *marginal* Δ-BPB over the anchored context!
  4. **Plackett-Luce ListNet KL Warm-Start Loss**: matches softmax(scores / T_p) directly to the
     target distribution softmax(marginal_gains / T_y) computed by the target forecaster (`9B-Base` SFT).
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from slf.baselines.retrieval import PurePythonBM25
from slf.rl.policy import (
    format_policy_item_text,
    format_policy_query_text,
    policy_entropy,
    sample_subset_plackett_luce,
    subset_logprob_plackett_luce,
)

logger = logging.getLogger(__name__)

NUM_STRUCTURED_FEATURES = 15
NUM_INTERACT_FEATURES = 10
HEAD_INPUT_DIM = 1 + NUM_STRUCTURED_FEATURES + NUM_INTERACT_FEATURES  # 26


def _extract_state_token(location: str) -> str:
    loc = (location or "").strip()
    if not loc or loc.lower() in ("unknown", "twitter"):
        return ""
    parts = [p.strip() for p in re.split(r"[,;—\-]", loc) if p.strip()]
    return parts[-1].lower() if parts else loc.lower()


def get_anchored_recent_indices(
    candidates: Sequence[Mapping[str, Any]],
    anchor_recent_k: int,
) -> List[int]:
    """Return indices of the `anchor_recent_k` freshest original social posts in `candidates`."""
    if anchor_recent_k <= 0 or not candidates:
        return []
    # Pool is ascending by timestamp; freshest social posts are at the end!
    social_idxs = [
        i for i, it in enumerate(candidates)
        if str(it.get("source") or "") in ("truth_social", "twitter")
    ]
    if len(social_idxs) >= anchor_recent_k:
        return social_idxs[-anchor_recent_k:]
    picked = list(social_idxs)
    picked_set = set(picked)
    for i in range(len(candidates) - 1, -1, -1):
        if len(picked) >= anchor_recent_k:
            break
        if i not in picked_set:
            picked.append(i)
            picked_set.add(i)
    return sorted(picked)


def extract_candidate_features(
    state: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    dense_cos_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute deterministic `[M, 15]` float32 structured feature matrix for `(state, candidates)`."""
    m = len(candidates)
    if m == 0:
        return np.zeros((0, NUM_STRUCTURED_FEATURES), dtype=np.float32)

    feats = np.zeros((m, NUM_STRUCTURED_FEATURES), dtype=np.float32)
    sp_state = _extract_state_token(str(state.get("location") or ""))

    # Live per-checkpoint prefix BM25 against candidate texts (dynamic topic match at checkpoint t!)
    pref_words = str(state.get("prefix_text") or "").split()
    live_query = " ".join(pref_words[-384:])
    if live_query.strip():
        bm = PurePythonBM25().build([str(c.get("text") or "") for c in candidates])
        raw_bm = bm.score_subset(live_query, set(range(m)))
        bm_arr = np.asarray([float(raw_bm.get(i, 0.0)) for i in range(m)], dtype=np.float64)
        bm_std = float(np.std(bm_arr))
        if bm_std > 1e-6:
            bm_z = np.clip((bm_arr - float(np.mean(bm_arr))) / bm_std, -3.0, 3.0) / 3.0
        else:
            bm_z = np.zeros(m, dtype=np.float64)
    else:
        bm_z = np.zeros(m, dtype=np.float64)

    # Compute recency rank (0.0 = freshest, 1.0 = oldest)
    ages = [max(1.0, float(c.get("age_days", 1) or 1)) for c in candidates]
    order_by_age = np.argsort(ages)
    ranks = np.zeros(m, dtype=np.float32)
    denom = max(1.0, float(m - 1))
    for r_pos, orig_i in enumerate(order_by_age):
        ranks[orig_i] = float(r_pos) / denom

    for i, it in enumerate(candidates):
        age = ages[i]
        src = str(it.get("source") or "").lower()
        eng_z = float(it.get("engagement_z", 0.0) or 0.0)
        n_tok = float(it.get("n_tokens", 80) or 80)
        it_state = _extract_state_token(str(it.get("location") or ""))
        same_st = 1.0 if (sp_state and len(sp_state) >= 2 and it_state == sp_state) else 0.0

        feats[i, 0] = min(2.0, math.log1p(age) / 5.0)
        feats[i, 1] = 1.0 if age <= 1.0 else 0.0
        feats[i, 2] = 1.0 if age <= 3.0 else 0.0
        feats[i, 3] = 1.0 if age <= 7.0 else 0.0
        feats[i, 4] = ranks[i]
        feats[i, 5] = 1.0 if src == "truth_social" else 0.0
        feats[i, 6] = 1.0 if src == "twitter" else 0.0
        feats[i, 7] = 1.0 if src == "prior_speech_excerpt" else 0.0
        feats[i, 8] = 1.0 if src == "dcpd_official" else 0.0
        feats[i, 9] = 1.0 if src == "news_headline" else 0.0
        feats[i, 10] = float(np.clip(eng_z, -3.0, 3.0) / 3.0)
        feats[i, 11] = same_st
        feats[i, 12] = float(bm_z[i])
        feats[i, 13] = min(1.0, n_tok / 160.0)

    if dense_cos_scores is not None and len(dense_cos_scores) == m:
        c_arr = np.asarray(dense_cos_scores, dtype=np.float64)
        c_std = float(np.std(c_arr))
        if c_std > 1e-6:
            c_z = np.clip((c_arr - float(np.mean(c_arr))) / c_std, -3.0, 3.0) / 3.0
            feats[:, 14] = c_z.astype(np.float32)

    return feats


def listnet_kl_loss(
    scores: Any,
    target_gains: Any,
    *,
    temp_target: float = 0.0025,
    temp_pred: float = 1.0,
) -> Any:
    """ListNet KL divergence matching policy Plackett-Luce distribution to empirical gain distribution."""
    import torch
    import torch.nn.functional as F

    # Standardize gains gently if variance is tiny so temperature is numerically well-behaved
    y = target_gains.float()
    std_y = y.std(unbiased=False)
    if float(std_y.item()) > 1e-7:
        # Blend raw scale (preserving true bpb gaps) with normalized scale via adaptive temp
        eff_temp = max(float(temp_target), float(std_y.item()) * 0.75)
        p_target = F.softmax(y / eff_temp, dim=0)
    else:
        p_target = torch.full_like(y, 1.0 / max(1, y.numel()))
    log_p_pred = F.log_softmax(scores.float() / float(temp_pred), dim=0)
    return F.kl_div(log_p_pred, p_target, reduction="sum")


class _ResidualFeatureHead:
    """Wrapper holding torch.nn.Module for lazy torch import compatibility."""

    @staticmethod
    def build(device: Any) -> Any:
        import torch
        import torch.nn as nn

        class ResidualFusionHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.alpha = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
                self.beta_dense = nn.Parameter(torch.tensor(1.5, dtype=torch.float32))
                self.net = nn.Sequential(
                    nn.Linear(HEAD_INPUT_DIM, 64),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(64, 32),
                    nn.GELU(),
                    nn.Linear(32, 1),
                )
                # Initialize final layer near zero so step 0 starts at strong dense+CE prior
                nn.init.zeros_(self.net[-1].weight)
                nn.init.zeros_(self.net[-1].bias)

            def forward(self, raw_ce: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
                if raw_ce.numel() > 1:
                    std = raw_ce.std(unbiased=False).clamp(min=0.25)
                    z_ce = (raw_ce - raw_ce.mean()) / std
                else:
                    z_ce = raw_ce
                z_col = z_ce.unsqueeze(-1)
                inter = z_col * feats[:, :NUM_INTERACT_FEATURES]
                x = torch.cat([z_col, feats, inter], dim=-1)
                delta = self.net(x).squeeze(-1)
                dense_z = feats[:, 14] if feats.shape[-1] > 14 else torch.zeros_like(z_ce)
                return self.alpha * z_ce + self.beta_dense * dense_z + delta

        return ResidualFusionHead().to(device)


class FeatureFusedCrossEncoderPolicy:
    """Arm A v2 policy: BAAI/bge-reranker-base + 14-dim structured residual head + optional hybrid anchor."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        *,
        device: Optional[str] = None,
        max_length: int = 512,
        anchor_recent_k: int = 0,
        freeze_backbone: bool = False,
        dense_embed_model: Optional[str] = "BAAI/bge-small-en-v1.5",
    ) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.max_length = int(max_length)
        self.anchor_recent_k = max(0, int(anchor_recent_k))
        self.freeze_backbone = bool(freeze_backbone)
        self.dense_embed_model = dense_embed_model
        self.device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=1,
            ignore_mismatched_sizes=True,
        ).to(self.device)
        if self.freeze_backbone:
            for p in self.model.parameters():
                p.requires_grad_(False)
        elif hasattr(self.model, "gradient_checkpointing_enable"):
            try:
                self.model.gradient_checkpointing_enable()
            except Exception:
                pass
        self.head = _ResidualFeatureHead.build(self.device)
        self._ce_score_cache: Dict[str, np.ndarray] = {}

        # Optional frozen dense bi-encoder (`BAAI/bge-small-en-v1.5`) for fast cached cosine feature #15
        self._dense_encoder = None
        self._dense_item_cache: Dict[str, np.ndarray] = {}
        self._dense_query_cache: Dict[str, np.ndarray] = {}
        if dense_embed_model:
            try:
                from sentence_transformers import SentenceTransformer

                self._dense_encoder = SentenceTransformer(dense_embed_model, device=str(self.device))
                logger.info("FeatureFusedCrossEncoderPolicy loaded dense feature encoder %s", dense_embed_model)
            except Exception as exc:
                logger.warning("Dense encoder %s unavailable (%s); feature #15 defaults to 0.", dense_embed_model, exc)

    def _compute_dense_cosine(
        self,
        state: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
    ) -> Optional[np.ndarray]:
        if self._dense_encoder is None or not candidates:
            return None
        missing_ids: List[str] = []
        missing_txts: List[str] = []
        for it in candidates:
            iid = str(it["item_id"])
            if iid not in self._dense_item_cache:
                missing_ids.append(iid)
                missing_txts.append(str(it.get("text") or ""))
        if missing_txts:
            embs = self._dense_encoder.encode(
                missing_txts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
            )
            for iid, emb in zip(missing_ids, embs):
                self._dense_item_cache[iid] = np.asarray(emb, dtype=np.float32)

        sid = str(state.get("state_id") or "")
        if sid and sid in self._dense_query_cache:
            q_emb = self._dense_query_cache[sid]
        else:
            q_text = format_policy_query_text(state)
            q_emb = np.asarray(
                self._dense_encoder.encode([q_text], normalize_embeddings=True, show_progress_bar=False)[0],
                dtype=np.float32,
            )
            if sid:
                self._dense_query_cache[sid] = q_emb
        mat = np.stack([self._dense_item_cache[str(it["item_id"])] for it in candidates], axis=0)
        return mat @ q_emb

    def backbone_parameters(self) -> List[Any]:
        if self.freeze_backbone:
            return []
        return [p for p in self.model.parameters() if p.requires_grad]

    def head_parameters(self) -> List[Any]:
        return list(self.head.parameters())

    def parameters(self) -> List[Any]:
        return self.backbone_parameters() + self.head_parameters()

    def train(self) -> None:
        if self.freeze_backbone:
            self.model.eval()
        else:
            self.model.train()
        self.head.train()

    def eval(self) -> None:
        self.model.eval()
        self.head.eval()

    def score_candidates(
        self,
        state: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        *,
        chunk_size: int = 32,
        grad: bool = True,
        precomputed_ce: Optional[np.ndarray] = None,
    ) -> Any:
        """Return `[M]` scalar logits combining cross-encoder relevance and 14 structured features."""
        import torch

        n_items = len(candidates)
        if n_items == 0:
            return torch.empty((0,), dtype=torch.float32, device=self.device)

        dense_cos = self._compute_dense_cosine(state, candidates)
        feats_np = extract_candidate_features(state, candidates, dense_cos_scores=dense_cos)
        feats_t = torch.tensor(feats_np, dtype=torch.float32, device=self.device)

        cache_key = None
        if self.freeze_backbone and state.get("state_id"):
            cache_key = f"{state['state_id']}::{len(candidates)}"

        if precomputed_ce is not None and self.freeze_backbone:
            raw_ce = torch.tensor(precomputed_ce, dtype=torch.float32, device=self.device)
        elif cache_key is not None and cache_key in self._ce_score_cache:
            raw_ce = torch.tensor(self._ce_score_cache[cache_key], dtype=torch.float32, device=self.device)
        else:
            q_text = format_policy_query_text(state)
            item_texts = [format_policy_item_text(c) for c in candidates]
            all_scores: List[Any] = []
            ce_grad = grad and (not self.freeze_backbone)
            eff_chunk = 16 if ce_grad else chunk_size
            ctx = torch.enable_grad() if ce_grad else torch.inference_mode()
            with ctx:
                for start in range(0, n_items, eff_chunk):
                    end = min(start + eff_chunk, n_items)
                    enc = self.tokenizer(
                        [q_text] * (end - start),
                        item_texts[start:end],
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
            raw_ce = torch.cat(all_scores, dim=0)
            if not ce_grad:
                raw_ce = raw_ce.clone().detach()
                if cache_key is not None:
                    self._ce_score_cache[cache_key] = raw_ce.cpu().numpy().astype(np.float32)

        head_ctx = torch.enable_grad() if grad else torch.inference_mode()
        with head_ctx:
            return self.head(raw_ce, feats_t)

    def select_topk(
        self,
        state: Mapping[str, Any],
        candidates: Sequence[Mapping[str, Any]],
        k: int,
    ) -> List[int]:
        """Deterministic inference selection respecting `anchor_recent_k` hybrid slots."""
        import torch

        k_eff = min(int(k), len(candidates))
        if k_eff <= 0:
            return []

        anchor_idxs = get_anchored_recent_indices(candidates, min(self.anchor_recent_k, k_eff))
        anchor_set = set(anchor_idxs)
        rem_k = k_eff - len(anchor_idxs)
        if rem_k <= 0:
            return anchor_idxs[:k_eff]

        with torch.inference_mode():
            scores = self.score_candidates(state, candidates, grad=False)
            masked = scores.clone()
            for ai in anchor_idxs:
                masked[ai] = -1e9
            chosen_rl = [int(i.item()) for i in torch.topk(masked, rem_k).indices]

        return anchor_idxs + [i for i in chosen_rl if i not in anchor_set]

    def save(self, out_dir: Path) -> None:
        import torch

        out_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(str(out_dir))
        self.tokenizer.save_pretrained(str(out_dir))
        torch.save(self.head.state_dict(), out_dir / "feature_head.pt")
        meta = {
            "policy_version": "v2_feature_fused",
            "model_name": self.model_name,
            "max_length": self.max_length,
            "anchor_recent_k": self.anchor_recent_k,
            "freeze_backbone": self.freeze_backbone,
            "dense_embed_model": self.dense_embed_model,
            "num_structured_features": NUM_STRUCTURED_FEATURES,
        }
        (out_dir / "policy_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, ckpt_dir: Path, device: Optional[str] = None) -> "FeatureFusedCrossEncoderPolicy":
        import torch

        meta = json.loads((ckpt_dir / "policy_meta.json").read_text(encoding="utf-8"))
        obj = cls(
            model_name=str(ckpt_dir),
            device=device,
            max_length=int(meta.get("max_length", 512)),
            anchor_recent_k=int(meta.get("anchor_recent_k", 0)),
            freeze_backbone=bool(meta.get("freeze_backbone", False)),
            dense_embed_model=meta.get("dense_embed_model", "BAAI/bge-small-en-v1.5"),
        )
        obj.model_name = str(meta.get("model_name", ckpt_dir))
        head_p = ckpt_dir / "feature_head.pt"
        if head_p.exists():
            sd = torch.load(head_p, map_location=obj.device, weights_only=True)
            if "beta_dense" not in sd:
                # Backward-compatible load for earlier v2 checkpoints saved before beta_dense existed
                sd["beta_dense"] = torch.tensor(0.0, dtype=torch.float32, device=obj.device)
            obj.head.load_state_dict(sd, strict=False)
        return obj
