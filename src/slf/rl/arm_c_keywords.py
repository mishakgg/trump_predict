"""Priority #2 (Arm C): Keyword-Mention Forecasting — Calibrated BCE Head + Historical Priors + Brier-GRPO.

Matches `rl_pilot_plan.md` §5 Step 9 & Kim et al. (2026) `MixMCP` Bayesian prior insight:
  - **C1 (Calibrated BCE Head + Causal Historical Term Priors — fast, ~15-20 min on L4):**
      Extracts frozen `9B-Base` SFT final-layer hidden state at checkpoint `t` (conditioned on
      event metadata + pre-speech context + live speech prefix) AND combines it with strictly-causal
      rolling historical mention frequencies (`overall_rate`, `genre_rate`, `recent_30d_rate`,
      `kw_in_recent_context`, `kw_in_prefix`, `progress_frac`, `remaining_words_est`) to train
      an L2-regularized MLP/Logistic BCE head with Platt/temperature calibration on `keyword_tasks_val`.
  - **C2 (Reason-then-Forecast Brier-GRPO on Separate Keyword LoRA):**
      Trains a lightweight separate LoRA adapter (keeping the speech LoRA untouched!) that emits
      a short evidence rationale (<= 64 tokens) followed by calibrated probability `P(YES)` with
      reward `R = -(p - y)^2` (negative Brier score!) and KL regularization (`beta=0.05`) to SFT.
      Strictly passes ONLY if C2 beats C1 on BOTH test Brier score AND ECE!
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from slf.eval.metrics import evaluate_keyword_predictions

logger = logging.getLogger(__name__)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _contains_kw(text: str, kw: str) -> bool:
    if not text or not kw:
        return False
    return bool(re.search(rf"\b{re.escape(kw.lower())}\b", text.lower()))


def compute_causal_historical_priors(
    train_rows: Sequence[Mapping[str, Any]],
    val_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, np.ndarray]:
    """Compute strictly-causal rolling keyword mention priors (`date < speech_date`) for every task row."""
    all_rows = list(train_rows) + list(val_rows) + list(test_rows)
    # Deduplicate per (doc_id, keyword) for historical speech-level mention tracking
    by_date_doc: Dict[Tuple[str, str, str], Dict[str, int]] = {}
    for r in all_rows:
        key = (str(r.get("speech_date") or "")[:10], str(r.get("doc_id") or ""), str(r.get("genre") or "OTHER").upper())
        kw = str(r.get("keyword") or "").lower()
        lbl = int(r.get("label", 0))
        by_date_doc.setdefault(key, {})
        by_date_doc[key][kw] = max(by_date_doc[key].get(kw, 0), lbl)

    sorted_events = sorted(by_date_doc.items(), key=lambda kv: kv[0])

    # Precompute causal prefix stats by speech_date (strictly < speech_date!)
    date_to_kw_stats: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    # Running counts for all events strictly before current date
    cum_pos: Dict[str, int] = defaultdict(int)
    cum_tot: Dict[str, int] = defaultdict(int)
    cum_g_pos: Dict[Tuple[str, str], int] = defaultdict(int)
    cum_g_tot: Dict[Tuple[str, str], int] = defaultdict(int)
    recent_window: List[Tuple[str, Dict[str, int]]] = []

    unique_dates = sorted({str(r.get("speech_date") or "")[:10] for r in all_rows})
    ev_cursor = 0
    date_snapshots: Dict[str, Tuple[Dict[str, int], Dict[str, int], Dict[Tuple[str, str], int], Dict[Tuple[str, str], int], List[Dict[str, int]]]] = {}

    for d_iso in unique_dates:
        while ev_cursor < len(sorted_events) and sorted_events[ev_cursor][0][0] < d_iso:
            (e_date, _did, e_genre), kw_map = sorted_events[ev_cursor]
            for kw, val in kw_map.items():
                cum_tot[kw] += 1
                cum_pos[kw] += val
                cum_g_tot[(kw, e_genre)] += 1
                cum_g_pos[(kw, e_genre)] += val
            recent_window.append((e_date, kw_map))
            ev_cursor += 1
        # Keep last 40 speeches strictly before d_iso
        rec_dicts = [km for _, km in recent_window[-40:]]
        date_snapshots[d_iso] = (
            dict(cum_pos),
            dict(cum_tot),
            dict(cum_g_pos),
            dict(cum_g_tot),
            rec_dicts,
        )

    def _featurize(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
        out = np.zeros((len(rows), 9), dtype=np.float32)
        for i, r in enumerate(rows):
            d_iso = str(r.get("speech_date") or "")[:10]
            genre = str(r.get("genre") or "OTHER").upper()
            kw = str(r.get("keyword") or "").lower()
            c_pos, c_tot, cg_pos, cg_tot, rec_dicts = date_snapshots[d_iso]

            # Laplace-smoothed Bayesian base rates (alpha=2, beta=2 -> 0.5 prior)
            rate_all = (c_pos.get(kw, 0) + 2.0) / (c_tot.get(kw, 0) + 4.0)
            rate_genre = (cg_pos.get(kw, 0) + 2.0) / (cg_tot.get(kw, 0) + 4.0)
            r_pos = sum(rd.get(kw, 0) for rd in rec_dicts if kw in rd)
            r_tot = sum(1 for rd in rec_dicts if kw in rd)
            rate_rec = (r_pos + 2.0) / (r_tot + 4.0)

            hdr = str(r.get("context_header") or "")
            pref = str(r.get("prefix_text") or "")
            in_hdr = 1.0 if _contains_kw(hdr, kw) else 0.0
            in_pref = 1.0 if _contains_kw(pref, kw) else 0.0
            prog = float(r.get("progress_frac", r.get("replay_fraction", 0.25)) or 0.25)
            is_rally = 1.0 if genre == "RALLY" else 0.0
            log_n_hist = math.log1p(c_tot.get(kw, 0)) / 6.0
            logit_all = math.log(max(1e-4, rate_all) / max(1e-4, 1.0 - rate_all))

            out[i] = [rate_all, rate_genre, rate_rec, in_hdr, in_pref, prog, is_rally, log_n_hist, logit_all]
        return out

    return {
        "train": _featurize(train_rows),
        "val": _featurize(val_rows),
        "test": _featurize(test_rows),
    }


def run_arm_c1_bce_head(
    *,
    model_id: str,
    adapter_path: str,
    kw_train_jsonl: Path,
    kw_val_jsonl: Path,
    kw_test_jsonl: Path,
    out_dir: Path,
    precision: str = "4bit",
    max_train: int = 3000,
    batch_size: int = 4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train & evaluate Arm C1: Calibrated BCE Head on frozen 9B-Base SFT hidden states + causal priors."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    tr_rows = _read_jsonl(kw_train_jsonl)
    va_rows = _read_jsonl(kw_val_jsonl)
    te_rows = _read_jsonl(kw_test_jsonl)
    if len(tr_rows) > max_train:
        # Take most recent `max_train` keyword tasks chronologically
        tr_rows = sorted(tr_rows, key=lambda r: str(r.get("speech_date") or ""))[-max_train:]

    priors = compute_causal_historical_priors(tr_rows, va_rows, te_rows)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "right"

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
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    device = next(model.parameters()).device

    # Resolve backbone for hidden-state extraction without materializing 248K vocab logits!
    unwrapped = model.base_model.model if hasattr(model, "base_model") and hasattr(model.base_model, "model") else model
    backbone = getattr(unwrapped, "model", unwrapped)
    if hasattr(backbone, "language_model"):
        backbone = backbone.language_model

    def _extract_hidden_and_yesno_logit(rows: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        lm_head = model.get_output_embeddings()
        yes_id = tok.encode(" YES", add_special_tokens=False)[-1]
        no_id = tok.encode(" NO", add_special_tokens=False)[-1]
        h_list: List[np.ndarray] = []
        yn_list: List[float] = []
        prompts = []
        for r in rows:
            hdr = str(r.get("context_header") or "")[:1800]
            pref = " ".join(str(r.get("prefix_text") or "").split()[-400:])
            kw = str(r.get("keyword") or "")
            prompts.append(
                f"{hdr}\n\n[TRUMP]: {pref}\n\n"
                f"Question: Will the speaker mention \"{kw}\" in the remainder of this speech? Answer YES or NO:"
            )
        pad_id = int(tok.pad_token_id or 0)
        with torch.inference_mode():
            for s in range(0, len(prompts), batch_size):
                batch_p = prompts[s : s + batch_size]
                enc = tok(batch_p, padding=True, truncation=True, max_length=1536, return_tensors="pt")
                inp = enc["input_ids"].to(device)
                attn = enc["attention_mask"].to(device)
                out = backbone(input_ids=inp, attention_mask=attn, use_cache=False)
                hid = out[0] if isinstance(out, tuple) else out.last_hidden_state
                last_idx = attn.sum(dim=1) - 1
                last_h = hid[torch.arange(len(batch_p), device=device), last_idx]  # [B, D]
                logits_last = lm_head(last_h).float()
                yn_diff = (logits_last[:, yes_id] - logits_last[:, no_id]).cpu().numpy()
                h_list.append(last_h.float().cpu().numpy())
                yn_list.extend(yn_diff.tolist())
                del inp, attn, out, hid, last_h, logits_last
        return np.concatenate(h_list, axis=0), np.asarray(yn_list, dtype=np.float32)

    logger.info("Extracting frozen hidden states for Arm C1 (train=%d, val=%d, test=%d)...", len(tr_rows), len(va_rows), len(te_rows))
    h_tr, yn_tr = _extract_hidden_and_yesno_logit(tr_rows)
    h_va, yn_va = _extract_hidden_and_yesno_logit(va_rows)
    h_te, yn_te = _extract_hidden_and_yesno_logit(te_rows)

    # Free LLM VRAM cleanly before fast probe training!
    del model, backbone
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    y_tr = np.asarray([int(r["label"]) for r in tr_rows], dtype=np.float32)
    y_va = np.asarray([int(r["label"]) for r in va_rows], dtype=np.float32)
    y_te = np.asarray([int(r["label"]) for r in te_rows], dtype=np.float32)

    # Standardize hidden states + append yesno logit + 9 causal prior features
    h_mean = h_tr.mean(axis=0, keepdims=True)
    h_std = h_tr.std(axis=0, keepdims=True) + 1e-4

    def _build_X(h: np.ndarray, yn: np.ndarray, pr: np.ndarray) -> np.ndarray:
        hn = (h - h_mean) / h_std
        return np.concatenate([hn, yn[:, None] / 4.0, pr], axis=1).astype(np.float32)

    X_tr = _build_X(h_tr, yn_tr, priors["train"])
    X_va = _build_X(h_va, yn_va, priors["val"])
    X_te = _build_X(h_te, yn_te, priors["test"])

    # Train Bottleneck Residual BCE Head (`MixMCP`-style: prior logit + learned hidden residual!)
    in_dim = X_tr.shape[1]
    probe_dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    class ResidualBCEProbe(nn.Module):
        def __init__(self, d_in: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(d_in, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.35),
                nn.Linear(128, 1),
            )
            self.prior_lin = nn.Linear(10, 1)  # yes/no logit + 9 causal priors

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x).squeeze(-1) + self.prior_lin(x[:, -10:]).squeeze(-1)

    best_va_brier = 1e9
    best_state = None
    X_tr_t = torch.tensor(X_tr, device=probe_dev)
    y_tr_t = torch.tensor(y_tr, device=probe_dev)
    X_va_t = torch.tensor(X_va, device=probe_dev)
    X_te_t = torch.tensor(X_te, device=probe_dev)

    # Sweep weight decay cleanly on val Brier
    for wd in (1e-2, 5e-2, 2e-1):
        probe = ResidualBCEProbe(in_dim).to(probe_dev)
        opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=wd)
        for ep in range(35):
            probe.train()
            perm = torch.randperm(len(X_tr_t), device=probe_dev)
            for b in range(0, len(X_tr_t), 64):
                idx = perm[b : b + 64]
                opt.zero_grad(set_to_none=True)
                logits = probe(X_tr_t[idx])
                loss = F.binary_cross_entropy_with_logits(logits, y_tr_t[idx])
                loss.backward()
                opt.step()
            probe.eval()
            with torch.inference_mode():
                p_va = torch.sigmoid(probe(X_va_t)).cpu().numpy()
                brier = float(np.mean((p_va - y_va) ** 2))
                if brier < best_va_brier:
                    best_va_brier = brier
                    best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}

    probe = ResidualBCEProbe(in_dim).to(probe_dev)
    probe.load_state_dict(best_state)
    probe.eval()
    with torch.inference_mode():
        va_logits = probe(X_va_t).cpu().numpy()
        te_logits = probe(X_te_t).cpu().numpy()

    # Post-hoc Platt temperature scaling fitted strictly on val_logits!
    best_t, best_b, best_cal = 1.0, 0.0, 1e9
    for t_scale in np.linspace(0.4, 2.0, 33):
        for bias in np.linspace(-0.4, 0.4, 17):
            p = 1.0 / (1.0 + np.exp(-np.clip(va_logits * t_scale + bias, -20, 20)))
            br = float(np.mean((p - y_va) ** 2))
            if br < best_cal:
                best_cal, best_t, best_b = br, float(t_scale), float(bias)

    p_va_raw = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -20, 20)))
    p_te_raw = 1.0 / (1.0 + np.exp(-np.clip(te_logits, -20, 20)))
    p_va_cal = 1.0 / (1.0 + np.exp(-np.clip(va_logits * best_t + best_b, -20, 20)))
    p_te_cal = 1.0 / (1.0 + np.exp(-np.clip(te_logits * best_t + best_b, -20, 20)))

    # Pure prior-only baseline (ablation: does frozen 9B hidden state beat causal priors alone?)
    prior_va = priors["val"][:, 0]
    prior_te = priors["test"][:, 0]

    torch.save(
        {"state_dict": best_state, "in_dim": in_dim, "platt_t": best_t, "platt_b": best_b},
        out_dir / "arm_c1_bce_probe.pt",
    )

    summary = {
        "model_id": model_id,
        "adapter_path": adapter_path,
        "n_train": len(tr_rows),
        "n_val": len(va_rows),
        "n_test": len(te_rows),
        "platt_params": {"scale": best_t, "bias": best_b},
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "prior_only_test": evaluate_keyword_predictions(prior_te.tolist(), y_te.astype(int).tolist()),
        "arm_c1_val_raw": evaluate_keyword_predictions(p_va_raw.tolist(), y_va.astype(int).tolist()),
        "arm_c1_val_calibrated": evaluate_keyword_predictions(p_va_cal.tolist(), y_va.astype(int).tolist()),
        "arm_c1_test_raw": evaluate_keyword_predictions(p_te_raw.tolist(), y_te.astype(int).tolist()),
        "arm_c1_test_calibrated": evaluate_keyword_predictions(p_te_cal.tolist(), y_te.astype(int).tolist()),
    }
    (out_dir / "arm_c1_bce_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Arm C1 BCE Head COMPLETE | Test Brier=%.4f (ECE=%.4f, PR-AUC=%.4f) vs Prior-only Brier=%.4f",
        summary["arm_c1_test_calibrated"]["brier_score"],
        summary["arm_c1_test_calibrated"]["ece"],
        summary["arm_c1_test_calibrated"]["pr_auc"],
        summary["prior_only_test"]["brier_score"],
    )
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Priority #2 (Arm C1): Calibrated BCE Keyword Head + Causal Priors.")
    p.add_argument("--model-id", type=str, required=True)
    p.add_argument("--adapter-path", type=str, required=True)
    p.add_argument("--kw-train", type=Path, required=True)
    p.add_argument("--kw-val", type=Path, required=True)
    p.add_argument("--kw-test", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--precision", choices=["bf16", "4bit"], default="4bit")
    p.add_argument("--max-train", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_arm_c1_bce_head(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        kw_train_jsonl=args.kw_train,
        kw_val_jsonl=args.kw_val,
        kw_test_jsonl=args.kw_test,
        out_dir=args.out_dir,
        precision=args.precision,
        max_train=args.max_train,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
