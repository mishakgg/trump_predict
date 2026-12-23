"""Priority #1: EM / Context-Aligned SFT Refinement + LoRA Checkpoint Soup (SWA).

Closes the SFT <-> RL format mismatch:
  - Builds strictly-prior-day (`item_date < speech_date`) multi-source headers containing
    `<TRUTH_SOCIAL>`, `<TWITTER>`, `<PRIOR_SPEECH_EXCERPT>`, `<DCPD_OFFICIAL>`, and `<NEWS_HEADLINE>`
    selected by our frozen winning Arm A v2 RL policy (at speech start `t=0`, using ONLY pre-speech
    event metadata so ZERO speech text leaks into any header!).
  - Supports low-LR continuation SFT via `slf.training.sft_lora --init-adapter` so `9B-Base` SFT
    learns natively to attend to official White House orders, daily news, and prior speech chunks.
  - Also implements `build_lora_checkpoint_soup()` to average LoRA adapter weights across
    checkpoints (e.g., `step300`, `step400`, `best_adapter`, `em_refined`) for zero-cost variance
    reduction and lower BPB!
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from slf.rl.candidates import _read_jsonl
from slf.rl.candidates_v2 import CandidatePoolBuilderV2
from slf.rl.policy import CrossEncoderContextPolicy
from slf.rl.policy_v2 import FeatureFusedCrossEncoderPolicy

logger = logging.getLogger(__name__)


def format_em_multisource_header(
    speech: Mapping[str, Any],
    selected_items: Sequence[Mapping[str, Any]],
) -> str:
    """Format strictly-prior-day multi-source header in ascending timestamp order."""
    ordered = sorted(
        selected_items,
        key=lambda it: (str(it.get("timestamp") or ""), str(it.get("item_id") or "")),
    )
    lines = [
        "[EVENT_META]",
        f"DATE: {str(speech.get('speech_date') or '')[:10]}",
        f"TIMESTAMP_UTC: {speech.get('speech_timestamp_utc') or (str(speech.get('speech_date') or '')[:10] + 'T00:00:00Z')}",
        f"GENRE: {speech.get('genre') or 'SPEECH'}",
        f"LOCATION: {speech.get('location') or 'Unknown'}",
        f"TITLE: {speech.get('title') or ''}",
        "[/EVENT_META]",
        "[RECENT_POSTS]",
    ]
    if not ordered:
        lines.append("<NO_RECENT_POSTS>")
    else:
        for it in ordered:
            src = str(it.get("source") or "SOCIAL").upper()
            ts = str(it.get("timestamp") or "")
            txt = str(it.get("text") or "").strip()
            lines.append(f"<{src}> [{ts}] {txt}")
    lines.append("[/RECENT_POSTS]")
    return "\n".join(lines)


def build_em_multisource_sft_corpus(
    *,
    v2_corpus_dir: Path,
    processed_dir: Path,
    policy_ckpt_dir: Path,
    out_dir: Path,
    k: int = 8,
    max_train_spoken: int = 1200,
) -> Dict[str, Any]:
    """Rewrite SFT headers for train/val/prospective using frozen Arm A v2 selector (strictly t=0 pre-speech)."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((policy_ckpt_dir / "policy_meta.json").read_text(encoding="utf-8"))
    policy = (
        FeatureFusedCrossEncoderPolicy.load(policy_ckpt_dir)
        if meta.get("policy_version") == "v2_feature_fused"
        else CrossEncoderContextPolicy.load(policy_ckpt_dir)
    )
    policy.eval()

    train_all = _read_jsonl(v2_corpus_dir / "sft_train_v2.jsonl")
    val_all = _read_jsonl(v2_corpus_dir / "sft_val_v2.jsonl")
    prosp_all = _read_jsonl(v2_corpus_dir / "eval_prospective_v2.jsonl")

    all_spoken = [r for r in train_all + val_all + prosp_all if not str(r.get("genre", "")).upper().endswith("_DAILY")]
    social_p = v2_corpus_dir / "social_enriched.parquet"
    social_df = pd.read_parquet(social_p if social_p.exists() else processed_dir / "social_clean.parquet")
    dcpd_df = pd.read_parquet(v2_corpus_dir / "dcpd_official_written.parquet")
    news_df = pd.read_parquet(v2_corpus_dir / "daily_news_headlines.parquet")

    builder = CandidatePoolBuilderV2(
        social_df=social_df,
        speech_records=all_spoken,
        dcpd_written_df=dcpd_df,
        news_df=news_df,
    )

    def _rewrite_split(docs: Sequence[Dict[str, Any]], out_jsonl: Path, limit_spoken: Optional[int] = None) -> Dict[str, Any]:
        # Take most recent spoken docs when limiting for fast EM continuation (~1200 recent spoken docs = ~3h on L4)
        spoken_docs = [d for d in docs if not str(d.get("genre", "")).upper().endswith("_DAILY")]
        if limit_spoken is not None and len(spoken_docs) > limit_spoken:
            spoken_docs = sorted(spoken_docs, key=lambda r: str(r.get("speech_date") or ""))[-limit_spoken:]

        src_mix: Dict[str, int] = {}
        n_written = 0
        with out_jsonl.open("w", encoding="utf-8", newline="\n") as f:
            for d in spoken_docs:
                pool = builder.build_pool_for_speech(d)
                # Strictly pre-speech t=0 query (empty prefix -> ZERO target leakage!)
                t0_state = {
                    "state_id": f"t0_{d['doc_id']}",
                    "doc_id": str(d["doc_id"]),
                    "speech_date": str(d["speech_date"])[:10],
                    "genre": str(d.get("genre") or "SPEECH"),
                    "location": str(d.get("location") or ""),
                    "title": str(d.get("title") or ""),
                    "prefix_text": "",
                }
                chosen_idxs = policy.select_topk(t0_state, pool, k=k) if pool else []
                chosen_items = [pool[i] for i in chosen_idxs]
                for it in chosen_items:
                    # Hard leakage assertion
                    assert str(it["timestamp"])[:10] < str(d["speech_date"])[:10]
                    src_mix[it["source"]] = src_mix.get(it["source"], 0) + 1
                rec = dict(d)
                rec["context_header"] = format_em_multisource_header(d, chosen_items)
                rec["em_selected_sources"] = [it["source"] for it in chosen_items]
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_written += 1
        return {"docs": n_written, "source_mix": src_mix, "path": str(out_jsonl)}

    stats = {
        "policy_ckpt": str(policy_ckpt_dir),
        "k": k,
        "train": _rewrite_split(train_all, out_dir / "sft_train_em_v2.jsonl", limit_spoken=max_train_spoken),
        "val": _rewrite_split(val_all, out_dir / "sft_val_em_v2.jsonl"),
        "prospective": _rewrite_split(prosp_all, out_dir / "eval_prospective_em_v2.jsonl"),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "em_corpus_report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    logger.info("Built EM context-aligned SFT corpus -> %s | stats=%s", out_dir, stats)
    return stats


def build_lora_checkpoint_soup(
    adapter_dirs: Sequence[Path],
    weights: Sequence[float],
    out_dir: Path,
) -> Path:
    """Weighted average (Model Soup / SWA) of compatible LoRA adapter_model.safetensors checkpoints."""
    import torch
    from safetensors.torch import load_file, save_file

    assert len(adapter_dirs) == len(weights) and len(adapter_dirs) >= 2
    w_sum = sum(float(w) for w in weights)
    norm_w = [float(w) / w_sum for w in weights]

    merged: Dict[str, torch.Tensor] = {}
    for idx, (adir, w) in enumerate(zip(adapter_dirs, norm_w)):
        st_path = adir / "adapter_model.safetensors"
        sd = load_file(str(st_path), device="cpu")
        if idx == 0:
            merged = {k: v.float() * w for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if k in merged and merged[k].shape == v.shape:
                    merged[k] = merged[k] + v.float() * w
        del sd

    out_dir.mkdir(parents=True, exist_ok=True)
    # Copy config/tokenizer metadata from first adapter
    for fname in ("adapter_config.json", "tokenizer_config.json", "chat_template.jinja", "README.md"):
        src_f = adapter_dirs[0] / fname
        if src_f.exists():
            shutil.copy2(src_f, out_dir / fname)

    out_sd = {k: v.to(torch.bfloat16) for k, v in merged.items()}
    save_file(out_sd, str(out_dir / "adapter_model.safetensors"))
    (out_dir / "soup_manifest.json").write_text(
        json.dumps({"adapters": [str(a) for a in adapter_dirs], "weights": norm_w}, indent=2),
        encoding="utf-8",
    )
    logger.info("Saved LoRA Checkpoint Soup -> %s (weights=%s)", out_dir, norm_w)
    return out_dir


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description="Priority #1: EM Context-Aligned SFT Corpus & LoRA Soup.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-corpus", help="Build EM multi-source SFT corpus using frozen RL policy.")
    pb.add_argument("--v2-corpus-dir", type=Path, required=True)
    pb.add_argument("--processed-dir", type=Path, required=True)
    pb.add_argument("--policy-ckpt", type=Path, required=True)
    pb.add_argument("--out-dir", type=Path, required=True)
    pb.add_argument("--k", type=int, default=8)
    pb.add_argument("--max-train-spoken", type=int, default=1200)

    ps = sub.add_parser("soup", help="Merge multiple LoRA adapters via weighted Model Soup (SWA).")
    ps.add_argument("--adapters", nargs="+", type=Path, required=True)
    ps.add_argument("--weights", nargs="+", type=float, required=True)
    ps.add_argument("--out-dir", type=Path, required=True)

    args = p.parse_args()
    if args.cmd == "build-corpus":
        res = build_em_multisource_sft_corpus(
            v2_corpus_dir=args.v2_corpus_dir,
            processed_dir=args.processed_dir,
            policy_ckpt_dir=args.policy_ckpt,
            out_dir=args.out_dir,
            k=args.k,
            max_train_spoken=args.max_train_spoken,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "soup":
        build_lora_checkpoint_soup(args.adapters, args.weights, args.out_dir)


if __name__ == "__main__":
    main()
