"""Generate publication-quality §8 deliverable figures for SLF Base -> SFT -> RL v1 & RL v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(p: Path) -> Dict:
    return json.loads(p.read_text(encoding="utf-8"))


def main() -> None:
    root = Path(r"F:\trump_predict\results")
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # ------------------------------------------------------------------
    # Figure 1: Base -> SFT Scaling & Prospective Generalization
    # ------------------------------------------------------------------
    step1 = _load(root / "base_and_sft/v2_step1_eval_protocol.json")["arms"]
    step3b = _load(root / "base_and_sft/v2_step3b_pilots_eval.json")["arms"]
    bench9 = _load(root / "base_and_sft/v2_9b_benchmark_speech_eval.json")["arms"]

    labels = ["4B-Base\n(Zero-shot)", "9B-Base\n(Zero-shot)", "4B-Base Pilot\n(20% v2 4bit)", "v1 4B SFT\n(100% v1)", "9B-Base SFT\n(100% v2)"]
    val_bpb = [
        step1["4b_base"]["val_with_header"]["OVERALL"]["bits_per_byte"],
        step1["9b_base"]["val_with_header"]["OVERALL"]["bits_per_byte"],
        step3b["pilot_4bit_fixed"]["val_with_header"]["OVERALL"]["bits_per_byte"],
        bench9["v1_4b_sft"]["val_with_header"]["OVERALL"]["bits_per_byte"],
        bench9["v2_9b_base_sft"]["val_with_header"]["OVERALL"]["bits_per_byte"],
    ]
    prosp_bpb = [
        np.nan,
        bench9["9b_base"]["prospective_with_header"]["OVERALL"]["bits_per_byte"],
        np.nan,
        bench9["v1_4b_sft"]["prospective_with_header"]["OVERALL"]["bits_per_byte"],
        bench9["v2_9b_base_sft"]["prospective_with_header"]["OVERALL"]["bits_per_byte"],
    ]

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, val_bpb, w, label="Val (Nov 2025–Feb 2026, 40 docs)", color="#2b6cb0")
    prosp_idx = [i for i, v in enumerate(prosp_bpb) if not np.isnan(v)]
    prosp_vals = [prosp_bpb[i] for i in prosp_idx]
    b2 = ax.bar(np.asarray(prosp_idx) + w / 2, prosp_vals, w, label="Locked Prospective (Mar–Oct 2026, 40 docs)", color="#dd6b20")
    for bar, v in zip(b1, val_bpb):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    for bar, v in zip(b2, prosp_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.68, 0.855)
    ax.set_ylabel("Bits per Byte (BPB, lower is better)")
    ax.set_title("Speech Forecasting Progression: Base → SFT Across 4B and 9B (8K Sliding Window)")
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_base_vs_sft_progression.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Arm A v1 Cross-Model RL Transfer (Val + Locked 2026 Prospective)
    # ------------------------------------------------------------------
    val_9b = _load(root / "rl_v1/rl_confirm_val_9b_base.json")
    prosp_9b = _load(root / "rl_v1/rl_confirm_prospective_9b_base.json")
    prosp_v1 = _load(root / "rl_v1/rl_confirm_prospective_v1_4b.json")
    prosp_4p = _load(root / "rl_v1/rl_confirm_prospective_4b_pilot.json")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

    # Left: Locked 2026 Prospective Gain over most_recent_k8 across all 3 models
    ax = axes[0]
    models = ["4B-Base Pilot", "v1 4B SFT", "9B-Base SFT"]
    objs = [prosp_4p, prosp_v1, prosp_9b]
    methods = [
        ("Embedding Top-k8", lambda d: d["by_k"]["8"]["embedding_topk"]["gain_over_recent"], "#718096"),
        ("A1_k4 (GRPO)", lambda d: d["policies"]["A1_k4"]["gain_over_recent"], "#3182ce"),
        ("A2_k8 (GRPO)", lambda d: d["policies"]["A2_k8"]["gain_over_recent"], "#2f855a"),
        ("A3_warmstart_k8", lambda d: d["policies"]["A3_warmstart_k8"]["gain_over_recent"], "#d69e2e"),
    ]
    xm = np.arange(len(models))
    bw = 0.19
    for idx_m, (mname, fn, col) in enumerate(methods):
        means = [fn(o)["mean"] * 1000.0 for o in objs]
        lo = [(fn(o)["mean"] - fn(o)["ci_lo"]) * 1000.0 for o in objs]
        hi = [(fn(o)["ci_hi"] - fn(o)["mean"]) * 1000.0 for o in objs]
        ax.bar(xm + (idx_m - 1.5) * bw, means, bw, yerr=[lo, hi], capsize=3, label=mname, color=col, alpha=0.92)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(xm)
    ax.set_xticklabels(models)
    ax.set_ylabel("Gain vs. Most Recent (milli-BPB, higher = better)")
    ax.set_title("Locked Prospective (Mar–Oct 2026) RL Gain w/ 95% Speech CI")
    ax.legend(fontsize=8, loc="upper right")

    # Right: 9B-Base SFT Val per-year-bucket breakdown (A3_warmstart_k8 vs Embed vs Oracle)
    ax = axes[1]
    buckets = ["2016-2019", "2020-2022", "2023-2025", "2025-2026_val"]
    xb = np.arange(len(buckets))
    b_methods = [
        ("Embed Top-k8", val_9b["by_k"]["8"]["embedding_topk"]["gain_over_recent_by_year_bucket"], "#718096"),
        ("A3_warmstart_k8 (v1)", val_9b["policies"]["A3_warmstart_k8"]["gain_over_recent_by_year_bucket"], "#2f855a"),
        ("v2 Hybrid 4Rec+4Emb", _load(root / "rl_v2/rl_v2_baselines_9b_base.json")["by_k"]["8"]["hybrid_recent4_embed"]["gain_over_recent_by_year_bucket"], "#805ad5"),
        ("v2 True 9B Oracle", _load(root / "rl_v2/rl_v2_baselines_9b_base.json")["by_k"]["8"]["singleton_oracle"]["gain_over_recent_by_year_bucket"], "#dd6b20"),
    ]
    for idx_m, (mname, bmap, col) in enumerate(b_methods):
        means = [bmap[b]["mean"] * 1000.0 for b in buckets]
        ax.bar(xb + (idx_m - 1.5) * bw, means, bw, label=mname, color=col, alpha=0.92)
    ax.axhline(0.0, color="black", lw=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels(["2016–19", "2020–22", "2023–25", "2025–26 Val"])
    ax.set_ylabel("Gain vs. Most Recent k=8 (milli-BPB)")
    ax.set_title("9B-Base Val Per-Era Breakdown (4-Recent Fixes 2023–25)")
    ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(fig_dir / "02_rl_cross_model_and_era_breakdown.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: RQ3 Source Mix & Item Age Analysis (Arm A v1 & v2 True 9B Oracle)
    # ------------------------------------------------------------------
    v2_base = _load(root / "rl_v2/rl_v2_baselines_9b_base.json")
    methods_rq3 = [
        ("Most Recent\n(k=8)", val_9b["by_k"]["8"]["most_recent"]["source_mix"]),
        ("Embed Top-k8\n(v1)", val_9b["by_k"]["8"]["embedding_topk"]["source_mix"]),
        ("A2_k8 GRPO\n(v1)", val_9b["policies"]["A2_k8"]["source_mix"]),
        ("A3 WarmStart\n(v1)", val_9b["policies"]["A3_warmstart_k8"]["source_mix"]),
        ("v2 Hybrid\n4Rec+4Emb", v2_base["by_k"]["8"]["hybrid_recent4_embed"]["source_mix"]),
        ("v2 True 9B\nOracle (5-src)", v2_base["by_k"]["8"]["singleton_oracle"]["source_mix"]),
    ]
    sources = ["truth_social", "twitter", "prior_speech_excerpt", "news_headline", "dcpd_official"]
    src_labels = ["Truth Social", "Twitter", "Prior Speech Excerpt", "Daily News (v2)", "GovInfo Official WH (v2)"]
    src_colors = ["#3182ce", "#63b3ed", "#dd6b20", "#38a169", "#805ad5"]

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    xs = np.arange(len(methods_rq3))
    bottom = np.zeros(len(methods_rq3))
    for src, slbl, col in zip(sources, src_labels, src_colors):
        pcts = []
        for _, smap in methods_rq3:
            tot = max(1, sum(smap.values()))
            pcts.append(100.0 * smap.get(src, 0) / tot)
        ax.bar(xs, pcts, 0.58, bottom=bottom, label=slbl, color=col)
        bottom += np.asarray(pcts)
    ax.set_xticks(xs)
    ax.set_xticklabels([m[0] for m in methods_rq3], fontsize=9)
    ax.set_ylabel("Share of Selected Context Items (%)")
    ax.set_ylim(0, 108)
    ax.set_title("RQ3 Context Source Composition: Recency vs. Retrieval vs. Learned RL vs. 5-Source Oracle")
    ax.legend(ncol=3, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    fig.tight_layout()
    fig.savefig(fig_dir / "03_rq3_source_mix_analysis.png", bbox_inches="tight")
    plt.close(fig)

    print("Generated 3 figures cleanly in", fig_dir)


if __name__ == "__main__":
    main()
