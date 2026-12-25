"""Paired comparison of arms scored by `eval_v2_protocol` on the same documents.

For each set (validation, prospective) and each arm against `--ref`, reports the bytes-weighted BPB and
the mean per-document BPB gain over the reference with a 95% document bootstrap CI (positive = better).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping

from slf.rl.reward import speech_cluster_bootstrap_ci

SETS = ("val_with_header", "prospective_with_header", "extra_with_header")


def compare(report: Mapping[str, Any], ref: str) -> Dict[str, Any]:
    arms = report["arms"]
    out: Dict[str, Any] = {"ref": ref, "sets": {}}
    for st in SETS:
        base = {d[0]: d for d in arms[ref].get("per_doc", {}).get(st, [])}
        if not base:
            continue
        rows: Dict[str, Any] = {}
        for name, arm in arms.items():
            docs = {d[0]: d for d in arm.get("per_doc", {}).get(st, [])}
            common = sorted(set(docs) & set(base))
            row: Dict[str, Any] = {
                "n_docs": len(common),
                "bpb": round(sum(docs[k][2] * docs[k][3] for k in common) / max(1, sum(docs[k][3] for k in common)), 6),
            }
            if name != ref and common:
                row["gain_vs_ref"] = speech_cluster_bootstrap_ci(common, [base[k][2] - docs[k][2] for k in common])
            rows[name] = row
        out["sets"][st] = rows
    return out


def choose_train_set(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Pick the training set for the large run from the 4B pilot arms `v2`, `v3_clean`, `v3_full`.

    Prospective speeches decide, validation must not disagree:
      - `v3_clean` is the default: it only removes text that is not the speaker's. It falls back to `v2`
        only if it is clearly worse on prospective (CI entirely below zero).
      - `v3_full` replaces it if it beats `v3_clean` on both sets (mean gain > 0).
    """
    def gain(r: Mapping[str, Any], st: str, arm: str) -> Dict[str, Any]:
        return r["sets"].get(st, {}).get(arm, {}).get("gain_vs_ref") or {}

    vs_v2 = compare(report, "v2")
    choice, why = "v3_clean", "default: v3_clean only drops text that is not the speaker's"
    if gain(vs_v2, "prospective_with_header", "v3_clean").get("ci_hi", 1.0) < 0:
        choice, why = "v2", "v3_clean is clearly worse than v2 on prospective"
    elif "v3_full" in report["arms"]:
        vs_clean = compare(report, "v3_clean")
        p, v = gain(vs_clean, "prospective_with_header", "v3_full"), gain(vs_clean, "val_with_header", "v3_full")
        if p.get("mean", -1) > 0 and v.get("mean", -1) > 0:
            choice, why = "v3_full", "v3_full beats v3_clean on both prospective and validation"
    return {"choice": choice, "why": why, "vs_v2": vs_v2}


def choose_media_set(report: Mapping[str, Any]) -> Dict[str, Any]:
    """Pick between the media pilot arms `v3_clean`, `v4` and `v4_pre2015` (rule fixed before any run).

    Same rule as `v3_full` above: an arm with more data replaces the smaller one only if its mean gain is
    positive on both validation and prospective speeches. The extra interview set is reported, not used
    to decide, because only the media arms have seen that genre in quantity.
    """
    def gain(r: Mapping[str, Any], st: str, arm: str) -> float:
        return float((r["sets"].get(st, {}).get(arm, {}).get("gain_vs_ref") or {}).get("mean", -1.0))

    choice, why = "v3_clean", "default: the media arms did not beat v3_clean on both sets"
    vs_base = compare(report, "v3_clean")
    if "v4" in report["arms"] and gain(vs_base, "val_with_header", "v4") > 0 and gain(vs_base, "prospective_with_header", "v4") > 0:
        choice, why = "v4", "v4 beats v3_clean on both validation and prospective"
        if "v4_pre2015" in report["arms"]:
            vs_v4 = compare(report, "v4")
            if gain(vs_v4, "val_with_header", "v4_pre2015") > 0 and gain(vs_v4, "prospective_with_header", "v4_pre2015") > 0:
                choice, why = "v4_pre2015", "v4_pre2015 beats v4 on both validation and prospective"
    return {"choice": choice, "why": why, "vs_v3_clean": vs_base}


def table(res: Mapping[str, Any]) -> str:
    lines: List[str] = []
    for st, rows in res["sets"].items():
        lines.append(f"{st} (gain vs {res['ref']}, positive = better)")
        for name, r in rows.items():
            g = r.get("gain_vs_ref")
            ci = f"{g['mean']:+.5f} [{g['ci_lo']:+.5f}, {g['ci_hi']:+.5f}]" if g else "reference"
            lines.append(f"  {name:<14} bpb={r['bpb']:.5f} n={r['n_docs']:<4} {ci}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--choose-out", type=Path, default=None, help="Also pick the training set (4B pilot arms)")
    p.add_argument("--rule", choices=["v3", "media"], default="v3", help="Which pilot decision rule --choose-out applies")
    args = p.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.choose_out:
        pick = choose_media_set(report) if args.rule == "media" else choose_train_set(report)
        args.choose_out.write_text(json.dumps({k: pick[k] for k in ("choice", "why")}, indent=2), encoding="utf-8")
        print(f"CHOICE {pick['choice']}: {pick['why']}")
    res = compare(report, args.ref)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(table(res))


if __name__ == "__main__":
    main()
