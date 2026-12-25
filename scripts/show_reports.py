"""Print the level_up reports in short lines, for a narrow terminal. Usage: python scripts/show_reports.py words9|words27|quote|mix"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", "/content/drive/MyDrive/speaker-language-forecasting"))
E = ROOT / "outputs/eval/level_up"


def ci(v: dict, scale: float = 1e4) -> str:
    return " ".join(f"{v[k] * scale:.0f}" for k in ("value", "ci_lo", "ci_hi"))


for what in sys.argv[1:]:
    print(f"# {what}")
    if what.startswith("words"):  # gains in 0.0001 bits, shares of the gain in %
        d = json.loads((E / f"word_classes_{what[5:]}b.json").read_text())
        print(d["n_speeches"], d["n_tokens"], *d["bits_per_byte"].values())
        for ref in ("no_posts", "wrong_date"):
            g = d[f"bpb_gain_vs_{ref}"]
            print(f"vs {ref} bpb e-5 {ci(g, 1e5)}")
            for group in ("classes", "first_or_repeat", "class_by_use"):
                for name, r in d[group].items():
                    name = name.replace("person_org_names", "names").replace("other_", "").replace("function_words", "function").replace(" / first", "1").replace(" / repeat", "+")
                    print(f"{name[:12]:<12} {ci(r[f'gain_vs_{ref}'])} {100 * r[f'share_of_gain_vs_{ref}']['value']:.0f}%")
    elif what == "quote":
        d = json.loads((E / "quote_check.json").read_text())
        for n, by in d["auc"].items():
            for other, r in by.items():
                print(n, other, *r["passages"])
                for k in ("saved", "tuned", "style"):
                    print(f"  {k} " + " ".join(f"{x:.3f}" for x in r[k]))
    elif what == "mix":
        d = json.loads((E / "mixing.json").read_text())
        print(d["validation_speeches"], d["test_speeches"], d["test_tokens"], "best", d["best_single_model"])
        for arm, r in d["arms"].items():
            print(arm, " ".join(f"{x:.4f}" for x in r["bits_per_byte"]))
            if "gain_over_best_model" in r:
                print("  gain " + " ".join(f"{x:+.4f}" for x in r["gain_over_best_model"]))
            for k, v in r.get("weights", {}).items():
                print(f"  {k[:6]}", *v)
