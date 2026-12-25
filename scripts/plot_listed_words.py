"""Figure: who says the words people bet on. Usage: python scripts/plot_listed_words.py  (reads results/level_up/controls.json)"""
import json
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
HIS, OTHERS, GREY = "#C2410C", "#1D4E89", "#6B6B6B"


def draw(controls: dict) -> plt.Figure:
    room = controls["others_in_the_room"]["said"]
    seen = controls["listed_before"]["all"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.55})
    rows = [("Trump", "trump", HIS, "o"), ("Guests and\nofficials", "guests", OTHERS, "s"), ("Mostly\nreporters", "reporters", OTHERS, "D")]
    for i, (_, key, colour, marker) in enumerate(rows):
        m, lo, hi = room[key]["excess"]
        a.plot([lo, hi], [i, i], color=colour, lw=2, solid_capstyle="butt")
        a.plot(m, i, marker, color=colour, ms=7)
    a.axvline(0, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=0)
    a.set_yticks(range(3), [r[0] for r in rows])
    a.set(ylim=(2.6, -0.6), xlim=(-0.25, 3.6), xticks=[0, 1, 2, 3], xlabel="Extra chance of a listed word\nin 300 words (points)")
    a.set_title("Guests, whose words settle no bet,\nsay listed words more, too")
    for i, k in enumerate(seen):
        m, lo, hi = seen[k]["excess"]
        b.plot([i, i], [lo, hi], color=HIS, lw=2, solid_capstyle="butt")
        b.plot(i, m, "o", color=HIS, ms=7)
    b.axhline(0, color=GREY, lw=0.8, ls=(0, (4, 3)), zorder=0)
    b.set_xticks(range(len(seen)), [k.capitalize().replace("-", "\u2013") for k in seen])
    b.set(xlim=(-0.5, 3.5), ylim=(-1.5, 30), yticks=[0, 10, 20, 30], xlabel="Earlier speeches with a bet on the word", ylabel="Extra chance that Trump\nsays it (points)")
    b.set_title("Words new to the lists rise most,\nnot words he could have learned")
    for ax, letter, dx in ((a, "a", -0.36), (b, "b", -0.30)):
        ax.text(dx, 1.10, letter, transform=ax.transAxes, fontweight="bold", fontsize=plt.rcParams["axes.titlesize"] if isinstance(plt.rcParams["axes.titlesize"], float) else 11, va="bottom")
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.0, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
    out = HERE / "results/figures/04_who_says_listed_words.png"
    draw(json.loads((HERE / "results/level_up/controls.json").read_text())).savefig(out)
    print(out)
