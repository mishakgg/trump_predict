"""Did he say it? How well the tuned model tells Trump's words from other people's, by passage length.

    python -m slf.eval.quote_check --trump BASE_DIR TUNED_DIR --others biden=BASE_DIR,TUNED_DIR same_events=BASE_DIR,TUNED_DIR --out FILE

The folders come from `slf.eval.token_losses score`, once with the untuned model and once with the tuned one. The score of a
passage is how many bits per token the tuning saved on it. The untuned model takes out how predictable the text is anyway,
so a cliche does not count as Trump and an odd phrase does not count against him.

With `--style-trump` and `--style-others`, `style` is a letter-pattern classifier trained on earlier speeches, and `both` is the
mean of the two scores. How hard a rival `style` is depends on who is in `--style-others`: Biden, or the people at his events.

The same numbers answer a second question: how much of the gain from tuning is about Trump, and how much is about reading
transcripts of presidents in general (`saved_bits_per_byte`: the gain on Trump against the gain on others).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

LENGTHS = (15, 30, 60, 120, 240)


def load_pair(base: Path, tuned: Path, condition: str) -> List[Dict[str, Any]]:
    out = []
    for f in sorted(Path(tuned).glob("*.npz")):
        g = Path(base) / f.name
        if not g.exists():
            continue
        a, b = np.load(g), np.load(f)
        assert np.array_equal(a["token_ids"], b["token_ids"]), f"different tokens for {f.name}"
        out.append({"doc_id": str(b["doc_id"]), "turn": b["turn"], "start": b["start"], "end": b["end"], "bytes": float(b["n_bytes"]), "text": b["text"].tobytes().decode("utf-8"),
                    "base": a[f"nll_{condition}"].astype(np.float64) / np.log(2), "tuned": b[f"nll_{condition}"].astype(np.float64) / np.log(2)})
    return out


def passages(doc: Mapping[str, Any], length: int, per_doc: int, rng: np.random.Generator) -> List[Dict[str, Any]]:
    """Up to `per_doc` separate runs of `length` tokens, each inside one turn."""
    turn, spots = doc["turn"], []
    edges = np.r_[0, np.flatnonzero(turn[1:] != turn[:-1]) + 1, len(turn)]
    for a, b in zip(edges[:-1], edges[1:]):
        spots += list(range(a, b - length + 1, length))
    pick = rng.permutation(spots)[:per_doc]
    return [{"doc": doc["doc_id"], "saved": float((doc["base"][i : i + length] - doc["tuned"][i : i + length]).mean()), "tuned": float(-doc["tuned"][i : i + length].mean()),
             "text": doc["text"][doc["start"][i] : doc["end"][i + length - 1]]} for i in pick]


def auc(pos: np.ndarray, neg: np.ndarray, wp: Optional[np.ndarray] = None, wn: Optional[np.ndarray] = None) -> float:
    """Chance that a Trump passage scores higher than another one; ties count half."""
    wp = np.ones(len(pos)) if wp is None else wp
    wn = np.ones(len(neg)) if wn is None else wn
    order = np.argsort(neg)
    neg, c = neg[order], np.r_[0.0, np.cumsum(wn[order])]
    below, upto = c[np.searchsorted(neg, pos, "left")], c[np.searchsorted(neg, pos, "right")]
    return float((wp * (below + upto) / 2).sum() / (wp.sum() * c[-1]))


def auc_ci(pos: Sequence[Mapping[str, Any]], neg: Sequence[Mapping[str, Any]], key: str, n_boot: int = 1000, seed: int = 0) -> List[float]:
    """AUC and 95% interval from resampling whole speeches on both sides."""
    rng = np.random.default_rng(seed)
    (x, dx), (y, dy) = ((np.array([p[key] for p in s]), np.unique([p["doc"] for p in s], return_inverse=True)[1]) for s in (pos, neg))
    draw = lambda d: rng.multinomial(d.max() + 1, np.full(d.max() + 1, 1 / (d.max() + 1)))[d].astype(float)
    b = [auc(x, y, draw(dx), draw(dy)) for _ in range(n_boot)]
    return [round(v, 3) for v in (auc(x, y), *np.percentile(b, [2.5, 97.5]))]


def style_baseline(train: Sequence[Tuple[str, int]], sets: Mapping[str, Sequence[Dict[str, Any]]]) -> None:
    """Letter-pattern classifier trained on earlier text of both kinds; adds its score to every passage."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    m = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=300_000), LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"))
    m.fit([t for t, _ in train], [y for _, y in train])
    for ps in sets.values():
        for p, s in zip(ps, m.decision_function([p["text"] for p in ps])):
            p["style"] = float(s)


def text_pieces(path: Path, words: int, n: int, seed: int = 0) -> List[str]:
    rng, out = np.random.default_rng(seed), []
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    for i in rng.integers(0, len(rows), n * 3):
        w = rows[i]["trump_text"].split(" ")
        if len(w) > words:
            j = rng.integers(0, len(w) - words)
            out.append(" ".join(w[j : j + words]))
        if len(out) == n:
            break
    return out


def saved(docs: Sequence[Mapping[str, Any]], seed: int = 0) -> List[float]:
    b, t, n = (np.array([d[k] if k == "bytes" else d[k].sum() for d in docs]) for k in ("base", "tuned", "bytes"))
    w = np.random.default_rng(seed).multinomial(len(docs), np.full(len(docs), 1 / len(docs)), size=4000)
    return [round(float(v), 4) for v in ((b - t).sum() / n.sum(), *np.percentile((w @ (b - t)) / (w @ n), [2.5, 97.5]))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--trump", type=Path, nargs=2, required=True, metavar=("BASE_DIR", "TUNED_DIR"))
    p.add_argument("--others", nargs="+", required=True, metavar="NAME=BASE_DIR,TUNED_DIR")
    p.add_argument("--condition", default="no_posts")
    p.add_argument("--per-doc", type=int, default=20)
    p.add_argument("--style-trump", type=Path, help="earlier Trump speeches for the letter-pattern baseline (jsonl)")
    p.add_argument("--style-others", type=Path, help="earlier speeches by other people, not among --others (jsonl)")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    sets = {"trump": load_pair(*a.trump, a.condition)}
    for o in a.others:
        name, dirs = o.split("=", 1)
        sets[name] = load_pair(*(Path(d) for d in dirs.split(",")), a.condition)
    res: Dict[str, Any] = {"saved_bits_per_byte": {k: {"speeches": len(v), "bytes": int(sum(d["bytes"] for d in v)), "saved": saved(v)} for k, v in sets.items()}, "auc": {}}
    print("bits per byte that tuning saved:")
    for k, v in res["saved_bits_per_byte"].items():
        print(f"  {k:<14}{v['saved'][0]:+.4f} [{v['saved'][1]:+.4f}, {v['saved'][2]:+.4f}]  {v['speeches']} speeches")
    keys = ["saved", "tuned"] + (["style", "both"] if a.style_trump and a.style_others else [])
    for n in LENGTHS:
        rng = np.random.default_rng(0)
        ps = {k: [x for d in v for x in passages(d, n, a.per_doc, rng)] for k, v in sets.items()}
        if "style" in keys:
            words = max(8, int(n * 0.8))
            train = [(t, 1) for t in text_pieces(a.style_trump, words, 4000)] + [(t, 0) for t in text_pieces(a.style_others, words, 4000)]
            style_baseline(train, ps)
            for k in ("saved", "style"):  # both scores on one scale, then their mean; no labels are used
                v = np.array([p[k] for q in ps.values() for p in q])
                for q in ps.values():
                    for p in q:
                        p["both"] = p.get("both", 0.0) + (p[k] - v.mean()) / v.std() / 2
        res["auc"][n] = {}
        for k in sets:
            if k != "trump" and len(ps[k]) >= 50:
                res["auc"][n][k] = {"passages": [len(ps["trump"]), len(ps[k])], **{s: auc_ci(ps["trump"], ps[k], s) for s in keys}}
                print(f"{n:>4} tokens, Trump against {k:<12} " + "  ".join(f"{s} {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for s, v in res["auc"][n][k].items() if s != "passages"))
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
