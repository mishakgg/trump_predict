"""Link simulated speeches (slf.sim.simulate) to word markets.

    python -m slf.markets.from_sims pick    --matched FILE --processed DIR --out ids.txt [--max-speeches 60]
    python -m slf.markets.from_sims convert --matched FILE --processed DIR --sims DIR --out sims.parquet
    python -m slf.markets.from_sims explain --pairs same_forecast_pairs_both.parquet --sims DIR --out FILE

`pick` lists speeches with markets that the models never trained on (the prospective set), those with most markets first, and
writes a copy of the speeches in which the title is the market's, because transcript titles are written after the event.
`convert` writes the share of simulations that meet each contract: the --extra file for slf.markets.benchmark.
`explain` asks whether the model, which knows the event and nothing about the bets, also says the listed words more often
than the unlisted words with the same forecast. As far as it does, those words simply fit the event.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from slf.markets.listing import cluster_mean
from slf.markets.match import public_titles
from slf.markets.words import Counts, load_events, make_term

FILES = ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl")


def convert(matched: pd.DataFrame, doc_of: List[str], sims: Dict[str, List[str]]) -> pd.DataFrame:
    rows = []
    for e, g in matched.groupby("event"):
        texts = sims.get(doc_of[int(e)])
        if not texts:
            continue
        terms = {t.key: t for t in map(make_term, g["word"].astype(str))}
        c = Counts(texts, [f for t in terms.values() for f in t.forms])
        rows += [{"event": int(e), "key": k, "p_sims": (float((c.of(t.forms) >= t.min_count).sum()) + 0.5) / (len(texts) + 1), "n_sims": len(texts)} for k, t in terms.items()]
    return pd.DataFrame(rows)


def explain(pairs: pd.DataFrame, sims: Dict[str, List[str]]) -> Dict[str, Any]:
    rows = []
    for doc, g in pairs[pairs["doc_id"].isin(sims)].groupby("doc_id"):
        texts = sims[doc]
        terms = {k: make_term(k) for k in {*g["key"], *(j for n in g["near"] for j in n)}}
        c = Counts(texts, [f for t in terms.values() for f in t.forms])
        p = {k: float((c.of(t.forms) >= t.min_count).mean()) for k, t in terms.items()}
        rows += [(doc, y, u, p[k], np.mean([p[j] for j in n])) for k, n, y, u in zip(g["key"], g["near"], g["listed"], g["unlisted"])]
    d = pd.DataFrame(rows, columns=["doc", "listed", "unlisted", "sim_listed", "sim_unlisted"])
    ev = np.unique(d["doc"], return_inverse=True)[1]
    pts = lambda x: [round(100 * v, 1) for v in cluster_mean(np.asarray(x, float), ev)]
    real, sim = d["listed"] - d["unlisted"], d["sim_listed"] - d["sim_unlisted"]
    return {"words": len(d), "speeches": int(d["doc"].nunique()), "said_listed": round(d["listed"].mean(), 3), "said_unlisted": round(d["unlisted"].mean(), 3),
            "simulated_listed": round(d["sim_listed"].mean(), 3), "simulated_unlisted": round(d["sim_unlisted"].mean(), 3), "excess_real": pts(real), "excess_simulated": pts(sim),
            "excess_left_over": pts(real - sim)}


def read_sims(folder: Path) -> Dict[str, List[str]]:
    sims: Dict[str, List[str]] = {}
    for f in sorted(folder.glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as g:
            for line in g:
                r = json.loads(line)
                sims.setdefault(str(r["doc_id"]), []).append(r["text"])
    return sims


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["pick", "convert", "explain"])
    p.add_argument("--matched", type=Path)
    p.add_argument("--processed", type=Path)
    p.add_argument("--pairs", type=Path)
    p.add_argument("--sims", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-speeches", type=int, default=60)
    p.add_argument("--min-words", type=int, default=300)
    p.add_argument("--genres", nargs="+", default=["RALLY", "REMARKS", "SPEECH"], help="simulations are monologues, so no press conferences or interviews")
    a = p.parse_args()
    if a.command == "explain":
        r = explain(pd.read_parquet(a.pairs), read_sims(a.sims))
        a.out.write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
        return
    ev, d = load_events([a.processed / f for f in FILES]), pd.read_parquet(a.matched)
    if a.command == "pick":
        with (a.processed / FILES[-1]).open(encoding="utf-8") as f:
            unseen = {json.loads(line)["doc_id"] for line in f}
        n = d.drop_duplicates(["event", "key"]).groupby("event").size()
        n = n[[ev["doc_id"][e] in unseen and ev["n_words"][e] >= a.min_words and ev["genre"][e] in a.genres for e in n.index]].sort_values(ascending=False)
        pick = sorted(n.index[: a.max_speeches])
        a.out.write_text("\n".join(ev["doc_id"][e] for e in pick) + "\n")
        titles = {ev["doc_id"][e]: t for e, t in public_titles(d).items()}
        with (a.processed / FILES[-1]).open(encoding="utf-8") as f, a.out.with_suffix(".jsonl").open("w", encoding="utf-8", newline="\n") as g:
            for line in f:  # the same speeches, with the title that was public beforehand
                r = json.loads(line)
                if r["doc_id"] in titles:
                    r["title"] = titles[r["doc_id"]]
                    r["context_header"] = re.sub(r"^TITLE:.*$", lambda _: f"TITLE: {r['title']}", r["context_header"], count=1, flags=re.MULTILINE)
                g.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{len(n)} unseen speeches with markets; {len(pick)} picked, {int(n[pick].sum())} words, {ev['day'][pick[0]]} to {ev['day'][pick[-1]]}, "
              f"genres {ev['genre'][pick].value_counts().to_dict()}, median words {int(np.median(ev['n_words'][pick]))}")
        return
    sims = read_sims(a.sims)
    out = convert(d, ev["doc_id"].tolist(), sims)
    out.to_parquet(a.out, index=False)
    print(f"{len(sims)} simulated speeches, {len(out)} contracts")


if __name__ == "__main__":
    main()
