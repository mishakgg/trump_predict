"""Link simulated speeches (slf.sim.simulate) to word markets.

    python -m slf.markets.from_sims pick    --matched FILE --processed DIR --out ids.txt [--max-speeches 60]
    python -m slf.markets.from_sims convert --matched FILE --processed DIR --sims DIR --out sims.parquet

`pick` lists speeches with markets that the models never trained on (the prospective set), those with most markets first.
`convert` writes the share of simulations that meet each contract: the --extra file for slf.markets.benchmark.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["pick", "convert"])
    p.add_argument("--matched", type=Path, required=True)
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--sims", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-speeches", type=int, default=60)
    p.add_argument("--min-words", type=int, default=300)
    p.add_argument("--genres", nargs="+", default=["RALLY", "REMARKS", "SPEECH"], help="simulations are monologues, so no press conferences or interviews")
    a = p.parse_args()
    ev, d = load_events([a.processed / f for f in FILES]), pd.read_parquet(a.matched)
    if a.command == "pick":
        with (a.processed / FILES[-1]).open(encoding="utf-8") as f:
            unseen = {json.loads(line)["doc_id"] for line in f}
        n = d.drop_duplicates(["event", "key"]).groupby("event").size()
        n = n[[ev["doc_id"][e] in unseen and ev["n_words"][e] >= a.min_words and ev["genre"][e] in a.genres for e in n.index]].sort_values(ascending=False)
        pick = sorted(n.index[: a.max_speeches])
        a.out.write_text("\n".join(ev["doc_id"][e] for e in pick) + "\n")
        print(f"{len(n)} unseen speeches with markets; {len(pick)} picked, {int(n[pick].sum())} words, {ev['day'][pick[0]]} to {ev['day'][pick[-1]]}, "
              f"genres {ev['genre'][pick].value_counts().to_dict()}, median words {int(np.median(ev['n_words'][pick]))}")
        return
    sims: Dict[str, List[str]] = {}
    for f in sorted(a.sims.glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as g:
            for line in g:
                r = json.loads(line)
                sims.setdefault(str(r["doc_id"]), []).append(r["text"])
    out = convert(d, ev["doc_id"].tolist(), sims)
    out.to_parquet(a.out, index=False)
    print(f"{len(sims)} simulated speeches, {len(out)} contracts")


if __name__ == "__main__":
    main()
