"""Score forecasts of "will he say it" against market prices taken at the same moment.

    python -m slf.markets.benchmark --matched matched_markets_kalshi.parquet --prices prices.parquet \
        --markets markets.parquet --processed DIR --news FILE --posts FILE --out DIR [--extra forecasts.parquet]

Every forecast for month M is fitted on markets that settled before month M:
  price        the market price h hours before the speech
  price_fixed  the price after correcting its known bias (logistic regression on its log-odds)
  history      what past speeches, news and posts say about the word (no market information)
  settled      how earlier contracts on the same word settled (needs no transcript, so it is never weeks behind)
  blend_*      price and the named forecasts together; the question is whether they beat price_fixed
`--extra` adds columns (event, key, p_<name>), for example simulated speeches; each gets its own blend.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd

from slf.markets.listing import FEATURES, candidate_table, cluster_mean, fit_boosted, vocabulary
from slf.markets.match import public_titles
from slf.markets.run_listing import embedder
from slf.markets.words import History, load_events, make_term

logger = logging.getLogger(__name__)
HORIZONS = (1, 3, 24, 72)


def logit(p: Any) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 0.01, 0.99)
    return np.log(p / (1 - p))


def price_at(prices: pd.DataFrame, start: pd.Series, hours: float, max_spread: float = 0.25) -> pd.Series:
    """Last quote at least `hours` before the start: the midpoint when the spread is tight, else the last trade."""
    p = prices.copy()
    spread = p["ask"] - p["bid"]
    mid = (p["ask"] + p["bid"]) / 2
    p["p"] = np.where(spread.notna() & (spread <= max_spread) & (spread >= 0), mid, p["price"])
    p = p[p["p"].notna()].merge(start.rename("start"), left_on="market_uid", right_index=True)
    p = p[(p["ts"] <= p["start"] - hours * 3600) & (p["ts"] >= p["start"] - (hours + 72) * 3600)]
    return p.sort_values("ts").groupby("market_uid")["p"].last()


def walk_forward(d: pd.DataFrame, cols: Sequence[str], min_events: int = 25) -> np.ndarray:
    """Logistic regression on the columns' log-odds, refitted each month on earlier months only."""
    from sklearn.linear_model import LogisticRegression

    x, out = np.column_stack([logit(d[c]) for c in cols]), np.full(len(d), np.nan)
    for m in sorted(d["month"].unique()):
        tr, te = (d["month"] < m).to_numpy(), (d["month"] == m).to_numpy()
        if d.loc[tr, "event"].nunique() >= min_events:
            out[te] = LogisticRegression(C=1.0, max_iter=1000).fit(x[tr], d.loc[tr, "outcome"]).predict_proba(x[te])[:, 1]
    return out


def cross_fit(d: pd.DataFrame, cols: Sequence[str], folds: int = 10, seed: int = 0) -> np.ndarray:
    """Logistic regression on the columns' log-odds, each tenth of the speeches predicted from the others. For forecasts that
    exist for too few speeches to fit on earlier months alone; speeches from later months take part in the fit."""
    from sklearn.linear_model import LogisticRegression

    x, out = np.column_stack([logit(d[c]) for c in cols]), np.full(len(d), np.nan)
    events = np.random.default_rng(seed).permutation(d["event"].unique())
    fold = d["event"].map({e: i % folds for i, e in enumerate(events)}).to_numpy()
    for f in range(min(folds, len(events))):
        out[fold == f] = LogisticRegression(C=1.0, max_iter=1000).fit(x[fold != f], d["outcome"].to_numpy()[fold != f]).predict_proba(x[fold == f])[:, 1]
    return out


def score(d: pd.DataFrame, arms: Sequence[str], ref: str) -> Dict[str, Any]:
    d = d.dropna(subset=list(arms))
    y, ev = d["outcome"].to_numpy(float), d["event"].to_numpy()
    out: Dict[str, Any] = {"markets": len(d), "events": int(d["event"].nunique()), "said": round(float(y.mean()), 3) if len(d) else None}
    if len(d) < 100:
        return out
    loss = {a: (d[a].to_numpy(float) - y) ** 2 for a in arms}
    for a in arms:
        out[a] = {"brier": round(float(loss[a].mean()), 4), "mean_forecast": round(float(d[a].mean()), 3)}
        if a != ref:
            out[a][f"gain_vs_{ref}"] = [round(v, 4) for v in cluster_mean(loss[ref] - loss[a], ev)]
        if a != "price" and "price" in loss:
            out[a]["gain_vs_price"] = [round(v, 4) for v in cluster_mean(loss["price"] - loss[a], ev)]
    return out


def settled_rate(markets: pd.DataFrame, keys: Sequence[str], when: np.ndarray, half_life_days: float = 45.0, weight: float = 3.0) -> np.ndarray:
    """Recency-weighted YES rate of the word's contracts that closed before `when` (UTC seconds), shrunk to the rate of all earlier contracts."""
    m = markets[markets["outcome"].notna()].sort_values("closes_at")
    t = ((m["closes_at"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(float)
    y = m["outcome"].to_numpy(float)
    total = np.concatenate([[0.0], np.cumsum(y)])
    by_key = {k: np.asarray(i) for k, i in m.reset_index(drop=True).groupby("key").indices.items()}
    out = np.empty(len(keys))
    for i, (k, w) in enumerate(zip(keys, when)):
        n = np.searchsorted(t, w, "left")
        prior = (total[n] + 2.0) / (n + 4.0)
        j = by_key.get(k, np.array([], dtype=int))
        j = j[t[j] < w]
        d = 0.5 ** ((w - t[j]) / 86400 / half_life_days)
        out[i] = ((d * y[j]).sum() + weight * prior) / (d.sum() + weight)
    return out


def history_forecast(ev: pd.DataFrame, h: History, d: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Boosted trees on what was known before each speech, refitted each month on earlier speeches (listed words or not)."""
    out = np.full(len(d), np.nan)
    months = ev["day"].str[:7].to_numpy()
    feats = np.vstack([h.features(h.terms[k], np.array([e]))[0] for e, k in d[["event", "term"]].to_numpy(int)])
    usable = np.flatnonzero((ev["day"] >= "2017-01-20") & (ev["n_words"] >= 300))
    table = candidate_table(h, usable, min_prior=5, keep=0.06, seed=seed)
    tm = months[table["event"].to_numpy(int)]
    for m in sorted(d["month"].unique()):
        tr, te = tm < m, (d["month"] == m).to_numpy()
        model = fit_boosted(table.loc[tr, FEATURES].to_numpy(), table.loc[tr, "y"].to_numpy(int))
        out[te] = model.predict_proba(feats[te])[:, 1]
        logger.info("history forecast %s: %d training pairs, %d markets", m, tr.sum(), te.sum())
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.ERROR)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--matched", "--prices", "--processed", "--news", "--posts", "--out"):
        p.add_argument(a, type=Path, required=True)
    p.add_argument("--markets", type=Path, required=True, help="all markets, for the settled contracts")
    p.add_argument("--extra", type=Path)
    a = p.parse_args()
    ev = load_events([a.processed / f for f in ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl")])
    d = pd.read_parquet(a.matched).reset_index(drop=True)
    titles = public_titles(d)
    ev.loc[list(titles), "title"] = list(titles.values())
    vocab = vocabulary(ev)
    known = {t.key for t in vocab}
    extra_terms = {t.key: t for t in (make_term(w) for w in d["word"].astype(str)) if t.key not in known and t.aliases}
    terms = vocab + list(extra_terms.values())
    d["term"] = d["key"].map({t.key: i for i, t in enumerate(terms)})
    d["month"] = ev["day"].str[:7].to_numpy()[d["event"]]
    h = History(ev, pd.read_parquet(a.news), pd.read_parquet(a.posts), terms, embed=embedder())
    d["history"] = history_forecast(ev, h, d)
    names: List[str] = ["history", "settled"]
    every = pd.read_parquet(a.markets, columns=["word", "outcome", "closes_at"])
    every["key"] = [make_term(w).key for w in every["word"].astype(str)]
    if a.extra:
        x = pd.read_parquet(a.extra)
        d = d.merge(x, on=["event", "key"], how="left")
    exact = ev["exact"].to_numpy()[d["event"]]
    seconds = ((ev["ts"] - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    start = pd.Series(seconds[d["event"]], index=d["market_uid"])
    midnight = ((pd.to_datetime(ev["day"]).dt.tz_localize("America/New_York").dt.tz_convert("UTC") - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    prices = pd.read_parquet(a.prices)
    res: Dict[str, Any] = {}
    for hz in ("night", *HORIZONS):
        if hz == "night":  # known for every event, exact start time or not
            when, use = pd.Series(midnight[d["event"]], index=d["market_uid"]), np.ones(len(d), bool)
        else:
            when, use = start - hz * 3600, exact
        q = d.assign(price=d["market_uid"].map(price_at(prices, when[use], 0)))[use].dropna(subset=["price"])
        q["settled"] = settled_rate(every, q["key"].tolist(), when[q["market_uid"]].to_numpy(float) - 6 * 3600)
        q["price_fixed"] = walk_forward(q, ["price"])
        arms = ["price", "price_fixed"]
        for n in names:
            s = q[n].notna().to_numpy()
            q[f"{n}_fixed"], q[f"blend_{n}"] = np.nan, np.nan
            q.loc[s, f"{n}_fixed"] = walk_forward(q[s], [n])
            q.loc[s, f"blend_{n}"] = walk_forward(q[s], ["price", n])
            arms += [f"{n}_fixed", f"blend_{n}"]
        full = q[names].notna().all(axis=1).to_numpy()
        q["blend_all"] = np.nan
        q.loc[full, "blend_all"] = walk_forward(q[full], ["price", *names])
        arms.append("blend_all")
        name = "night" if hz == "night" else f"{hz}h"
        res[name] = score(q, arms, "price_fixed")
        for platform, part in q.groupby("platform"):
            res[name][platform] = score(part, arms, "price_fixed")
        print(f"\n{'midnight before' if hz == 'night' else f'{hz} h before'}: {len(q)} markets, {q['event'].nunique()} events with a price; scored {res[name]['markets']} in {res[name]['events']}, said {res[name]['said']}")
        for arm in arms:
            r = res[name].get(arm)
            if r:
                g = r.get("gain_vs_price_fixed")
                print(f"  {arm:<18} brier {r['brier']:.4f}  mean {r['mean_forecast']:.3f}" + (f"  gain vs price_fixed {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]" if g else ""))
        for n in [c for c in q.columns if c.startswith("p_")]:  # only for some speeches: a table of its own
            z = q[q[n].notna()].copy()
            if z["event"].nunique() < 10:
                continue
            fits = {"price_fixed": ["price"], f"{n}_fixed": [n], "history_fixed": ["history"], f"blend_{n}": ["price", n], "blend_history": ["price", "history"], f"history_and_{n}": ["history", n],
                    f"blend_history_{n}": ["price", "history", n]}
            for arm, cols in fits.items():
                z[arm] = cross_fit(z, cols)
            res[f"{name} {n}"] = r = {**score(z, ["price", *fits], "price_fixed"), "history_gain_from_it": [round(v, 4) for v in cluster_mean(
                ((z["history_fixed"] - z["outcome"]) ** 2 - (z[f"history_and_{n}"] - z["outcome"]) ** 2).to_numpy(float), z["event"].to_numpy())]}
            print(f"  with {n}: {json.dumps(r)}")
        q.drop(columns=["event_title"]).to_parquet(a.out / f"benchmark_rows_{name}.parquet", index=False)
    (a.out / "market_benchmark.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
