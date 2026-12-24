"""Score term forecasts from simulated speeches against causal mention rates. CPU only.

Every term is scored for every speech, at its natural rate. Forecasts, all made before the speech:
  rates           logistic regression on mention rates in earlier speeches (`MentionRates`); it is fitted once,
                  on speeches from before the first simulated one
  sims            share of simulated speeches that contain the term, shrunk towards 1/2
  rates_refit     `rates` recalibrated walk-forward: for each day, fitted on simulated speeches of earlier days
  combined        rates and sims together, fitted on exactly the same earlier speeches
`combined` has to beat `rates_refit`, not only `rates`: part of any gain could come from the recalibration.
Without --sims only the rates are scored.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from slf.eval.metrics import evaluate_keyword_predictions
from slf.eval.token_losses import load_speeches
from slf.rl.keyword_pilot import RATE_NAMES, MentionRates, _logit, count_mentions, fit_combiner
from slf.rl.reward import speech_cluster_bootstrap_ci
from slf.sim.simulate import n_words, pick_speeches

logger = logging.getLogger(__name__)

BANDS = (0.0, 0.05, 0.2, 0.5, 0.8, 1.0)


# ---------------------------------------------------------------- terms, labels, simulations


def load_terms(path: Path) -> List[Dict[str, Any]]:
    """`[{term, aliases, min_count}]`, or a keyword bank `{"keywords": [{keyword, aliases}]}`."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("terms") or raw["keywords"]
    # `\b` cannot match next to punctuation at the edge of a term: `U.S.` is searched as `u.s`
    clean = lambda s: re.sub(r"^\W+|\W+$", "", str(s).lower().replace("\u2019", "'"))
    out = []
    for t in raw:
        term = str(t.get("term") or t["keyword"])
        words = sorted({clean(w) for w in (term, *(t.get("aliases") or []))} - {""})
        k = int(t.get("min_count") or 1)
        out.append({"name": f"{term} x{k}" if k > 1 else term, "keyword": words[0], "aliases": words, "min_count": k})
    return out


def mention_matrix(texts: Sequence[str], terms: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """[text, term] -> 1 if the term is said at least `min_count` times."""
    low = [t.lower().replace("\u2019", "'") for t in texts]
    return np.stack([count_mentions(low, t["aliases"]) >= t["min_count"] for t in terms], axis=1)


def load_sims(folders: Sequence[Path]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for path in sorted(p for d in folders for p in Path(d).glob("*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        out[str(rows[0]["doc_id"])] = rows
    return out


def shrink(hits: np.ndarray, m: int, prior: float) -> np.ndarray:
    """`prior` pseudo-simulations, half of them with the term. With 1.0, 0 of 64 hits gives 0.8%, not 0%."""
    return (hits + 0.5 * prior) / (m + prior)


# ---------------------------------------------------------------- forecasts


def rate_rows(rates: MentionRates, speeches: Sequence[Mapping[str, Any]], terms: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """[speech, term, rate] from strictly earlier days."""
    return np.asarray([[[r[n] for n in RATE_NAMES] for t in terms
                        for r in [rates({**t, "speech_date": s["speech_date"], "genre": s.get("genre", "")})]] for s in speeches])


def fit_rates(rates: MentionRates, past: Sequence[Mapping[str, Any]], terms: Sequence[Mapping[str, Any]], n: int = 200) -> Any:
    """Rates model from the last `n` of the `past` speeches. Returns forecasts for a [speech, term, rate] array."""
    fit_on = sorted(past, key=lambda r: (str(r["speech_date"]), str(r["doc_id"])))[-n:]
    x = _logit(rate_rows(rates, fit_on, terms)).reshape(-1, len(RATE_NAMES))
    model = fit_combiner(x, mention_matrix([str(r["trump_text"]) for r in fit_on], terms).reshape(-1).astype(int))
    return lambda z: model(_logit(z).reshape(-1, len(RATE_NAMES))).reshape(z.shape[:2])


def walk_forward(features: np.ndarray, y: np.ndarray, days: Sequence[str], min_speeches: int) -> np.ndarray:
    """Logistic regression on [speech, term, feature], refitted for each day on speeches of strictly earlier days.

    NaN where fewer than `min_speeches` earlier speeches exist.
    """
    day = np.asarray(days)
    out = np.full(y.shape, np.nan)
    for d in np.unique(day):
        past, now = day < d, day == d
        if past.sum() >= min_speeches and len(np.unique(y[past])) == 2:
            model = fit_combiner(features[past].reshape(-1, features.shape[-1]), y[past].reshape(-1))
            out[now] = model(features[now].reshape(-1, features.shape[-1])).reshape(now.sum(), -1)
    return out


# ---------------------------------------------------------------- report


def summary(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    m = evaluate_keyword_predictions(p.ravel().tolist(), y.ravel().astype(int).tolist(), include_bins=False)
    return {"brier": round(m["brier_score"], 5), "log_loss": round(m["log_loss"], 5), "ece": round(m["ece"], 4),
            "bias": round(float(np.mean(p - y)), 4)}


def gain(p: np.ndarray, ref: np.ndarray, y: np.ndarray, docs: Sequence[str]) -> Dict[str, float]:
    """Paired Brier gain of `p` over `ref`, positive is better, 95% CI from resampling speeches."""
    d = (ref - y) ** 2 - (p - y) ** 2
    return speech_cluster_bootstrap_ci(np.repeat(docs, y.shape[1]).tolist(), d.ravel().tolist())


def band_table(level: np.ndarray, preds: Mapping[str, np.ndarray], y: np.ndarray) -> List[Dict[str, Any]]:
    """Bias and Brier by how often the term was said in earlier speeches of this genre."""
    out = []
    for lo, hi in zip(BANDS, BANDS[1:]):
        k = (level >= lo) & ((level < hi) | (hi == BANDS[-1]))
        if k.any():
            out.append({"band": f"{lo:.0%}-{hi:.0%}", "n": int(k.sum()), "said": round(float(y[k].mean()), 4),
                        **{name: {"mean_forecast": round(float(p[k].mean()), 4), "bias": round(float((p[k] - y[k]).mean()), 4),
                                  "brier": round(float(((p[k] - y[k]) ** 2).mean()), 5)} for name, p in preds.items()}})
    return out


def text_drift(texts: Sequence[str], block: int = 1000, n_blocks: int = 8) -> List[Dict[str, float]]:
    """By position: distinct words per block, and share of 4-word sequences already used earlier in the same text."""
    rows: List[List[Tuple[float, float]]] = [[] for _ in range(n_blocks)]
    for text in texts:
        w = re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower().replace("\u2019", "'"))
        seen: set = set()
        for b in range(min(n_blocks, len(w) // block)):  # full blocks only
            part = w[b * block : (b + 1) * block]
            repeated = 0
            for g in zip(part, part[1:], part[2:], part[3:]):
                repeated += g in seen
                seen.add(g)
            rows[b].append((len(set(part)) / block, repeated / (block - 3)))
    return [{"words_from": b * block, "n_texts": len(r), "distinct_words": round(float(np.mean([x[0] for x in r])), 4),
             "repeated_4grams": round(float(np.mean([x[1] for x in r])), 4)} for b, r in enumerate(rows) if r]


def sanity_check(speeches: Sequence[Mapping[str, Any]], sims: Mapping[str, Sequence[Mapping[str, Any]]], per_speech: int = 16) -> Dict[str, Any]:
    real = [str(s["trump_text"]) for s in speeches]
    made = [x for s in speeches for x in sims[str(s["doc_id"])]]
    size = lambda texts: {f"p{q}": int(np.percentile([len(t.split()) for t in texts], q)) for q in (10, 50, 90)}
    return {"words_real": size(real), "words_simulated": size([x["text"] for x in made]),
            "simulations_cut_short": int(sum(x["n_tokens"] < x["target_len"] for x in made)),
            "speaker_tags_removed": int(sum(x.get("cuts", 0) for x in made)), "real": text_drift(real),
            "simulated": text_drift([x["text"] for s in speeches for x in sims[str(s["doc_id"])][:per_speech]])}


def evaluate(speeches: Sequence[Mapping[str, Any]], terms: Sequence[Mapping[str, Any]], history: Sequence[Mapping[str, Any]],
             sims: Optional[Mapping[str, Sequence[Mapping[str, Any]]]] = None, *, fit_only: Sequence[Mapping[str, Any]] = (),
             prior: float = 1.0, min_words: int = 800, min_fit: int = 8, sizes: Sequence[int] = (16, 32, 64),
             draws: int = 10, seed: int = 0) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Report and one row per (speech, term). `fit_only` speeches have simulations, but only train the combiners."""
    scored = {str(s["doc_id"]) for s in speeches}
    every = sorted([*speeches, *(s for s in fit_only if str(s["doc_id"]) not in scored)], key=lambda r: (str(r["speech_date"]), str(r["doc_id"])))
    test = np.asarray([str(s["doc_id"]) in scored for s in every])
    docs, days = np.asarray([str(s["doc_id"]) for s in every]), [str(s["speech_date"])[:10] for s in every]
    y = mention_matrix([str(s["trump_text"]) for s in every], terms).astype(float)

    pool = {str(r["doc_id"]): r for r in [*history, *every] if n_words(r) >= min_words}  # same kind of speech as the scored ones
    rates = MentionRates(list(pool.values()))
    genres = {str(s.get("genre", "")).upper() for s in every}
    past = [r for r in pool.values() if str(r["speech_date"])[:10] < days[0] and str(r.get("genre", "")).upper() in genres]
    if not past:
        raise SystemExit("no speeches from before the first scored one: pass --history")
    r4 = rate_rows(rates, every, terms)
    preds = {"rates": fit_rates(rates, past, terms)(r4)}
    level = r4[..., RATE_NAMES.index("rate_genre")]
    out: Dict[str, Any] = {"n_speeches": int(test.sum()), "n_terms": len(terms), "n_pairs": int(test.sum()) * len(terms),
                           "said_share": round(float(y[test].mean()), 4), "first_day": days[int(np.argmax(test))], "prior": prior}
    if sims is not None:
        m = min(len(sims[d]) for d in docs)
        hit = np.stack([mention_matrix([x["text"] for x in sims[d][:m]], terms) for d in docs])  # [speech, simulation, term]
        preds["sims"] = shrink(hit.sum(1), m, prior)
        forward = lambda *p: walk_forward(np.stack([_logit(x) for x in p], -1), y, days, min_fit)
        preds["rates_refit"], preds["combined"] = forward(preds["rates"]), forward(preds["rates"], preds["sims"])
        out["n_sims"] = m
    basic = [k for k in ("rates", "sims") if k in preds]
    out["all_speeches"] = {k: summary(preds[k][test], y[test]) for k in basic}
    out["by_frequency"] = band_table(level[test], {k: preds[k][test] for k in basic}, y[test])
    if sims is not None:
        out["all_speeches"]["sims"]["gain_vs_rates"] = gain(preds["sims"][test], preds["rates"][test], y[test], docs[test])
        late = test & np.isfinite(preds["combined"]).all(1)
        out["walk_forward"] = {"n_speeches": int(late.sum()), "min_fit_speeches": min_fit}
        if late.any():
            out["walk_forward"].update({k: summary(p[late], y[late]) for k, p in preds.items()})
            for k, ref in (("sims", "rates"), ("rates_refit", "rates"), ("combined", "rates"), ("combined", "rates_refit")):
                out["walk_forward"][k][f"gain_vs_{ref}"] = gain(preds[k][late], preds[ref][late], y[late], docs[late])
        rng = np.random.default_rng(seed)
        out["by_n_sims"] = {}
        for k in [s for s in sizes if s <= m]:
            err = []  # squared errors of sims and combined, averaged over random subsets of the simulations
            for _ in range(1 if k == m else draws):
                p = shrink(hit[:, rng.choice(m, k, replace=False)].sum(1), k, prior)
                err.append(np.stack([(p - y) ** 2, (forward(preds["rates"], p) - y) ** 2]))
            e_sims, e_comb = np.mean(err, axis=0)
            paired = lambda e, rows, ref: speech_cluster_bootstrap_ci(
                np.repeat(docs[rows], len(terms)).tolist(), ((preds[ref] - y) ** 2 - e)[rows].ravel().tolist())
            out["by_n_sims"][str(k)] = {"sims_gain_vs_rates": paired(e_sims, test, "rates"),
                                        **({"combined_gain_vs_rates_refit": paired(e_comb, late, "rates_refit")} if late.any() else {})}
        out["sanity_check"] = sanity_check([s for s, t in zip(every, test) if t], sims)
    rows = [{"doc_id": docs[i], "speech_date": days[i], "genre": str(every[i].get("genre", "")), "term": t["name"], "said": int(y[i, j]),
             **{k: None if np.isnan(p[i, j]) else round(float(p[i, j]), 5) for k, p in preds.items()}}
            for i in np.flatnonzero(test) for j, t in enumerate(terms)]
    return out, rows


def print_report(r: Mapping[str, Any]) -> None:
    ci = lambda g: f"{g['mean']:+.4f} [{g['ci_lo']:+.4f}, {g['ci_hi']:+.4f}]"

    def table(title: str, part: Mapping[str, Any]) -> None:
        print(f"\n{title}\n{'forecast':<13}{'Brier':>8}{'log loss':>10}{'ECE':>8}{'bias':>9}   Brier gain [95% CI], positive is better")
        for k, v in part.items():
            if isinstance(v, dict):
                print(f"{k:<13}{v['brier']:>8.4f}{v['log_loss']:>10.4f}{v['ece']:>8.4f}{v['bias']:>+9.4f}   "
                      + "; ".join(f"{g[5:]} {ci(x)}" for g, x in v.items() if g.startswith("gain_")))

    print(f"{r['n_speeches']} speeches x {r['n_terms']} terms, said in {r['said_share']:.1%} of pairs" + (f", {r['n_sims']} simulations" if "n_sims" in r else ""))
    table("All speeches", r["all_speeches"])
    if "walk_forward" in r:
        table(f"{r['walk_forward']['n_speeches']} speeches with at least {r['walk_forward']['min_fit_speeches']} earlier ones to fit on", r["walk_forward"])
        print("\nBy number of simulations")
        for k, v in r["by_n_sims"].items():
            print(f"  {k:>3}: " + "; ".join(f"{a.replace('_', ' ')} {ci(g)}" for a, g in v.items()))
    print("\nBy how often the term was said in earlier speeches of the genre")
    for b in r["by_frequency"]:
        print(f"  {b['band']:<9} n={b['n']:<6} said {b['said']:.3f}  " + "  ".join(
            f"{k}: mean {v['mean_forecast']:.3f}, bias {v['bias']:+.3f}, Brier {v['brier']:.4f}" for k, v in b.items() if isinstance(v, dict)))
    if "sanity_check" in r:
        s = r["sanity_check"]
        print(f"\nWords per speech, 10/50/90%: real {list(s['words_real'].values())}, simulated {list(s['words_simulated'].values())}; "
              f"{s['simulations_cut_short']} simulations cut short, {s['speaker_tags_removed']} speaker tags removed")
        for name in ("real", "simulated"):
            print(f"  {name:<10}" + " | ".join(f"{b['words_from']}+: {b['distinct_words']:.0%} distinct, {b['repeated_4grams']:.1%} repeated 4-grams" for b in s[name]))


def main(argv: Optional[Sequence[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--speeches", type=Path, nargs="+", required=True, help="files that contain the simulated speeches")
    p.add_argument("--history", type=Path, nargs="*", default=[], help="earlier speeches for the mention rates")
    p.add_argument("--terms", type=Path, required=True)
    p.add_argument("--sims", type=Path, help="output folder of simulate.py; without it only the rates are scored")
    p.add_argument("--fit-dir", type=Path, nargs="*", default=[], help="simulations of other speeches, used only to fit the combiners")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prior", type=float, default=1.0)
    p.add_argument("--min-words", type=int, default=800, help="earlier speeches shorter than this do not count for the rates")
    p.add_argument("--min-fit", type=int, default=8, help="earlier simulated speeches needed before the combiners are used")
    p.add_argument("--n-speeches", type=int, help="without --sims: score this many, evenly spaced by date")
    p.add_argument("--genres", nargs="+", default=["RALLY", "REMARKS", "SPEECH"], help="without --sims")
    args = p.parse_args(argv)
    rows = {str(r["doc_id"]): r for f in args.speeches for r in load_speeches(f)}
    slim = lambda r: {k: r.get(k) for k in ("doc_id", "speech_date", "genre", "trump_text")}
    history = [slim(r) for f in args.history for r in load_speeches(f)] + [slim(r) for r in rows.values()]
    sims, fit_only = None, []
    if args.sims:
        sims = load_sims([args.sims])
        scored = pick_speeches(list(rows.values()), doc_ids=sorted(sims))
        extra = load_sims(args.fit_dir)
        fit_only = [r for r in history if r["doc_id"] in extra and r["doc_id"] not in sims]
        sims = {**extra, **sims}
    else:
        scored = pick_speeches(list(rows.values()), n=args.n_speeches, genres=args.genres, min_words=args.min_words)
    report, table = evaluate(scored, load_terms(args.terms), history, sims, fit_only=fit_only, prior=args.prior, min_words=args.min_words, min_fit=args.min_fit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.out.with_suffix(".rows.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in table), encoding="utf-8")
    print_report(report)


if __name__ == "__main__":
    main()
