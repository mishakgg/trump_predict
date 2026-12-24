"""Run the listing test (see slf.markets.listing) and write listing_test.json.

    python -m slf.markets.run_listing --processed DIR --markets DIR/markets.parquet --out DIR

Stages: match markets to transcripts; the paper's comparison on real listings; the same comparison on words a
learned rule picks (a) in the same covered events but not listed, (b) in 2017-2020 events, before any market;
and the forecast trained on years without markets, compared between listed and unlisted words.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from slf.markets.listing import (FEATURES, Substitutes, candidate_table, cluster_mean, did_rows, draw_listing, fit_boosted, off_contract_forms,
                                 same_day_others, vocabulary)
from slf.markets.match import attach, match_events, resolve_ties
from slf.markets.words import History, Term, load_events

logger = logging.getLogger(__name__)


def embedder(name: str = "BAAI/bge-small-en-v1.5") -> Any:
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = AutoTokenizer.from_pretrained(name), AutoModel.from_pretrained(name).eval().to(device)

    def run(texts: Sequence[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 128):
            enc = tok(list(texts[i : i + 128]), return_tensors="pt", padding=True, truncation=True, max_length=64).to(device)
            with torch.inference_mode():
                v = model(**enc).last_hidden_state[:, 0]
            out.append(torch.nn.functional.normalize(v, dim=-1).cpu().numpy())
        return np.concatenate(out)

    return run


def summarise(d: pd.DataFrame) -> Dict[str, Any]:
    c = d["event"].to_numpy()
    out: Dict[str, Any] = {"words": len(d), "events": int(d["event"].nunique()), **{k: round(float(d[k].mean()), 3) for k in ("pre", "window", "pre_c", "window_c")}}
    for k in ("did", "ddd"):
        if d[k].notna().sum() >= 30:
            m, lo, hi = cluster_mean(d[k].to_numpy(), c)
            out[k] = [round(100 * x, 1) for x in (m, lo, hi)]
            out[k + "_n"] = int(d[k].notna().sum())
    return out


def compare(h: History, listed: pd.DataFrame, subs: Optional[Substitutes], off: Dict[str, List[str]], other: Dict[int, np.ndarray]) -> Dict[str, Any]:
    """The paper's comparison with both control words."""
    out = {}
    pick: List[Optional[Term]] = []
    for e, k in listed[["event", "term"]].to_numpy(int):
        forms = off.get(h.terms[k].key, [])
        n = [h.speech.of([f])[: h.start[e]].astype(bool).sum() if f in h.speech.index else 0 for f in forms]
        pick.append(Term(forms[int(np.argmax(n))], [forms[int(np.argmax(n))]]) if n and max(n) > 0 else None)
    exact = [None if t is None else ExactTerm(t.key) for t in pick]
    out["other_form"] = summarise(did_rows(h, listed, exact, other))
    if subs:
        banned: Dict[int, set] = {}
        for e, k in listed[["event", "term"]].to_numpy(int):
            banned.setdefault(e, set()).update(h.terms[k].forms)
        words = subs([(h.terms[k], e) for e, k in listed[["event", "term"]].to_numpy(int)], banned)
        out["similar_word"] = summarise(did_rows(h, listed, [None if w is None or w not in h.speech.index else ExactTerm(w) for w in words], other))
    return out


class ExactTerm(Term):
    """A control word counted in exactly this form."""

    def __init__(self, w: str) -> None:
        super().__init__("=" + w, [w], 1)

    @property
    def forms(self) -> List[str]:
        return [self.aliases[0]]


def same_forecast_pairs(cand: pd.DataFrame, listed_flag: np.ndarray, model: Any) -> pd.DataFrame:
    """Each listed word with the 10 unlisted words of the same event that have the closest forecast (on the log-odds scale)."""
    p = np.clip(model.predict_proba(cand[FEATURES].to_numpy())[:, 1], 1e-4, 1 - 1e-4)
    z = np.log(p / (1 - p))
    rows = []
    for e, idx in cand.groupby("event").indices.items():
        a, b = idx[listed_flag[idx]], idx[~listed_flag[idx]]
        if not len(a) or len(b) < 50:
            continue
        b = b[np.argsort(z[b])]
        for i in a:
            j = np.searchsorted(z[b], z[i])
            near = b[max(0, j - 10) : j + 10]
            near = near[np.argsort(np.abs(z[near] - z[i]))[:10]]
            if np.abs(z[near] - z[i]).max() < 0.5:
                rows.append((e, cand["term"].iat[i], cand["term"].to_numpy()[near], cand["y"].iat[i], cand["y"].to_numpy()[near].mean(), p[i]))
    return pd.DataFrame(rows, columns=["event", "term", "near", "listed", "unlisted", "forecast"])


def excess(d: pd.DataFrame, seed: int = 0) -> Dict[str, Any]:
    """Within one speech: are listed words said more often than unlisted words with the same forecast?"""
    m, lo, hi = cluster_mean((d["listed"] - d["unlisted"]).to_numpy(), d["event"].to_numpy(), seed=seed)
    return {"words": len(d), "events": int(d["event"].nunique()), "said_listed": round(d["listed"].mean(), 3), "said_unlisted_same_forecast": round(d["unlisted"].mean(), 3),
            "forecast": round(d["forecast"].mean(), 3), "excess_points": [round(100 * x, 1) for x in (m, lo, hi)]}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("httpx").setLevel(logging.ERROR)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--news", type=Path, required=True)
    p.add_argument("--posts", type=Path, required=True)
    p.add_argument("--markets", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--platform", choices=["polymarket", "kalshi", "both"], default="both")
    p.add_argument("--min-score", type=float, default=1.0)
    p.add_argument("--min-agree", type=float, default=0.8)
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--placebo-events", type=int, default=300)
    p.add_argument("--no-bert", action="store_true", help="skip the similar-word control (slow without a GPU)")
    p.add_argument("--match-only", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng, t0 = np.random.default_rng(a.seed), time.time()
    ev = load_events([a.processed / f for f in ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl")])
    mk = pd.read_parquet(a.markets)
    if a.platform != "both":
        mk = mk[mk["platform"] == a.platform]
    matched = match_events(mk, ev)
    print(resolve_ties(mk, matched, ev).to_string())
    full, _ = attach(mk, matched, ev)
    good = full[(full["score"] >= a.min_score) & (full["event_agree"] >= a.min_agree)]
    res: Dict[str, Any] = {"platform": a.platform, "matched": {
        "market_events": int(full["event_id"].nunique()), "kept_events": int(good["event_id"].nunique()), "kept_markets": len(good),
        "settlement_agreement_kept": round(float(good["agree"].mean()), 4), "transcripts": int(good["event"].nunique())}}
    print(json.dumps(res["matched"]))
    good.drop(columns=["rules", "question"]).to_parquet(a.out / f"matched_markets_{a.platform}.parquet", index=False)
    if a.match_only:
        return
    # one listing per word and transcript; keep the label from our transcript
    good = good.sort_values("opened_at").drop_duplicates(["event", "key"])
    vocab = vocabulary(ev)
    known = {t.key for t in vocab}
    from slf.markets.words import make_term

    extra = {t.key: t for t in (make_term(w) for w in good["word"].astype(str)) if t.key not in known and t.aliases}
    terms = vocab + list(extra.values())
    h = History(ev, pd.read_parquet(a.news), pd.read_parquet(a.posts), terms, embed=embedder())
    index = {t.key: i for i, t in enumerate(terms)}
    good["term"] = good["key"].map(index)
    logger.info("%d terms, history built, %.0fs", len(terms), time.time() - t0)

    off = off_contract_forms(h, [t.key for t in vocab if " " not in t.key])
    # control words need exact counts too
    from slf.markets.words import Counts

    h.speech = Counts(ev["trump"], [f for t in terms for f in t.forms] + [f for v in off.values() for f in v])
    if not a.no_bert:
        import torch

        torch.set_num_threads(2)
    subs = None if a.no_bert else Substitutes(ev, h.start)
    other = same_day_others(ev, min_words=100)
    real = good[["event", "term"]].astype(int)
    res["real_listings"] = compare(h, real, subs, off, other)
    print("real listings", json.dumps(res["real_listings"]))
    first = good.sort_values("opened_at").drop_duplicates("key")[["event", "term"]].astype(int)  # the paper keeps a word's first market
    res["real_first_listing_only"] = compare(h, first, subs, off, other)
    print("first listing of each word", json.dumps(res["real_first_listing_only"]))

    # ---- the listing rule, fitted on covered events with cross-fitting by event
    at = np.sort(real["event"].unique())
    cand = candidate_table(h, at)
    pairs = set(map(tuple, real.to_numpy()))
    flag = np.array([(e, k) in pairs for e, k in zip(cand["event"], cand["term"])])
    listed_alias = {(e, x) for e, k in pairs for x in terms[k].aliases}
    dup = np.array([(e, terms[k].key) in listed_alias for e, k in zip(cand["event"], cand["term"])]) & ~flag
    cand, flag = cand[~dup].reset_index(drop=True), flag[~dup]
    logger.info("candidates %d, listed among them %d of %d, %.0fs", len(cand), flag.sum(), len(pairs), time.time() - t0)
    from sklearn.metrics import roc_auc_score

    fold = pd.Series(rng.permutation(len(at)) % 5, index=at)[cand["event"]].to_numpy()
    keep = flag | (rng.random(len(cand)) < 0.15)
    w = np.where(flag, 1.0, 1 / 0.15)
    x = cand[FEATURES].to_numpy()
    oof = np.zeros(len(cand))
    drawn = []
    sizes = np.bincount(np.searchsorted(at, real["event"]))
    for f in range(5):
        tr = keep & (fold != f)
        m = fit_boosted(x[tr], flag[tr].astype(int), w[tr])
        oof[fold == f] = m.predict_proba(x[fold == f])[:, 1]
        c = cand[(fold == f) & ~flag]
        drawn.append(draw_listing(c, m, sizes, rng))
    res["rule"] = {"auc_held_out_events": round(float(roc_auc_score(flag, oof)), 3)}
    rule_same = pd.concat(drawn)[["event", "term"]].astype(int)
    res["rule_words_not_listed_same_events"] = compare(h, rule_same, subs, off, other)
    print("rule", res["rule"], "\nrule-picked, not listed, same events", json.dumps(res["rule_words_not_listed_same_events"]))

    # ---- years without markets, with the covered events' mix of types
    rule = fit_boosted(x[keep], flag[keep].astype(int), w[keep])
    old = ev[(ev["day"] >= "2017-01-20") & (ev["day"] < "2021-01-20") & (ev["n_words"] >= 300)]
    mix = ev.iloc[at]["genre"].value_counts(normalize=True)
    runs = []
    base_cand: Dict[int, pd.DataFrame] = {}
    for d in range(a.draws):
        pw = old["genre"].map(mix).fillna(0).to_numpy() / old["genre"].map(old["genre"].value_counts()).to_numpy()
        pick = np.sort(rng.choice(old.index.to_numpy(), size=min(a.placebo_events, int((pw > 0).sum())), replace=False, p=pw / pw.sum()))
        new = [e for e in pick if e not in base_cand]
        if new:
            t = candidate_table(h, np.array(new))
            base_cand.update({int(e): g for e, g in t.groupby("event")})
        c = pd.concat([base_cand[int(e)] for e in pick if int(e) in base_cand])
        runs.append(draw_listing(c, rule, sizes, rng)[["event", "term"]].astype(int))
        if d == 0:
            res["years_without_markets"] = compare(h, runs[0], subs, off, other)
            ex = [terms[k].key for k in runs[0].groupby("event")["term"].first()[:25]]
            res["example_words_2017_2020"] = ex
            print("2017-2020, no markets", json.dumps(res["years_without_markets"]), "\nexamples", ex)
    more = [compare(h, r, None, off, other)["other_form"] for r in runs]
    res["years_without_markets_all_draws_other_form_did"] = [m.get("did") for m in more]
    print("other-form result over draws", res["years_without_markets_all_draws_other_form_did"])

    # ---- forecast fitted only on years without markets
    before = pd.concat(list(base_cand.values()))
    s = before.sample(min(len(before), 1_500_000), random_state=0)
    forecast = fit_boosted(s[FEATURES].to_numpy(), s["y"].to_numpy(int))
    d = same_forecast_pairs(cand, flag, forecast)
    res["listed_vs_same_forecast"] = excess(d)
    print("same forecast, same speech:", json.dumps(res["listed_vs_same_forecast"]))
    from slf.markets.mechanism import mechanism

    pd.DataFrame({"doc_id": ev["doc_id"].to_numpy()[d["event"]], "event": d["event"], "key": [terms[k].key for k in d["term"]], "near": [[terms[j].key for j in n] for n in d["near"]],
                  "listed": d["listed"], "unlisted": d["unlisted"], "forecast": d["forecast"]}).to_parquet(a.out / f"same_forecast_pairs_{a.platform}.parquet", index=False)
    res["mechanism"] = mechanism(h, ev, d, good, other)
    for k, v in res["mechanism"].items():
        print(f"{k}: {json.dumps(v)}")
    (a.out / f"listing_test_{a.platform}{'_no_bert' if a.no_bert else ''}.json").write_text(json.dumps(res, indent=1))
    logger.info("done in %.0fs", time.time() - t0)


if __name__ == "__main__":
    main()
