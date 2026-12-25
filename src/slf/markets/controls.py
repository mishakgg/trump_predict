"""Sharper checks on why listed words are said more often than unlisted words with the same forecast.

    python -m slf.markets.controls --pairs same_forecast_pairs_both.parquet --matched matched_markets_both.parquet --processed DIR --out FILE

Two stories again: the listed words fit the event, or he says them because people bet on them. What each predicts:
  others in the room   nobody bets on what his guests and the reporters say. If the words fit the event, these people say
                       them more as well. If he says them for the bets, the jump is his alone
  time on the list     a word needs time to reach him. If bets matter, words listed early gain more than words added late
  listed before        he and his staff can learn which words keep coming back. If bets matter, a word that was listed at many
                       earlier events gains more; if fit matters, words that are new to the lists gain more
  transcript source    not a story but a possible error: 2024 rallies come from another archive than presidential speeches, so
                       their labels are checked against how the contracts settled

People speak for different lengths, so mentions are turned into the chance that a sample of `SAMPLE` words has the word.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from slf.markets.mechanism import points
from slf.markets.words import Counts, Term, load_events, make_term, tokens

SAMPLE, PRE, LONG_TURN = 300, 14, 40
SIDES = ("trump", "others", "guests", "reporters")


def in_sample(count: np.ndarray, words: np.ndarray, sample: int = SAMPLE) -> np.ndarray:
    """Chance that a random `sample` words of the text hold at least one of `count` mentions."""
    return 1 - (1 - np.minimum(1.0, sample / np.maximum(words, 1))) ** count


def sides_of(turns: Sequence[Tuple[bool, str]]) -> Tuple[np.ndarray, np.ndarray]:
    """Words per turn, and who speaks: his turns, long turns of others (guests, officials), short ones (mostly reporters)."""
    n = np.array([len(tokens(t)) for _, t in turns], dtype=float)
    return n, np.array([0 if trump else 1 if k >= LONG_TURN else 2 for (trump, _), k in zip(turns, n)], dtype=int)


def room_table(ev: pd.DataFrame, events: Sequence[int], terms: Mapping[str, Term], sample: int = SAMPLE) -> Dict[str, np.ndarray]:
    """[side, event, word]: chance that the side says the word in a sample; `lead` counts only mentions made before the other
    side's first one, so an echo does not count. NaN where a side spoke too little."""
    keys = list(terms)
    forms = {f: i for i, f in enumerate(dict.fromkeys(f for t in terms.values() for f in t.forms))}
    link = [(forms[f], j) for j, k in enumerate(keys) for f in dict.fromkeys(terms[k].forms)]
    to_word = sparse.csr_matrix((np.ones(len(link), np.float32), tuple(zip(*link))), shape=(len(forms), len(keys)))
    said, lead = (np.full((len(SIDES), len(events), len(keys)), np.nan, np.float32) for _ in range(2))
    for i, e in enumerate(events):
        turns = ev["turns"].iat[int(e)]
        n, who = sides_of(turns)
        per_turn = (Counts([t for _, t in turns], forms).m @ to_word).toarray()  # [turn, word]
        his = who == 0
        first = lambda mask: np.where((per_turn[mask] > 0).any(0), np.flatnonzero(mask)[np.argmax(per_turn[mask] > 0, axis=0)], len(turns)) if mask.any() else np.full(len(keys), len(turns))
        his_first, their_first = first(his), first(~his)
        at = np.arange(len(turns))[:, None]
        for s, mask in enumerate((his, ~his, who == 1, who == 2)):
            total = n[mask].sum()
            if total >= sample:
                said[s, i] = in_sample(per_turn[mask].sum(0), total, sample)
                before = at < (their_first if s == 0 else his_first)
                lead[s, i] = in_sample((per_turn * before)[mask].sum(0), total, sample)
    return {"said": said, "lead": lead}


def others_in_room(ev: pd.DataFrame, d: pd.DataFrame, terms: Mapping[str, Term], sample: int = SAMPLE) -> Dict[str, Any]:
    """The excess of listed words for him and for the other people at the same event, above the same gap at the 14 events before."""
    n_side = np.array([[sum(len(tokens(t)) for s, t in turns if s == his) for his in (True, False)] for turns in ev["turns"]])
    both = np.flatnonzero((n_side >= sample).all(1))
    covered = np.intersect1d(d["event"].unique(), both)
    before = {int(e): both[both < e][-PRE:] for e in covered}
    events = np.unique(np.concatenate([covered, *before.values()])) if len(covered) else covered
    d = d[[len(before.get(int(e), ())) == PRE for e in d["event"]]]
    out: Dict[str, Any] = {"events": int(d["event"].nunique()), "words": len(d)}
    if len(d) < 50:
        return out
    used = {k: terms[k] for k in dict.fromkeys([*d["key"], *(j for near in d["near"] for j in near)])}
    col, row = {k: i for i, k in enumerate(used)}, {int(e): i for i, e in enumerate(events)}
    table = room_table(ev, events, used, sample)
    for name, x in table.items():
        gap = {}
        for s, side in enumerate(SIDES):
            here, usual = [], []
            for e, k, near in zip(d["event"], d["key"], d["near"]):
                r, p, a, b = row[int(e)], [row[int(q)] for q in before[int(e)]], col[k], [col[j] for j in near]
                here.append(x[s, r, a] - x[s, r, b].mean())
                g = x[s, p, a] - x[s][np.ix_(p, b)].mean(1)
                usual.append(np.nanmean(g) if (~np.isnan(g)).any() else np.nan)
            gap[side] = np.array(here) - np.array(usual)
        ev_id = d["event"].to_numpy()
        res = {side: {"words": int((~np.isnan(g)).sum()), "excess": points(g, ev_id)} for side, g in gap.items() if (~np.isnan(g)).sum() >= 50}
        for side in SIDES[1:]:
            if side in res:
                res[f"trump minus {side}"] = points(gap["trump"] - gap[side], ev_id)
        out[name] = res
    return out


def within_speech(d: pd.DataFrame, x: np.ndarray, n_boot: int = 2000) -> List[float]:
    """Change of the excess, in points, for one unit of `x`: between words of one speech that have similar forecasts."""
    f = pd.get_dummies(np.minimum(9, (d["forecast"] * 10).astype(int)), prefix="f", dtype=float)
    f.insert(0, "x", np.asarray(x, float))
    y = (d["listed"] - d["unlisted"]).astype(float)
    f, y = (v - v.groupby(d["event"].to_numpy()).transform("mean") for v in (f, y))
    ids, inv = np.unique(d["event"], return_inverse=True)
    a, b = f.to_numpy(), y.to_numpy()
    xx, xy = (np.stack([a[inv == i].T @ m[inv == i] for i in range(len(ids))]) for m in (a, b))
    solve = lambda w: (np.linalg.pinv(np.tensordot(w, xx, 1)) @ (w @ xy))[0]
    pick = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot).astype(float)
    return [round(100 * v, 1) for v in (solve(np.ones(len(ids))), *np.quantile([solve(w) for w in pick], [0.025, 0.975]))]


def time_on_list(d: pd.DataFrame, good: pd.DataFrame, ev: pd.DataFrame) -> Dict[str, Any]:
    """Words added to a speech's list later than its first words, and how long before the speech the list opened."""
    opened = pd.to_datetime(good["opened_at"], utc=True).groupby([good["event"], good["key"]]).min()
    x = d.join(opened.rename("opened"), on=["event", "key"]).dropna(subset=["opened"])
    diff = (x["listed"] - x["unlisted"]).to_numpy()
    late = (x["opened"] - x.groupby("event")["opened"].transform("min")) / pd.Timedelta(hours=1)
    added = (late >= 6).to_numpy()
    mixed = x["event"].isin(x["event"][added]).to_numpy()
    start = pd.to_datetime(pd.Series(ev["day"].to_numpy()[x["event"].to_numpy(int)], index=x.index)).dt.tz_localize("America/New_York")
    days = (start - x.groupby("event")["opened"].transform("min")) / pd.Timedelta(days=1)
    out: Dict[str, Any] = {"words": len(x), "speeches_with_late_words": int(x["event"][added].nunique()), "late_words": int(added.sum())}
    if added.sum() >= 50:
        out["excess"] = {n: points(diff[s], x["event"][s]) for n, s in (("first words", mixed & ~added), ("added 6 hours later or more", added))}
        out["late_minus_first_same_speech"] = within_speech(x[mixed], added[mixed])
    cut = pd.cut(days, [-99, 0, 1, 3, 7, 999], labels=["same day", "under 1 day", "1-3 days", "3-7 days", "over 7 days"]).astype(str)
    out["excess_by_time_before_the_day"] = {k: {"speeches": int(x["event"][(cut == k).to_numpy()].nunique()), "excess": points(diff[(cut == k).to_numpy()], x["event"][(cut == k).to_numpy()])}
                                            for k in ("same day", "under 1 day", "1-3 days", "3-7 days", "over 7 days") if (cut == k).sum() >= 50}
    return out


def listed_before(d: pd.DataFrame, good: pd.DataFrame, ev: pd.DataFrame) -> Dict[str, Any]:
    """Excess by how many earlier speeches had a contract on the same word. Thresholds count as the same word."""
    base = lambda k: " / ".join(sorted(make_term(k).aliases))
    g = good.assign(word=[base(k) for k in good["key"]])
    seen = {w: np.sort(s["event"].unique()) for w, s in g.groupby("word")}
    n = np.array([np.searchsorted(seen.get(base(k), np.array([])), e) for e, k in zip(d["event"], d["key"])])
    diff, e = (d["listed"] - d["unlisted"]).to_numpy(), d["event"].to_numpy()
    genre, day = ev["genre"].to_numpy(str)[e], ev["day"].to_numpy(str)[e]
    bands = {"never": n == 0, "1-4": (n >= 1) & (n < 5), "5-19": (n >= 5) & (n < 20), "20 or more": n >= 20}
    part = lambda s: {k: {"words": int((b & s).sum()), "excess": points(diff[b & s], e[b & s])} for k, b in bands.items() if (b & s).sum() >= 40}
    rally, late = genre == "RALLY", day >= "2025-01-20"
    return {"all": part(np.ones(len(d), bool)), "rallies, campaign": part(rally & ~late), "rallies, presidency": part(rally & late),
            "per_tenfold_same_speech": within_speech(d, np.log10(1 + n))}


def source_check(d: pd.DataFrame, good: pd.DataFrame, ev: pd.DataFrame) -> Dict[str, Any]:
    """Rallies before and after the inauguration: archive, length, agreement with the settlement, and platform."""
    src = np.array([str(x).split("_")[0] for x in ev["doc_id"]])
    out = {}
    for name, keep in (("campaign", lambda day: day < "2025-01-20"), ("presidency", lambda day: day >= "2025-01-20")):
        at = [e for e in good["event"].unique() if ev["genre"].iat[int(e)] == "RALLY" and keep(ev["day"].iat[int(e)])]
        g, p = good[good["event"].isin(at)], d[d["event"].isin(at)]
        if len(p) < 40:
            continue
        diff = (p["listed"] - p["unlisted"]).to_numpy()
        plat = p.join(g.groupby(["event", "key"])["platform"].agg(lambda s: "+".join(sorted(set(s)))), on=["event", "key"])["platform"].to_numpy(str)
        out[name] = {"speeches": len(at), "archives": pd.Series(src[at]).value_counts().to_dict(), "median_words": int(ev["n_words"].iloc[at].median()), "agrees_with_settlement": round(float(g["agree"].mean()), 3),
                     "said_in_transcript": round(float(g["label"].mean()), 3), "settled_yes": round(float(g["outcome"].mean()), 3),
                     "by_platform": {k: {"words": int((plat == k).sum()), "excess": points(diff[plat == k], p["event"][plat == k])} for k in sorted(set(plat)) if (plat == k).sum() >= 40}}
    return out


def rally_rematch(ev: pd.DataFrame, d: pd.DataFrame, good: pd.DataFrame, terms: Mapping[str, Term], k: int = 10) -> Dict[str, Any]:
    """Rallies again, without the forecast: each listed word against the `k` unlisted words with the most similar use in his
    last 14 rallies and last 14 speeches of any type. As president he holds few rallies, so a forecast that leans on recent
    speeches knows less about them, and that alone could look like an effect."""
    keys = list(terms)
    c = Counts(ev["trump"], [f for t in terms.values() for f in t.forms])
    said = np.stack([c.of(terms[w].forms) >= terms[w].min_count for w in keys], 1).astype(np.float32)
    col = {w: i for i, w in enumerate(keys)}
    rally = np.flatnonzero((ev["genre"] == "RALLY").to_numpy())
    listed = good.groupby("event")["key"].agg(set).to_dict()
    at = [e for e in d["event"].unique() if ev["genre"].iat[int(e)] == "RALLY"]
    rows = []
    for e in at:
        past = rally[rally < e][-PRE:]
        if len(past) < PRE:
            continue
        use = np.stack([said[past].mean(0), said[max(0, int(e) - PRE) : int(e)].mean(0)], 1)
        free = np.array([w not in listed[e] for w in keys])
        for w in d["key"][d["event"] == e]:
            i = col[w]
            far = np.abs(use - use[i]) @ np.array([1.0, 0.5])
            far[~free] = np.inf
            near = np.argpartition(far, k)[:k]
            if far[near].max() <= 0.1:
                rows.append((e, said[e, i], said[e, near].mean(), use[i, 0], (pd.Timestamp(ev["day"].iat[int(e)]) - pd.Timestamp(ev["day"].iat[int(past[0])])).days))
    r = pd.DataFrame(rows, columns=["event", "listed", "unlisted", "usual", "span"])
    late = ev["day"].to_numpy(str)[r["event"].to_numpy(int)] >= "2025-01-20"
    return {n: {"speeches": int(r["event"][s].nunique()), "words": int(s.sum()), "median_days_covered_by_last_14_rallies": int(r["span"][s].median()), "said_in_last_14_rallies": round(100 * float(r["usual"][s].mean()), 1),
                "said_listed": round(100 * float(r["listed"][s].mean()), 1), "excess": points((r["listed"] - r["unlisted"])[s], r["event"][s])}
            for n, s in (("campaign", ~late), ("presidency", late)) if s.sum() >= 40}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--pairs", "--matched", "--processed", "--out"):
        p.add_argument(a, type=Path, required=True)
    a = p.parse_args()
    ev = load_events([a.processed / f for f in ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl")])
    d, good = pd.read_parquet(a.pairs).reset_index(drop=True), pd.read_parquet(a.matched)
    d["near"] = [list(n) for n in d["near"]]
    assert (ev["doc_id"].to_numpy()[d["event"]] == d["doc_id"]).all(), "the pairs belong to another version of the corpus"
    terms = {k: make_term(k) for k in dict.fromkeys([*d["key"], *(j for near in d["near"] for j in near)])}
    plain = d[[terms[k].min_count == 1 for k in d["key"]]]
    out = {"others_in_the_room": others_in_room(ev, plain, terms), "time_on_the_list": time_on_list(d, good, ev),
           "listed_before": listed_before(d, good, ev), "rally_sources": source_check(d, good, ev),
           "others_other_sample_sizes": {n: {k: v for k, v in others_in_room(ev, plain, terms, n).items() if k != "lead"} for n in (150, 600)},
           "rallies_without_the_forecast": rally_rematch(ev, plain, good, terms)}
    a.out.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k}: {json.dumps(v)}")


if __name__ == "__main__":
    main()
