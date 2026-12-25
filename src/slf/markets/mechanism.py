"""If listed words are said more often than unlisted words with the same forecast, why?

Two stories. "Fits": whoever wrote the list knew the event, so the words belong to its topic. "Triggered": he (or his staff)
says a word because money rides on it. They predict different things:
  how often     a word that belongs to the topic comes up many times; a word said to settle a contract needs to come up once
  thresholds    contracts such as "Iran 5+ times" pay from the fifth mention. If counts were steered they would pile up just at
                the threshold, not just below it. The same count at made-up thresholds shows what is normal
  who first     a word can only be triggered if he brings it up. If a reporter says it first, he is answering
  other speeches of the day     a topic of the day also shows up in speeches without that contract
  when, where, how much money   steering needs money and attention, so it should be weaker when markets were small

    python -m slf.markets.mechanism --pairs same_forecast_pairs_both.parquet --matched matched_markets_both.parquet --processed DIR --out FILE

runs the follow-up checks that need no forecast: the same word in covered and uncovered speeches of the same type and length,
the money on a word within one speech, and the 2024 campaign against the presidency for rallies alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from slf.markets.listing import cluster_mean
from slf.markets.words import Counts, History, load_events, make_term

BINS = {"0": (0, 0), "1": (1, 1), "2": (2, 2), "3-4": (3, 4), "5+": (5, 10**6)}


def points(x: Sequence[float], e: Sequence[int]) -> List[float]:
    return [round(100 * v, 1) for v in cluster_mean(np.asarray(x, float), np.asarray(e))]


def count_bins(h: History, d: pd.DataFrame, cnt: Mapping[int, np.ndarray]) -> Dict[str, Any]:
    """Excess of listed words by number of mentions, and how often a said word was said exactly once."""
    a = np.array([cnt[k][e] for e, k in zip(d["event"], d["term"])])
    b = np.array([[cnt[j][e] for j in near] for e, near in zip(d["event"], d["near"])])
    out: Dict[str, Any] = {"excess_points_by_mentions": {n: points(((a >= lo) & (a <= hi)).astype(float) - ((b >= lo) & (b <= hi)).mean(1), d["event"]) for n, (lo, hi) in BINS.items()}}
    said = pd.DataFrame({"event": np.r_[d["event"], np.repeat(d["event"].to_numpy(), b.shape[1])], "c": np.r_[a, b.ravel()], "listed": np.r_[np.ones(len(a), bool), np.zeros(b.size, bool)]})
    said = said[said["c"] > 0]
    out["said_exactly_once_if_said"] = {n: points((s["c"] == 1).astype(float), s["event"]) for n, s in (("listed", said[said["listed"]]), ("unlisted", said[~said["listed"]]))}
    return out


def bunching(counts: np.ndarray, thresholds: np.ndarray, event: np.ndarray, shifts: Sequence[int] = (-3, -2, 2, 3, 4), n_boot: int = 2000) -> Dict[str, Any]:
    """Of contracts that ended within two mentions of the threshold, the share that just made it: at the real threshold and at shifted ones."""
    def near(t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ok = (t >= 3) & (counts >= t - 2) & (counts <= t + 1)
        return (counts[ok] >= t[ok]).astype(float), event[ok]

    y, e = near(thresholds)
    fake = [near(thresholds + s) for s in shifts]
    fy, fe = np.concatenate([f[0] for f in fake]), np.concatenate([f[1] for f in fake])
    out: Dict[str, Any] = {"contracts": int(len(thresholds)), "near_real_threshold": len(y), "near_shifted": len(fy)}
    if len(y) < 20 or len(fy) < 20:
        return out
    ids = np.unique(np.r_[e, fe])
    pick = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)
    share = lambda v, c: (pick[:, np.searchsorted(ids, c)] @ v) / np.maximum(1, pick[:, np.searchsorted(ids, c)].sum(1))
    b = share(y, e) - share(fy, fe)
    out.update(just_made_it=round(100 * y.mean(), 1), just_made_it_shifted=round(100 * fy.mean(), 1),
               difference_points=[round(100 * v, 1) for v in (y.mean() - fy.mean(), *np.quantile(b, [0.025, 0.975]))])
    return out


def who_first(h: History, ev: pd.DataFrame, d: pd.DataFrame) -> Dict[str, Any]:
    """Excess split by whether he brought the word up himself or somebody else in the room had already said it."""
    need: Dict[int, set] = {}
    for e, k, near in zip(d["event"], d["term"], d["near"]):
        need.setdefault(int(e), set()).update([int(k), *map(int, near)])
    lead: Dict[Tuple[int, int], int] = {}
    for e, ks in need.items():
        turns = ev["turns"].iat[e]
        c = Counts([t for _, t in turns], [f for k in ks for f in h.terms[k].forms])
        trump = np.array([s for s, _ in turns])
        for k in ks:
            hit = c.of(h.terms[k].forms) > 0
            mine, theirs = np.flatnonzero(hit & trump), np.flatnonzero(hit & ~trump)
            lead[e, k] = 0 if not len(mine) else 1 if not len(theirs) or mine[0] < theirs[0] else 2
    a = np.array([lead[int(e), int(k)] for e, k in zip(d["event"], d["term"])])
    b = np.array([[lead[int(e), int(j)] for j in near] for e, near in zip(d["event"], d["near"])])
    has_others = np.array([sum(len(t.split()) for s, t in ev["turns"].iat[e] if not s) >= 100 for e in d["event"]])
    out = {}
    for name, sel in (("all speeches", np.ones(len(d), bool)), ("others spoke at least 100 words", has_others), ("others hardly spoke", ~has_others)):
        if sel.sum() >= 50:
            out[name] = {"words": int(sel.sum()), "he said it first": points((a[sel] == 1) - (b[sel] == 1).mean(1), d["event"][sel]),
                         "somebody else said it first": points((a[sel] == 2) - (b[sel] == 2).mean(1), d["event"][sel])}
    return out


def other_speeches(d: pd.DataFrame, said: Mapping[int, np.ndarray], other: Mapping[int, np.ndarray], covered: set) -> Dict[str, Any]:
    """The same words in the day's other speeches: with their own contract on the word or without."""
    rows = []
    for e, k, near, y, u in zip(d["event"], d["term"], d["near"], d["listed"], d["unlisted"]):
        o = [x for x in other.get(int(e), []) if (int(x), int(k)) not in covered]
        if o:
            rows.append((e, y - u, said[k][o].mean() - np.mean([said[j][o].mean() for j in near])))
    r = pd.DataFrame(rows, columns=["event", "here", "there"])
    return {"words": len(r), "excess_in_covered_speech": points(r["here"], r["event"]), "excess_in_uncovered_speeches_same_day": points(r["there"], r["event"]),
            "difference": points(r["here"] - r["there"], r["event"])}


def mechanism(h: History, ev: pd.DataFrame, d: pd.DataFrame, good: pd.DataFrame, other: Mapping[int, np.ndarray]) -> Dict[str, Any]:
    """`d` from run_listing.same_forecast_pairs; `good` the matched contracts with event, term, volume, platform."""
    used = {int(k) for k in d["term"]} | {int(j) for near in d["near"] for j in near}
    cnt = {k: h.speech.of(h.terms[k].forms) for k in used}
    said = {k: h.said(h.terms[k]) for k in used}
    plain = np.array([h.terms[k].min_count == 1 for k in d["term"]])
    out: Dict[str, Any] = {"mentions": count_bins(h, d[plain], cnt)}

    g = good.drop_duplicates(["event", "key"])
    g = g[[h.terms[int(k)].min_count >= 3 for k in g["term"]]]
    c = np.array([h.speech.of(h.terms[int(k)].forms)[int(e)] for e, k in zip(g["event"], g["term"])])
    out["thresholds"] = bunching(c, np.array([h.terms[int(k)].min_count for k in g["term"]]), g["event"].to_numpy(int))
    out["who_first"] = who_first(h, ev, d[plain])
    out["other_speeches_same_day"] = other_speeches(d, said, other, set(zip(good["event"].astype(int), good["term"].astype(int))))

    info = good.groupby(["event", "term"]).agg(volume=("volume", "sum"), platform=("platform", lambda s: "+".join(sorted(set(s)))))
    x = d.join(info, on=["event", "term"])
    diff = (x["listed"] - x["unlisted"]).to_numpy()
    day = ev["day"].to_numpy()[x["event"].to_numpy(int)]
    half = np.array([f"{v[:4]}{'H1' if v[5:7] <= '06' else 'H2'}" for v in day])
    part = lambda key: {str(k): {"words": int((key == k).sum()), "excess": points(diff[key == k], x["event"][key == k])} for k in sorted(set(key)) if (key == k).sum() >= 50}
    out["by_period"] = part(half)
    out["by_platform"] = part(x["platform"].to_numpy(str))
    rank = pd.qcut(x["volume"].rank(method="first"), 4, labels=["1 least money", "2", "3", "4 most money"])
    out["by_volume"] = part(rank.astype(str).to_numpy())
    out["by_volume"]["quartile_limits"] = [round(float(v)) for v in x["volume"].quantile([0.25, 0.5, 0.75])]
    out["by_event_type"] = part(ev["genre"].to_numpy(str)[x["event"].to_numpy(int)])
    out["by_forecast"] = part(np.array(["0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1"])[np.minimum(4, (x["forecast"] * 5).astype(int))])
    return out


# ---------------------------------------------------------------- follow-up checks


def same_word_elsewhere(ev: pd.DataFrame, cnt: Mapping[str, np.ndarray], listed: pd.DataFrame, covered: set, days: int = 90, ratio: float = 1.5) -> Dict[str, Any]:
    """How often a listed word comes up, if it comes up: in the covered speech and in uncovered speeches of the same type,
    similar length and within `days`. The word is its own control, so it does not matter that listed words are mostly names."""
    day, n, genre = pd.to_datetime(ev["day"]).to_numpy(), ev["n_words"].to_numpy(float), ev["genre"].to_numpy(str)
    rows = []
    for e, k in zip(listed["event"], listed["key"]):
        c = cnt[k]
        if c[e] == 0:
            continue
        ok = (np.abs(day - day[e]) <= np.timedelta64(days, "D")) & (genre == genre[e]) & (n > n[e] / ratio) & (n < n[e] * ratio) & (c > 0)
        o = [x for x in np.flatnonzero(ok) if x != e and (x, k) not in covered]
        if o:
            rows.append((e, c[e] == 1, np.mean(c[o] == 1), np.log(c[e]), np.log(c[o]).mean()))  # logs before averaging, or the ratio is biased
    r = pd.DataFrame(rows, columns=["event", "once", "once_else", "log", "log_else"])
    out = {"words": len(r), "exactly_once_covered": points(r["once"], r["event"]), "exactly_once_elsewhere": points(r["once_else"], r["event"]),
           "difference_points": points(r["once"].astype(float) - r["once_else"], r["event"])}
    out["log_ratio_of_mentions"] = [round(v, 3) for v in cluster_mean((r["log"] - r["log_else"]).to_numpy(), r["event"].to_numpy())]
    return out


def money_within_speech(d: pd.DataFrame, n_boot: int = 2000) -> Dict[str, Any]:
    """Change of the excess, in points, when ten times more money rides on a word: between words of one speech with similar forecasts."""
    x = pd.get_dummies(np.minimum(9, (d["forecast"] * 10).astype(int)), prefix="f", dtype=float)
    x.insert(0, "money", np.log10(np.maximum(1.0, d["volume"].to_numpy(float))))
    y = d["listed"] - d["unlisted"]
    x, y = (v - v.groupby(d["event"]).transform("mean") for v in (x, y))
    ids, inv = np.unique(d["event"], return_inverse=True)
    a, b = x.to_numpy(), y.to_numpy()
    xx = np.stack([a[inv == i].T @ a[inv == i] for i in range(len(ids))])
    xy = np.stack([a[inv == i].T @ b[inv == i] for i in range(len(ids))])
    solve = lambda w: np.linalg.pinv(np.tensordot(w, xx, 1)) @ (w @ xy)
    pick = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot)
    boot = [solve(w.astype(float))[0] for w in pick]
    return {"words": len(d), "points_per_tenfold_money": [round(100 * v, 1) for v in (solve(np.ones(len(ids)))[0], *np.quantile(boot, [0.025, 0.975]))]}


def same_mix(diff: np.ndarray, event: np.ndarray, forecast: np.ndarray, target: np.ndarray, n_boot: int = 2000) -> List[float]:
    """Average excess after reweighting these words so that their forecasts are spread like `target`. Words he nearly always
    says have no room for a jump, so two periods can only be compared at the same mix."""
    b, t = (np.minimum(4, (np.asarray(f) * 5).astype(int)) for f in (forecast, target))
    share = np.bincount(t, minlength=5) / len(t)
    share = np.where(np.bincount(b, minlength=5) >= 10, share, 0)
    ids, inv = np.unique(event, return_inverse=True)
    total, count = np.zeros((len(ids), 5)), np.zeros((len(ids), 5))
    np.add.at(total, (inv, b), diff)
    np.add.at(count, (inv, b), 1)

    def mean(w: np.ndarray) -> float:
        n = w @ count
        ok = (n > 0) & (share > 0)
        return float((share[ok] * (w @ total)[ok] / n[ok]).sum() / share[ok].sum())

    pick = np.random.default_rng(0).multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=n_boot).astype(float)
    return [round(100 * v, 1) for v in (mean(np.ones(len(ids))), *np.quantile([mean(w) for w in pick], [0.025, 0.975]))]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--pairs", "--matched", "--processed", "--out"):
        p.add_argument(a, type=Path, required=True)
    a = p.parse_args()
    ev = load_events([a.processed / f for f in ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl")])
    d, good = pd.read_parquet(a.pairs), pd.read_parquet(a.matched)
    d = d.join(good.groupby(["event", "key"])["volume"].sum(), on=["event", "key"])
    terms = {k: make_term(k) for k in d["key"].unique()}
    c = Counts(ev["trump"], [f for t in terms.values() for f in t.forms])
    cnt = {k: c.of(t.forms) for k, t in terms.items()}
    plain = d[[terms[k].min_count == 1 for k in d["key"]]]
    # a word is covered in a speech if any contract there pays on it, whatever the threshold
    base = lambda k: " / ".join(sorted(make_term(k).aliases))
    covered = {(int(e), base(k)) for e, k in zip(good["event"], good["key"])}
    out: Dict[str, Any] = {"same_word_elsewhere": same_word_elsewhere(ev, cnt, plain, covered), "money_within_speech": money_within_speech(d)}
    genre, day = ev["genre"].to_numpy(str)[d["event"]], ev["day"].to_numpy(str)[d["event"]]
    diff = (d["listed"] - d["unlisted"]).to_numpy()
    f, e, rally = d["forecast"].to_numpy(), d["event"].to_numpy(), genre == "RALLY"
    early, late = rally & (day < "2025-01-20"), rally & (day >= "2025-01-20")
    for name, s in (("campaign, until 2025-01-19", early), ("presidency", late)):
        out[f"rallies, {name}"] = {"speeches": int(d["event"][s].nunique()), "words": int(s.sum()), "mean_forecast": round(float(f[s].mean()), 3), "excess": points(diff[s], e[s])}
        out[f"rallies, {name}"]["by_forecast"] = {f"{k / 5:.1f}-{(k + 1) / 5:.1f}": [int((s & (np.minimum(4, (f * 5).astype(int)) == k)).sum()), points(diff[s & (np.minimum(4, (f * 5).astype(int)) == k)], e[s & (np.minimum(4, (f * 5).astype(int)) == k)])]
                                                  for k in range(5) if (s & (np.minimum(4, (f * 5).astype(int)) == k)).sum() >= 20}
    if early.sum() >= 50 and late.sum() >= 50:
        out["rallies, presidency"]["excess_at_campaign_mix"] = same_mix(diff[late], e[late], f[late], f[early])
    a.out.write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k}: {json.dumps(v)}")


if __name__ == "__main__":
    main()
