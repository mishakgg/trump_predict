"""If listed words are said more often than unlisted words with the same forecast, why?

Two stories. "Fits": whoever wrote the list knew the event, so the words belong to its topic. "Triggered": he (or his staff)
says a word because money rides on it. They predict different things:
  how often     a word that belongs to the topic comes up many times; a word said to settle a contract needs to come up once
  thresholds    contracts such as "Iran 5+ times" pay from the fifth mention. If counts were steered they would pile up just at
                the threshold, not just below it. The same count at made-up thresholds shows what is normal
  who first     a word can only be triggered if he brings it up. If a reporter says it first, he is answering
  other speeches of the day     a topic of the day also shows up in speeches without that contract
  when, where, how much money   steering needs money and attention, so it should be weaker when markets were small
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from slf.markets.listing import cluster_mean
from slf.markets.words import Counts, History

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
