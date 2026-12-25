"""Trump markets that are not about his words: is the price beatable, and do his recent words help?

    python -m slf.markets.actions --listing FILE.parquet --processed DIR --out DIR

The listing comes from scripts/survey_trump_actions.py. A price is taken only at a moment that was known in advance (two days after
opening, halfway to the scheduled deadline, seven days before it) and only when the market was still open then. Counting back from the
real closing time would leak: a market closes early exactly when the thing happens.
"""
import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from slf.markets.pull import polymarket_prices
from slf.markets.words import load_events, tokens

FILES = ("sft_train_v2.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl")
MOMENTS = ("day2", "half", "week_left")
HIS = ("insults, praise, endorsements", "orders, pardons, vetoes", "people in and out", "tariffs and trade", "meetings, calls, travel", "war and foreign policy", "other")
STOP = set("""trump trumps donald will would does did do is are was be been being by before after in on of the a an and or to for from with at as than more less least most any
how many what when which who whom whose first next new this that these those his her its their he she it they us u s united states america american president presidential white house
january february march april may june july august september october november december jan feb mar apr jun jul aug sep sept oct nov dec day days week weeks month year years end
through between during until up down out over under above below no yes not if else other another one two three four five six seven eight nine ten happen announce announces announced
sign signs signed make makes made say says said get gets take takes win again
""".split())


def topic(question: str) -> list:
    return list(dict.fromkeys(w for w in tokens(question) if w not in STOP and len(w) > 2 and not re.search(r"\d", w)))


class Talk:
    """How much he talked about a topic lately, in speeches and posts, counted only up to a given moment."""

    def __init__(self, texts, times, terms):
        order = np.argsort(times)
        self.t = np.asarray(times, float)[order]
        self.index = {w: i for i, w in enumerate(sorted(set(terms)))}
        n = np.zeros((len(order) + 1, len(self.index)), np.float32)
        size = np.zeros(len(order) + 1)
        for k, j in enumerate(order, 1):
            words = tokens(texts[j])
            size[k] = len(words)
            for w in words:
                if w in self.index:
                    n[k, self.index[w]] += 1
        self.n, self.size = n.cumsum(0, dtype=np.float64), size.cumsum()

    def rate(self, words, start, end):
        a, b = np.searchsorted(self.t, [start, end], side="right")
        i = [self.index[w] for w in words if w in self.index]
        return (self.n[b, i] - self.n[a, i] + 0.2) / (self.size[b] - self.size[a] + 2000) * 1000

    def features(self, words, now):
        if not words:
            return 0.0, 0.0
        day = 86400
        recent, year = self.rate(words, now - 14 * day, now), self.rate(words, now - 379 * day, now - 14 * day)
        rare = -np.log(year)  # rare words say more about the topic than common ones
        w = np.clip(rare, 0.1, None) / np.clip(rare, 0.1, None).sum()
        return float(w @ np.log(recent)), float(w @ np.log(recent / year))


def moments(opened, deadline):
    return {"day2": opened + 2 * 86400, "half": (opened + deadline) / 2, "week_left": deadline - 7 * 86400}


def price_rows(r):
    opened, deadline, closed = (r[c].timestamp() for c in ("start", "deadline", "end"))
    try:
        h = polymarket_prices(r["token"], int(opened), int(closed))
    except Exception:
        return []
    out = []
    for name, t in moments(opened, deadline).items():
        p = [x for x in h if x["ts"] <= t]
        if p and opened + 86400 <= t < closed and t - p[-1]["ts"] < 5 * 86400:
            out.append({"uid": r["uid"], "event": r["event"], "kind": r["kind"], "question": r["question"], "outcome": r["outcome"], "volume": r["volume"], "moment": name, "t": t, "closed": closed, "deadline": deadline, "price": p[-1]["price"]})
    return out


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def walk_forward(d, columns, parts=8, first=0.3):
    """Every forecast comes from a model fitted only on markets that had closed, and whose deadline had passed, before its moment.

    Without the deadline rule the fit would see early "yes" answers and miss the "no" answers still to come.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    out = np.full(len(d), np.nan)
    edges = d["t"].quantile(np.linspace(first, 1, parts + 1)).to_numpy().copy()
    edges[-1] += 1
    for a, b in zip(edges[:-1], edges[1:]):
        test, train = ((d["t"] >= a) & (d["t"] < b)).to_numpy(), (d[["closed", "deadline"]].max(axis=1) < a).to_numpy()
        if test.sum() == 0 or train.sum() < 100 or d.loc[train, "outcome"].nunique() < 2:
            continue
        s = StandardScaler().fit(d.loc[train, columns])
        m = LogisticRegression(C=0.3).fit(s.transform(d.loc[train, columns]), d.loc[train, "outcome"])
        out[test] = m.predict_proba(s.transform(d.loc[test, columns]))[:, 1]
    return out


def interval(values, groups, n=2000, seed=0):
    """Mean with a 95% interval that resamples whole events."""
    g = pd.DataFrame({"v": values, "g": groups}).groupby("g")["v"].agg(["sum", "count"]).to_numpy()
    w = np.random.default_rng(seed).multinomial(len(g), np.full(len(g), 1 / len(g)), n)
    b = (w @ g[:, 0]) / (w @ g[:, 1])
    return [round(float(np.mean(values)), 4), *(round(float(x), 4) for x in np.percentile(b, [2.5, 97.5]))]


def report(q):
    r = {"contracts": len(q), "events": int(q["event"].nunique()), "mean_price": round(float(q["price"].mean()), 3), "happened": round(float(q["outcome"].mean()), 3),
         "price_minus_outcome": interval((q["price"] - q["outcome"]).to_numpy(), q["event"].to_numpy()), "brier_price": round(float(((q["price"] - q["outcome"]) ** 2).mean()), 4)}
    mid = q[q["price"].between(0.1, 0.9)]
    if len(mid) >= 30:
        r["open_questions"] = {"contracts": len(mid), "mean_price": round(float(mid["price"].mean()), 3), "happened": round(float(mid["outcome"].mean()), 3), "price_minus_outcome": interval((mid["price"] - mid["outcome"]).to_numpy(), mid["event"].to_numpy())}
    for c in ("recalibrated", "with_his_words"):
        x = q.dropna(subset=[c]) if c in q else q.iloc[:0]
        if len(x) >= 50:
            gain = ((x["price"] - x["outcome"]) ** 2 - (x[c] - x["outcome"]) ** 2).to_numpy()
            r[c] = {"contracts": len(x), "events": int(x["event"].nunique()), "brier_price": round(float(((x["price"] - x["outcome"]) ** 2).mean()), 4), "gain_over_price": interval(gain, x["event"].to_numpy())}
            if c == "with_his_words":
                r[c]["gain_over_recalibrated"] = interval(((x["recalibrated"] - x["outcome"]) ** 2 - (x[c] - x["outcome"]) ** 2).to_numpy(), x["event"].to_numpy())
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--listing", type=Path, required=True)
    p.add_argument("--processed", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--per-kind", type=int, default=700)
    a = p.parse_args()
    d = pd.read_parquet(a.listing)
    now = pd.Timestamp.now(tz="UTC")
    # the deadline must have passed, or early "yes" answers would be counted while the open "no" ones are still missing
    ok = d["outcome"].notna() & d["token"].notna() & d["start"].notna() & d["end"].notna() & (d["deadline"] < now) & (d["volume"] >= 1000) & (d["deadline"] - d["start"] >= pd.Timedelta(days=4))
    d = d[ok & ~d["kind"].isin(["his words", "post counts"])]
    kinds, answers = d.set_index("uid")["kind"], d.groupby("event")["uid"].transform("size").set_axis(d["uid"])
    print("settled with a passed deadline", d["kind"].value_counts().to_dict(), flush=True)
    d = pd.concat([g.sample(min(len(g), a.per_kind), random_state=0) for _, g in d.groupby("kind")])
    cache, t0 = a.out / "action_prices.parquet", time.time()
    if cache.exists():
        q = pd.read_parquet(cache)
    else:
        with ThreadPoolExecutor(8) as ex:
            q = pd.DataFrame([x for rows in ex.map(price_rows, d.to_dict("records")) for x in rows])
        q.to_parquet(cache, index=False)
    q["kind"], q["answers"], q["year"] = q["uid"].map(kinds), q["uid"].map(answers), pd.to_datetime(q["t"], unit="s").dt.year
    q = q[q["kind"].notna()].reset_index(drop=True)
    print("price rows", len(q), "from", q["uid"].nunique(), "contracts in", round(time.time() - t0), "s", flush=True)

    ev, posts = load_events([a.processed / f for f in FILES]), pd.read_parquet(a.processed / "social_clean.parquet")
    c = next(x for x in posts.columns if "created" in x or "time" in x or "date" in x)
    pt = pd.to_datetime(posts[c], utc=True, errors="coerce", format="mixed")
    posts, pt = posts[pt.notna()], pt[pt.notna()]
    # a speech without a start time counts from the end of the next day; one with a time counts six hours later
    st = [ts.timestamp() + (6 if e else 48) * 3600 for ts, e in zip(ev["ts"], ev["exact"])]
    texts, times = ev["trump"].tolist() + posts["text"].astype(str).tolist(), st + [x.timestamp() for x in pt]
    q["words"] = q["question"].map(topic)
    talk = Talk(texts, times, [w for ws in q["words"] for w in ws])
    last = max(times)
    f = [talk.features(w, t) if t <= last + 3 * 86400 else (np.nan, np.nan) for w, t in zip(q["words"], q["t"])]
    q["level"], q["surge"] = [x[0] for x in f], [x[1] for x in f]
    q = q.dropna(subset=["level", "surge"]).reset_index(drop=True)
    q["x"], q["days_left"] = logit(q["price"]), np.log1p((q["deadline"] - q["t"]) / 86400)
    print("texts", len(texts), "last", pd.Timestamp(last, unit="s"), flush=True)

    res = {"his_actions": {}, "by_kind": {}, "words_alone": {}, "by_year": {}, "by_answers": {}, "by_volume": {}, "insults_and_praise": {}}
    for name in MOMENTS:
        s = q[(q["moment"] == name)].reset_index(drop=True)
        own = s[s["kind"].isin(HIS)].reset_index(drop=True)
        own["recalibrated"] = walk_forward(own, ["x", "days_left"])
        own["with_his_words"] = walk_forward(own, ["x", "days_left", "level", "surge"])
        res["his_actions"][name] = report(own)
        res["by_kind"][name] = {k: report(g) for k, g in s.groupby("kind") if len(g) >= 40}
        res["by_year"][name] = {str(y): report(g) for y, g in own.groupby("year") if len(g) >= 40}
        res["by_answers"][name] = {"one yes-or-no question": report(own[own["answers"] == 1]), "several answers": report(own[own["answers"] > 1])}
        talkish = own[own["kind"] == HIS[0]].reset_index(drop=True)  # the group closest to a language model gets a fit of its own
        for c, cols in (("recalibrated", ["x", "days_left"]), ("with_his_words", ["x", "days_left", "level", "surge"])):
            talkish[c] = walk_forward(talkish, cols, parts=5)
        res["insults_and_praise"][name] = report(talkish)
        size = pd.cut(own["volume"], [0, 1e4, 1e5, np.inf], labels=["under $10k traded", "$10k to $100k", "over $100k"])
        res["by_volume"][name] = {f"{a} / {v}": report(g) for a, part in (("one", own["answers"] == 1), ("several", own["answers"] > 1)) for v, g in own[part].groupby(size[part], observed=True) if len(g) >= 40}
        third = own["surge"].rank(pct=True)
        res["words_alone"][name] = {k: {"contracts": int(m.sum()), "mean_price": round(float(own.loc[m, "price"].mean()), 3), "happened": round(float(own.loc[m, "outcome"].mean()), 3), "price_minus_outcome": interval((own["price"] - own["outcome"])[m].to_numpy(), own["event"][m].to_numpy())}
                                    for k, m in (("talks about it less than usual", third <= 1 / 3), ("about the same", (third > 1 / 3) & (third <= 2 / 3)), ("more than usual", third > 2 / 3))}
    (a.out / "trump_actions.json").write_text(json.dumps(res, indent=1))
    q.drop(columns=["words"]).to_parquet(a.out / "trump_action_rows.parquet", index=False)
    for name in MOMENTS:
        print(name, json.dumps(res["his_actions"][name]))
        for k, v in res["words_alone"][name].items():
            print("   ", k, v)
    for name in MOMENTS:
        print("insults and praise", name, json.dumps(res["insults_and_praise"][name]))
    for part in ("by_volume", "by_year", "by_answers", "by_kind"):
        for name in MOMENTS:
            for k, v in res[part][name].items():
                w = v.get("recalibrated", {}).get("gain_over_price")
                print(name, "|", k, v["contracts"], v["events"], "price", v["mean_price"], "happened", v["happened"], v["price_minus_outcome"], "gain", w, "| open", (v.get("open_questions") or {}).get("contracts"), (v.get("open_questions") or {}).get("price_minus_outcome"))


if __name__ == "__main__":
    main()
