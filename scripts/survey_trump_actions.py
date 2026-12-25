"""Trump markets that are not about his words: which kinds exist, how often they settle yes, and how good their prices were.

Usage: PYTHONPATH=src python scripts/survey_trump_actions.py OUT.json      (public listings and prices, no account, no bets)
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from slf.markets.pull import GAMMA, KALSHI, get_json, kalshi_events, polymarket_prices, _loads

KINDS = [  # the first match counts
    ("his words", r"\b(say|says|said|mention|mentions|word|words|announcers)\b"),
    ("post counts", r"truth social|# (?:of )?(?:tweets|posts)|\btweets?\b|\bposts?\b"),
    ("approval and polls", r"approv|favorab|poll(?:s|ing)?\b|silver bulletin"),
    ("elections", r"\belect|\bwin\b|nominee|primary|electoral|popular vote|inaugurat|margin|swing state|ballot|debate|midterm|senate|house seat"),
    ("orders, pardons, vetoes", r"executive order|pardon|commut|veto|sign(?:s|ed)? |proclamation|emergency"),
    ("people in and out", r"cabinet|nominat|appoint|fire[sd]?\b|firing|resign|leave|out (?:as|by)|out of|confirm|replace|step down|secretary|chair\b|attorney general|director"),
    ("tariffs and trade", r"tariff|trade deal|trade war|import"),
    ("meetings, calls, travel", r"meet|visit|call\b|talk to|speak (?:to|with)|summit|travel|attend|handshake|golf"),
    ("war and foreign policy", r"strike|invade|war\b|ceasefire|military|troops|nuclear|iran|israel|gaza|hamas|russia|ukrain|putin|china|xi\b|taiwan|greenland|canada|panama|venezuela|maduro|cuba|nato|korea"),
    ("courts and investigations", r"court|indict|convict|guilty|trial|sentenc|jail|prison|lawsuit|sue[sd]?\b|impeach|epstein|judge|contempt"),
]


def kind(title: str) -> str:
    return next((k for k, rx in KINDS if re.search(rx, title, re.I)), "other")


def polymarket() -> pd.DataFrame:
    seen = {}
    for tag in ("trump", "trump-presidency", "trump-administration", "donald-trump", "trump-cabinet", "tariffs", "truth-social"):
        for closed in ("true", "false"):
            for offset in range(0, 20000, 100):
                page = get_json(f"{GAMMA}/events", {"tag_slug": tag, "closed": closed, "limit": 100, "offset": offset, "order": "id", "ascending": "true"}) or []
                seen.update({str(e["id"]): e for e in page})
                if len(page) < 100:
                    break
    rows = []
    for e in seen.values():
        title = str(e.get("title") or "")
        for m in e.get("markets") or []:
            names, prices, tokens = [str(x).lower() for x in _loads(m.get("outcomes"))], _loads(m.get("outcomePrices")), _loads(m.get("clobTokenIds"))
            q = str(m.get("question") or title)
            if not re.search(r"trump|white house|truth social|president\b", f"{title} {q}", re.I):
                continue
            yes = names.index("yes") if "yes" in names else None
            won = float(prices[yes]) if yes is not None and m.get("closed") and len(prices) > yes else None
            rows.append({"event": str(e["id"]), "title": title, "question": q, "kind": kind(title), "outcome": won if won in (0.0, 1.0) else None, "closed": bool(m.get("closed")), "volume": float(m.get("volume") or 0),
                         "token": tokens[yes] if yes is not None and len(tokens) > yes else None, "start": m.get("startDate") or m.get("createdAt"), "end": m.get("closedTime") or m.get("endDate")})
    d = pd.DataFrame(rows)
    for c in ("start", "end"):
        d[c] = pd.to_datetime(d[c], utc=True, errors="coerce", format="mixed")
    return d


def price_at(row, days):
    """Last price at least `days` before the market closed; it must exist for at least a day by then."""
    try:
        h = polymarket_prices(row["token"], int(row["start"].timestamp()), int(row["end"].timestamp()))
    except Exception:
        return [None] * len(days)
    out = []
    for d in days:
        t = row["end"].timestamp() - d * 86400
        p = [x for x in h if x["ts"] <= t]
        out.append(p[-1]["price"] if p and t - row["start"].timestamp() > 86400 else None)
    return out


if __name__ == "__main__":
    d = polymarket()
    k = {}
    for cat in ("Politics", "World", "Elections", "Companies", "Economics", "Social", None):
        for s in (get_json(f"{KALSHI}/series", {"category": cat} if cat else None) or {}).get("series") or []:
            if re.search(r"trump|white house|executive order|pardon|cabinet|potus|president", f"{s.get('title')} {s['ticker']}", re.I) and kind(str(s.get("title"))) != "his words" and "MENTION" not in s["ticker"]:
                k[s["ticker"]] = s

    def count(t):
        try:
            ev = kalshi_events(t)
            ms = [m for e in ev for m in e.get("markets") or []]
            return {"ticker": t, "title": k[t].get("title"), "kind": kind(f"{k[t].get('title')}"), "events": len(ev), "open": sum(str(m.get("status")) in ("active", "open") for m in ms), "volume": round(sum(float(m.get("volume") or m.get("volume_fp") or 0) for m in ms))}
        except Exception as e:
            return {"ticker": t, "error": str(e)[:80]}

    with ThreadPoolExecutor(4) as ex:
        kalshi = list(ex.map(count, k))
    res = {"kalshi": kalshi, "polymarket": {}}
    print("listed", len(d), "contracts", d["event"].nunique(), "events;", len(k), "Kalshi series", flush=True)
    settled = d[d["outcome"].notna() & d["token"].notna() & d["start"].notna() & d["end"].notna() & (d["volume"] >= 1000) & (d["end"] - d["start"] > pd.Timedelta(days=3))]
    pick = settled[settled["kind"] != "his words"].groupby("kind", group_keys=False).apply(lambda g: g.sample(min(len(g), 350), random_state=0), include_groups=True)
    days = (30, 7, 2, 1)
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        got = list(ex.map(lambda r: price_at(r, days), pick.to_dict("records")))
    for i, n in enumerate(days):
        pick[f"p{n}"] = pd.to_numeric(pd.Series([g[i] for g in got], index=pick.index), errors="coerce")
    print("prices", len(pick), round(time.time() - t0), "s", flush=True)
    for name, g in d.groupby("kind"):
        s, q = g[g["outcome"].notna()], pick[pick["kind"] == name]
        res["polymarket"][name] = {"events": int(g["event"].nunique()), "contracts": len(g), "open": int((~g["closed"]).sum()), "settled": len(s), "yes_share": round(float(s["outcome"].mean()), 3) if len(s) else None, "volume_m": round(g["volume"].sum() / 1e6, 1),
                                   "examples": g.sort_values("volume", ascending=False)["title"].drop_duplicates().head(4).tolist(), "recent": g.sort_values("end", ascending=False)["title"].drop_duplicates().head(4).tolist()}
        for n in days:
            x = q.dropna(subset=[f"p{n}"])
            if len(x) >= 30:
                base = x["outcome"].mean()
                mid = x[(x[f"p{n}"] > 0.1) & (x[f"p{n}"] < 0.9)]
                res["polymarket"][name][f"{n}d"] = {"n": len(x), "events": int(x["event"].nunique()), "brier": round(float(((x[f"p{n}"] - x["outcome"]) ** 2).mean()), 4), "brier_base_rate": round(float(base * (1 - base)), 4), "mean_price": round(float(x[f"p{n}"].mean()), 3), "yes": round(float(base), 3),
                                                    "open_question_share": round(len(mid) / len(x), 3), "mid_price": round(float(mid[f"p{n}"].mean()), 3) if len(mid) else None, "mid_yes": round(float(mid["outcome"].mean()), 3) if len(mid) else None}
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    pick.drop(columns=["token"]).to_parquet(sys.argv[1].replace(".json", ".parquet"), index=False)
    print("done")
