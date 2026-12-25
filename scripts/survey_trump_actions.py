"""Trump markets that are not about his words: which kinds exist and how often they settle yes.

Usage: PYTHONPATH=src python scripts/survey_trump_actions.py OUT.json      (public listings, no account, no bets; also writes OUT.parquet for slf.markets.actions)
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from slf.markets.pull import GAMMA, KALSHI, _loads, get_json, kalshi_events

KINDS = [  # the first match counts
    ("insults, praise, endorsements", r"insult|prais|nickname|endorse|apologi|mock|curse|swear|\bthank|dance|\bsing\b"),
    ("his companies", r"trump media|\btmtg\b|\bdjt\b|\$trump|world liberty|\bwlfi\b|trump (?:mobile|phone|coin|token|tower|organization)|truth social (?:launch|app|ipo)"),
    ("his words", r"\b(say|says|said|mention|mentions|word|words|announcers)\b"),
    ("post counts", r"truth social|# (?:of )?(?:tweets|posts)|\btweets?\b|\bposts?\b"),
    ("approval and polls", r"approv|favorab|poll(?:s|ing)?\b|silver bulletin"),
    ("elections", r"\belect|\bwins?\b|\bwon\b|kamala|harris|\bbiden\b|nominee|\d{3}-\d{3}|VP pick|running mate|primary|electoral|popular vote|inaugurat|margin|swing state|ballot|debate|midterm|senate|house seat"),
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
    for tag in ("trump", "trump-presidency", "donald-trump", "trump-cabinet", "tariffs", "truth-social"):
        for closed in ("true", "false"):
            ids = {}
            for ascending in ("true", "false"):  # the site stops at 2,100 events, so read from both ends
                offset = 0
                while True:
                    page = get_json(f"{GAMMA}/events", {"tag_slug": tag, "closed": closed, "limit": 100, "offset": offset, "order": "id", "ascending": ascending}) or []
                    ids.setdefault(ascending, set()).update(str(e["id"]) for e in page)
                    seen.update({str(e["id"]): e for e in page})
                    offset += len(page)
                    if not page:
                        break
            print(tag, closed, len(ids["true"] | ids["false"]), "events", "complete" if ids["true"] & ids["false"] or not ids["true"] else "GAP IN THE MIDDLE", flush=True)
    rows = []
    for e in seen.values():
        title = str(e.get("title") or "")
        for m in e.get("markets") or []:
            names, prices, tokens = [str(x).lower() for x in _loads(m.get("outcomes"))], _loads(m.get("outcomePrices")), _loads(m.get("clobTokenIds"))
            q = str(m.get("question") or title)
            if not re.search(r"trump|white house|truth social", f"{title} {q}", re.I):
                continue
            yes = names.index("yes") if "yes" in names else None
            won = float(prices[yes]) if yes is not None and m.get("closed") and len(prices) > yes else None
            rows.append({"uid": str(m["id"]), "event": str(e["id"]), "title": title, "question": q, "kind": kind(title), "outcome": won if won in (0.0, 1.0) else None, "closed": bool(m.get("closed")), "volume": float(m.get("volume") or 0),
                         "token": tokens[yes] if yes is not None and len(tokens) > yes else None, "start": m.get("startDate") or m.get("createdAt"), "end": m.get("closedTime") or m.get("endDate"), "deadline": m.get("endDate") or e.get("endDate")})
    d = pd.DataFrame(rows)
    for c in ("start", "end", "deadline"):
        d[c] = pd.to_datetime(d[c], utc=True, errors="coerce", format="mixed")
    return d


if __name__ == "__main__":
    d = polymarket()
    d.to_parquet(sys.argv[1].replace(".json", ".parquet"), index=False)
    print("Polymarket", len(d), "contracts in", d["event"].nunique(), "events", flush=True)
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
    for name, g in d.groupby("kind"):
        s = g[g["outcome"].notna()]
        res["polymarket"][name] = {"events": int(g["event"].nunique()), "contracts": len(g), "open": int((~g["closed"]).sum()), "settled": len(s), "yes_share": round(float(s["outcome"].mean()), 3) if len(s) else None, "volume_m": round(g["volume"].sum() / 1e6, 1),
                                   "examples": g.sort_values("volume", ascending=False)["title"].drop_duplicates().head(4).tolist(), "open_examples": g[~g["closed"]].sort_values("volume", ascending=False)["title"].drop_duplicates().head(6).tolist()}
        print("PM", name, {k: v for k, v in res["polymarket"][name].items() if "examples" not in k}, flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
    t = pd.DataFrame([x for x in kalshi if "error" not in x])
    print(t.groupby("kind").agg(series=("ticker", "size"), events=("events", "sum"), open=("open", "sum")).to_string())
    print(t.sort_values("events", ascending=False).head(25)[["ticker", "events", "open", "kind"]].to_string(index=False))
