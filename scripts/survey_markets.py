"""Which other markets could the project's methods be tested on? Counts public contracts on what people say or post.

Usage: PYTHONPATH=src python scripts/survey_markets.py OUT.json      (public listings only, no account, no bets)
"""
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from slf.markets.pull import GAMMA, KALSHI, get_json, kalshi_events

SAY = re.compile(r"\b(say|says|said|mention|mentions|mentioned|word|words|speech|speak|speaks|speaking|tweet|tweets|post|posts|address|remarks)\b", re.I)
POLY = {"mention-markets", "tweets-markets", "tweet-markets", "earnings-calls", "earnings", "speeches", "truth-social", "elon-tweets", "press-briefing", "fed", "podcast"}


def who(title: str) -> str:
    """The speaker in "What will X say ..." or "X # tweets ...", or the title with dates and numbers taken out."""
    for rx in (r"^(?:what|which words?|who|how many times|how many|what words) will (.+?) (?:say|mention|name|post|tweet)", r"^will (.+?) (?:say|mention|post|tweet)", r"^(.+?) (?:# (?:of )?(?:tweets|truth social posts|posts))",
               r"^(.+?) (?:earnings call|mentions?)\b"):
        m = re.search(rx, title.strip(), re.I)
        if m:
            return re.sub(r"\s+", " ", m.group(1)).strip()[:50] + (" [posts]" if re.search(r"tweet|post", title, re.I) else "")
    return "other: " + re.sub(r"[\d$,.]+|\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", "", title, flags=re.I).strip()[:45]


def kalshi() -> dict:
    series = {}
    for cat in ("Mentions", "Politics", "Companies", "Economics", "Entertainment", "Social", None):
        r = get_json(f"{KALSHI}/series", {"category": cat} if cat else None) or {}
        for s in r.get("series") or []:
            if s.get("category") == "Mentions" or SAY.search(s.get("title", "")) or "MENTION" in s["ticker"]:
                series[s["ticker"]] = s

    def count(t):
        try:
            ev = kalshi_events(t)
        except Exception as e:  # one broken series must not stop the survey
            return t, {"error": str(e)[:80]}
        ms = [m for e in ev for m in e.get("markets") or []]
        close = sorted(str(m.get("close_time"))[:10] for m in ms)
        return t, {"title": series[t].get("title"), "category": series[t].get("category"), "events": len(ev), "contracts": len(ms), "settled": sum(str(m.get("result")) in ("yes", "no") for m in ms),
                   "open": sum(str(m.get("status")) in ("active", "open") for m in ms), "volume": round(sum(float(m.get("volume") or m.get("volume_fp") or 0) for m in ms)), "first": close[0] if close else None, "last": close[-1] if close else None}

    with ThreadPoolExecutor(4) as ex:
        return dict(ex.map(count, series))


def polymarket() -> dict:
    seen = {}
    for tag in sorted(POLY):
        for closed in ("true", "false"):
            for offset in range(0, 20000, 100):
                page = get_json(f"{GAMMA}/events", {"tag_slug": tag, "closed": closed, "limit": 100, "offset": offset, "order": "id", "ascending": "true"}) or []
                for e in page:
                    seen.setdefault(str(e["id"]), {**e, "tag": tag})
                if len(page) < 100:
                    break
    out = defaultdict(lambda: {"events": 0, "contracts": 0, "open_events": 0, "volume": 0.0, "first": "9999", "last": "", "tags": set(), "example": ""})
    for e in seen.values():
        t = str(e.get("title") or "")
        if not SAY.search(t):
            continue
        g = out[who(t)]
        g["events"] += 1
        g["contracts"] += len(e.get("markets") or [])
        g["open_events"] += not e.get("closed")
        g["volume"] += float(e.get("volume") or 0)
        d = str(e.get("endDate") or "")[:10]
        g["first"], g["last"] = min(g["first"], d or "9999"), max(g["last"], d)
        g["tags"].add(e["tag"])
        g["example"] = t[:90]
    return {k: {**v, "volume": round(v["volume"]), "tags": sorted(v["tags"])} for k, v in out.items()}


if __name__ == "__main__":
    res = {"kalshi": kalshi(), "polymarket": polymarket()}
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    k = [(v["settled"], v["events"], v["open"], v["volume"], v["last"], t, v["title"]) for t, v in res["kalshi"].items() if "error" not in v and v["contracts"]]
    print("KALSHI", len(k), "series,", sum(x[0] for x in k), "settled contracts")
    for x in sorted(k, key=lambda x: -x[0])[:60]:
        print("%6d settled %4d ev %4d open $%d last %s %s | %s" % x)
    p = [(v["contracts"], v["events"], v["open_events"], v["volume"], v["last"], n) for n, v in res["polymarket"].items()]
    print("POLYMARKET", len(p), "groups,", sum(x[0] for x in p), "contracts")
    for x in sorted(p, reverse=True)[:50]:
        print("%6d contracts %4d ev %3d open $%d last %s | %s" % x)
