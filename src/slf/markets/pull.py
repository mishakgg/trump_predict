"""Download settled "will Trump say X" markets from the public Polymarket and Kalshi APIs.

Read-only market data. Writes to --out:
  polymarket_events.jsonl.gz, kalshi_events.jsonl.gz   raw answers, kept so parsing can be redone
  markets.parquet                                      one row per market (see COLUMNS)
  prices.parquet                                       market_uid, ts (UTC seconds), price (0-1), bid, ask

Usage:
    python -m slf.markets.pull list   --out DIR
    python -m slf.markets.pull prices --out DIR [--max-minutes 60]
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

GAMMA = "https://gamma-api.polymarket.com"
PM_DATA = "https://data-api.polymarket.com/v2"
KALSHI = "https://api.elections.kalshi.com/trade-api/v2"
POLY_TAGS = ("mention-markets", "mentions", "trump-mentions")
COLUMNS = ["market_uid", "platform", "event_id", "event_title", "question", "word", "rules", "opened_at", "closes_at",
           "event_start", "outcome", "volume", "token_id", "series"]
_TRUMP = re.compile(r"\btrump\b", re.I)
_SAY = re.compile(r"\b(say|says|said|mention|mentions|mentioned)\b", re.I)
_local = threading.local()


def get_json(url: str, params: Optional[Mapping[str, Any]] = None, tries: int = 6) -> Any:
    """GET with backoff. Returns None for 404 and for 400 (Polymarket answers 400 past the last page)."""
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "slf-research/0.1 (academic speech forecasting)"
    for i in range(tries):
        try:
            r = _local.s.get(url, params=params, timeout=30)
            if r.status_code in (400, 404, 422):
                return None
            if r.status_code == 429 or r.status_code >= 500:
                raise requests.HTTPError(str(r.status_code))
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            if i == tries - 1:
                raise
            logger.debug("retry %s: %s", url, e)
            time.sleep(min(30.0, 1.5 * 2**i))


def _dump(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _loads(x: Any) -> List[Any]:
    """Gamma sends some lists as JSON strings."""
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return []
    return list(x or [])


# ---------------------------------------------------------------- Polymarket


def polymarket_events() -> List[Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    for tag in POLY_TAGS:
        n0 = len(seen)
        for closed in ("true", "false"):
            for offset in range(0, 20000, 100):
                page = get_json(f"{GAMMA}/events", {"tag_slug": tag, "closed": closed, "limit": 100, "offset": offset,
                                                    "order": "id", "ascending": "true"})
                for e in page or []:
                    seen[str(e["id"])] = e
                if not page or len(page) < 100:
                    break
        logger.info("polymarket tag %s: +%d events", tag, len(seen) - n0)
    return list(seen.values())


def is_trump_event(title: str) -> bool:
    return bool(_TRUMP.search(title) and _SAY.search(title))


def polymarket_rows(events: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for e in events:
        if not is_trump_event(str(e.get("title", ""))):
            continue
        for m in e.get("markets") or []:
            names, prices, tokens = (_loads(m.get(k)) for k in ("outcomes", "outcomePrices", "clobTokenIds"))
            yes = next((i for i, n in enumerate(names) if str(n).lower() == "yes"), None)
            outcome = None
            if yes is not None and m.get("closed") and len(prices) > yes:
                p = float(prices[yes])
                outcome = 1 if p > 0.99 else 0 if p < 0.01 else None  # 0.5 means a refunded market
            rows.append({
                "market_uid": f"pm_{m['id']}", "platform": "polymarket", "event_id": str(e["id"]), "event_title": e.get("title"),
                "question": m.get("question"), "word": m.get("groupItemTitle") or m.get("question"),
                "rules": m.get("description") or e.get("description"),
                "opened_at": m.get("startDate") or m.get("createdAt"), "closes_at": m.get("closedTime") or m.get("endDate"),
                "event_start": e.get("endDate"), "outcome": outcome, "volume": float(m.get("volume") or 0.0),
                "token_id": str(tokens[yes]) if yes is not None and len(tokens) > yes else None, "series": e.get("seriesSlug"),
            })
    return rows


def polymarket_prices(token_id: str, opened: int, closed: int) -> List[Dict[str, Any]]:
    """Whole life at 3-hour steps, the finest step kept forever, plus 30-minute steps for the last days (kept about 90 days).

    A point is stamped with the start of its step but holds the step's last price, so `ts` here is the step's end.
    Steps that end after the market closed are dropped, and so is the zero-width "as of now" point.
    """
    out: Dict[int, float] = {}
    recent = closed > time.time() - 85 * 86400
    windows = [{"interval": "max", "bucket_seconds": 10800}]
    if recent:
        end = closed // 1800 * 1800 + 1800
        windows.append({"start": max(opened // 1800 * 1800, end - 14 * 86400), "end": end, "bucket_seconds": 1800})
    for w in windows:
        cursor = None
        for _ in range(50):
            r = get_json(f"{PM_DATA}/prices-history", {"token_id": token_id, **w, **({"cursor": cursor} if cursor else {})}) or {}
            for x in r.get("data") or []:
                width = int(x.get("resolution_seconds") or 0)
                ts = int(x["timestamp"]) + width
                if width and ts <= closed + 1800:
                    out[ts] = float(x["price"])
            cursor = (r.get("pagination") or {}).get("next_cursor")
            if not cursor:
                break
    return [{"ts": t, "price": p, "bid": None, "ask": None} for t, p in sorted(out.items())]


# ---------------------------------------------------------------- Kalshi


def kalshi_series() -> List[Dict[str, Any]]:
    out = {}
    for cat in ("Mentions", "Politics", None):
        r = get_json(f"{KALSHI}/series", {"category": cat} if cat else None) or {}
        for s in r.get("series") or []:
            if "TRUMP" in s["ticker"].upper() and (_SAY.search(s.get("title", "")) or "MENTION" in s["ticker"] or "SAY" in s["ticker"]):
                out[s["ticker"]] = s
    return list(out.values())


def kalshi_events(series: str) -> List[Dict[str, Any]]:
    out, cursor = [], None
    while True:
        p = {"series_ticker": series, "with_nested_markets": "true", "limit": 200}
        if cursor:
            p["cursor"] = cursor
        r = get_json(f"{KALSHI}/events", p) or {}
        out += r.get("events") or []
        cursor = r.get("cursor")
        if not cursor:
            return out


def kalshi_markets(event: str) -> List[Dict[str, Any]]:
    """Older settled markets can be missing from the nested list; ask for them by event, live then archived."""
    for path in ("markets", "historical/markets"):
        r = get_json(f"{KALSHI}/{path}", {"event_ticker": event, "limit": 1000}) or {}
        if r.get("markets"):
            return r["markets"]
    return []


def kalshi_rows(events: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for e in events:
        for m in e.get("markets") or []:
            strike = m.get("custom_strike") or {}
            word = m.get("yes_sub_title") or next(iter(strike.values()), None) or m.get("subtitle")
            res = str(m.get("result") or "").lower()
            rows.append({
                "market_uid": f"ks_{m['ticker']}", "platform": "kalshi", "event_id": e["event_ticker"], "event_title": e.get("title"),
                "question": m.get("title"), "word": word, "rules": m.get("rules_primary"), "opened_at": m.get("open_time"),
                "closes_at": m.get("close_time"), "event_start": m.get("occurrence_datetime") or m.get("expected_expiration_time"),
                "outcome": {"yes": 1, "no": 0}.get(res), "volume": float(m.get("volume") or m.get("volume_fp") or 0.0),
                "token_id": m["ticker"], "series": e.get("series_ticker"),
            })
    return rows


def _dollars(d: Optional[Mapping[str, Any]], key: str = "close") -> Optional[float]:
    """Kalshi quotes `close_dollars` (text), or `close`: whole cents from the live address, dollars as text from the historical one."""
    d = d or {}
    if d.get(f"{key}_dollars") is not None:
        return float(d[f"{key}_dollars"])
    v = d.get(key)
    if v is None:
        return None
    return float(v) if isinstance(v, str) or (isinstance(v, float) and not v.is_integer()) else v / 100


def kalshi_prices(series: str, ticker: str, start: int, end: int) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    step = 4900 * 3600  # the API caps the number of candles per call
    for s in range(start, end, step):
        q = {"start_ts": s, "end_ts": min(end, s + step), "period_interval": 60}
        r = (get_json(f"{KALSHI}/series/{series}/markets/{ticker}/candlesticks", q)
             or get_json(f"{KALSHI}/historical/markets/{ticker}/candlesticks", q) or {})
        for c in r.get("candlesticks") or []:
            out.append({"ts": int(c["end_period_ts"]), "price": _dollars(c.get("price")), "bid": _dollars(c.get("yes_bid")), "ask": _dollars(c.get("yes_ask"))})
    return out


# ---------------------------------------------------------------- commands


def run_list(out: Path) -> pd.DataFrame:
    pm = polymarket_events()
    _dump(out / "polymarket_events.jsonl.gz", pm)
    ks: List[Dict[str, Any]] = []
    for s in kalshi_series():
        evs = kalshi_events(s["ticker"])
        for e in evs:
            if not e.get("markets"):
                e["markets"] = kalshi_markets(e["event_ticker"])
        logger.info("kalshi %-22s %-60s events %4d markets %5d", s["ticker"], s.get("title", "")[:60], len(evs), sum(len(e["markets"]) for e in evs))
        ks += evs
    _dump(out / "kalshi_events.jsonl.gz", ks)
    df = pd.DataFrame(polymarket_rows(pm) + kalshi_rows(ks), columns=COLUMNS).drop_duplicates("market_uid")
    for c in ("opened_at", "closes_at", "event_start"):
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce", format="mixed")
    df.to_parquet(out / "markets.parquet", index=False)
    for p, d in df.groupby("platform"):
        s = d[d.outcome.notna()]
        print(f"{p}: {len(d)} markets, {d.event_id.nunique()} events, settled {len(s)}, yes rate {s.outcome.mean():.3f}, "
              f"{d.opened_at.min():%Y-%m-%d} to {d.closes_at.max():%Y-%m-%d}, volume {d.volume.sum():,.0f}")
    return df


def run_prices(out: Path, max_minutes: float, workers: int = 16) -> None:
    df = pd.read_parquet(out / "markets.parquet")
    df = df[df.outcome.notna() & df.token_id.notna()]
    path, t0 = out / "prices.parquet", time.time()
    old = pd.read_parquet(path) if path.exists() else None
    done_path = out / "prices_done.json"
    done = set(json.loads(done_path.read_text())) if done_path.exists() else set()
    todo = [r for r in df.to_dict("records") if r["market_uid"] not in done]
    matched = {u for f in out.glob("matched_markets_*.parquet") for u in pd.read_parquet(f, columns=["market_uid"])["market_uid"]}
    todo.sort(key=lambda r: (r["market_uid"] in matched, r["closes_at"]), reverse=True)  # markets with a transcript first, then the newest
    logger.info("prices: %d done, %d to do, %d of them with a transcript", len(done), len(todo), sum(r["market_uid"] in matched for r in todo))

    failed: List[str] = []

    def one(r: Mapping[str, Any]) -> List[Dict[str, Any]]:
        try:
            return fetch(r)
        except requests.RequestException as e:
            failed.append(r["market_uid"])
            if len(failed) > 200:
                raise
            logger.warning("%s: %s", r["market_uid"], e)
            return []

    def fetch(r: Mapping[str, Any]) -> List[Dict[str, Any]]:
        a, b = int(r["opened_at"].timestamp()), int(r["closes_at"].timestamp())
        if r["platform"] == "polymarket":
            rows = polymarket_prices(r["token_id"], a, b)
        else:
            rows = kalshi_prices(r["series"], r["token_id"], a, b + 3600)
        return [{"market_uid": r["market_uid"], **x} for x in rows]

    frames = [old] if old is not None else []
    for i in range(0, len(todo), 400):
        if time.time() - t0 > max_minutes * 60:
            logger.info("time limit reached; rerun to continue")
            break
        batch = todo[i : i + 400]
        with ThreadPoolExecutor(workers) as ex:
            got = list(ex.map(one, batch))
        rows = [x for g in got for x in g]
        if rows:
            frames.append(pd.DataFrame(rows).astype({"price": "float64", "bid": "float64", "ask": "float64"}))
        done |= {r["market_uid"] for r in batch} - set(failed)
        pd.concat(frames).to_parquet(path, index=False)
        done_path.write_text(json.dumps(sorted(done)))
        logger.info("prices %d/%d, empty in this batch %d, %.0fs", len(done), len(df), sum(not g for g in got), time.time() - t0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["list", "prices"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--max-minutes", type=float, default=90)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run_list(a.out) if a.command == "list" else run_prices(a.out, a.max_minutes)


if __name__ == "__main__":
    main()
