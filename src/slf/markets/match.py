"""Match a market event ("What will Trump say during his rally in Texas?") to the transcript it settles on."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from slf.markets.words import Counts, Term, make_term, tokens

PERIOD_SERIES = re.compile(r"MONTH|COMPANY|COUNTRY|NICKNAME|DURATION|TOPIC|TRUTH", re.I)
PERIOD_TITLE = re.compile(r"\b(?:this week|this month|next week|week of|before|by (?:the end|january|february|march|april|may|june|july|august|september|october|"
                          r"november|december)|in (?:january|february|march|april|may|june|july|august|september|october|november|december)|"
                          r"truth social|post|posts|tweet|how long|how many times|first)\b", re.I)
KIND = {"RALLY": r"rally|rallies|campaign", "PRESS_CONF": r"press conference|news conference|presser|briefing", "INTERVIEW": r"interview|podcast|60 minutes|rogan",
        "GAGGLE": r"gaggle|departure|arrival|reporters", "SPEECH": r"address|speech|state of the union|sotu|inaugurat"}
NOISE = set("what will trump say during his the in at on with and of a an for to from donald president s remarks mention mentions event live announcement scheduled".split())
STATES = {"tx": "texas", "oh": "ohio", "pa": "pennsylvania", "ny": "york", "nc": "carolina", "ga": "georgia", "ia": "iowa", "fl": "florida", "mi": "michigan", "az": "arizona"}


def event_day(row: pd.Series) -> Optional[str]:
    """The day the market is about, in US Eastern time: from the Kalshi ticker, the title, or the closing time."""
    m = re.search(r"-(\d\d)(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d\d)", str(row["event_id"]))
    if m:
        return pd.to_datetime(f"20{m.group(1)} {m.group(2)} {m.group(3)}", format="%Y %b %d").strftime("%Y-%m-%d")
    t = row["closes_at"]
    m = re.search(r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(\d{1,2})\b", str(row["event_title"]))
    if m and pd.notna(t):
        d = pd.to_datetime(f"{t.year} {m.group(1)} {m.group(2)}", format="%Y %B %d")
        return (d - pd.DateOffset(years=1) if d - t.tz_localize(None) > pd.Timedelta(days=90) else d).strftime("%Y-%m-%d")
    return t.tz_convert("America/New_York").strftime("%Y-%m-%d") if pd.notna(t) else None


def similarity(market_title: str, title: str, genre: str, n_words: int) -> float:
    a = {STATES.get(t, t) for t in tokens(market_title)} - NOISE
    b = set(tokens(title)) - NOISE
    s = 2.0 * len(a & b) / max(1, len(a))
    for g, rx in KIND.items():
        if re.search(rx, market_title, re.I):
            s += 1.0 if g == genre or re.search(rx, title, re.I) else -0.5
    return s + 0.25 * min(1.0, n_words / 5000)


def match_events(markets: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """One row per market event with the best transcript of that day (or the next, when only the date is known)."""
    m = markets[markets["outcome"].notna()]
    m = m[~m["event_id"].astype(str).str.contains(PERIOD_SERIES) & ~m["event_title"].astype(str).str.contains(PERIOD_TITLE)]
    by_day = events.groupby("day").indices
    rows = []
    for eid, g in m.groupby("event_id"):
        r = g.iloc[0]
        day = event_day(r)
        if day is None:
            continue
        cand = []
        for off, pen in ((0, 0.0), (1, 0.6), (-1, 0.8)):
            d = (pd.Timestamp(day) + pd.Timedelta(days=off)).strftime("%Y-%m-%d")
            for i in by_day.get(d, []):
                e = events.iloc[i]
                cand.append((similarity(r["event_title"], e["title"], e["genre"], e["n_words"]) - pen, int(i)))
        cand.sort(reverse=True)
        if cand:
            rows.append({"event_id": eid, "platform": r["platform"], "event_title": r["event_title"], "market_day": day, "event": cand[0][1],
                         "score": cand[0][0], "margin": cand[0][0] - (cand[1][0] if len(cand) > 1 else -1.0), "n_markets": len(g)})
    return pd.DataFrame(rows)


def attach(markets: pd.DataFrame, matched: pd.DataFrame, events: pd.DataFrame) -> Tuple[pd.DataFrame, List[Term]]:
    """Listed words of matched events with the label our transcript gives, and the settled outcome."""
    d = markets[markets["outcome"].notna()].merge(matched[["event_id", "event", "score", "margin"]], on="event_id")
    terms: Dict[str, Term] = {}
    for w in d["word"].astype(str):
        t = make_term(w)
        if t.aliases:
            terms.setdefault(t.key, t)
    d["key"] = [make_term(w).key for w in d["word"].astype(str)]
    d = d[d["key"].isin(terms)]
    counts = Counts(events["trump"], [f for t in terms.values() for f in t.forms])
    cache = {k: counts.of(t.forms) >= t.min_count for k, t in terms.items()}
    d["label"] = [int(cache[k][e]) for k, e in zip(d["key"], d["event"])]
    d["agree"] = (d["label"] == d["outcome"]).astype(float)
    d["event_agree"] = d.groupby("event_id")["agree"].transform("mean")
    return d.reset_index(drop=True), list(terms.values())


def resolve_ties(markets: pd.DataFrame, matched: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Agreement by match score, to choose a cut-off that keeps right matches."""
    d, _ = attach(markets, matched, events)
    d["bin"] = pd.cut(d["score"], [-5, 0, 0.5, 1, 1.5, 2, 5])
    return d.groupby("bin", observed=True).agg(events=("event_id", "nunique"), markets=("agree", "size"), agree=("agree", "mean"))


_ASK = re.compile(r"^(?:what|which words?|how many times) will (?:donald |president )?trump say(?: that)?\s*|^will (?:donald |president )?trump say [^?]*?(?= (?:during|at|in|on|before|with) )\s*", re.I)


def public_titles(matched: pd.DataFrame) -> Dict[int, str]:
    """What anyone could read about the event beforehand: the title of its most traded market, without the question around it.

    Transcript titles are written afterwards and can give away what happened, so forecasts that face a price use these."""
    out = {}
    for e, g in matched.groupby("event"):
        t = str(g.groupby("event_title")["volume"].sum().idxmax()).strip().rstrip("?")
        t = re.sub(r"\s+", " ", _ASK.sub("", t)).strip()
        out[int(e)] = f"Remarks {t}" if t else "Remarks"
    return out
