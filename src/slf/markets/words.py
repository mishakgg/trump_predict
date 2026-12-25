"""Events, contract words and what was known about a word before an event.

An event is one spoken appearance. Every feature of a (word, event) pair uses only earlier days, except
the event's own type and title, which are announced beforehand.
"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_COUNT = re.compile(r"\(?\b(\d+)\s*\+?\s*(?:or more\s+)?times\)?|\((\d+)\+\)", re.I)
FEATURES = ["last14", "last60", "genre100", "all_prior", "per1k_last14", "news1", "news7", "news60", "posts1", "posts7",
            "posts60", "title_has", "title_sim", "genre_len", "similar20"]


def tokens(text: str) -> List[str]:
    return _TOKEN.findall(str(text).lower().replace("\u2019", "'").replace("\u2018", "'"))


def parse_word(word: str) -> Tuple[List[str], int]:
    """'Oil / Gas / Gasoline' -> three aliases; 'Iran (5+ times)' -> min count 5."""
    m = _COUNT.search(word)
    n = int(m.group(1) or m.group(2)) if m else 1
    parts = re.split(r"\s*/\s*|\s+or\s+", _COUNT.sub("", word))
    out = [" ".join(tokens(p)) for p in parts]
    return list(dict.fromkeys(p for p in out if p)), max(1, n)


def surface_forms(alias: str) -> List[str]:
    """A contract pays on the word, its plural and its possessive."""
    last = alias.split()[-1]
    if last.endswith("'s"):
        return [alias]
    plural = alias[:-1] + "ies" if re.search(r"[^aeiou]y$", alias) else alias + ("es" if re.search(r"(s|x|z|ch|sh)$", alias) else "s")
    return list(dict.fromkeys([alias, plural, alias + "'s", plural + "'"]))


# ---------------------------------------------------------------- events


def load_events(paths: Iterable[Path]) -> pd.DataFrame:
    """One row per spoken appearance, in time order. `day` is the US Eastern date when the start time is known."""
    rows, seen = [], set()
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                x = json.loads(line)
                if x["genre"] == "TWITTER_DAILY" or x["doc_id"] in seen:
                    continue
                seen.add(x["doc_id"])
                turns = ast.literal_eval(x["turns"]) if isinstance(x["turns"], str) else x["turns"]
                other = "\n".join(t["text"] for t in turns if t["speaker"] != "TRUMP")
                exact = str(x["has_exact_time"]) == "True"
                ts = pd.Timestamp(x["speech_timestamp_utc"])
                day = ts.tz_convert("America/New_York").strftime("%Y-%m-%d") if exact else str(x["speech_date"])[:10]
                rows.append({"doc_id": x["doc_id"], "day": day, "ts": ts, "exact": exact, "genre": x["genre"], "title": x["title"],
                             "trump": x["trump_text"], "other": other,
                             "turns": [(t["speaker"] == "TRUMP", t["text"]) for t in turns]})
    df = pd.DataFrame(rows).sort_values(["day", "ts", "doc_id"]).reset_index(drop=True)
    df["n_words"] = [len(tokens(t)) for t in df["trump"]]
    return df


def clean_title(title: str) -> str:
    """Drop the parts of an archive title that say nothing about the topic."""
    t = re.sub(r"(?i)\b(and an exchange with reporters|in an exchange with reporters|the president's|remarks|campaign rally speech)\b", " ", title)
    t = re.sub(r"\([^)]*\)|[\u2014-]", " ", t)
    return re.sub(r"\s+", " ", t).strip(" .,")


# ---------------------------------------------------------------- counting


class Counts:
    """How often each phrase occurs in each document. Built once for a fixed phrase list."""

    def __init__(self, texts: Sequence[str], phrases: Iterable[str]) -> None:
        self.index = {p: i for i, p in enumerate(dict.fromkeys(phrases))}
        by_len: Dict[int, Dict[Tuple[str, ...], int]] = {}
        for p, i in self.index.items():
            k = tuple(p.split())
            by_len.setdefault(len(k), {})[k] = i
        r, c, v = [], [], []
        for d, text in enumerate(texts):
            toks, hits = tokens(text), {}
            for n, table in by_len.items():
                for j in range(len(toks) - n + 1):
                    i = table.get(tuple(toks[j : j + n]))
                    if i is not None:
                        hits[i] = hits.get(i, 0) + 1
            r += [d] * len(hits)
            c += hits.keys()
            v += hits.values()
        self.m = sparse.csr_matrix((v, (r, c)), shape=(len(texts), len(self.index)), dtype=np.float32).tocsc()

    def of(self, phrases: Iterable[str]) -> np.ndarray:
        """Total count per document of any of the phrases."""
        cols = [self.index[p] for p in phrases if p in self.index]
        return np.asarray(self.m[:, cols].sum(axis=1)).ravel() if cols else np.zeros(self.m.shape[0], dtype=np.float32)


@dataclass
class Term:
    key: str
    aliases: List[str]
    min_count: int = 1

    @property
    def forms(self) -> List[str]:
        return [f for a in self.aliases for f in surface_forms(a)]


def make_term(word: str) -> Term:
    aliases, n = parse_word(word)
    return Term(" / ".join(sorted(aliases)) + (f" ({n}+)" if n > 1 else ""), aliases, n)


# ---------------------------------------------------------------- features


class History:
    """What was known about a term before each event."""

    def __init__(self, events: pd.DataFrame, news: pd.DataFrame, posts: pd.DataFrame, terms: Sequence[Term], embed: Any = None) -> None:
        self.ev, self.terms = events, list(terms)
        forms = [f for t in self.terms for f in t.forms]
        self.speech = Counts(events["trump"], forms)
        self.titles = [clean_title(t) for t in events["title"]]
        self.title_counts = Counts(self.titles, forms)
        days = pd.date_range("2015-01-01", "2026-12-31").strftime("%Y-%m-%d")
        self.day_no = {d: i for i, d in enumerate(days)}
        self.news = self._daily(news["date_iso"], news["text"], forms, len(days))
        self.posts = self._daily(posts["created_at_utc"].str[:10], posts["text"], forms, len(days))
        self.ev_day = np.array([self.day_no[d] for d in events["day"]])
        # first event of the same day: only events before it are history
        self.start = np.searchsorted(self.ev_day, self.ev_day, side="left")
        self.words = events["n_words"].to_numpy(float)
        self.genres = events["genre"].to_numpy(str)
        self.embed_title = embed(self.titles) if embed else None
        self.embed_term = {t.key: v for t, v in zip(self.terms, embed([" ".join(t.aliases) for t in self.terms]))} if embed else {}
        self._same = {g: np.flatnonzero(self.genres == g) for g in set(self.genres)}
        self.similar = self._similar_events(20) if embed else None

    def _similar_events(self, k: int) -> np.ndarray:
        """For each event the `k` earlier ones with the most similar title, same type first: what did he say at events like this?"""
        out = np.full((len(self.ev), k), -1)
        for e in range(len(self.ev)):
            n = self.start[e]
            if n >= k:
                s = self.embed_title[:n] @ self.embed_title[e] + 0.1 * (self.genres[:n] == self.genres[e])
                out[e] = np.argpartition(-s, k - 1)[:k]
        return out

    def _daily(self, day: pd.Series, text: pd.Series, forms: Sequence[str], n_days: int) -> Counts:
        merged = [""] * n_days
        for d, t in text.groupby(day.to_numpy()).agg("\n".join).items():
            if d in self.day_no:
                merged[self.day_no[d]] = t
        return Counts(merged, forms)

    def said(self, t: Term) -> np.ndarray:
        return (self.speech.of(t.forms) >= t.min_count).astype(float)

    def features(self, t: Term, at: np.ndarray) -> np.ndarray:
        """Rows follow FEATURES for the events in `at`. Rates are shrunk to the all-time rate."""
        cnt, said = self.speech.of(t.forms), self.said(t)
        cs, cc, cw = (np.concatenate([[0.0], np.cumsum(x)]) for x in (said, cnt, self.words))
        hi = self.start[at]
        overall = (cs[hi] + 0.5) / (hi + 10.0)

        def rate(n: int, w: float) -> np.ndarray:
            lo = np.maximum(0, hi - n)
            return (cs[hi] - cs[lo] + w * overall) / (hi - lo + w)

        lo14 = np.maximum(0, hi - 14)
        per1k = 1000 * (cc[hi] - cc[lo14]) / np.maximum(1.0, cw[hi] - cw[lo14])
        g_rate, g_len = np.zeros(len(at)), np.zeros(len(at))
        for g in set(self.genres[at]):
            idx, sel = self._same[g], self.genres[at] == g
            pos = np.searchsorted(idx, hi[sel])
            s, w = (np.concatenate([[0.0], np.cumsum(x[idx])]) for x in (said, self.words))
            lo = np.maximum(0, pos - 100)
            g_rate[sel] = (s[pos] - s[lo] + 5 * overall[sel]) / (pos - lo + 5)
            g_len[sel] = np.log1p((w[pos] - w[lo]) / np.maximum(1, pos - lo))
        cols = [rate(14, 2.0), rate(60, 2.0), g_rate, overall, np.log1p(per1k)]
        d = self.ev_day[at]
        for src in (self.news, self.posts):
            cum = np.concatenate([[0.0], np.cumsum(src.of(t.forms))])
            for n in (1, 7, 60):
                cols.append(np.log1p((cum[d] - cum[np.maximum(0, d - n)]) / (1 if n < 60 else 8)))
        title = self.title_counts.of(t.forms)[at] > 0
        sim = self.embed_title[at] @ self.embed_term[t.key] if self.embed_term else np.zeros(len(at))
        like = overall if self.similar is None else np.where(self.similar[at, 0] >= 0, (said[self.similar[at]].sum(1) + 2 * overall) / (self.similar.shape[1] + 2), overall)
        cols += [title.astype(float), sim, g_len, like]
        return np.column_stack(cols)
