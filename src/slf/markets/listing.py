"""Do betting markets change what Trump says, or are listed words simply the words that fit the event?

Elkobi & Karell (2026) compare each listed word with a control word, before and after a market opens, and
find a jump of 13 to 27 points in the covered speech. This module runs the same comparison on words that
were "listed" in years when no market existed: a rule learned from real listings picks words for 2017-2020
events from information available before each event. A similar jump there cannot come from betting.

It also fits a forecast of "will he say it" on years without markets only, and asks whether listed words in
2025-2026 are said more often than unlisted words with the same forecast in the same speech.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from slf.markets.words import FEATURES, History, Term, clean_title, make_term, surface_forms, tokens

PRE = 14  # pre-event periods, as in the paper
STOP = set(
    "the a an and or but if so to of in on at for from by with as is are was were be been being am do does did done have has had having it its it's "
    "this that these those there here he she they them his her their him we us our you your yours i me my mine who whom whose which what when where why how "
    "not no nor yes all any both each few more most other some such only own same than too very can could will would shall should may might must just don't "
    "doesn't didn't isn't aren't wasn't weren't won't wouldn't couldn't can't i'm i've i'll i'd we're we've we'll you're you've they're they've he's she's "
    "that's what's let's about into over after before between out up down off again then once because while during through also even ever never always much many "
    "really actually going gonna got get gets getting go goes went gone come came coming know knew known think thought say said says saying tell told like right "
    "well okay ok thank thanks please want wanted good great big very lot lots thing things people one two three four five six seven eight nine ten first last "
    "new old time times year years day days today back way ways make made making take took taken look looking see saw seen put give gave given call called "
    "something everything nothing somebody everybody nobody anybody anything guy guys mr mrs sir oh uh um applause laughter inaudible audience members member".split()
)


# ---------------------------------------------------------------- candidate words


def vocabulary(events: pd.DataFrame, min_docs: int = 12, max_bigrams: int = 1500) -> List[Term]:
    """Content words and capitalised two-word names that Trump used in at least `min_docs` appearances."""
    uni: Counter = Counter()
    bi: Counter = Counter()
    name = re.compile(r"\b([A-Z][a-z]+)\s([A-Z][a-z]+)\b")
    for text in events["trump"]:
        uni.update({t for t in tokens(text) if len(t) >= 3 and "'" not in t and t not in STOP and not t.isdigit()})
        bi.update({f"{a} {b}".lower() for a, b in name.findall(text) if a.lower() not in STOP and b.lower() not in STOP})
    words = [w for w, n in uni.items() if n >= min_docs]
    plural = {f for w in words for f in surface_forms(w)[1:]}
    words = [w for w in words if w not in plural]
    words += [w for w, n in bi.most_common(max_bigrams) if n >= min_docs]
    return [Term(w, [w]) for w in words]


def candidate_table(h: History, at: np.ndarray, min_prior: int = 3, window: int = 200, keep: float = 1.0, seed: int = 0) -> pd.DataFrame:
    """All (event, term) pairs that could have been listed: used in the last 200 appearances, or named in the title.

    `keep` below 1 returns a random share of them."""
    parts, rng = [], np.random.default_rng(seed)
    for k, t in enumerate(h.terms):
        said = h.said(t)
        cs = np.concatenate([[0.0], np.cumsum(said)])
        hi = h.start[at]
        ok = (cs[hi] - cs[np.maximum(0, hi - window)] >= min_prior) | (h.title_counts.of(t.forms)[at] > 0)
        sel = at[ok & (rng.random(len(at)) < keep)] if keep < 1 else at[ok]
        if len(sel):
            x = h.features(t, sel)
            parts.append(pd.DataFrame(x, columns=FEATURES).assign(event=sel, term=k, y=said[sel]))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------- models


def fit_boosted(x: np.ndarray, y: np.ndarray, w: Optional[np.ndarray] = None, seed: int = 0) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=60,
                                          l2_regularization=1.0, early_stopping=False, random_state=seed).fit(x, y, sample_weight=w)


def draw_listing(cand: pd.DataFrame, model: Any, per_event: Sequence[int], rng: np.random.Generator) -> pd.DataFrame:
    """Pick words for each event with the learned rule: weighted draws without replacement by the model's odds."""
    p = np.clip(model.predict_proba(cand[FEATURES].to_numpy())[:, 1], 1e-9, 1 - 1e-6)
    cand = cand.assign(key=np.log(p / (1 - p)) + rng.gumbel(size=len(cand)))
    sizes = {e: int(rng.choice(per_event)) for e in sorted(cand["event"].unique())}
    ranked = cand.sort_values("key", ascending=False)
    return ranked[ranked.groupby("event").cumcount() < ranked["event"].map(sizes)].drop(columns="key").reset_index(drop=True)


# ---------------------------------------------------------------- control words


def off_contract_forms(h: History, vocab: Sequence[str]) -> Dict[str, List[str]]:
    """Other forms of the same word that a contract would not pay on (tariff -> tariffed), by shared stem."""
    from nltk.stem.snowball import SnowballStemmer

    stem = SnowballStemmer("english").stem
    demonyms = {"china": "chinese", "russia": "russian", "ukraine": "ukrainian", "iran": "iranian", "israel": "israeli", "mexico": "mexican", "canada": "canadian",
                "japan": "japanese", "korea": "korean", "germany": "german", "france": "french", "europe": "european", "america": "american", "poland": "polish",
                "india": "indian", "syria": "syrian", "turkey": "turkish", "italy": "italian", "venezuela": "venezuelan", "cuba": "cuban", "democrat": "democratic"}
    groups = defaultdict(list)
    for w in vocab:
        groups[stem(w)].append(w)
    out = {}
    for t in h.terms:
        if len(t.aliases) != 1 or " " in t.aliases[0]:
            continue
        a, paid = t.aliases[0], set(t.forms)
        forms = [w for w in groups[stem(a)] if w not in paid and w[:3] == a[:3]]
        forms += [demonyms[a]] if a in demonyms else []
        if forms:
            out[t.key] = sorted(set(forms) - paid)
    return out


class Substitutes:
    """The paper's other control: the word BERT finds most likely in the last ten sentences that used the listed word."""

    def __init__(self, events: pd.DataFrame, start: np.ndarray, batch: int = 32) -> None:
        import torch
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch, self.batch = torch, batch * (8 if self.device == "cuda" else 1)
        self.tok = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
        self.model = AutoModelForMaskedLM.from_pretrained("google-bert/bert-base-uncased").eval().to(self.device)
        self.texts, self.start = events["trump"].tolist(), start
        self.words = self.tok.convert_ids_to_tokens(range(len(self.tok)))

    def contexts(self, t: Term, event: int, k: int = 10, side: int = 220) -> List[str]:
        rx = re.compile(r"\b(?:" + "|".join(re.escape(f) for f in sorted(t.forms, key=len, reverse=True)) + r")\b", re.I)
        out: List[str] = []
        for e in range(int(self.start[event]) - 1, max(-1, int(self.start[event]) - 400), -1):
            text = self.texts[e]
            for m in reversed(list(rx.finditer(text))):
                out.append(text[max(0, m.start() - side) : m.start()] + self.tok.mask_token + text[m.end() : m.end() + side])
                if len(out) == k:
                    return out
        return out

    def __call__(self, pairs: Sequence[Tuple[Term, int]], banned: Mapping[int, set]) -> List[Optional[str]]:
        ctx, owner = [], []
        for i, (t, e) in enumerate(pairs):
            c = self.contexts(t, e)
            ctx += c
            owner += [i] * len(c)
        order = np.argsort([len(c) for c in ctx])
        top: List[Dict[int, float]] = [defaultdict(float) for _ in pairs]
        for s in range(0, len(ctx), self.batch):
            idx = order[s : s + self.batch]
            enc = self.tok([ctx[i] for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=192).to(self.device)
            mask = enc["input_ids"] == self.tok.mask_token_id
            with self.torch.inference_mode():  # word scores at the mask only: for all positions they take gigabytes
                at_mask = self.model.bert(**enc).last_hidden_state[self.torch.arange(len(idx)), mask.int().argmax(1)]
                p, j = self.model.cls(at_mask).softmax(-1).topk(50)
            for i, ok, ws, ps in zip(idx, mask.any(1).tolist(), j.tolist(), p.tolist()):
                for a, b in zip(ws, ps) if ok else ():
                    top[owner[i]][a] += b
        out: List[Optional[str]] = []
        for i, (t, e) in enumerate(pairs):
            bad = set(t.forms) | {w for a in t.aliases for w in a.split()} | banned.get(e, set())
            best = next((self.words[a] for a, _ in sorted(top[i].items(), key=lambda kv: -kv[1])
                         if self.words[a].isalpha() and len(self.words[a]) >= 3 and self.words[a] not in STOP and self.words[a] not in bad), None)
            out.append(best)
        return out


# ---------------------------------------------------------------- the comparison


def pre_and_window(said: np.ndarray, start: int, event: int) -> Tuple[float, float, int]:
    lo = max(0, start - PRE)
    return float(said[lo:start].mean()) if start > lo else np.nan, float(said[event]), start - lo


def did_rows(h: History, listed: pd.DataFrame, control: Sequence[Optional[Term]], other: Mapping[int, np.ndarray]) -> pd.DataFrame:
    """One row per listed word: use before and in the covered event, for the word and its control, and in the day's other events."""
    cache: Dict[str, np.ndarray] = {}

    def said(t: Term) -> np.ndarray:
        if t.key not in cache:
            cache[t.key] = h.said(t)
        return cache[t.key]

    rows = []
    for (e, k), c in zip(listed[["event", "term"]].to_numpy(int), control):
        if c is None:
            continue
        s, y, yc = int(h.start[e]), said(h.terms[k]), said(c)
        p1, w1, n = pre_and_window(y, s, e)
        p0, w0, _ = pre_and_window(yc, s, e)
        if n < 5:
            continue
        o = other.get(e, np.array([], dtype=int))
        rows.append({"event": e, "term": h.terms[k].key, "control": c.key, "pre": p1, "window": w1, "pre_c": p0, "window_c": w0,
                     "did": (w1 - p1) - (w0 - p0), "other": y[o].mean() if len(o) else np.nan, "other_c": yc[o].mean() if len(o) else np.nan})
    d = pd.DataFrame(rows)
    d["ddd"] = d["did"] - ((d["other"] - d["pre"]) - (d["other_c"] - d["pre_c"]))
    return d


def cluster_mean(x: np.ndarray, cluster: np.ndarray, n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    """Mean and 95% interval from resampling whole events."""
    ok = ~np.isnan(x)
    x, cluster = x[ok], cluster[ok]
    ids, inv = np.unique(cluster, return_inverse=True)
    s, n = np.bincount(inv, x), np.bincount(inv)
    pick = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    b = s[pick].sum(1) / n[pick].sum(1)
    return float(x.mean()), float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def same_day_others(events: pd.DataFrame, min_words: int = 0) -> Dict[int, np.ndarray]:
    out = {}
    for _, idx in events.groupby("day").groups.items():
        idx = np.asarray(idx)
        for e in idx:
            o = idx[(idx != e) & (events["n_words"].to_numpy()[idx] >= min_words)]
            if len(o):
                out[int(e)] = o
    return out
