"""Construct hindsight-free train-derived keyword bank, forecasting tasks, and data_report.json.

CRITICAL LEAKAGE GUARANTEE:
The candidate keyword bank and `historical_base_rate` values are derived STRICTLY from
`sft_train.jsonl`. Neither `sft_val.jsonl` nor `eval_prospective.jsonl` is ever inspected
during keyword selection, alias grouping, or base-rate estimation.

Outputs:
- `data/processed/keyword_bank.json`
- `data/processed/keyword_tasks_train.jsonl`
- `data/processed/keyword_tasks_val.jsonl`
- `data/processed/keyword_tasks_test.jsonl`
- `data/processed/data_report.json`

Usage:
    python -m slf.data.keyword_tasks --raw-dir F:\\slf_cache\\raw
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import math
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd

from slf.config import CUTOFFS, ProjectPaths, REPLAY_FRACTIONS

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z]{3,}")
_RECENT_POSTS_BLOCK_RE = re.compile(
    r"\[RECENT_POSTS\]\s*(.*?)\s*\[/RECENT_POSTS\]", flags=re.S
)

# General English stopwords + generic spoken-speech discourse fillers (zero future/test peeking).
STOPWORDS: Set[str] = {
    # Standard English function words
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his",
    "from", "they", "say", "her", "she", "will", "one", "all", "would", "there",
    "their", "what", "out", "about", "who", "get", "which", "when", "make", "can",
    "like", "time", "just", "him", "know", "take", "into", "year", "your", "good",
    "some", "could", "them", "see", "other", "than", "then", "now", "look", "only",
    "come", "its", "over", "think", "also", "back", "after", "use", "two", "how",
    "our", "work", "first", "well", "way", "even", "new", "want", "because", "any",
    "these", "give", "day", "most", "was", "were", "been", "are", "has", "had",
    "did", "does", "doing", "done", "being", "having", "very", "much", "more",
    "many", "such", "here", "where", "why", "while", "before", "through", "between",
    "under", "again", "further", "once", "during", "both", "each", "few", "same",
    "own", "those", "down", "off", "above", "below", "should", "must", "might",
    "may", "shall", "without", "within", "against", "across", "around", "along",
    "still", "too", "yet", "ever", "never", "always", "often", "sometimes", "already",
    "almost", "enough", "quite", "rather", "really", "actually", "probably", "maybe",
    "perhaps", "however", "though", "although", "whether", "unless", "until", "since",
    # Contraction fragments & pronouns
    "don", "didn", "doesn", "won", "wouldn", "couldn", "shouldn", "isn", "aren",
    "wasn", "weren", "hasn", "haven", "hadn", "can", "cant", "ain", "let", "lets",
    "going", "gonna", "wanna", "gotta", "got", "getting", "gets", "put", "putting",
    "said", "says", "saying", "told", "tell", "telling", "talk", "talked", "talking",
    "ask", "asked", "asking", "called", "calling", "call", "came", "coming", "went",
    "gone", "made", "making", "took", "taking", "taken", "gave", "giving", "given",
    "seen", "saw", "looking", "looked", "looks", "thought", "thinking", "knew",
    "known", "knowing", "wanted", "wanting", "need", "needed", "needs", "used",
    "using", "try", "trying", "tried", "keep", "keeping", "kept", "start", "started",
    "starting", "stop", "stopped", "mean", "means", "meant", "seem", "seems", "seemed",
    "feel", "feels", "felt", "believe", "believes", "happen", "happened", "happening",
    "happens", "bring", "brought", "bringing", "leave", "left", "leaving", "stay",
    "live", "lived", "living", "move", "moved", "moving", "turn", "turned", "show",
    "showed", "shown", "hear", "heard", "hearing", "play", "played", "playing", "run",
    "running", "ran", "stand", "standing", "stood", "sit", "sitting", "sat", "set",
    "help", "helped", "helping", "work", "worked", "working", "works", "watch",
    "watching", "watched", "remember", "wait", "waiting", "guess", "suppose", "hope",
    "wish", "thank", "thanks", "thanked", "please", "welcome", "hello", "goodbye",
    # Generic spoken/speech/discourse fillers & ubiquitous boilerplate
    "applause", "laughter", "inaudible", "cheering", "cheers", "crowd", "booing",
    "people", "person", "persons", "country", "countries", "nation", "nations",
    "national", "america", "american", "americans", "united", "states", "state",
    "world", "president", "presidential", "donald", "trump", "white", "house",
    "great", "greatest", "better", "best", "worse", "worst", "big", "bigger",
    "biggest", "small", "smaller", "little", "large", "long", "longer", "short",
    "high", "higher", "highest", "low", "lower", "lowest", "old", "older", "young",
    "bad", "terrible", "horrible", "wonderful", "amazing", "incredible", "fantastic",
    "tremendous", "beautiful", "nice", "fine", "okay", "right", "wrong", "true",
    "false", "real", "sure", "clear", "hard", "easy", "fast", "quick", "full",
    "whole", "entire", "total", "different", "important", "special", "strong",
    "stronger", "strongest", "smart", "happy", "proud", "sad", "sorry", "crazy",
    "thing", "things", "stuff", "lot", "lots", "bit", "kind", "sort", "type",
    "part", "parts", "place", "places", "point", "points", "side", "end", "front",
    "top", "line", "fact", "case", "matter", "issue", "issues", "problem", "problems",
    "question", "questions", "answer", "answers", "story", "stories", "word", "words",
    "name", "names", "number", "numbers", "group", "groups", "family", "families",
    "friend", "friends", "man", "men", "woman", "women", "guy", "guys", "folks",
    "everybody", "everyone", "somebody", "someone", "nobody", "anyone", "anybody",
    "everything", "something", "nothing", "anything", "myself", "yourself", "himself",
    "herself", "itself", "ourselves", "themselves", "other", "others", "another",
    "today", "tonight", "tomorrow", "yesterday", "morning", "afternoon", "evening",
    "night", "week", "weeks", "month", "months", "years", "days", "hour", "hours",
    "minute", "minutes", "second", "seconds", "ago", "soon", "later", "early",
    "earlier", "late", "next", "last", "past", "future", "history", "historical",
    "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
    "ninety", "hundred", "hundreds", "thousand", "thousands", "million", "millions",
    "billion", "billions", "trillion", "trillions", "percent", "percentage", "half",
    "third", "fourth", "fifth", "couple", "several", "single", "double", "triple",
    "zero", "yes", "yeah", "yep", "nope", "hey", "wow", "whoa", "well", "look",
    "listen", "frankly", "honestly", "basically", "literally", "totally", "completely",
    "absolutely", "definitely", "certainly", "obviously", "especially", "particularly",
    "probably", "possibly", "exactly", "simply", "truly", "highly", "deeply", "greatly",
    "quickly", "slowly", "easily", "hardly", "nearly", "mostly", "mainly", "finally",
    "recently", "currently", "immediately", "together", "alone", "away", "forward",
    "ahead", "behind", "inside", "outside", "everywhere", "somewhere", "nowhere",
    "anywhere", "home", "room", "building", "city", "town", "area", "region",
    "money", "dollar", "dollars", "cost", "costs", "price", "prices", "deal", "deals",
    "plan", "plans", "program", "programs", "system", "systems", "level", "levels",
    "rate", "rates", "record", "records", "order", "power", "force", "change",
    "changes", "life", "lives", "hand", "hands", "head", "eyes", "face", "heart",
    "mind", "voice", "body", "stand", "care", "love", "loved", "loving", "hate",
    "like", "liked", "enjoy", "win", "winning", "won", "lose", "losing", "lost",
    "fight", "fighting", "fought", "pay", "paying", "paid", "spend", "spending",
    "spent", "buy", "buying", "bought", "sell", "selling", "sold", "build", "building",
    "built", "create", "created", "creating", "open", "opened", "opening", "close",
    "closed", "closing", "cut", "cutting", "save", "saved", "saving", "pass", "passed",
    "passing", "sign", "signed", "signing", "send", "sending", "sent", "hold", "held",
    "holding", "meet", "meeting", "met", "lead", "leading", "led", "leader", "leaders",
    "follow", "followed", "following", "support", "supported", "supporting", "agree",
    "agreed", "continue", "continued", "allow", "allowed", "include", "including",
    "included", "become", "became", "becoming", "remain", "check", "checked", "read",
    "reading", "write", "written", "wrote", "speak", "speaking", "spoke", "spoken",
    "speech", "remarks", "statement", "report", "reports", "paper", "papers", "book",
    "books", "letter", "letters", "list", "note", "sir", "ma'am", "gentlemen", "ladies",
    "gentleman", "lady", "honor", "honored", "grateful", "appreciate", "appreciated",
    "congratulations", "proud", "bless", "god", "amen", "every", "much", "many",
    "someone", "person", "people", "government", "administration", "office", "official",
    "officials", "department", "agency", "member", "members", "committee", "council",
    "board", "commission", "director", "secretary", "minister", "general", "chief",
    "chairman", "chair", "vice", "governor", "senator", "congressman", "representative",
    "mayor", "attorney", "ambassador", "colonel", "admiral", "captain", "judge",
    "justice", "doctor", "professor", "coach", "mr", "mrs", "ms", "dr", "jr", "sr",
    "january", "february", "march", "april", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "north", "south", "east", "west", "central",
    "middle", "northern", "southern", "eastern", "western", "around", "toward",
    "towards", "upon", "onto", "into", "from", "with", "about", "above", "below",
    "million", "billion", "percent", "chance", "reason", "result", "results",
    "moment", "period", "process", "action", "actions", "effort", "efforts",
    "decision", "decisions", "situation", "position", "condition", "conditions",
    "service", "services", "public", "private", "local", "global", "international",
    "foreign", "domestic", "major", "minor", "common", "general", "specific",
    "possible", "impossible", "likely", "unlikely", "certain", "available", "ready",
    "able", "unable", "willing", "free", "fair", "unfair", "safe", "unsafe", "clean",
    "dead", "alive", "rich", "poor", "sick", "healthy", "weak", "tough", "smart",
    "stupid", "dumb", "fake", "corrupt", "honest", "dishonest", "dangerous", "massive",
    "huge", "enormous", "historic", "extraordinary", "unbelievable", "phenomenal",
    "disastrous", "disaster", "catastrophe", "success", "successful", "failure",
    "failed", "failing", "victory", "respect", "respected", "believe", "believed",
    "stand", "stood", "protect", "protected", "protecting", "defend", "defending",
    "secure", "secured", "security", "freedom", "liberty", "dream", "dreams",
    "promise", "promised", "promises", "future", "generation", "generations",
    "community", "communities", "citizen", "citizens", "company", "companies",
    "business", "businesses", "industry", "industries", "market", "markets",
    "product", "products", "plant", "plants", "factory", "factories", "store", "stores",
    "center", "centers", "project", "projects", "team", "teams", "game", "games",
    "event", "events", "stage", "step", "steps", "move", "moves", "way", "ways",
    "run", "runs", "hit", "hits", "shot", "watch", "stand", "wait", "pick", "pull",
    "push", "drop", "dropped", "fall", "fell", "falling", "rise", "rising", "rose",
    "grow", "growing", "grew", "grown", "growth", "increase", "increased", "decrease",
    "reduce", "reduced", "reduction", "raise", "raised", "raising", "lower", "lowered",
    "lower", "lose", "loss", "gain", "gained", "return", "returned", "returning",
    "reach", "reached", "reaching", "break", "broke", "broken", "breaking", "fix",
    "fixed", "fixing", "solve", "solved", "solving", "finish", "finished", "complete",
    "completed", "miss", "missed", "missing", "forget", "forgot", "forgotten",
    "understand", "understood", "realize", "realized", "recognize", "recognized",
    "consider", "considered", "expect", "expected", "imagine", "suppose", "wonder",
    "decided", "decide", "choose", "chose", "chosen", "offer", "offered", "accept",
    "accepted", "refuse", "refused", "deny", "denied", "admit", "admitted", "claim",
    "claimed", "claims", "charge", "charged", "charges", "blame", "blamed", "attack",
    "attacked", "attacks", "destroy", "destroyed", "destroying", "kill", "killed",
    "killing", "die", "died", "dying", "death", "deaths", "hurt", "hurting", "burn",
    "burned", "burning", "steal", "stole", "stolen", "stealing", "cheat", "cheated",
    "cheating", "lie", "lied", "lies", "lying", "throw", "threw", "thrown", "walk",
    "walked", "walking", "drive", "driving", "drove", "fly", "flying", "flew", "wear",
    "wearing", "wore", "eat", "eating", "ate", "drink", "drinking", "sleep", "sleeping",
    "wake", "woke", "live", "lives", "stay", "stayed", "visit", "visited", "travel",
    "arrive", "arrived", "send", "deliver", "delivered", "receive", "received",
    "provide", "provided", "require", "required", "produce", "produced", "supply",
    "demand", "control", "controlled", "manage", "managed", "handle", "handled",
    "treat", "treated", "treating", "deal", "dealing", "dealt", "face", "faced",
    "facing", "join", "joined", "joining", "share", "shared", "sharing", "serve",
    "served", "serving", "represent", "representing", "elected", "running",
    "announced", "announce", "announcement", "mention", "mentioned", "explain",
    "explained", "describe", "described", "discuss", "discussed", "discussion",
    "negotiate", "negotiating", "negotiation", "negotiations", "agreement", "agreements",
    "relationship", "relationships", "partnership", "alliance", "allies", "ally",
    "enemy", "enemies", "opponent", "opponents", "friend", "friendly", "partner",
    "partners", "neighbor", "neighbors", "region", "regions", "territory",
    "campaign", "campaigns", "party", "parties", "political", "politics", "politician",
    "politicians", "policy", "policies", "law", "laws", "legal", "illegal", "rule",
    "rules", "regulation", "regulations", "bill", "bills", "act", "acts", "amendment",
    "constitution", "constitutional", "federal", "national", "local", "executive",
    "order", "orders", "court", "courts", "case", "cases", "trial", "right", "rights",
    "vote", "votes", "voted", "voting", "voter", "voters", "poll", "polls", "polling",
    "news", "press", "reporter", "reporters", "journalist", "journalists", "television",
    "network", "networks", "show", "shows", "interview", "interviews", "camera",
    "cameras", "microphone", "headline", "headlines", "article", "articles",
    "thousand", "hundred", "million", "billion", "actually", "literally", "somehow",
    "anyway", "besides", "instead", "otherwise", "therefore", "meanwhile", "furthermore",
    "moreover", "nevertheless", "nonetheless", "according", "regarding", "concerning",
    "including", "excluding", "following", "previous", "current", "recent", "modern",
    "traditional", "original", "official", "unofficial", "initial", "final", "ultimate",
    "primary", "secondary", "basic", "simple", "complex", "serious", "critical",
    "vital", "essential", "necessary", "important", "significant", "substantial",
    "dramatic", "tremendous", "remarkable", "unprecedented", "incredible", "extraordinary",
    # Additional generic spoken fillers, adverbs, verbs & non-topical words
    "pretty", "else", "far", "term", "terms", "times", "wants", "knows", "find", "found",
    "less", "ones", "anymore", "hell", "goes", "badly", "whatever", "idea", "ideas", "mine",
    "powerful", "comes", "gotten", "largest", "supposed", "interesting", "either", "least",
    "amount", "choice", "involved", "sense", "importantly", "beginning", "hopefully", "ended",
    "makes", "rid", "reasons", "course", "example", "pouring", "strongly", "seeing",
    "difference", "particular", "huh", "cannot", "takes", "beat", "form", "beyond", "sudden",
    "advantage", "rest", "loves", "essentially", "approved", "likes", "trouble", "ridiculous",
    "thrilled", "based", "shape", "add", "worry", "mess", "worth", "except", "terrific",
    "areas", "greater", "meaning", "expensive", "progress", "presidents", "boy", "son",
    "wife", "father", "john", "mike", "earth", "spirit", "human", "class", "air", "land",
    "street", "rebuild", "movement", "prime", "strength", "safety", "social", "credit",
    "cuts", "truth", "leadership", "equipment", "enforcement", "children", "cities", "plane",
    "fire", "car", "cars", "race", "health", "supreme", "joe",
}

# Remove high-value substantive political terms that shouldn't be filtered out as stopwords
_KEEP_POLITICAL_TERMS: Set[str] = {
    "tariff", "tariffs", "border", "borders", "immigration", "immigrant", "immigrants",
    "inflation", "economy", "economic", "jobs", "tax", "taxes", "energy", "oil", "gas",
    "coal", "nuclear", "military", "veterans", "police", "crime", "fentanyl", "cartel",
    "cartels", "deport", "deportation", "asylum", "wall", "sanctions", "nato", "china",
    "chinese", "russia", "russian", "ukraine", "ukrainian", "iran", "iranian", "israel",
    "israeli", "gaza", "hamas", "mexico", "mexican", "canada", "canadian", "europe",
    "european", "venezuela", "taiwan", "japan", "japanese", "india", "indian", "korea",
    "korean", "afghanistan", "syria", "iraq", "isis", "saudi", "cuba", "greenland",
    "panama", "biden", "obama", "harris", "pelosi", "schumer", "clinton", "putin",
    "zelensky", "zelenskyy", "netanyahu", "maduro", "democrat", "democrats", "democratic",
    "republican", "republicans", "congress", "senate", "senators", "fbi", "cia", "doj",
    "pentagon", "ice", "healthcare", "medicare", "medicaid", "obamacare", "abortion",
    "vaccine", "vaccines", "covid", "pandemic", "lockdown", "fauci", "election",
    "elections", "ballot", "ballots", "filibuster", "impeachment", "indictment",
    "manufacturing", "steel", "aluminum", "auto", "farmers", "agriculture", "housing",
    "mortgage", "interest", "debt", "deficit", "crypto", "bitcoin", "semiconductor",
    "chips", "tiktok", "twitter", "facebook", "cnn", "fox", "media", "climate", "solar",
    "wind", "electric", "drill", "pipeline", "keystone", "refinery", "opioid", "drugs",
    "prescription", "education", "school", "schools", "university", "universities",
    "campus", "transgender", "olympics", "space", "mars", "missile", "missiles",
    "submarine", "drone", "drones", "terrorist", "terrorists", "terrorism", "hostage",
    "hostages", "ceasefire", "peace", "war", "wars", "troops", "soldiers", "navy",
    "army", "marines", "musk", "elon", "vance", "rubio", "desantis", "pence", "newsom",
    "sanders", "warren", "cuomo", "whitmer", "walz", "kimmel", "maher", "epstein",
    "doge", "brics", "usmca", "nafta", "wto", "who", "unesco", "paris", "davos",
    "alaska", "california", "texas", "florida", "pennsylvania", "michigan", "wisconsin",
    "georgia", "arizona", "nevada", "ohio", "iowa", "virginia", "minnesota", "chicago",
    "detroit", "york", "washington", "miami", "jerusalem", "tehran", "beijing", "moscow",
    "kyiv", "kabul", "baghdad", "caracas", "havana", "ottawa", "brussels", "london",
    "tokyo", "seoul", "berlin", "rome", "geneva", "dubai", "riyadh", "doha",
}
STOPWORDS = STOPWORDS - _KEEP_POLITICAL_TERMS

# Clean morphological / spelling alias families (purely linguistic lemmatization, NOT future terms)
MORPH_GROUPS: Dict[str, List[str]] = {
    "china": ["china", "chinese"],
    "russia": ["russia", "russian", "russians"],
    "ukraine": ["ukraine", "ukrainian", "ukrainians"],
    "iran": ["iran", "iranian", "iranians"],
    "israel": ["israel", "israeli", "israelis"],
    "mexico": ["mexico", "mexican", "mexicans"],
    "canada": ["canada", "canadian", "canadians"],
    "europe": ["europe", "european", "europeans"],
    "japan": ["japan", "japanese"],
    "india": ["india", "indian", "indians"],
    "korea": ["korea", "korean", "koreans"],
    "democrats": ["democrat", "democrats", "democratic"],
    "republicans": ["republican", "republicans"],
    "tariffs": ["tariff", "tariffs"],
    "taxes": ["tax", "taxes", "taxation"],
    "immigration": ["immigration", "immigrant", "immigrants"],
    "border": ["border", "borders"],
    "deportation": ["deport", "deported", "deporting", "deportation", "deportations"],
    "election": ["election", "elections"],
    "ballots": ["ballot", "ballots"],
    "sanctions": ["sanction", "sanctions", "sanctioned"],
    "missiles": ["missile", "missiles"],
    "terrorists": ["terrorist", "terrorists", "terrorism"],
    "hostages": ["hostage", "hostages"],
    "vaccines": ["vaccine", "vaccines", "vaccinated", "vaccination"],
    "cartels": ["cartel", "cartels"],
    "veterans": ["veteran", "veterans"],
    "farmers": ["farmer", "farmers", "farming"],
    "workers": ["worker", "workers"],
    "jobs": ["job", "jobs"],
    "schools": ["school", "schools"],
    "universities": ["university", "universities"],
    "zelenskyy": ["zelensky", "zelenskyy"],
    "economy": ["economy", "economic", "economies"],
    "manufacturing": ["manufacturing", "manufacturer", "manufacturers"],
    "nuclear": ["nuclear"],
    "drugs": ["drug", "drugs"],
    "drones": ["drone", "drones"],
    "wars": ["war", "wars"],
    "troops": ["troop", "troops"],
    "soldiers": ["soldier", "soldiers"],
    "protesters": ["protest", "protests", "protester", "protesters"],
    "oil": ["oil"],
    "gas": ["gas", "gasoline"],
    "police": ["police", "policing"],
    "crime": ["crime", "crimes", "criminal", "criminals"],
    "murder": ["murder", "murders", "murderer", "murderers"],
    "guns": ["gun", "guns"],
    "judges": ["judge", "judges"],
    "senators": ["senator", "senators"],
    "governors": ["governor", "governors"],
    "subsidies": ["subsidy", "subsidies"],
    "regulations": ["regulation", "regulations", "deregulation"],
    "imports": ["import", "imports", "imported"],
    "exports": ["export", "exports", "exported"],
    "wages": ["wage", "wages"],
    "hospitals": ["hospital", "hospitals"],
    "churches": ["church", "churches"],
    "prisons": ["prison", "prisons", "prisoner", "prisoners"],
    "factories": ["factory", "factories"],
    "pipelines": ["pipeline", "pipelines"],
    "mortgages": ["mortgage", "mortgages"],
}

# Build reverse lookup from any variant -> canonical key
_VARIANT_TO_CANON: Dict[str, str] = {}
for _canon, _variants in MORPH_GROUPS.items():
    for _v in _variants:
        _VARIANT_TO_CANON[_v] = _canon


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


_WORD_BOUNDARY_RE = re.compile(r"[a-z0-9]+")


def _extract_surface_terms(text: str) -> Set[str]:
    """Extract all lowercase unigrams and space-joined bigrams in a single linear pass."""
    if not text:
        return set()
    toks = _WORD_BOUNDARY_RE.findall(text.lower())
    terms: Set[str] = set(toks)
    for i in range(len(toks) - 1):
        terms.add(f"{toks[i]} {toks[i + 1]}")
    return terms


def _matches_aliases(terms: Set[str], alias_set: Set[str]) -> bool:
    return not alias_set.isdisjoint(terms)


def _compile_keyword_regex(aliases: Sequence[str]) -> re.Pattern[str]:
    escaped = sorted({re.escape(a.lower()) for a in aliases if a}, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(escaped) + r")\b", flags=re.IGNORECASE)


def _extract_recent_posts_text(context_header: str) -> str:
    m = _RECENT_POSTS_BLOCK_RE.search(context_header or "")
    if not m:
        return ""
    body = m.group(1).strip()
    if "<NO_RECENT_POSTS>" in body:
        return ""
    return body


def build_train_only_keyword_bank(
    train_samples: Sequence[Dict[str, Any]],
    bank_size: int = 200,
    min_df: float = 0.025,
    max_df: float = 0.72,
) -> List[Dict[str, Any]]:
    """Derive a hindsight-free candidate keyword bank STRICTLY from `train_samples`.

    Scores canonical unigrams (with morphological/plural grouping) and high-PMI
    substantive political bigrams strictly on `train_samples`, blending unweighted
    document frequency and recency-weighted document frequency.
    """
    n_docs = len(train_samples)
    if n_docs == 0:
        return []

    total_weight = sum(float(s.get("recency_weight", 1.0)) for s in train_samples) or 1.0

    # Pass 1: collect unigram & bigram document frequencies strictly on train_samples
    uni_df: Counter[str] = Counter()
    uni_wdf: Dict[str, float] = defaultdict(float)
    raw_surface_df: Counter[str] = Counter()
    bi_df: Counter[str] = Counter()
    bi_wdf: Dict[str, float] = defaultdict(float)

    for sample in train_samples:
        w = float(sample.get("recency_weight", 1.0))
        tokens = _TOKEN_RE.findall((sample.get("trump_text") or "").lower())
        seen_raw: Set[str] = set()
        seen_canon: Set[str] = set()
        seen_bi: Set[str] = set()

        prev_good: Optional[str] = None
        for tok in tokens:
            if tok in STOPWORDS or len(tok) < 3:
                prev_good = None
                continue
            seen_raw.add(tok)
            canon = _VARIANT_TO_CANON.get(tok, tok)
            seen_canon.add(canon)
            if prev_good is not None and prev_good != tok:
                seen_bi.add(f"{prev_good} {tok}")
            prev_good = tok

        for r in seen_raw:
            raw_surface_df[r] += 1
        for c in seen_canon:
            uni_df[c] += 1
            uni_wdf[c] += w
        for b in seen_bi:
            bi_df[b] += 1
            bi_wdf[b] += w

    # Auto-group simple regular plurals (term + 's' / 'es') not already in MORPH_GROUPS
    merged_aliases: Dict[str, Set[str]] = {}
    absorbed: Set[str] = set()

    for canon in list(uni_df.keys()):
        if canon in MORPH_GROUPS:
            present = {v for v in MORPH_GROUPS[canon] if raw_surface_df.get(v, 0) >= 3}
            merged_aliases[canon] = present or {canon}
            continue
        # Check if canon is a plural of a base word present in train
        if canon.endswith("s") and not canon.endswith("ss") and len(canon) >= 5:
            stem = canon[:-1]
            if stem in uni_df and stem not in MORPH_GROUPS:
                absorbed.add(canon)
                continue
        aliases = {canon}
        if f"{canon}s" in uni_df and f"{canon}s" not in MORPH_GROUPS:
            aliases.add(f"{canon}s")
        merged_aliases[canon] = aliases

    # Build candidate pool: unigrams + top substantive bigrams (up to 35 bigrams)
    candidates: List[Tuple[float, str, List[str]]] = []

    for canon, aliases in merged_aliases.items():
        if canon in absorbed:
            continue
        # Estimate combined df from unigram count (exact base rate will be computed below)
        df_frac = uni_df[canon] / n_docs
        wdf_frac = uni_wdf[canon] / total_weight
        if df_frac < min_df or df_frac > max_df:
            continue
        # Favor medium-frequency substantive terms with strong recency presence
        balance_bonus = 4.0 * df_frac * (1.0 - df_frac)  # peaks at 0.5
        score = 0.45 * wdf_frac + 0.35 * df_frac + 0.20 * balance_bonus
        candidates.append((score, canon, sorted(aliases)))

    # Select up to 35 high-PMI substantive political bigrams (strictly from train)
    bigram_candidates: List[Tuple[float, str, List[str]]] = []
    for bg, cnt in bi_df.items():
        df_frac = cnt / n_docs
        if df_frac < max(min_df, 0.03) or df_frac > 0.55:
            continue
        t1, t2 = bg.split(" ")
        p1 = raw_surface_df[t1] / n_docs
        p2 = raw_surface_df[t2] / n_docs
        if p1 <= 0 or p2 <= 0:
            continue
        pmi = math.log2(df_frac / (p1 * p2) + 1e-12)
        if pmi < 1.5:
            continue
        wdf_frac = bi_wdf[bg] / total_weight
        score = (0.5 * wdf_frac + 0.5 * df_frac) * min(pmi / 2.5, 2.0)
        bigram_candidates.append((score, bg, [bg]))

    bigram_candidates.sort(key=lambda x: (-x[0], x[1]))
    max_bigrams = min(35, max(1, bank_size // 5))
    top_bigrams = bigram_candidates[:max_bigrams]

    candidates.sort(key=lambda x: (-x[0], x[1]))
    target_uni = max(1, bank_size - len(top_bigrams))
    selected_raw = candidates[:target_uni] + top_bigrams

    # Deduplicate any identical canonical keyword and compute EXACT train historical_base_rate
    bank: List[Dict[str, Any]] = []
    seen_kw: Set[str] = set()
    compiled: List[Tuple[str, List[str], Set[str]]] = []
    for _, kw, aliases in selected_raw:
        if kw in seen_kw:
            continue
        seen_kw.add(kw)
        compiled.append((kw, aliases, {a.lower() for a in aliases if a}))

    exact_hits = [0] * len(compiled)
    exact_whits = [0.0] * len(compiled)
    for sample in train_samples:
        terms = _extract_surface_terms(sample.get("trump_text") or "")
        w = float(sample.get("recency_weight", 1.0))
        for idx, (_, _, alias_set) in enumerate(compiled):
            if not alias_set.isdisjoint(terms):
                exact_hits[idx] += 1
                exact_whits[idx] += w

    for idx, (kw, aliases, _) in enumerate(compiled):
        base_rate = exact_hits[idx] / n_docs
        w_base_rate = exact_whits[idx] / total_weight
        if base_rate < 0.02 or base_rate > 0.80:
            continue
        bank.append(
            {
                "keyword": kw,
                "aliases": aliases,
                "historical_base_rate": round(base_rate, 6),
                "recency_weighted_base_rate": round(w_base_rate, 6),
                "train_doc_hits": int(exact_hits[idx]),
            }
        )

    bank.sort(key=lambda x: (-x["recency_weighted_base_rate"], x["keyword"]))
    return bank[:bank_size]


def _truncate_prefix_tail(full_prefix: str, max_chars: int) -> str:
    if not full_prefix or len(full_prefix) <= max_chars:
        return full_prefix
    tail = full_prefix[-max_chars:].lstrip()
    # Align cleanly to nearest word boundary
    space_idx = tail.find(" ")
    if 0 < space_idx < 40:
        tail = tail[space_idx + 1 :]
    return f"[...] {tail}"


def generate_split_keyword_tasks(
    samples: Sequence[Dict[str, Any]],
    keyword_bank: Sequence[Dict[str, Any]],
    split: str,
    progress_fracs: Sequence[float] = REPLAY_FRACTIONS,
    max_pos_per_slice: int = 4,
    min_speech_words: int = 100,
    max_prefix_chars: int = 1200,
    max_total_tasks: Optional[int] = None,
    seed: int = 20260303,
) -> List[Dict[str, Any]]:
    """Generate balanced + hard-negative remainder-of-speech binary keyword forecasting tasks."""
    if not samples or not keyword_bank:
        return []

    compiled_bank = [
        (entry, {a.lower() for a in entry["aliases"] if a}) for entry in keyword_bank
    ]

    all_tasks: List[Dict[str, Any]] = []

    for sample in samples:
        trump_text = (sample.get("trump_text") or "").strip()
        words = trump_text.split()
        if len(words) < min_speech_words:
            continue

        doc_id = str(sample["doc_id"])
        genre = str(sample["genre"])
        speech_date = str(sample["speech_date"])
        speech_ts = str(sample["speech_timestamp_utc"])
        context_header = str(sample["context_header"])
        recent_posts_text = _extract_recent_posts_text(context_header)
        posts_terms = _extract_surface_terms(recent_posts_text)

        # Precompute `mentioned_in_recent_posts` once per speech
        in_posts_flags = [
            bool(posts_terms and not alias_set.isdisjoint(posts_terms))
            for _, alias_set in compiled_bank
        ]

        for frac in progress_fracs:
            split_idx = int(len(words) * frac)
            full_prefix = " ".join(words[:split_idx])
            remainder = " ".join(words[split_idx:])
            if not remainder:
                continue

            stored_prefix = _truncate_prefix_tail(full_prefix, max_chars=max_prefix_chars)
            rem_terms = _extract_surface_terms(remainder)
            pre_terms = _extract_surface_terms(full_prefix) if full_prefix else set()

            # Deterministic RNG seeded strictly by (seed, doc_id, frac)
            seed_bytes = hashlib.sha256(f"{seed}:{doc_id}:{frac:.2f}".encode("utf-8")).digest()
            rng = random.Random(int.from_bytes(seed_bytes[:8], "big"))

            pos_indices: List[int] = []
            hard_neg_indices: List[int] = []
            easy_neg_indices: List[int] = []
            in_prefix_cache: Dict[int, bool] = {}

            for kw_idx, (entry, alias_set) in enumerate(compiled_bank):
                in_rem = not alias_set.isdisjoint(rem_terms)
                in_pre = bool(pre_terms and not alias_set.isdisjoint(pre_terms))
                in_prefix_cache[kw_idx] = in_pre
                if in_rem:
                    pos_indices.append(kw_idx)
                else:
                    # Hard negative if mentioned in pre-speech social posts, prefix, or high base rate
                    if (
                        in_posts_flags[kw_idx]
                        or in_pre
                        or entry["historical_base_rate"] >= 0.25
                    ):
                        hard_neg_indices.append(kw_idx)
                    else:
                        easy_neg_indices.append(kw_idx)

            rng.shuffle(pos_indices)
            rng.shuffle(hard_neg_indices)
            rng.shuffle(easy_neg_indices)

            chosen_pos = pos_indices[:max_pos_per_slice]
            n_neg_target = max(len(chosen_pos), 2) if (chosen_pos or hard_neg_indices) else 0
            n_hard = min(len(hard_neg_indices), (n_neg_target + 1) // 2)
            n_easy = min(len(easy_neg_indices), n_neg_target - n_hard)
            chosen_neg = hard_neg_indices[:n_hard] + easy_neg_indices[:n_easy]
            # Top up from remaining hard negatives if easy negatives were scarce
            if len(chosen_neg) < n_neg_target and len(hard_neg_indices) > n_hard:
                needed = n_neg_target - len(chosen_neg)
                chosen_neg.extend(hard_neg_indices[n_hard : n_hard + needed])

            chosen_pairs = [(idx, 1) for idx in chosen_pos] + [(idx, 0) for idx in chosen_neg]
            rng.shuffle(chosen_pairs)

            frac_tag = int(round(frac * 100))
            for kw_idx, label in chosen_pairs:
                entry = keyword_bank[kw_idx]
                kw_slug = re.sub(r"[^a-z0-9]+", "_", entry["keyword"].lower()).strip("_")
                all_tasks.append(
                    {
                        "task_id": f"{split}_{doc_id}_f{frac_tag:02d}_{kw_slug}",
                        "doc_id": doc_id,
                        "split": split,
                        "genre": genre,
                        "speech_date": speech_date,
                        "speech_timestamp_utc": speech_ts,
                        "progress_frac": float(frac),
                        "context_header": context_header,
                        "prefix_text": stored_prefix,
                        "keyword": entry["keyword"],
                        "aliases": entry["aliases"],
                        "mentioned_in_prefix": bool(in_prefix_cache[kw_idx]),
                        "mentioned_in_recent_posts": bool(in_posts_flags[kw_idx]),
                        "historical_base_rate": float(entry["historical_base_rate"]),
                        "label": int(label),
                    }
                )

    # Optional stratified downsample for train split to keep task set compact & balanced
    if max_total_tasks is not None and len(all_tasks) > max_total_tasks:
        rng = random.Random(seed + 17)
        by_bucket: Dict[Tuple[float, int], List[Dict[str, Any]]] = defaultdict(list)
        for t in all_tasks:
            by_bucket[(t["progress_frac"], t["label"])].append(t)
        per_bucket = max(1, max_total_tasks // max(1, len(by_bucket)))
        sampled: List[Dict[str, Any]] = []
        for bucket_key in sorted(by_bucket.keys()):
            items = by_bucket[bucket_key]
            rng.shuffle(items)
            sampled.extend(items[:per_bucket])
        sampled.sort(key=lambda r: (r["speech_timestamp_utc"], r["doc_id"], r["progress_frac"], r["keyword"]))
        all_tasks = sampled

    return all_tasks


def _disk_free_gb(path_str: str) -> Optional[float]:
    try:
        usage = shutil.disk_usage(path_str)
        return round(usage.free / (1024 ** 3), 3)
    except OSError:
        return None


def _summarize_tasks(tasks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not tasks:
        return {"count": 0, "positive_rate": 0.0, "by_progress_frac": {}}
    pos = sum(t["label"] for t in tasks)
    by_frac: Dict[str, Dict[str, Any]] = {}
    for frac in REPLAY_FRACTIONS:
        sub = [t for t in tasks if abs(t["progress_frac"] - frac) < 1e-6]
        by_frac[f"{frac:.2f}"] = {
            "count": len(sub),
            "positive_rate": round(sum(t["label"] for t in sub) / len(sub), 4) if sub else 0.0,
        }
    return {
        "count": len(tasks),
        "unique_docs": len({t["doc_id"] for t in tasks}),
        "positive_rate": round(pos / len(tasks), 4),
        "mentioned_in_prefix_rate": round(
            sum(1 for t in tasks if t["mentioned_in_prefix"]) / len(tasks), 4
        ),
        "mentioned_in_recent_posts_rate": round(
            sum(1 for t in tasks if t["mentioned_in_recent_posts"]) / len(tasks), 4
        ),
        "by_progress_frac": by_frac,
    }


def run_keyword_tasks_and_report(
    processed_dir: Path,
    raw_dir: Optional[Path] = None,
    bank_size: int = 200,
    train_max_tasks: int = 24000,
    val_max_pos_per_slice: int = 6,
    test_max_pos_per_slice: int = 4,
    max_prefix_chars: int = 1200,
) -> Dict[str, Any]:
    """Generate train-only keyword bank, keyword forecasting JSONLs, and data_report.json."""
    train_samples = _read_jsonl(processed_dir / "sft_train.jsonl")
    val_samples = _read_jsonl(processed_dir / "sft_val.jsonl")
    test_samples = _read_jsonl(processed_dir / "eval_prospective.jsonl")

    logger.info(
        "Loaded corpus JSONLs: train=%d, val=%d, test_prospective=%d",
        len(train_samples),
        len(val_samples),
        len(test_samples),
    )

    # 1. Build hindsight-free keyword bank STRICTLY from train_samples ONLY
    keyword_bank = build_train_only_keyword_bank(train_samples, bank_size=bank_size)
    bank_payload = {
        "derived_strictly_from": "sft_train.jsonl",
        "train_end_utc": CUTOFFS.train_end_utc,
        "train_speech_count": len(train_samples),
        "bank_size": len(keyword_bank),
        "keywords": keyword_bank,
    }
    bank_path = processed_dir / "keyword_bank.json"
    bank_path.write_text(json.dumps(bank_payload, indent=2), encoding="utf-8")
    logger.info("Derived %d train-only keywords -> %s", len(keyword_bank), bank_path)

    # 2. Generate tasks per split
    tasks_by_split = {
        "train": generate_split_keyword_tasks(
            train_samples,
            keyword_bank,
            split="train",
            max_pos_per_slice=3,
            max_prefix_chars=max_prefix_chars,
            max_total_tasks=train_max_tasks,
            seed=20260303,
        ),
        "val": generate_split_keyword_tasks(
            val_samples,
            keyword_bank,
            split="val",
            max_pos_per_slice=val_max_pos_per_slice,
            max_prefix_chars=max_prefix_chars,
            max_total_tasks=None,
            seed=20260304,
        ),
        "test_prospective": generate_split_keyword_tasks(
            test_samples,
            keyword_bank,
            split="test_prospective",
            max_pos_per_slice=test_max_pos_per_slice,
            max_prefix_chars=max_prefix_chars,
            max_total_tasks=None,
            seed=20260305,
        ),
    }

    out_files = {
        "train": processed_dir / "keyword_tasks_train.jsonl",
        "val": processed_dir / "keyword_tasks_val.jsonl",
        "test_prospective": processed_dir / "keyword_tasks_test.jsonl",
    }
    task_file_sizes: Dict[str, int] = {}
    for split, out_path in out_files.items():
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for row in tasks_by_split[split]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        task_file_sizes[out_path.name] = out_path.stat().st_size
        logger.info(
            "Wrote %d keyword tasks -> %s (%.2f MB)",
            len(tasks_by_split[split]),
            out_path,
            out_path.stat().st_size / 1e6,
        )

    # 3. Assemble comprehensive data_report.json
    download_manifest: Dict[str, Any] = {}
    if raw_dir is not None and (raw_dir / "download_manifest.json").exists():
        download_manifest = json.loads((raw_dir / "download_manifest.json").read_text(encoding="utf-8"))

    clean_stats: Dict[str, Any] = {}
    if (processed_dir / "clean_dedup_stats.json").exists():
        clean_stats = json.loads((processed_dir / "clean_dedup_stats.json").read_text(encoding="utf-8"))

    corpus_stats: Dict[str, Any] = {}
    if (processed_dir / "build_corpus_stats.json").exists():
        corpus_stats = json.loads((processed_dir / "build_corpus_stats.json").read_text(encoding="utf-8"))

    speeches_df = pd.read_parquet(processed_dir / "speeches_clean.parquet")
    social_df = pd.read_parquet(processed_dir / "social_clean.parquet")

    split_breakdowns: Dict[str, Any] = {}
    for sp in ("train", "val", "excluded_buffer", "test_prospective"):
        sub = speeches_df[speeches_df["split"] == sp]
        split_breakdowns[sp] = {
            "doc_count": int(len(sub)),
            "date_min": str(sub["speech_date"].min()) if not sub.empty else None,
            "date_max": str(sub["speech_date"].max()) if not sub.empty else None,
            "exact_time_count": int(sub["has_exact_time"].sum()) if not sub.empty else 0,
            "trump_words": int(sub["trump_word_count"].sum()) if not sub.empty else 0,
            "approx_trump_tokens": int(round(sub["trump_word_count"].sum() * 1.33)) if not sub.empty else 0,
            "by_source": sub["source"].value_counts().to_dict() if not sub.empty else {},
            "by_genre": sub["genre"].value_counts().to_dict() if not sub.empty else {},
        }

    processed_file_sizes_mb = {
        p.name: round(p.stat().st_size / 1e6, 3)
        for p in sorted(processed_dir.iterdir())
        if p.is_file()
    }

    report: Dict[str, Any] = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "temporal_cutoffs": {
            "data_start_utc": CUTOFFS.data_start_utc,
            "train_end_utc": CUTOFFS.train_end_utc,
            "val_start_utc": CUTOFFS.val_start_utc,
            "val_end_utc": CUTOFFS.val_end_utc,
            "prospective_test_start_utc": CUTOFFS.prospective_test_start_utc,
            "social_dark_gap_start_utc": CUTOFFS.social_dark_gap_start_utc,
            "social_dark_gap_end_utc": CUTOFFS.social_dark_gap_end_utc,
        },
        "source_status_and_gaps": {
            "factbase_hf_status": download_manifest.get("datasets", {})
            .get("factbase", {})
            .get("status", "not_checked"),
            "factbase_note": (
                "arianpasquali/rollcall-factbase-trump-discourses is manually gated (HTTP 401) "
                "on Hugging Face without an approved HF_TOKEN. Official U.S. GPO Daily Compilation "
                "of Presidential Documents (govinfo.gov DCPD 2017-2021, 2025-2026) was ingested "
                "as an authoritative, public-domain multi-genre spoken corpus alongside TRUMP-CHRONOS "
                "(2015-2025 campaign rallies). Gap note: out-of-office non-rally interviews/pressers "
                "during 2021-01-21..2025-01-19 are covered only by TRUMP-CHRONOS rallies until HF "
                "Factbase access is enabled via HF_TOKEN."
            ),
            "prospective_test_status": {
                "populated": bool(len(test_samples) > 0),
                "source": "U.S. GPO GovInfo DCPD (public domain) paired with chrissoria/trump-truth-social",
                "doc_count": len(test_samples),
                "date_min": split_breakdowns["test_prospective"]["date_min"],
                "date_max": split_breakdowns["test_prospective"]["date_max"],
                "genre_breakdown": split_breakdowns["test_prospective"]["by_genre"],
                "paired_with_pre_speech_truth_social": corpus_stats.get(
                    "paired_with_posts_by_split", {}
                ).get("test_prospective", 0),
            },
        },
        "speeches_summary": {
            "total_cleaned_docs": int(len(speeches_df)),
            "dedup_stats": clean_stats.get("speeches", {}).get("dedup_stats", {}),
            "govinfo_dcpd_filter_stats": clean_stats.get("speeches", {}).get(
                "govinfo_dcpd_filter_stats", {}
            ),
            "splits": split_breakdowns,
            "corpus_pairing": corpus_stats,
        },
        "social_summary": {
            "total_cleaned_posts": int(len(social_df)),
            "by_platform": social_df["platform"].value_counts().to_dict() if not social_df.empty else {},
            "date_min": str(social_df["created_at_utc"].min()) if not social_df.empty else None,
            "date_max": str(social_df["created_at_utc"].max()) if not social_df.empty else None,
            "gdelt_populated_posts": int(social_df["gdelt_avg_tone"].notna().sum()) if not social_df.empty else 0,
            "cleaning_stats": clean_stats.get("social", {}),
        },
        "keyword_forecasting_summary": {
            "bank_derived_strictly_from": "sft_train.jsonl",
            "bank_size": len(keyword_bank),
            "top_25_keywords": [k["keyword"] for k in keyword_bank[:25]],
            "tasks_by_split": {
                sp: _summarize_tasks(rows) for sp, rows in tasks_by_split.items()
            },
        },
        "disk_usage": {
            "processed_dir_files_mb": processed_file_sizes_mb,
            "processed_dir_total_mb": round(sum(processed_file_sizes_mb.values()), 3),
            "c_drive_free_gb": _disk_free_gb("C:\\"),
            "f_drive_free_gb": _disk_free_gb("F:\\"),
        },
    }

    report_path = processed_dir / "data_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Wrote comprehensive data report -> %s", report_path)
    return report


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    paths = ProjectPaths()
    parser = argparse.ArgumentParser(description="Build hindsight-free keyword forecasting tasks.")
    parser.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    parser.add_argument("--raw-dir", type=Path, default=paths.raw_dir)
    parser.add_argument("--bank-size", type=int, default=200)
    parser.add_argument("--train-max-tasks", type=int, default=24000)
    parser.add_argument("--max-prefix-chars", type=int, default=1200)
    args = parser.parse_args(argv)

    report = run_keyword_tasks_and_report(
        processed_dir=args.processed_dir,
        raw_dir=args.raw_dir,
        bank_size=args.bank_size,
        train_max_tasks=args.train_max_tasks,
        max_prefix_chars=args.max_prefix_chars,
    )
    print(json.dumps(report["keyword_forecasting_summary"], indent=2))
    print(json.dumps(report["disk_usage"], indent=2))


if __name__ == "__main__":
    main()
