"""Clean, speaker-parse, deduplicate, and chronologically split SLF corpora.

Reads raw datasets from `--raw-dir` (e.g., `F:\\slf_cache\\raw`) and produces:
- `data/processed/speeches_clean.parquet`
- `data/processed/social_clean.parquet`
- `data/processed/clean_dedup_stats.json`

All cross-source near-duplicate detection (within a +/-2 day window using normalized
5-gram Jaccard >= 0.35 or containment >= 0.60) is executed BEFORE chronological
splitting so no duplicate can ever leak across train/val/test boundaries.

Usage:
    python -m slf.data.clean_dedup --raw-dir F:\\slf_cache\\raw
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as html_lib
import json
import logging
import re
from collections import defaultdict
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from slf.config import CUTOFFS, ProjectPaths

logger = logging.getLogger(__name__)

CANONICAL_GENRES = {
    "RALLY",
    "SPEECH",
    "REMARKS",
    "PRESS_CONF",
    "INTERVIEW",
    "DEBATE",
    "GAGGLE",
    "OTHER",
}

# Lower number = higher retention priority during deduplication
SOURCE_PRIORITY: Dict[str, int] = {
    "factbase": 0,
    "govinfo_dcpd": 1,
    "prospective_web": 2,
    "app": 2,
    "trump_chronos": 3,
}

# ---------------------------------------------------------------------------
# HTML / Social Text Cleaning
# ---------------------------------------------------------------------------

_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\bt\.co/\S+|bit\.ly/\S+|tinyurl\.com/\S+)",
    flags=re.IGNORECASE,
)
_REPOST_RE = re.compile(
    r'^\s*["\u201c\u201d\']?\s*(?:RT(?:\s+|:\s*|@)|ReTruth\b)',
    flags=re.IGNORECASE,
)
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")


class _HTMLStripper(HTMLParser):
    """Built-in html.parser-based HTML stripper (zero external deps)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: List[str] = []
        self._skip = False

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._skip = True
        elif t in ("br", "p", "div", "li", "tr"):
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._skip = False
        elif t in ("p", "div", "li", "tr"):
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip and data:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def strip_html(raw: Any) -> str:
    """Strip HTML tags and unescape HTML entities using Python's built-in html.parser."""
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return ""
    text = str(raw)
    if "<" in text and ">" in text:
        stripper = _HTMLStripper()
        stripper.feed(text)
        stripper.close()
        text = stripper.get_text()
    text = html_lib.unescape(text)
    return _WS_RE.sub(" ", text).strip()


def is_repost_text(raw_text: str) -> bool:
    """Return True if raw social post text looks like a Retweet or ReTruth."""
    if not raw_text:
        return False
    return bool(_REPOST_RE.match(raw_text))


def clean_social_text(raw_text: str) -> str:
    """Strip HTML, URLs (including t.co), and normalize whitespace for a social post."""
    txt = strip_html(raw_text)
    txt = _URL_RE.sub(" ", txt)
    # Remove leftover bare "RT:" or stray leading/trailing punctuation artifacts
    txt = _WS_RE.sub(" ", txt).strip()
    return txt


# ---------------------------------------------------------------------------
# US Local Time -> Exact UTC Conversion (Pure Stdlib, Zero tzdata Dependency)
# ---------------------------------------------------------------------------

# Unambiguous single-timezone US states / DC (offset in standard time hours from UTC)
_US_STATE_STD_OFFSET: Dict[str, Tuple[int, bool]] = {
    # Eastern (-5, DST=True)
    "DC": (-5, True), "CT": (-5, True), "DE": (-5, True), "GA": (-5, True),
    "ME": (-5, True), "MD": (-5, True), "MA": (-5, True), "NH": (-5, True),
    "NJ": (-5, True), "NY": (-5, True), "NC": (-5, True), "OH": (-5, True),
    "PA": (-5, True), "RI": (-5, True), "SC": (-5, True), "VT": (-5, True),
    "VA": (-5, True), "WV": (-5, True),
    # Central (-6, DST=True)
    "AL": (-6, True), "AR": (-6, True), "IL": (-6, True), "IA": (-6, True),
    "LA": (-6, True), "MN": (-6, True), "MS": (-6, True), "MO": (-6, True),
    "OK": (-6, True), "WI": (-6, True),
    # Mountain (-7, DST=True; AZ no DST)
    "CO": (-7, True), "MT": (-7, True), "NM": (-7, True), "UT": (-7, True),
    "WY": (-7, True), "AZ": (-7, False),
    # Pacific (-8, DST=True)
    "CA": (-8, True), "WA": (-8, True),
    # Alaska / Hawaii
    "HI": (-10, False),
}

# Well-known cities in split-timezone states (FL, TX, MI, IN, KY, TN, NV, KS, NE, etc.)
_SPLIT_STATE_CITY_OFFSET: Dict[str, Tuple[int, bool]] = {
    # Florida (mostly Eastern; panhandle Central)
    "palm beach": (-5, True), "west palm beach": (-5, True), "miami": (-5, True),
    "doral": (-5, True), "middleton": (-5, True), "the villages": (-5, True),
    "tampa": (-5, True), "orlando": (-5, True), "jacksonville": (-5, True),
    "fort lauderdale": (-5, True), "boca raton": (-5, True), "sarasota": (-5, True),
    "naples": (-5, True), "hialeah": (-5, True), "sanford": (-5, True),
    "jupiter": (-5, True), "stuart": (-5, True), "tallahassee": (-5, True),
    "pensacola": (-6, True), "panama city": (-6, True), "fort walton": (-6, True),
    # Michigan (almost all Eastern)
    "detroit": (-5, True), "grand rapids": (-5, True), "warren": (-5, True),
    "lansing": (-5, True), "flint": (-5, True), "saginaw": (-5, True),
    "macomb": (-5, True), "howell": (-5, True), "walker": (-5, True),
    "potterville": (-5, True), "novi": (-5, True), "auburn hills": (-5, True),
    # Texas (almost all Central; El Paso Mountain)
    "dallas": (-6, True), "houston": (-6, True), "austin": (-6, True),
    "san antonio": (-6, True), "fort worth": (-6, True), "waco": (-6, True),
    "mcallen": (-6, True), "corpus christi": (-6, True), "eagle pass": (-6, True),
    "el paso": (-7, True),
    # Nevada (almost all Pacific)
    "las vegas": (-8, True), "reno": (-8, True), "henderson": (-8, True),
    "carson city": (-8, True), "minden": (-8, True),
    # Tennessee / Kentucky / Indiana / Oregon / Idaho / Kansas / Nebraska
    "nashville": (-6, True), "memphis": (-6, True), "knoxville": (-5, True),
    "louisville": (-5, True), "lexington": (-5, True),
    "indianapolis": (-5, True), "evansville": (-6, True),
    "portland": (-8, True), "boise": (-7, True), "omaha": (-6, True),
    "wichita": (-6, True), "topeka": (-6, True),
}

_US_STATE_FULL_NAME: Dict[str, str] = {
    "alabama": "AL", "arizona": "AZ", "arkansas": "AR", "california": "CA",
    "colorado": "CO", "connecticut": "CT", "delaware": "DE", "district of columbia": "DC",
    "georgia": "GA", "hawaii": "HI", "illinois": "IL", "iowa": "IA",
    "louisiana": "LA", "maine": "ME", "maryland": "MD", "massachusetts": "MA",
    "minnesota": "MN", "mississippi": "MS", "missouri": "MO", "montana": "MT",
    "new hampshire": "NH", "new jersey": "NJ", "new mexico": "NM", "new york": "NY",
    "north carolina": "NC", "ohio": "OH", "oklahoma": "OK", "pennsylvania": "PA",
    "rhode island": "RI", "south carolina": "SC", "utah": "UT", "vermont": "VT",
    "virginia": "VA", "washington": "WA", "west virginia": "WV", "wisconsin": "WI",
    "wyoming": "WY",
}

_NOTE_TIME_RE = re.compile(
    r"spoke\s+at\s+(?:approximately\s+|about\s+)?(\d{1,2})(?::(\d{2}))?\s*(a\.m\.|p\.m\.|noon|midnight)",
    flags=re.IGNORECASE,
)


def _is_us_dst(local_dt: dt.datetime) -> bool:
    """Return True if naive local_dt falls within US Daylight Saving Time (2007+ rules)."""
    year = local_dt.year
    # 2nd Sunday in March at 02:00
    mar1 = dt.date(year, 3, 1)
    first_sun_mar = 1 + (6 - mar1.weekday()) % 7
    dst_start = dt.datetime(year, 3, first_sun_mar + 7, 2, 0, 0)
    # 1st Sunday in November at 02:00
    nov1 = dt.date(year, 11, 1)
    first_sun_nov = 1 + (6 - nov1.weekday()) % 7
    dst_end = dt.datetime(year, 11, first_sun_nov, 2, 0, 0)
    return dst_start <= local_dt < dst_end


def _infer_us_tz_offset(
    location: str, note_text: str, title: str = ""
) -> Optional[Tuple[int, bool]]:
    """Infer (std_offset_hours, observes_dst) if location is an unambiguous US place."""
    loc = (location or "").strip()
    note_low = (note_text or "").lower()
    title_low = (title or "").lower()

    # In-flight Air Force One press gaggles have ambiguous timezone; stay conservative
    if "aboard air force one" in title_low or "in the press cabin" in note_low:
        return None

    # White House / DC metro / Mar-a-Lago landmarks are always US Eastern
    if any(
        k in note_low
        for k in (
            "white house",
            "oval office",
            "rose garden",
            "east room",
            "state dining room",
            "cabinet room",
            "south lawn",
            "joint base andrews",
            "camp david",
            "u.s. capitol",
            "united states capitol",
            "arlington national cemetery",
            "kennedy center",
            "pentagon",
            "westin dc",
            "mar-a-lago",
            "palm beach international airport",
            "bedminster",
            "trump tower",
        )
    ):
        return (-5, True)

    combined_loc = " ; ".join(p for p in (loc, title, note_text[:220]) if p)
    first_loc = loc.split(";")[0].strip().rstrip(".") if loc else ""
    for candidate in (first_loc, combined_loc):
        if not candidate:
            continue
        cand_low = candidate.lower()
        for city, tz_info in _SPLIT_STATE_CITY_OFFSET.items():
            if re.search(rf"\b{re.escape(city)}\b", cand_low):
                return tz_info
        m = re.search(r",\s*([A-Z]{2})\b", candidate)
        if m and m.group(1) in _US_STATE_STD_OFFSET:
            return _US_STATE_STD_OFFSET[m.group(1)]
        for st_name, st_code in _US_STATE_FULL_NAME.items():
            if re.search(rf",\s*{re.escape(st_name)}\b", cand_low):
                return _US_STATE_STD_OFFSET[st_code]
    return None


def parse_dcpd_timestamp(
    date_iso: str, location: str, note_text: str, title: str = ""
) -> Tuple[str, str, bool]:
    """Return (speech_date_utc, speech_timestamp_utc, has_exact_time).

    If exact local clock time AND unambiguous US timezone are found, converts strictly
    to UTC (`has_exact_time=True`) and aligns `speech_date` to the UTC date so date
    and timestamp boundaries are always mutually consistent. Otherwise returns
    `(date_iso, f"{date_iso}T00:00:00Z", False)` so downstream context pairing caps at
    `(speech_date - 1 day) 23:59:59Z`.
    """
    m = _NOTE_TIME_RE.search(note_text or "")
    tz_info = _infer_us_tz_offset(location, note_text, title=title)
    if not m or tz_info is None:
        return date_iso, f"{date_iso}T00:00:00Z", False

    hour = int(m.group(1))
    minute = int(m.group(2) or "0")
    ampm = m.group(3).lower()
    if ampm == "noon":
        hour = 12
    elif ampm == "midnight":
        hour = 0
    elif ampm == "p.m." and hour != 12:
        hour += 12
    elif ampm == "a.m." and hour == 12:
        hour = 0

    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return date_iso, f"{date_iso}T00:00:00Z", False

    d = dt.date.fromisoformat(date_iso)
    local_dt = dt.datetime(d.year, d.month, d.day, hour, minute, 0)
    std_offset, observes_dst = tz_info
    offset_hours = std_offset + (1 if (observes_dst and _is_us_dst(local_dt)) else 0)
    utc_dt = local_dt - dt.timedelta(hours=offset_hours)
    ts_utc = utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return utc_dt.strftime("%Y-%m-%d"), ts_utc, True


# ---------------------------------------------------------------------------
# Speaker-Turn Parsing (Both Structured DCPD Runs & Generic Plain-Text)
# ---------------------------------------------------------------------------

_TRUMP_LABEL_RE = re.compile(
    r"^(?:"
    r"the\s+president"
    r"|president\s+(?:donald\s+(?:j\.?\s+)?)?trump"
    r"|president-elect\s+(?:donald\s+(?:j\.?\s+)?)?trump"
    r"|former\s+president\s+(?:donald\s+(?:j\.?\s+)?)?trump"
    r"|donald\s+(?:j\.?\s+)?trump"
    r"|trump"
    r"|mr\.?\s+trump"
    r")$",
    flags=re.IGNORECASE,
)

# Plain-text speaker line / cue detector: e.g. "Donald Trump:", "THE PRESIDENT:", "Q:", "Reporter:", "Sean Hannity:"
_PLAIN_SPEAKER_LINE_RE = re.compile(
    r"^\s*([A-Z][A-Za-z0-9.\-'\s]{0,55}?)\s*:\s*(.*)$"
)
_PLAIN_Q_DOT_RE = re.compile(
    r"^\s*(Q|The President|President Trump|Donald Trump|Audience members?|Reporter|Moderator)\.\s+(.*)$",
    flags=re.IGNORECASE,
)
_NON_SPEAKER_PREFIXES = {
    "note", "categories", "locations", "names", "subjects", "dcpd number",
    "date", "location", "title", "source", "http", "https", "re", "subject",
}


def classify_speaker_label(label: str) -> str:
    """Map a parsed speaker cue string to canonical 'TRUMP' or 'OTHER'."""
    cleaned = re.sub(r"[\s.:]+$", "", label or "").strip()
    cleaned = re.sub(r"\s*\([^)]*\)\s*", " ", cleaned).strip()
    if _TRUMP_LABEL_RE.match(cleaned):
        return "TRUMP"
    return "OTHER"


def _is_valid_dcpd_speaker_cue(italic_text: str) -> bool:
    """Return True if an italicized DCPD run is a genuine speaker cue (e.g. 'The President.', 'Q.')."""
    s = italic_text.strip()
    if not s or not s.endswith("."):
        return False
    # Exclude bracketed stage directions like "[Laughter]." or sentence-long italics
    if s.startswith("[") or len(s) > 85:
        return False
    if len(s.split()) > 12:
        return False
    # Exclude editorial prefixes
    low = s[:-1].strip().lower()
    if low in _NON_SPEAKER_PREFIXES or low.startswith(("note:", "see ", "at this point")):
        return False
    # Must start with uppercase letter (e.g., "Q.", "The President.", "Speaker Johnson.", "Participant.")
    if not s[0].isupper():
        return False
    # Avoid italic emphasis of a single ordinary lowercase-like word or acronym inside a sentence?
    # Note: we only treat it as speaker cue when it appears at paragraph start OR after a roman run
    # ending in sentence punctuation / em-dash.
    return True


def _merge_turns(raw_turns: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Drop empty turns and merge consecutive turns by the same speaker."""
    merged: List[Dict[str, str]] = []
    for turn in raw_turns:
        txt = _WS_RE.sub(" ", turn["text"]).strip()
        if not txt:
            continue
        spk = turn["speaker"]
        if merged and merged[-1]["speaker"] == spk:
            merged[-1]["text"] = f"{merged[-1]['text']}\n\n{txt}"
        else:
            merged.append({"speaker": spk, "text": txt})
    return merged


def parse_dcpd_turns(body_paras: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Parse speaker turns from structured DCPD paragraphs containing italic/roman runs."""
    raw_turns: List[Dict[str, str]] = []
    current_speaker = "TRUMP"

    for para in body_paras:
        runs: List[Tuple[bool, str]] = para.get("runs") or []
        if not runs:
            txt = para.get("text", "").strip()
            if txt:
                raw_turns.append({"speaker": current_speaker, "text": txt})
            continue

        buf: List[str] = []
        for idx, (is_italic, seg) in enumerate(runs):
            seg_clean = seg.strip()
            if not seg_clean:
                continue
            prev_text = "".join(buf).rstrip()
            at_turn_boundary = (idx == 0) or prev_text.endswith(
                (".", "?", "!", "—", "--", "——", '"', "”", "]")
            )
            if is_italic and at_turn_boundary and _is_valid_dcpd_speaker_cue(seg_clean):
                # Flush accumulated text for previous speaker
                if buf:
                    raw_turns.append({"speaker": current_speaker, "text": " ".join(buf)})
                    buf = []
                current_speaker = classify_speaker_label(seg_clean)
            else:
                buf.append(seg_clean)
        if buf:
            raw_turns.append({"speaker": current_speaker, "text": " ".join(buf)})

    return _merge_turns(raw_turns)


def parse_speaker_turns(text: str, default_speaker: str = "TRUMP") -> List[Dict[str, str]]:
    """Parse speaker turns from a plain-text transcript (interviews, pressers, rallies).

    Recognizes cues such as `Donald Trump:`, `President Trump:`, `THE PRESIDENT:`,
    `TRUMP:`, `Q:`, `Reporter:`, `Moderator:`, `Sean Hannity:`, and GPO-style
    `The President.` / `Q.` markers. Pure monologue transcripts return a single
    `[{"speaker": "TRUMP", "text": ...}]` turn.
    """
    if not text or not text.strip():
        return []

    lines = [ln.strip() for ln in text.replace("\r\n", "\n").split("\n")]
    raw_turns: List[Dict[str, str]] = []
    current_speaker = default_speaker

    for line in lines:
        if not line:
            continue
        matched = False

        # Check "Speaker Name: utterance" format
        m_colon = _PLAIN_SPEAKER_LINE_RE.match(line)
        if m_colon:
            cand_label = m_colon.group(1).strip()
            rest = m_colon.group(2).strip()
            words = cand_label.split()
            low_label = cand_label.lower()
            # Guard against timestamps ("10:30") or regular sentences with a colon
            if (
                1 <= len(words) <= 6
                and low_label not in _NON_SPEAKER_PREFIXES
                and not any(ch.isdigit() for ch in cand_label)
                and (
                    cand_label.isupper()
                    or _TRUMP_LABEL_RE.match(cand_label)
                    or low_label in (
                        "q", "question", "reporter", "journalist", "moderator",
                        "interviewer", "host", "audience", "audience member",
                        "audience members", "crowd", "press", "voice", "participant",
                        "announcer", "anchor", "panelist", "caller",
                    )
                    or all(
                        w[0].isupper() or w.lower() in ("of", "the", "de", "la", "van", "jr.", "sr.")
                        for w in words
                    )
                )
            ):
                current_speaker = classify_speaker_label(cand_label)
                if rest:
                    raw_turns.append({"speaker": current_speaker, "text": rest})
                matched = True

        if not matched:
            m_dot = _PLAIN_Q_DOT_RE.match(line)
            if m_dot:
                current_speaker = classify_speaker_label(m_dot.group(1))
                rest = m_dot.group(2).strip()
                if rest:
                    raw_turns.append({"speaker": current_speaker, "text": rest})
                matched = True

        if not matched:
            raw_turns.append({"speaker": current_speaker, "text": line})

    return _merge_turns(raw_turns)


def render_turns_text(turns: Sequence[Dict[str, str]]) -> str:
    """Render structured turns into clean canonical text."""
    if len(turns) == 1 and turns[0]["speaker"] == "TRUMP":
        return turns[0]["text"].strip()
    parts = [f"{t['speaker']}: {t['text'].strip()}" for t in turns if t.get("text", "").strip()]
    return "\n\n".join(parts)


def count_trump_words(turns: Sequence[Dict[str, str]]) -> int:
    """Count total whitespace-delimited words spoken by TRUMP."""
    return sum(len(t["text"].split()) for t in turns if t.get("speaker") == "TRUMP")


# ---------------------------------------------------------------------------
# Genre Normalization & DCPD Spoken Filter
# ---------------------------------------------------------------------------

_WRITTEN_ONLY_TITLE_RE = re.compile(
    r"^(?:"
    r"executive\s+order\b"
    r"|proclamation\b"
    r"|memorandum\b"
    r"|message\s+(?:on|to|for)\b"
    r"|statement\s+(?:on|by|regarding|concerning)\b"
    r"|joint\s+statement\b"
    r"|letter\s+to\b"
    r"|notice\s*[-—]"
    r"|presidential\s+determination\b"
    r"|digest\s+of\b"
    r"|checklist\s+of\b"
    r"|nominations\s+submitted\b"
    r"|acts\s+approved\b"
    r")",
    flags=re.IGNORECASE,
)

_SPOKEN_CATEGORY_MARKERS = (
    "addresses and remarks",
    "addresses to the nation",
    "interviews with the news media",
    "news conferences",
    "joint news conferences",
)

_SPOKEN_TITLE_MARKERS = (
    "remarks",
    "address",
    "inaugural",
    "news conference",
    "press conference",
    "exchange with reporters",
    "interview",
    "question-and-answer",
    "listening session",
    "roundtable",
    "telerally",
    "rally",
    "teleconference",
    "debate",
)


def is_dcpd_spoken(title: str, categories: str, note_text: str) -> bool:
    """Return True iff a GPO DCPD document is a genuine spoken transcript (not written)."""
    t_low = (title or "").strip().lower()
    c_low = (categories or "").strip().lower()
    n_low = (note_text or "").strip().lower()

    if _WRITTEN_ONLY_TITLE_RE.match(t_low):
        # Only keep if explicitly ALSO a spoken exchange (rare)
        if "exchange with reporters" not in t_low and "spoke at" not in n_low:
            return False

    if any(m in c_low for m in _SPOKEN_CATEGORY_MARKERS):
        return True
    if "the president spoke at" in n_low or "president trump spoke at" in n_low:
        return True
    if any(m in t_low for m in _SPOKEN_TITLE_MARKERS):
        return True
    return False


def normalize_genre(raw_genre: str, title: str = "", categories: str = "") -> str:
    """Map source genre / DCPD categories / title to canonical SLF genre taxonomy."""
    blob = f"{raw_genre or ''} {categories or ''} {title or ''}".lower()

    if "debate" in blob:
        return "DEBATE"
    if "news conference" in blob or "press conference" in blob or "press briefing" in blob:
        return "PRESS_CONF"
    if "gaggle" in blob or (
        "exchange with reporters" in blob
        and any(
            k in blob
            for k in (
                "prior to departure",
                "upon arrival",
                "aboard air force one",
                "south lawn",
                "joint base andrews",
                "after voting",
                "departing",
            )
        )
    ):
        return "GAGGLE"
    if (
        "interview" in (title or "").lower()
        or "interview" in (raw_genre or "").lower()
        or "interviews with the news media : interviews" in (categories or "").lower()
    ):
        return "INTERVIEW"
    if any(k in blob for k in ("rally", "telerally", "make america great again", "cpac", "campaign")):
        return "RALLY"
    if any(
        k in blob
        for k in (
            "inaugural address",
            "state of the union",
            "address before a joint session",
            "address to the nation",
            "general assembly",
            "commencement",
            "speech",
            "convention",
        )
    ):
        return "SPEECH"
    if any(
        k in blob
        for k in (
            "remarks",
            "exchange with reporters",
            "roundtable",
            "listening session",
            "cabinet meeting",
            "bill signing",
            "document signing",
            "addresses and remarks",
        )
    ):
        return "REMARKS"
    return "OTHER"


# ---------------------------------------------------------------------------
# Temporal Splitting (Strictly Aligned to CUTOFFS in src/slf/config.py)
# ---------------------------------------------------------------------------

def assign_split(speech_timestamp_utc: str) -> Optional[str]:
    """Assign chronological split strictly obeying CUTOFFS; return None if < data_start."""
    if speech_timestamp_utc < CUTOFFS.data_start_utc:
        return None
    if speech_timestamp_utc <= CUTOFFS.train_end_utc:
        return "train"
    if CUTOFFS.val_start_utc <= speech_timestamp_utc <= CUTOFFS.val_end_utc:
        return "val"
    if speech_timestamp_utc < CUTOFFS.prospective_test_start_utc:
        return "excluded_buffer"
    return "test_prospective"


# ---------------------------------------------------------------------------
# Cross-Source Near-Duplicate Detection (BEFORE Splitting)
# ---------------------------------------------------------------------------

def word_ngrams(text: str, n: int = 5) -> Set[str]:
    """Build normalized word n-gram shingle set for fuzzy deduplication."""
    tokens = _WORD_RE.findall((text or "").lower())
    if not tokens:
        return set()
    if len(tokens) < n:
        return {" ".join(tokens)}
    return {" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def ngram_similarity(set_a: Set[str], set_b: Set[str]) -> Tuple[float, float]:
    """Return (jaccard, containment) between two n-gram sets."""
    if not set_a or not set_b:
        return 0.0, 0.0
    inter = len(set_a & set_b)
    if inter == 0:
        return 0.0, 0.0
    union = len(set_a) + len(set_b) - inter
    min_len = min(len(set_a), len(set_b))
    return inter / union, inter / min_len


def deduplicate_speeches(
    records: List[Dict[str, Any]],
    day_window: int = 2,
    jaccard_threshold: float = 0.35,
    containment_threshold: float = 0.60,
    ngram_n: int = 5,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deduplicate speeches within +/- `day_window` days BEFORE splitting.

    Keeps the higher-priority source (`factbase` > `govinfo_dcpd` > `prospective_web`
    > `trump_chronos`), breaking ties by longer `trump_word_count`. Transfers missing
    `location` metadata from dropped duplicates onto retained records.
    """
    if not records:
        return [], {"input_count": 0, "kept_count": 0, "dropped_count": 0, "dropped_by_pair": {}}

    # Sort deterministically by priority (best first), then longer text, then doc_id
    indexed = list(enumerate(records))
    indexed.sort(
        key=lambda item: (
            SOURCE_PRIORITY.get(item[1]["source"], 99),
            -int(item[1].get("trump_word_count", 0)),
            item[1]["speech_date"],
            item[1]["doc_id"],
        )
    )

    # Precompute date ordinal and 5-gram shingles on Trump text (fallback full text)
    n_docs = len(indexed)
    ordinals: List[int] = []
    shingles: List[Set[str]] = []
    by_ordinal: Dict[int, List[int]] = defaultdict(list)

    for rank, (_, rec) in enumerate(indexed):
        ord_day = dt.date.fromisoformat(rec["speech_date"]).toordinal()
        ordinals.append(ord_day)
        # Use Trump speech words for cross-source matching so Factbase/DCPD vs Chronos align cleanly
        turns = json.loads(rec["turns_json"])
        trump_txt = " ".join(t["text"] for t in turns if t["speaker"] == "TRUMP")
        shingles.append(word_ngrams(trump_txt or rec["text"], n=ngram_n))
        by_ordinal[ord_day].append(rank)

    dropped = [False] * n_docs
    dropped_by_pair: Dict[str, int] = defaultdict(int)
    sample_drops: List[Dict[str, Any]] = []

    for rank_i in range(n_docs):
        if dropped[rank_i]:
            continue
        rec_i = indexed[rank_i][1]
        ord_i = ordinals[rank_i]
        sh_i = shingles[rank_i]

        for d_off in range(-day_window, day_window + 1):
            for rank_j in by_ordinal.get(ord_i + d_off, ()):
                if rank_j <= rank_i or dropped[rank_j]:
                    continue
                jacc, cont = ngram_similarity(sh_i, shingles[rank_j])
                if jacc >= jaccard_threshold or cont >= containment_threshold:
                    dropped[rank_j] = True
                    rec_j = indexed[rank_j][1]
                    # Transfer rich location metadata from dropped record if missing on kept
                    if (not rec_i.get("location")) and rec_j.get("location"):
                        rec_i["location"] = rec_j["location"]
                    pair_key = f"kept:{rec_i['source']}__dropped:{rec_j['source']}"
                    dropped_by_pair[pair_key] += 1
                    if len(sample_drops) < 20:
                        sample_drops.append(
                            {
                                "kept_doc_id": rec_i["doc_id"],
                                "kept_source": rec_i["source"],
                                "kept_date": rec_i["speech_date"],
                                "dropped_doc_id": rec_j["doc_id"],
                                "dropped_source": rec_j["source"],
                                "dropped_date": rec_j["speech_date"],
                                "jaccard": round(jacc, 4),
                                "containment": round(cont, 4),
                            }
                        )

    kept_records = [indexed[r][1] for r in range(n_docs) if not dropped[r]]
    # Sort chronologically for clean downstream processing
    kept_records.sort(key=lambda r: (r["speech_timestamp_utc"], r["doc_id"]))

    stats = {
        "input_count": n_docs,
        "kept_count": len(kept_records),
        "dropped_count": n_docs - len(kept_records),
        "dropped_by_pair": dict(sorted(dropped_by_pair.items())),
        "sample_dropped_pairs": sample_drops,
    }
    return kept_records, stats


# ---------------------------------------------------------------------------
# Raw Dataset Loaders (Schema-Inspecting)
# ---------------------------------------------------------------------------

def _pick_col(columns: Iterable[str], candidates: Sequence[str]) -> Optional[str]:
    col_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def load_trump_chronos(raw_path: Path, min_trump_words: int = 50) -> List[Dict[str, Any]]:
    """Load TRUMP-CHRONOS CSV/TSV and aggregate sentence rows by speech_id in order."""
    if not raw_path.exists():
        logger.warning("TRUMP-CHRONOS not found at %s; skipping.", raw_path)
        return []

    # Inspect delimiter from header line
    with raw_path.open("r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
    sep = "\t" if "\t" in header else (";" if header.count(";") > header.count(",") else ",")
    logger.info("Loading TRUMP-CHRONOS from %s (sep=%r)...", raw_path, sep)
    df = pd.read_csv(raw_path, sep=sep, dtype=str, keep_default_na=False)
    logger.info("TRUMP-CHRONOS columns: %s (rows=%d)", list(df.columns), len(df))

    id_col = _pick_col(df.columns, ("speech_id", "doc_id", "id"))
    date_col = _pick_col(df.columns, ("date", "speech_date"))
    loc_col = _pick_col(df.columns, ("location", "place", "city"))
    sent_col = _pick_col(df.columns, ("sentence", "text", "utterance"))
    camp_col = _pick_col(df.columns, ("campaign", "event", "title"))
    if not id_col or not date_col or not sent_col:
        raise ValueError(f"Unexpected TRUMP-CHRONOS columns: {list(df.columns)}")

    # Preserve original row ordering strictly while grouping by speech_id
    records: List[Dict[str, Any]] = []
    for speech_id, grp in df.groupby(id_col, sort=False):
        date_raw = str(grp[date_col].iloc[0]).strip()[:10]
        try:
            date_iso = dt.date.fromisoformat(date_raw).isoformat()
        except ValueError:
            continue
        ts_utc = f"{date_iso}T00:00:00Z"
        if ts_utc < CUTOFFS.data_start_utc:
            continue
        loc = str(grp[loc_col].iloc[0]).strip() if loc_col else ""
        camp = str(grp[camp_col].iloc[0]).strip() if camp_col else ""
        sentences = [s.strip() for s in grp[sent_col].tolist() if s and s.strip()]
        full_text = _WS_RE.sub(" ", " ".join(sentences)).strip()
        turns = [{"speaker": "TRUMP", "text": full_text}]
        wcount = count_trump_words(turns)
        if wcount < min_trump_words:
            continue
        title = f"Campaign Rally Speech ({camp})" if camp else "Campaign Rally Speech"
        if loc:
            title = f"{title} — {loc}"
        records.append(
            {
                "doc_id": f"chronos_{re.sub(r'[^A-Za-z0-9_-]+', '_', str(speech_id))}",
                "source": "trump_chronos",
                "genre": "RALLY",
                "title": title,
                "location": loc,
                "speech_date": date_iso,
                "speech_timestamp_utc": ts_utc,
                "has_exact_time": False,
                "text": full_text,
                "turns_json": json.dumps(turns, ensure_ascii=False),
                "trump_word_count": int(wcount),
            }
        )
    logger.info("Loaded %d TRUMP-CHRONOS speeches.", len(records))
    return records


def load_factbase(raw_path: Path, min_trump_words: int = 50) -> List[Dict[str, Any]]:
    """Load Roll Call Factbase parquet if available (schema-inspecting)."""
    if not raw_path.exists():
        logger.info("Factbase file not present at %s (expected if HF repo is gated).", raw_path)
        return []

    df = pd.read_parquet(raw_path)
    logger.info("Factbase columns: %s (rows=%d)", list(df.columns), len(df))
    text_col = _pick_col(df.columns, ("text", "transcript", "content", "speech_text"))
    date_col = _pick_col(df.columns, ("date", "speech_date", "timestamp", "datetime", "created_at"))
    title_col = _pick_col(df.columns, ("title", "headline", "event"))
    genre_col = _pick_col(df.columns, ("type", "genre", "category", "discourse_type"))
    loc_col = _pick_col(df.columns, ("location", "place", "city"))
    id_col = _pick_col(df.columns, ("id", "doc_id", "slug", "url"))
    if not text_col or not date_col:
        raise ValueError(f"Unexpected Factbase columns: {list(df.columns)}")

    records: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        raw_txt = str(row[text_col] or "").strip()
        if not raw_txt:
            continue
        raw_date = str(row[date_col] or "").strip()
        if not raw_date:
            continue
        parsed_ts = pd.to_datetime(raw_date, utc=True, errors="coerce")
        if pd.isna(parsed_ts):
            continue
        has_time = bool(re.search(r"\d{2}:\d{2}", raw_date)) and not raw_date.endswith("00:00:00")
        date_iso = parsed_ts.strftime("%Y-%m-%d")
        ts_utc = parsed_ts.strftime("%Y-%m-%dT%H:%M:%SZ") if has_time else f"{date_iso}T00:00:00Z"
        if ts_utc < CUTOFFS.data_start_utc:
            continue

        title = str(row[title_col] or "").strip() if title_col else ""
        raw_genre = str(row[genre_col] or "").strip() if genre_col else ""
        loc = str(row[loc_col] or "").strip() if loc_col else ""
        doc_key = str(row[id_col] or idx).strip() if id_col else str(idx)

        turns = parse_speaker_turns(raw_txt, default_speaker="TRUMP")
        wcount = count_trump_words(turns)
        if wcount < min_trump_words:
            continue
        records.append(
            {
                "doc_id": f"factbase_{re.sub(r'[^A-Za-z0-9_-]+', '_', doc_key)[:64]}",
                "source": "factbase",
                "genre": normalize_genre(raw_genre, title=title),
                "title": title or "Roll Call Factbase Transcript",
                "location": loc,
                "speech_date": date_iso,
                "speech_timestamp_utc": ts_utc,
                "has_exact_time": has_time,
                "text": render_turns_text(turns),
                "turns_json": json.dumps(turns, ensure_ascii=False),
                "trump_word_count": int(wcount),
            }
        )
    logger.info("Loaded %d Factbase speeches.", len(records))
    return records


def load_govinfo_dcpd(raw_path: Path, min_trump_words: int = 50) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load and clean spoken transcripts from GovInfo GPO DCPD parquet."""
    if not raw_path.exists():
        logger.warning("GovInfo DCPD parquet not found at %s; skipping.", raw_path)
        return [], {"raw_rows": 0, "non_spoken_dropped": 0, "short_dropped": 0, "kept": 0}

    df = pd.read_parquet(raw_path)
    logger.info("GovInfo DCPD columns: %s (rows=%d)", list(df.columns), len(df))

    records: List[Dict[str, Any]] = []
    non_spoken_dropped = 0
    short_dropped = 0

    for _, row in df.iterrows():
        title = str(row.get("title") or "").strip()
        categories = str(row.get("categories") or "").strip()
        note_text = str(row.get("note_text") or "").strip()
        locations = str(row.get("locations") or "").strip()
        if not locations and "Locations:" in categories:
            m_loc = re.search(
                r"Locations:\s*(.+?)(?:\bNames:|\bSubjects:|\bDCPD Number:|$)", categories
            )
            if m_loc:
                locations = m_loc.group(1).strip().rstrip(".")
        date_str = str(row.get("date_str") or "").strip()
        pkg_id = str(row.get("pkg_id") or "").strip()

        if not is_dcpd_spoken(title, categories, note_text):
            non_spoken_dropped += 1
            continue

        try:
            date_iso = dt.datetime.strptime(date_str, "%B %d, %Y").strftime("%Y-%m-%d")
        except ValueError:
            continue

        speech_date_utc, ts_utc, has_exact_time = parse_dcpd_timestamp(
            date_iso, locations, note_text, title=title
        )
        if ts_utc < CUTOFFS.data_start_utc:
            continue

        body_paras = json.loads(row["body_paras_json"]) if row.get("body_paras_json") else []
        turns = parse_dcpd_turns(body_paras)
        wcount = count_trump_words(turns)
        if wcount < min_trump_words:
            short_dropped += 1
            continue

        # Clean location string (strip trailing period)
        loc_clean = locations.split(";")[0].strip().rstrip(".") if locations else ""
        genre = normalize_genre("", title=title, categories=categories)
        records.append(
            {
                "doc_id": f"dcpd_{pkg_id}",
                "source": "govinfo_dcpd",
                "genre": genre,
                "title": title,
                "location": loc_clean,
                "speech_date": speech_date_utc,
                "speech_timestamp_utc": ts_utc,
                "has_exact_time": bool(has_exact_time),
                "text": render_turns_text(turns),
                "turns_json": json.dumps(turns, ensure_ascii=False),
                "trump_word_count": int(wcount),
            }
        )

    stats = {
        "raw_rows": int(len(df)),
        "non_spoken_dropped": non_spoken_dropped,
        "short_dropped": short_dropped,
        "kept": len(records),
    }
    logger.info("Loaded %d spoken GovInfo DCPD transcripts (stats=%s).", len(records), stats)
    return records, stats


# ---------------------------------------------------------------------------
# Social Stream Cleaning (Twitter + Truth Social)
# ---------------------------------------------------------------------------

def clean_twitter_df(raw_path: Path, min_chars: int = 15) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean Trump Twitter archive (`fschlatt/trump-tweets`)."""
    if not raw_path.exists():
        logger.warning("Twitter parquet not found at %s; skipping.", raw_path)
        return pd.DataFrame(), {"raw_rows": 0, "kept_rows": 0}

    df = pd.read_parquet(raw_path)
    logger.info("Twitter columns: %s (rows=%d)", list(df.columns), len(df))
    raw_count = len(df)

    dt_col = _pick_col(df.columns, ("datetime", "date", "created_at"))
    txt_col = _pick_col(df.columns, ("text", "content"))
    rt_col = _pick_col(df.columns, ("is_retweet", "isRetweet", "retweet"))
    id_col = _pick_col(df.columns, ("id", "post_id"))
    fav_col = _pick_col(df.columns, ("favorites", "favourites_count", "likes"))
    rts_col = _pick_col(df.columns, ("retweets", "reblogs_count"))

    ts = pd.to_datetime(df[dt_col], utc=True, errors="coerce")
    df = df.assign(_ts=ts).dropna(subset=["_ts"])
    cutoff_start = pd.Timestamp(CUTOFFS.data_start_utc)
    df = df[df["_ts"] >= cutoff_start]
    post_2015_count = len(df)

    # Drop explicit retweets
    if rt_col is not None:
        is_rt = df[rt_col].astype(str).str.lower().isin(("true", "1", "t", "yes"))
        df = df[~is_rt]

    rows: List[Dict[str, Any]] = []
    rt_text_dropped = 0
    short_dropped = 0
    for idx, row in df.iterrows():
        raw_txt = str(row[txt_col] or "")
        if is_repost_text(raw_txt):
            rt_text_dropped += 1
            continue
        cleaned = clean_social_text(raw_txt)
        if len(cleaned) < min_chars:
            short_dropped += 1
            continue
        favs = int(pd.to_numeric(row[fav_col], errors="coerce") or 0) if fav_col else 0
        rts = int(pd.to_numeric(row[rts_col], errors="coerce") or 0) if rts_col else 0
        pid = str(row[id_col]) if id_col else str(idx)
        rows.append(
            {
                "post_id": f"tw_{pid}",
                "platform": "TWITTER",
                "created_at_utc": row["_ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "text": cleaned,
                "is_repost": False,
                "engagement": int(favs + rts),
                "gdelt_avg_tone": np.nan,
                "gdelt_total_events": np.nan,
            }
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.drop_duplicates(subset=["post_id"]).drop_duplicates(
            subset=["created_at_utc", "text"]
        )
    stats = {
        "raw_rows": raw_count,
        "after_2015_slice": post_2015_count,
        "rt_text_dropped": rt_text_dropped,
        "short_or_url_only_dropped": short_dropped,
        "kept_rows": int(len(out_df)),
    }
    logger.info("Cleaned Twitter posts: %s", stats)
    return out_df, stats


def clean_truth_social_df(
    hf_path: Path, stiles_path: Optional[Path] = None, min_chars: int = 15
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean Truth Social archive (`chrissoria/trump-truth-social` or Stiles CSV fallback)."""
    if hf_path.exists():
        # Read only needed columns to minimize memory footprint
        all_cols = list(pq.ParquetFile(hf_path).schema_arrow.names)
        want = [
            c
            for c in (
                "post_id", "id", "datetime", "created_at", "text", "content_html", "content",
                "replies_count", "reblogs_count", "favourites_count",
                "gdelt_avg_tone", "gdelt_total_events",
            )
            if c in all_cols
        ]
        df = pd.read_parquet(hf_path, columns=want)
        source_used = "chrissoria_hf"
    elif stiles_path is not None and stiles_path.exists():
        df = pd.read_csv(stiles_path, low_memory=False)
        source_used = "stiles_github"
    else:
        logger.warning("No Truth Social raw dataset found; skipping.")
        return pd.DataFrame(), {"raw_rows": 0, "kept_rows": 0}

    logger.info("Truth Social (%s) columns: %s (rows=%d)", source_used, list(df.columns), len(df))
    raw_count = len(df)

    dt_col = _pick_col(df.columns, ("datetime", "created_at", "date"))
    txt_col = _pick_col(df.columns, ("text", "content"))
    html_col = _pick_col(df.columns, ("content_html",))
    id_col = _pick_col(df.columns, ("post_id", "id"))
    rep_col = _pick_col(df.columns, ("replies_count",))
    reb_col = _pick_col(df.columns, ("reblogs_count",))
    fav_col = _pick_col(df.columns, ("favourites_count",))
    tone_col = _pick_col(df.columns, ("gdelt_avg_tone",))
    ev_col = _pick_col(df.columns, ("gdelt_total_events",))

    ts = pd.to_datetime(df[dt_col], utc=True, errors="coerce")
    df = df.assign(_ts=ts).dropna(subset=["_ts"])

    rows: List[Dict[str, Any]] = []
    retruth_dropped = 0
    short_dropped = 0

    for idx, row in df.iterrows():
        raw_txt = str(row[txt_col] or "").strip() if txt_col else ""
        if not raw_txt and html_col:
            raw_txt = str(row[html_col] or "").strip()
        if not raw_txt:
            short_dropped += 1
            continue
        if is_repost_text(raw_txt):
            retruth_dropped += 1
            continue
        cleaned = clean_social_text(raw_txt)
        if is_repost_text(cleaned):
            retruth_dropped += 1
            continue
        if len(cleaned) < min_chars:
            short_dropped += 1
            continue

        reps = int(pd.to_numeric(row[rep_col], errors="coerce") or 0) if rep_col else 0
        rebs = int(pd.to_numeric(row[reb_col], errors="coerce") or 0) if reb_col else 0
        favs = int(pd.to_numeric(row[fav_col], errors="coerce") or 0) if fav_col else 0
        tone = float(row[tone_col]) if (tone_col and pd.notna(row[tone_col])) else np.nan
        events = float(row[ev_col]) if (ev_col and pd.notna(row[ev_col])) else np.nan
        pid = str(row[id_col]) if id_col else str(idx)
        rows.append(
            {
                "post_id": f"ts_{pid}",
                "platform": "TRUTH_SOCIAL",
                "created_at_utc": row["_ts"].strftime("%Y-%m-%dT%H:%M:%SZ"),
                "text": cleaned,
                "is_repost": False,
                "engagement": int(reps + rebs + favs),
                "gdelt_avg_tone": tone,
                "gdelt_total_events": events,
            }
        )

    out_df = pd.DataFrame(rows)
    if not out_df.empty:
        out_df = out_df.drop_duplicates(subset=["post_id"]).drop_duplicates(
            subset=["created_at_utc", "text"]
        )

    stats = {
        "source_used": source_used,
        "raw_rows": raw_count,
        "retruth_dropped": retruth_dropped,
        "media_url_or_short_dropped": short_dropped,
        "kept_rows": int(len(out_df)),
        "gdelt_populated_rows": int(out_df["gdelt_avg_tone"].notna().sum()) if not out_df.empty else 0,
    }
    logger.info("Cleaned Truth Social posts: %s", stats)
    return out_df, stats


# ---------------------------------------------------------------------------
# End-to-End Clean & Deduplicate Orchestrator
# ---------------------------------------------------------------------------

def run_clean_dedup(
    raw_dir: Path,
    processed_dir: Path,
    min_trump_words: int = 50,
) -> Dict[str, Any]:
    """Run full cleaning, speaker-turn parsing, cross-source dedup, and splitting."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load all spoken corpora
    fb_records = load_factbase(raw_dir / "factbase.parquet", min_trump_words=min_trump_words)
    dcpd_records, dcpd_stats = load_govinfo_dcpd(
        raw_dir / "govinfo_dcpd.parquet", min_trump_words=min_trump_words
    )
    chronos_records = load_trump_chronos(
        raw_dir / "trump_chronos.csv", min_trump_words=min_trump_words
    )

    all_speeches = fb_records + dcpd_records + chronos_records
    logger.info(
        "Total raw spoken records before dedup: %d (factbase=%d, govinfo_dcpd=%d, trump_chronos=%d)",
        len(all_speeches),
        len(fb_records),
        len(dcpd_records),
        len(chronos_records),
    )

    # 2. Cross-source & within-source deduplication BEFORE splitting!
    deduped_speeches, dedup_stats = deduplicate_speeches(
        all_speeches,
        day_window=2,
        jaccard_threshold=0.35,
        containment_threshold=0.60,
        ngram_n=5,
    )
    logger.info(
        "After deduplication: kept=%d, dropped=%d (%s)",
        dedup_stats["kept_count"],
        dedup_stats["dropped_count"],
        dedup_stats["dropped_by_pair"],
    )

    # 3. Assign chronological split strictly obeying CUTOFFS
    final_speeches: List[Dict[str, Any]] = []
    pre_cutoff_dropped = 0
    for rec in deduped_speeches:
        sp = assign_split(rec["speech_timestamp_utc"])
        if sp is None:
            pre_cutoff_dropped += 1
            continue
        rec["split"] = sp
        final_speeches.append(rec)

    speech_cols = [
        "doc_id",
        "source",
        "genre",
        "title",
        "location",
        "speech_date",
        "speech_timestamp_utc",
        "has_exact_time",
        "split",
        "text",
        "turns_json",
        "trump_word_count",
    ]
    speeches_df = pd.DataFrame(final_speeches, columns=speech_cols)
    speeches_out = processed_dir / "speeches_clean.parquet"
    speeches_df.to_parquet(speeches_out, index=False, compression="zstd", compression_level=12)
    logger.info(
        "Wrote %d cleaned speeches -> %s (%.2f MB)",
        len(speeches_df),
        speeches_out,
        speeches_out.stat().st_size / 1e6,
    )

    # 4. Clean social streams
    tw_df, tw_stats = clean_twitter_df(raw_dir / "trump_tweets.parquet")
    ts_df, ts_stats = clean_truth_social_df(
        raw_dir / "truth_social_hf.parquet",
        stiles_path=raw_dir / "truth_social_stiles.csv",
    )
    social_cols = [
        "post_id",
        "platform",
        "created_at_utc",
        "text",
        "is_repost",
        "engagement",
        "gdelt_avg_tone",
        "gdelt_total_events",
    ]
    social_parts = [d for d in (tw_df, ts_df) if not d.empty]
    social_df = (
        pd.concat(social_parts, ignore_index=True)[social_cols]
        if social_parts
        else pd.DataFrame(columns=social_cols)
    )
    if not social_df.empty:
        social_df = social_df.sort_values(["created_at_utc", "post_id"]).reset_index(drop=True)
    social_out = processed_dir / "social_clean.parquet"
    social_df.to_parquet(social_out, index=False, compression="zstd", compression_level=12)
    logger.info(
        "Wrote %d cleaned social posts -> %s (%.2f MB)",
        len(social_df),
        social_out,
        social_out.stat().st_size / 1e6,
    )

    summary = {
        "speeches": {
            "raw_counts_by_source": {
                "factbase": len(fb_records),
                "govinfo_dcpd": len(dcpd_records),
                "trump_chronos": len(chronos_records),
            },
            "govinfo_dcpd_filter_stats": dcpd_stats,
            "dedup_stats": dedup_stats,
            "pre_cutoff_dropped": pre_cutoff_dropped,
            "final_count": int(len(speeches_df)),
            "counts_by_split": speeches_df["split"].value_counts().to_dict() if not speeches_df.empty else {},
            "counts_by_source": speeches_df["source"].value_counts().to_dict() if not speeches_df.empty else {},
            "counts_by_genre": speeches_df["genre"].value_counts().to_dict() if not speeches_df.empty else {},
            "exact_time_count": int(speeches_df["has_exact_time"].sum()) if not speeches_df.empty else 0,
            "date_min": str(speeches_df["speech_date"].min()) if not speeches_df.empty else None,
            "date_max": str(speeches_df["speech_date"].max()) if not speeches_df.empty else None,
        },
        "social": {
            "twitter": tw_stats,
            "truth_social": ts_stats,
            "total_kept": int(len(social_df)),
            "date_min": str(social_df["created_at_utc"].min()) if not social_df.empty else None,
            "date_max": str(social_df["created_at_utc"].max()) if not social_df.empty else None,
        },
    }
    stats_out = processed_dir / "clean_dedup_stats.json"
    stats_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    paths = ProjectPaths()
    parser = argparse.ArgumentParser(description="Clean, parse turns, and deduplicate SLF data.")
    parser.add_argument("--raw-dir", type=Path, default=paths.raw_dir)
    parser.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    parser.add_argument("--min-trump-words", type=int, default=50)
    args = parser.parse_args(argv)

    summary = run_clean_dedup(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        min_trump_words=args.min_trump_words,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
