"""Where recordings of Trump speaking come from, and which listed items to keep.

Each `Source` is one channel, playlist, podcast feed or search query. Discovery lists its items and
keeps those whose title and length pass the filters below; voice identification later drops any
kept item in which Trump does not actually speak.

Tiers follow the agreed order:
  1. Government footage (US federal works, public domain). Mostly duplicates GPO transcripts that are
     already in the corpus, so its main uses are calibrating the pipeline against those transcripts and
     covering events the GPO has not published yet.
  2. Long-form interviews, podcasts and full event streams, above all 2021-2024, the biggest gap.
  3. Older TV and radio (2011-2015 and earlier). Only through reviewed search seeds.

Channel handles and podcast names have not all been checked from this workspace (it cannot reach
YouTube or Apple). `discover` logs every source that does not resolve, so the first run shows which
entries need fixing.

Safety rules that hold for every source:
  - No open-ended search results are downloaded without review. Seeds resolve through a search, so
    their hits land in a review file that a person approves (`needs_review`).
  - Titles that suggest impressions, parodies, AI voices, reactions or compilations are dropped,
    because a convincing imitation could pass voice identification.
  - Other members of the Trump family are excluded by title.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

TRUMP_TITLE = r"\b(?:donald\s+(?:j\.?\s+)?trump|president\s+trump|former\s+president\s+trump|trump)\b"

# Imitations, edits and clips: dropped even from trusted channels.
IMITATION_OR_EDIT = (
    r"\b(?:impression|impersonat\w*|parody|spoof|deep\s*fake|"
    r"(?:ai|a\.i\.)\b.{0,30}\b(?:voice|clone|generated|cover|sings?|reads?|narrat\w*)|"
    r"(?:voice|clone)\s+(?:ai|a\.i\.)|ai[- ]generated|"
    r"react(?:s|ion|ing)?|mashup|remix|song|music\s+video|lyrics|rap|cartoon|animated|meme|"
    r"compilation|supercut|highlights?|best\s+(?:of|moments)|funniest|top\s+\d+|#shorts|shorts|"
    r"snl|saturday\s+night\s+live|lip\s*read\w*|body\s+language|fact[- ]?check\w*|explained|"
    r"breakdown|trailer|teaser|preview|recap|in\s+\d+\s+minutes)\b"
)
OTHER_TRUMPS = (
    r"\b(?:eric\s+trump|lara\s+trump|donald\s+trump\s+jr\.?|don(?:ald)?\s+jr\.?|trump\s+jr\.?|melania|"
    r"ivanka|barron|tiffany\s+trump|kai\s+trump|fred\s+trump|mary\s+(?:l\.\s+)?trump)\b"
)
# Episodes about him rather than with him.
ABOUT_NOT_WITH = r"\b(?:on|about|vs\.?|versus|after|without|against|debunk\w*|why|how)\s+(?:donald\s+)?trump\b"
# Signs that he is actually on the episode. Daily talk and radio shows put "Trump" in many titles because
# they talk about him; on the first Kaggle run (25 Dec 2026) the title rule alone kept 3,911 episodes.
_NAME = r"(?:president\s+|former\s+president\s+)?(?:donald\s+(?:j\.?\s+)?)?trump"
WITH_HIM = (
    rf"(?:^|[-\u2013\u2014|:#]\s*|\bw/\s*|\bft\.?\s+|\bfeat\.?\s+|\bfeaturing\s+|\bguest:?\s+)(?:\d+\s*[-:]\s*)?{_NAME}\s*(?:$|[|:\-\u2013\u2014(\[])"
    rf"|\b(?:with|joins?|joined\s+by|interviews?|sits?\s+down\s+with|one[- ]on[- ]one\s+with|speaks?\s+with|talks?\s+(?:to|with)|conversation\s+with)\s+{_NAME}\b"
    rf"|\b{_NAME}\s+(?:joins|calls\s+in|sits\s+down|speaks\s+(?:to|with)|talks\s+(?:to|with)|interview|exclusive|on\s+the\s+(?:show|line|phone))\b"
    r"|\b(?:full|exclusive|entire|complete)\s+interview\b|\binterview\s+with\b"
)


@dataclass(frozen=True)
class Source:
    source_id: str
    kind: str  # "youtube": channel or playlist URL | "podcast": name looked up on Apple | "rss": feed URL | "seed": search query
    target: str
    tier: int
    rights: str  # "public_domain" | "research_use"
    medium: str  # "official" | "event_stream" | "own_video" | "podcast" | "tv" | "radio" | "x_spaces"
    genre_hint: str  # default genre before the title is read: REMARKS, INTERVIEW, RALLY, SPEECH, DEBATE
    min_minutes: float = 10.0
    max_minutes: float = 360.0
    date_from: str = "2011-01-01"
    date_to: str = "2100-01-01"
    require_trump_in_title: bool = True
    require_with_him: bool = False  # podcasts and radio: the title must show he is on (WITH_HIM)
    title_must: Optional[str] = None  # extra pattern on top of the Trump pattern
    needs_review: bool = False
    note: str = ""
    expect_year: Optional[int] = None  # seeds: hits more than a year away are dropped


def _yt(source_id: str, url: str, **kw) -> Source:
    return Source(source_id=source_id, kind="youtube", target=url, **kw)


def _pod(name: str, **kw) -> Source:
    sid = "pod_" + re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:40]
    kw.setdefault("tier", 2)
    kw.setdefault("rights", "research_use")
    kw.setdefault("medium", "podcast")
    kw.setdefault("genre_hint", "INTERVIEW")
    kw.setdefault("min_minutes", 12.0)
    kw.setdefault("require_with_him", kw.get("title_must") is None)
    return Source(source_id=sid, kind="podcast", target=name, **kw)


SOURCES: List[Source] = [
    # --- Tier 1: government footage -----------------------------------------------------------------
    _yt("yt_whitehouse", "https://www.youtube.com/@WhiteHouse/videos", tier=1, rights="public_domain",
        medium="official", genre_hint="REMARKS", min_minutes=4, date_from="2025-01-20",
        note="Second term only: the same channel carried Biden's videos 2021-2025"),
    _yt("yt_whitehouse_streams", "https://www.youtube.com/@WhiteHouse/streams", tier=1, rights="public_domain",
        medium="official", genre_hint="REMARKS", min_minutes=4, date_from="2025-01-20"),
    _yt("yt_trump_whitehouse_archived", "https://www.youtube.com/@TrumpWhiteHouse45/videos", tier=1,
        rights="public_domain", medium="official", genre_hint="REMARKS", min_minutes=4,
        date_from="2017-01-20", date_to="2021-01-21", note="Handle unverified"),
    # --- Tier 2: full event streams and long-form media ----------------------------------------------
    _yt("yt_rsbn", "https://www.youtube.com/@RSBN/streams", tier=2, rights="research_use", medium="event_stream",
        genre_hint="SPEECH", min_minutes=20, note="Full rallies and out-of-office speeches 2021-2024; handle unverified"),
    _yt("yt_donaldjtrump", "https://www.youtube.com/@DonaldJTrump/videos", tier=2, rights="research_use",
        medium="own_video", genre_hint="SPEECH", min_minutes=3, require_trump_in_title=False,
        note="His own channel: Agenda47 videos and the 2011-2013 video blog; handle unverified"),
    _pod("The Joe Rogan Experience", min_minutes=30),
    _pod("This Past Weekend w/ Theo Von", min_minutes=30),
    _pod("Full Send Podcast"),
    _pod("Impaulsive with Logan Paul"),
    _pod("Flagrant with Andrew Schulz"),
    _pod("PBD Podcast"),
    _pod("All-In with Chamath, Jason, Sacks & Friedberg"),
    _pod("Bussin' With The Boys"),
    _pod("Pardon My Take"),
    _pod("Barstool Sports"),
    _pod("The Tucker Carlson Show"),
    _pod("The Megyn Kelly Show"),
    _pod("The Hugh Hewitt Show", medium="radio"),
    _pod("The Clay Travis and Buck Sexton Show", medium="radio"),
    _pod("The Sean Hannity Show", medium="radio"),
    _pod("The Mark Levin Show", medium="radio"),
    _pod("The Dan Bongino Show"),
    _pod("The Charlie Kirk Show"),
    _pod("The Benny Show"),
    _pod("Sid & Friends in the Morning", medium="radio"),
    _pod("The John Fredericks Show", medium="radio"),
    _pod("The Howie Carr Show", medium="radio"),
    _pod("Cats Roundtable", medium="radio"),
    _pod("Brian Kilmeade Show", medium="radio"),
    _pod("Lara Trump: The Right View", require_trump_in_title=False,
         title_must=r"\b(?:president|donald|father[- ]in[- ]law|dad)\b",
         note="Family show: keep only episodes that name him; voice identification does the rest"),
    _pod("Ruthless"),
    # --- Seeds: single appearances found by search, reviewed before download --------------------------
]

# (query, expected year, medium, genre). Search hits go to the review file, never straight to download.
SEEDS: List[Tuple[str, int, str, str]] = [
    ("Trump CNN town hall New Hampshire full", 2023, "tv", "INTERVIEW"),
    ("Trump Meet the Press Kristen Welker full interview", 2023, "tv", "INTERVIEW"),
    ("Trump Bret Baier full interview Fox News", 2023, "tv", "INTERVIEW"),
    ("Trump Tucker Carlson interview X full August 2023", 2023, "tv", "INTERVIEW"),
    ("Trump Elon Musk X Spaces conversation full audio", 2024, "x_spaces", "INTERVIEW"),
    ("Trump Bloomberg Economic Club Chicago Micklethwait full", 2024, "tv", "INTERVIEW"),
    ("Trump NABJ convention interview full", 2024, "tv", "INTERVIEW"),
    ("Trump Univision town hall full", 2024, "tv", "INTERVIEW"),
    ("Trump Adin Ross stream full", 2024, "podcast", "INTERVIEW"),
    ("Trump civil fraud trial testimony audio", 2023, "tv", "OTHER"),
    ("Trump 2016 presidential debate full", 2016, "tv", "DEBATE"),
    ("Trump 2020 presidential debate full", 2020, "tv", "DEBATE"),
    ("Trump Biden debate CNN June 2024 full", 2024, "tv", "DEBATE"),
    ("Trump Harris debate ABC full", 2024, "tv", "DEBATE"),
    ("Republican primary debate 2015 full Trump", 2015, "tv", "DEBATE"),
    ("Republican primary debate 2016 full Trump", 2016, "tv", "DEBATE"),
    ("Trump 60 Minutes interview full 2015", 2015, "tv", "INTERVIEW"),
    ("Trump Fox and Friends phone interview 2014", 2014, "tv", "INTERVIEW"),
    ("Trump Fox and Friends phone interview 2013", 2013, "tv", "INTERVIEW"),
    ("From the Desk of Donald Trump video blog", 2012, "own_video", "SPEECH"),
    ("Trump Howard Stern interview full", 2006, "radio", "INTERVIEW"),
    ("Trump Larry King Live full interview", 1999, "tv", "INTERVIEW"),
    ("Trump Oprah 1988 interview", 1988, "tv", "INTERVIEW"),
    ("Trump David Letterman full interview", 2011, "tv", "INTERVIEW"),
    ("Trump CPAC 2011 speech full", 2011, "event_stream", "SPEECH"),
]

for _q, _year, _medium, _genre in SEEDS:
    SOURCES.append(Source(
        source_id="seed_" + re.sub(r"[^a-z0-9]+", "_", _q.lower()).strip("_")[:48],
        kind="seed", target=_q, tier=3 if _year < 2015 else 2, rights="research_use", medium=_medium,
        genre_hint=_genre, min_minutes=8 if _genre != "DEBATE" else 45, needs_review=True,
        expect_year=_year, require_trump_in_title=True,
    ))


_TRUMP_RE = re.compile(TRUMP_TITLE, re.I)
_EDIT_RE = re.compile(IMITATION_OR_EDIT, re.I)
_FAMILY_RE = re.compile(OTHER_TRUMPS, re.I)
_ABOUT_RE = re.compile(ABOUT_NOT_WITH, re.I)
_WITH_RE = re.compile(WITH_HIM, re.I)


def title_reason(title: str, source: Source) -> Optional[str]:
    """Why a listed title is dropped, or None to keep it. Pure, so the rules are testable."""
    t = str(title or "")
    if _EDIT_RE.search(t):
        return "imitation_or_edit"
    if _FAMILY_RE.search(t) and source.title_must is None:
        return "other_family_member"
    if source.require_trump_in_title and not _TRUMP_RE.search(t):
        return "no_trump_in_title"
    if source.title_must and not re.search(source.title_must, t, re.I):
        return "title_must_failed"
    if source.medium in ("podcast", "radio") and _ABOUT_RE.search(t) and not re.search(
        r"\b(?:with|ft\.?|feat\.?|featuring|interview|joins|president\s+trump\s*[:|-])", t, re.I
    ):
        return "about_not_with"
    if source.require_with_him and not _WITH_RE.search(t):
        return "no_sign_he_is_on"
    return None


def length_reason(duration_s: Optional[float], source: Source) -> Optional[str]:
    if duration_s is None:
        return None  # unknown in flat listings; checked again after full metadata
    m = float(duration_s) / 60.0
    if m < source.min_minutes:
        return "too_short"
    if m > source.max_minutes:
        return "too_long"
    return None


def date_reason(date_iso: Optional[str], source: Source) -> Optional[str]:
    if not date_iso:
        return None
    d = date_iso[:10]
    if d < source.date_from[:10]:
        return "before_source_window"
    if d >= source.date_to[:10]:
        return "after_source_window"
    if source.expect_year is not None and abs(int(d[:4]) - source.expect_year) > 1:
        return "seed_year_mismatch"
    return None


def by_id() -> Dict[str, Source]:
    out: Dict[str, Source] = {}
    for s in SOURCES:
        assert s.source_id not in out, f"duplicate source id {s.source_id}"
        out[s.source_id] = s
    return out
