"""Make machine transcripts read like the human transcripts already in the corpus.

Human transcripts (GPO, APP, TRUMP-CHRONOS) leave out fillers and stage noises; Whisper sometimes
keeps fillers and, on applause or music, invents loops ("Thank you. Thank you. ..."), boilerplate
("Thanks for watching") and bracketed tags. If these stayed in, part of any BPB change would only
measure how the transcripts were made. `style_stats` measures the remaining difference, so the
report can show it per source.
"""

from __future__ import annotations

import re
from typing import Dict, List

FILLER_WORDS = ("uh", "um", "umm", "uhm", "uh-huh", "erm", "er", "ah", "hmm", "hm", "mm", "mhm", "mm-hmm")
_FILLER_RE = re.compile(r"(?<![\w'-])(?:" + "|".join(re.escape(w) for w in sorted(FILLER_WORDS, key=len, reverse=True))
                        + r")(?![\w'-])[,.]?\s*", re.I)
_TAG_RE = re.compile(r"\[[^\]]{0,40}\]|\((?:applause|laughter|music|cheers|crosstalk|inaudible|booing)[^)]{0,20}\)|[♪♫]+", re.I)
_BOILERPLATE_RE = re.compile(
    r"(?:thanks?\s+(?:you\s+)?for\s+watching[.!]?|please\s+(?:like\s+and\s+)?subscribe[.!]?|"
    r"(?:subtitles|captions|transcription)\s+by\s+\S+(?:\s+\S+)?|transcribed\s+by\s+\S+|amara\.org\S*)",
    re.I,
)
_WS_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _key(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower())


def collapse_loops(text: str, max_unigram: int = 6, max_ngram: int = 4, max_n: int = 8) -> str:
    """Cut runs of the same 1..max_n word sequence repeated back to back.

    Real speech repeats ("very, very, very", "we will win, we will win, we will win"), so only runs
    longer than the limits are cut back to the limit. Decoding loops run far longer.
    """
    words = text.split()
    keys = [_key(w) for w in words]
    out: List[str] = []
    i = 0
    while i < len(words):
        cut = False
        for n in range(1, max_n + 1):  # shortest period first
            if i + 2 * n > len(words):
                continue
            unit = keys[i:i + n]
            if not any(unit):
                continue
            reps = 1
            while keys[i + reps * n:i + (reps + 1) * n] == unit:
                reps += 1
            limit = max_unigram if n == 1 else max_ngram
            if reps > limit:
                out.extend(words[i:i + n * limit])
                i += n * reps
                cut = True
                break
        if not cut:
            out.append(words[i])
            i += 1
    return " ".join(out)


def _capitalise_sentences(text: str) -> str:
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)


def clean_asr_text(text: str) -> str:
    t = str(text or "").replace("\u2019", "'").replace("\u2018", "'")
    t = _TAG_RE.sub(" ", t)
    t = _BOILERPLATE_RE.sub(" ", t)
    t = _FILLER_RE.sub("", t)
    t = _WS_RE.sub(" ", t).strip()
    t = re.sub(r"\s+([,.!?;:])", r"\1", t)
    t = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", t)
    t = re.sub(r"^[,.;:\s]+", "", t)
    t = collapse_loops(t)
    return _capitalise_sentences(t)


def style_stats(text: str) -> Dict[str, float]:
    """Per-1,000-word rates of the features that differ between transcript styles."""
    t = str(text or "")
    words = t.split()
    n = max(1, len(words))
    keys = [_key(w) for w in words]
    fillers = sum(1 for k in keys if k in FILLER_WORDS)
    repeats = sum(1 for a, b in zip(keys, keys[1:]) if a and a == b)
    sentences = max(1, len(re.findall(r"[.!?](?:\s|$)", t)))
    return {
        "words": float(len(words)),
        "fillers_per_1k": round(1000 * fillers / n, 2),
        "immediate_repeats_per_1k": round(1000 * repeats / n, 2),
        "commas_per_1k": round(1000 * t.count(",") / n, 1),
        "dashes_per_1k": round(1000 * (t.count("--") + t.count("\u2014") + t.count(" - ")) / n, 1),
        "words_per_sentence": round(len(words) / sentences, 1),
        "digit_tokens_per_1k": round(1000 * sum(1 for w in words if any(c.isdigit() for c in w)) / n, 1),
    }


def match_tokens(text: str) -> List[str]:
    """Tokens for matching transcripts of the same event: lower case, no fillers, no punctuation."""
    toks = _WORD_RE.findall(str(text or "").lower().replace("\u2019", "'"))
    return [t for t in toks if t not in FILLER_WORDS]
