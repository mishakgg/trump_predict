"""Training set v3: v2 without other people's words in the tweet days, plus Truth Social days.

v2 problems this fixes:
  - About half of the 2015 tweets and 14% of the 2016 tweets quote another account (`"@user: ...`), so
    their words were trained as Trump's. Those posts, and any `RT @` lines, are dropped.
  - Truth Social posts up to the training cutoff appeared only in headers, never as targets.

Writes, next to the v2 files:
  - `sft_train_v3_clean.jsonl`: v2 with the tweet days rebuilt without quotes and retweets
  - `sft_train_v3.jsonl`: v3_clean plus `TRUTH_SOCIAL_DAILY` documents (2022 to the cutoff)
  - `v3_corpus_report.json`
and, with `--pilot-dir`, 20% subsets of all three train sets that share the same speeches.
Validation and prospective files are not changed, so every arm is scored on the same documents.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import pandas as pd

from slf.config import CUTOFFS
from slf.data.build_corpus import compute_recency_weight, format_context_header

logger = logging.getLogger(__name__)

_OTHER_VOICE_RE = re.compile(r'^\s*(?:["\u201c\u201d]+\s*@\w+|RT\s+@\w+)', re.IGNORECASE)
DAILY_GENRES = {"TWITTER": "TWITTER_DAILY", "TRUTH_SOCIAL": "TRUTH_SOCIAL_DAILY"}
_DAILY_NAMES = {"TWITTER": ("Twitter", "twday", "twitter_daily"), "TRUTH_SOCIAL": ("Truth Social", "tsday", "truth_social_daily")}


def is_other_voice(text: str) -> bool:
    """A quote of another account or a retweet: not the speaker's own words."""
    return bool(_OTHER_VOICE_RE.match(str(text or "")))


def is_daily_bundle(genre: Any) -> bool:
    """Posts bundled by day (any platform), as opposed to a speech or interview."""
    return str(genre or "").upper().endswith("_DAILY")


def build_daily_samples(
    social: pd.DataFrame, platform: str, start_utc: str, end_utc: str, min_words_per_day: int = 20
) -> Dict[str, Any]:
    """One supervised document per UTC day of the speaker's own posts on `platform`."""
    location, tag, doc_prefix = _DAILY_NAMES[platform]
    genre = DAILY_GENRES[platform]
    df = social[
        (social["platform"] == platform)
        & (social["created_at_utc"] >= start_utc)
        & (social["created_at_utc"] <= end_utc)
    ]
    if "is_repost" in df:
        df = df[~df["is_repost"].fillna(False).astype(bool)]
    texts = df["text"].fillna("").astype(str).str.strip()
    other = texts.map(is_other_voice)
    df = df.assign(text=texts)[(texts != "") & ~other].sort_values(["created_at_utc", "post_id"])

    samples: List[Dict[str, Any]] = []
    for day, grp in df.groupby(df["created_at_utc"].str.slice(0, 10), sort=True):
        day_text = "\n".join(grp["text"])
        if len(day_text.split()) < min_words_per_day:
            continue
        ts = f"{day}T00:00:00Z"
        samples.append({
            "sample_id": f"train_{tag}_{day}",
            "doc_id": f"{doc_prefix}_{day}",
            "source": doc_prefix,
            "split": "train",
            "genre": genre,
            "speech_date": str(day),
            "speech_timestamp_utc": ts,
            "has_exact_time": False,
            "location": location,
            "title": f"Daily {location} Posts ({day})",
            "recency_weight": compute_recency_weight(ts, split="train"),
            "context_header": format_context_header(
                speech_date=str(day), speech_timestamp_utc=ts, genre=genre, location=location,
                title=f"Daily {location} Posts ({day}, {len(grp)} posts)", paired_posts=[],
            ),
            "turns": [{"speaker": "TRUMP", "text": day_text}],
            "trump_text": day_text,
            "context_post_ids": [],
            "max_context_timestamp_utc": None,
        })
    return {
        "samples": samples,
        "posts_in_window": int(len(texts)),
        "other_voice_dropped": int(other.sum()),
        "words": int(sum(len(s["trump_text"].split()) for s in samples)),
    }


def in_pilot(doc_id: str, fraction: float, salt: str = "v3pilot") -> bool:
    """Stable choice by document id, so every arm's subset holds the same speeches."""
    h = int(hashlib.sha1(f"{salt}:{doc_id}".encode()).hexdigest()[:8], 16)
    return h < fraction * 0x100000000


def _read(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(path: Path, rows: Iterable[Mapping[str, Any]]) -> int:
    n = 0
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    tmp.replace(path)
    return n


def _summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    c: Counter = Counter()
    words: Counter = Counter()
    for r in rows:
        g = str(r.get("genre", "")).upper()
        c[g] += 1
        words[g] += len(str(r.get("trump_text") or "").split())
    return {"docs": dict(c), "words": dict(words), "total_docs": len(rows), "total_words": sum(words.values())}


def build_v3(processed_dir: Path, pilot_dir: Path | None = None, pilot_fraction: float = 0.2) -> Dict[str, Any]:
    v2 = _read(processed_dir / "sft_train_v2.jsonl")
    social = pd.read_parquet(processed_dir / "social_clean.parquet")
    old_days = [r for r in v2 if str(r.get("genre", "")).upper() == "TWITTER_DAILY"]
    speeches = [r for r in v2 if not is_daily_bundle(r.get("genre"))]

    tw = build_daily_samples(social, "TWITTER", CUTOFFS.data_start_utc, CUTOFFS.train_end_utc)
    ts = build_daily_samples(social, "TRUTH_SOCIAL", CUTOFFS.data_start_utc, CUTOFFS.train_end_utc)
    clean = speeches + tw["samples"]
    full = clean + ts["samples"]
    order = lambda r: (str(r.get("speech_timestamp_utc", "")), str(r.get("doc_id", "")))
    clean.sort(key=order)
    full.sort(key=order)
    _write(processed_dir / "sft_train_v3_clean.jsonl", clean)
    _write(processed_dir / "sft_train_v3.jsonl", full)

    old_words = sum(len(str(r.get("trump_text") or "").split()) for r in old_days)
    report: Dict[str, Any] = {
        "train_end_utc": CUTOFFS.train_end_utc,
        "twitter_days": {"v2_docs": len(old_days), "v2_words": old_words, "v3_docs": len(tw["samples"]),
                         "v3_words": tw["words"], "posts_dropped_as_other_voice": tw["other_voice_dropped"],
                         "posts_in_window": tw["posts_in_window"]},
        "truth_social_days": {"docs": len(ts["samples"]), "words": ts["words"],
                              "posts_dropped_as_other_voice": ts["other_voice_dropped"],
                              "posts_in_window": ts["posts_in_window"]},
        "v2": _summary(v2), "v3_clean": _summary(clean), "v3": _summary(full),
    }
    if pilot_dir is not None:
        pilot_dir.mkdir(parents=True, exist_ok=True)
        pick = lambda rows: [r for r in rows if in_pilot(str(r["doc_id"]), pilot_fraction)]
        arms = {"v2": pick(v2), "v3_clean": pick(clean), "v3_full": pick(full)}
        report["pilot"] = {"fraction": pilot_fraction}
        for name, rows in arms.items():
            _write(pilot_dir / f"{name}_train.jsonl", rows)
            report["pilot"][name] = _summary(rows)
        same = {str(r["doc_id"]) for r in arms["v2"] if not is_daily_bundle(r.get("genre"))}
        assert same == {str(r["doc_id"]) for r in arms["v3_full"] if not is_daily_bundle(r.get("genre"))}
    (processed_dir / "v3_corpus_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--pilot-dir", type=Path, default=None)
    p.add_argument("--pilot-fraction", type=float, default=0.2)
    args = p.parse_args()
    rep = build_v3(args.processed_dir, args.pilot_dir, args.pilot_fraction)
    logger.info("%s", json.dumps({k: rep[k] for k in ("twitter_days", "truth_social_days")}, indent=2))
    for k in ("v2", "v3_clean", "v3"):
        logger.info("%s: %d docs, %d words", k, rep[k]["total_docs"], rep[k]["total_words"])


if __name__ == "__main__":
    main()
