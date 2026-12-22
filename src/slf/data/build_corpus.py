"""Build temporally causal SFT and prospective evaluation JSONL corpora.

Pairs every cleaned speech in `speeches_clean.parquet` with strictly preceding
social posts from `social_clean.parquet` within `CONTEXT_LOOKBACK_HOURS` (72h, up
to `MAX_CONTEXT_POSTS = 12`), strictly enforcing UTC temporal causality:
- `has_exact_time=True`: `post.created_at_utc < speech.speech_timestamp_utc`
- `has_exact_time=False`: `post.created_at_utc <= (speech_date - 1 day) 23:59:59Z`

Handles the Jan 9, 2021 - Feb 20, 2022 social dark gap (and any zero-post window)
with an explicit `<NO_RECENT_POSTS>` marker inside `[RECENT_POSTS]`.

Outputs:
- `data/processed/sft_train.jsonl`
- `data/processed/sft_val.jsonl`
- `data/processed/eval_prospective.jsonl`
- `data/processed/build_corpus_stats.json`

Usage:
    python -m slf.data.build_corpus
"""

from __future__ import annotations

import argparse
import bisect
import datetime as dt
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from slf.config import (
    CONTEXT_LOOKBACK_HOURS,
    CUTOFFS,
    MAX_CONTEXT_POSTS,
    ProjectPaths,
    RECENCY_HALF_LIFE_DAYS,
)

logger = logging.getLogger(__name__)

MAX_POST_SNIPPET_CHARS = 500


def parse_utc(iso_str: str) -> dt.datetime:
    """Parse an ISO 8601 UTC timestamp string (`...Z` or `+00:00`) to aware UTC datetime."""
    s = iso_str.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(s)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def is_in_social_dark_gap(speech_timestamp_utc: str) -> bool:
    """Return True if timestamp falls within the Jan 9, 2021 - Feb 20, 2022 dark gap."""
    return (
        CUTOFFS.social_dark_gap_start_utc
        <= speech_timestamp_utc
        <= CUTOFFS.social_dark_gap_end_utc
    )


def compute_context_window(
    speech_date: str,
    speech_timestamp_utc: str,
    has_exact_time: bool,
    lookback_hours: int = CONTEXT_LOOKBACK_HOURS,
) -> Tuple[dt.datetime, dt.datetime]:
    """Return `(window_start_inclusive, cutoff_exclusive)` in UTC.

    Every paired post must satisfy:
        `window_start_inclusive <= post_dt < cutoff_exclusive`
    - When `has_exact_time=True`: `cutoff_exclusive = speech_dt` (strictly `<`).
    - When `has_exact_time=False`: `cutoff_exclusive = speech_date 00:00:00Z`, which is
      strictly equivalent to `post_dt <= (speech_date - 1 day) 23:59:59Z` for 1-second
      resolution UTC timestamps, guaranteeing zero same-day post-speech leakage.
    """
    if has_exact_time:
        cutoff_exclusive = parse_utc(speech_timestamp_utc)
        window_start = cutoff_exclusive - dt.timedelta(hours=lookback_hours)
        return window_start, cutoff_exclusive

    d = dt.date.fromisoformat(speech_date)
    cutoff_exclusive = dt.datetime(d.year, d.month, d.day, 0, 0, 0, tzinfo=dt.timezone.utc)
    cap_inclusive = cutoff_exclusive - dt.timedelta(seconds=1)
    window_start = cap_inclusive - dt.timedelta(hours=lookback_hours)
    return window_start, cutoff_exclusive


def compute_recency_weight(
    speech_timestamp_utc: str,
    split: str,
    half_life_days: float = RECENCY_HALF_LIFE_DAYS,
    min_weight: float = 0.15,
    max_weight: float = 1.0,
) -> float:
    """Compute exponential recency weight for train samples (`1.0` for val/test)."""
    if split != "train":
        return 1.0
    train_end_dt = parse_utc(CUTOFFS.train_end_utc)
    speech_dt = parse_utc(speech_timestamp_utc)
    days_before = max(0.0, (train_end_dt - speech_dt).total_seconds() / 86400.0)
    raw = math.exp(-math.log(2.0) * days_before / half_life_days)
    return round(min(max_weight, max(min_weight, raw)), 6)


class SocialIndex:
    """Sorted UTC index over cleaned social posts for O(log N) causal pairing."""

    def __init__(self, social_df: pd.DataFrame) -> None:
        if social_df.empty:
            self.epochs: List[float] = []
            self.records: List[Dict[str, Any]] = []
            return

        df_sorted = social_df.sort_values(["created_at_utc", "post_id"]).reset_index(drop=True)
        self.records = df_sorted.to_dict(orient="records")
        self.epochs = [parse_utc(r["created_at_utc"]).timestamp() for r in self.records]

    def query_strictly_preceding(
        self,
        speech_date: str,
        speech_timestamp_utc: str,
        has_exact_time: bool,
        lookback_hours: int = CONTEXT_LOOKBACK_HOURS,
        max_posts: int = MAX_CONTEXT_POSTS,
    ) -> List[Dict[str, Any]]:
        """Return up to `max_posts` most recent strictly preceding social posts (chronological)."""
        if not self.epochs or is_in_social_dark_gap(speech_timestamp_utc):
            return []

        window_start, cutoff_exclusive = compute_context_window(
            speech_date=speech_date,
            speech_timestamp_utc=speech_timestamp_utc,
            has_exact_time=has_exact_time,
            lookback_hours=lookback_hours,
        )
        lo_epoch = window_start.timestamp()
        hi_epoch = cutoff_exclusive.timestamp()

        # bisect_left(hi_epoch) guarantees every index < hi_idx has epoch < hi_epoch (STRICT <!)
        lo_idx = bisect.bisect_left(self.epochs, lo_epoch)
        hi_idx = bisect.bisect_left(self.epochs, hi_epoch)
        if hi_idx <= lo_idx:
            return []

        start_idx = max(lo_idx, hi_idx - max_posts)
        return self.records[start_idx:hi_idx]


def format_post_line(platform: str, timestamp_utc: str, text: str) -> str:
    """One `[RECENT_POSTS]` line; shared by SFT headers and RL prompts so they cannot drift."""
    txt = str(text).strip()
    if len(txt) > MAX_POST_SNIPPET_CHARS:
        txt = txt[: MAX_POST_SNIPPET_CHARS - 3].rstrip() + "..."
    return f"<{str(platform).upper()}> [{timestamp_utc}] {txt}"


def format_context_header(
    speech_date: str,
    speech_timestamp_utc: str,
    genre: str,
    location: str,
    title: str,
    paired_posts: Sequence[Dict[str, Any]],
) -> str:
    """Build deterministic structured `[EVENT_META]` + `[RECENT_POSTS]` context header."""
    meta_lines = [
        "[EVENT_META]",
        f"DATE: {speech_date}",
        f"TIMESTAMP_UTC: {speech_timestamp_utc}",
        f"GENRE: {genre}",
        f"LOCATION: {location or 'Unknown'}",
        f"TITLE: {title}",
    ]

    # Attach latest causal GDELT geopolitical tone indicator if available on a paired post
    latest_tone: Optional[float] = None
    for post in reversed(paired_posts):
        val = post.get("gdelt_avg_tone")
        if val is not None and not (isinstance(val, float) and math.isnan(val)):
            latest_tone = float(val)
            break
    if latest_tone is not None:
        meta_lines.append(f"GDELT_AVG_TONE: {latest_tone:.2f}")

    meta_lines.append("[/EVENT_META]")

    post_lines = ["[RECENT_POSTS]"]
    if not paired_posts:
        post_lines.append("<NO_RECENT_POSTS>")
    else:
        for post in paired_posts:
            post_lines.append(
                format_post_line(post.get("platform") or "SOCIAL", str(post["created_at_utc"]), post["text"])
            )
    post_lines.append("[/RECENT_POSTS]")

    return "\n".join(meta_lines + post_lines)


def build_corpus(
    processed_dir: Path,
    lookback_hours: int = CONTEXT_LOOKBACK_HOURS,
    max_posts: int = MAX_CONTEXT_POSTS,
) -> Dict[str, Any]:
    """Generate `sft_train.jsonl`, `sft_val.jsonl`, and `eval_prospective.jsonl`."""
    speeches_path = processed_dir / "speeches_clean.parquet"
    social_path = processed_dir / "social_clean.parquet"

    speeches_df = pd.read_parquet(speeches_path)
    social_df = pd.read_parquet(social_path) if social_path.exists() else pd.DataFrame()
    social_index = SocialIndex(social_df)

    split_to_path = {
        "train": processed_dir / "sft_train.jsonl",
        "val": processed_dir / "sft_val.jsonl",
        "test_prospective": processed_dir / "eval_prospective.jsonl",
    }

    split_samples: Dict[str, List[Dict[str, Any]]] = {k: [] for k in split_to_path}
    excluded_buffer_count = 0
    dark_gap_count = 0
    paired_with_posts_counts: Dict[str, int] = {k: 0 for k in split_to_path}
    total_context_posts_counts: Dict[str, int] = {k: 0 for k in split_to_path}
    total_trump_words_by_split: Dict[str, int] = {k: 0 for k in split_to_path}

    # Ensure deterministic chronological ordering
    speeches_df = speeches_df.sort_values(["speech_timestamp_utc", "doc_id"]).reset_index(drop=True)

    for _, row in speeches_df.iterrows():
        split = str(row["split"])
        if split == "excluded_buffer":
            excluded_buffer_count += 1
            continue
        if split not in split_samples:
            continue

        doc_id = str(row["doc_id"])
        genre = str(row["genre"])
        speech_date = str(row["speech_date"])
        speech_ts = str(row["speech_timestamp_utc"])
        has_exact_time = bool(row["has_exact_time"])
        location = str(row.get("location") or "")
        title = str(row.get("title") or "")
        turns = json.loads(row["turns_json"])
        trump_text = "\n\n".join(
            t["text"].strip() for t in turns if t.get("speaker") == "TRUMP" and t.get("text", "").strip()
        )
        if not trump_text:
            continue

        if is_in_social_dark_gap(speech_ts):
            dark_gap_count += 1

        paired_posts = social_index.query_strictly_preceding(
            speech_date=speech_date,
            speech_timestamp_utc=speech_ts,
            has_exact_time=has_exact_time,
            lookback_hours=lookback_hours,
            max_posts=max_posts,
        )

        # Defensive hard assertion on strict UTC causality before emitting ANY sample!
        _, cutoff_exclusive = compute_context_window(
            speech_date=speech_date,
            speech_timestamp_utc=speech_ts,
            has_exact_time=has_exact_time,
            lookback_hours=lookback_hours,
        )
        for p in paired_posts:
            p_dt = parse_utc(p["created_at_utc"])
            if not (p_dt < cutoff_exclusive):
                raise AssertionError(
                    f"Causality violation for {doc_id}: post {p['post_id']} ({p['created_at_utc']}) "
                    f">= cutoff ({cutoff_exclusive.isoformat()})"
                )

        context_header = format_context_header(
            speech_date=speech_date,
            speech_timestamp_utc=speech_ts,
            genre=genre,
            location=location,
            title=title,
            paired_posts=paired_posts,
        )
        context_post_ids = [str(p["post_id"]) for p in paired_posts]
        max_ctx_ts = str(paired_posts[-1]["created_at_utc"]) if paired_posts else None
        recency_weight = compute_recency_weight(speech_ts, split=split)

        idx = len(split_samples[split])
        sample = {
            "sample_id": f"{split}_{idx:05d}_{doc_id}",
            "doc_id": doc_id,
            "split": split,
            "genre": genre,
            "speech_date": speech_date,
            "speech_timestamp_utc": speech_ts,
            "has_exact_time": has_exact_time,
            "location": location,
            "title": title,
            "recency_weight": recency_weight,
            "context_header": context_header,
            "turns": turns,
            "trump_text": trump_text,
            "context_post_ids": context_post_ids,
            "max_context_timestamp_utc": max_ctx_ts,
        }
        split_samples[split].append(sample)
        if context_post_ids:
            paired_with_posts_counts[split] += 1
            total_context_posts_counts[split] += len(context_post_ids)
        total_trump_words_by_split[split] += len(trump_text.split())

    file_sizes: Dict[str, int] = {}
    for split, out_path in split_to_path.items():
        with out_path.open("w", encoding="utf-8", newline="\n") as f:
            for sample in split_samples[split]:
                f.write(json.dumps(sample, ensure_ascii=False) + "\n")
        file_sizes[out_path.name] = out_path.stat().st_size
        logger.info(
            "Wrote %d samples -> %s (%.2f MB)",
            len(split_samples[split]),
            out_path,
            out_path.stat().st_size / 1e6,
        )

    stats = {
        "counts_by_split": {k: len(v) for k, v in split_samples.items()},
        "excluded_buffer_count": excluded_buffer_count,
        "social_dark_gap_speeches": dark_gap_count,
        "paired_with_posts_by_split": paired_with_posts_counts,
        "avg_context_posts_by_split": {
            k: round(total_context_posts_counts[k] / len(split_samples[k]), 2)
            if split_samples[k]
            else 0.0
            for k in split_samples
        },
        "trump_words_by_split": total_trump_words_by_split,
        "approx_trump_tokens_by_split": {
            k: int(round(w * 1.33)) for k, w in total_trump_words_by_split.items()
        },
        "output_sizes_bytes": file_sizes,
    }
    (processed_dir / "build_corpus_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    paths = ProjectPaths()
    parser = argparse.ArgumentParser(description="Build causal SFT and eval JSONL corpora.")
    parser.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    parser.add_argument("--lookback-hours", type=int, default=CONTEXT_LOOKBACK_HOURS)
    parser.add_argument("--max-posts", type=int, default=MAX_CONTEXT_POSTS)
    args = parser.parse_args(argv)

    stats = build_corpus(
        processed_dir=args.processed_dir,
        lookback_hours=args.lookback_hours,
        max_posts=args.max_posts,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
