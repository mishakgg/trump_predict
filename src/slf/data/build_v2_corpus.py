"""Build Training Plan v2 corpora (`sft_train_v2.jsonl`, `sft_val_v2.jsonl`, `eval_prospective_v2.jsonl`).

Additions over v1 (all strictly honoring CUTOFFS and cross-source deduplication BEFORE splitting):
  1. Integrates American Presidency Project (APP) Trump Interviews, News Conferences & Debates
     (`app_trump_spoken.parquet`), parsing speaker turns so ONLY Trump's turns are supervised.
  2. Runs cross-source 5-gram near-duplicate removal (`govinfo_dcpd > app > trump_chronos`)
     BEFORE splitting so zero duplicates ever cross train/val/test boundaries.
  3. Bundles Trump's cleaned Twitter archive (2015-06-01..2021-01-08) by UTC day as supervised
     `GENRE: TWITTER_DAILY` documents in `train` (strictly <= train_end_utc, no self-posts in header).
  4. Upgrades speech context headers to 10-20 most recent posts (`max_posts=20`, 7-day lookback)
     with STRICT prior-day causality (`post.created_at_utc < speech_date 00:00:00Z`) so ZERO
     same-day posts ever leak into headers.
  5. Writes outputs to `--out-dir` (default `F:\\slf_cache\\v2_corpus` to preserve C: disk) and
     copies compact `v2_corpus_report.json` into `data/processed/`.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from slf.config import CUTOFFS, ProjectPaths
from slf.data.build_corpus import (
    SocialIndex,
    compute_recency_weight,
    format_context_header,
    is_in_social_dark_gap,
    parse_utc,
)
from slf.data.clean_dedup import (
    assign_split,
    count_trump_words,
    deduplicate_speeches,
    normalize_genre,
    parse_speaker_turns,
    render_turns_text,
)

logger = logging.getLogger(__name__)


def load_app_spoken(app_parquet: Path, min_trump_words: int = 50) -> List[Dict[str, Any]]:
    """Load APP Trump spoken transcripts and parse speaker turns (Trump-only supervised)."""
    if not app_parquet.exists():
        logger.warning("APP parquet not found at %s; proceeding without APP.", app_parquet)
        return []

    df = pd.read_parquet(app_parquet)
    records: List[Dict[str, Any]] = []
    skipped_short = 0
    for _, row in df.iterrows():
        speech_date = str(row.get("speech_date") or "").strip()[:10]
        if not speech_date:
            continue
        ts_utc = f"{speech_date}T00:00:00Z"
        if ts_utc < CUTOFFS.data_start_utc:
            continue

        title = str(row.get("title") or "").strip()
        raw_genre = str(row.get("raw_genre") or "OTHER").strip().upper()
        body_text = str(row.get("body_text") or "").strip()
        if not body_text:
            continue

        # In interviews/news conferences/debates, speaker labels switch between interviewers & Trump;
        # default_speaker="OTHER" for debates/interviews if the transcript starts with a host/Q!
        first_line = body_text.split("\n", 1)[0].strip()
        default_spk = "TRUMP"
        if raw_genre in ("INTERVIEW", "DEBATE") and not re.match(
            r"^(?:THE PRESIDENT|PRESIDENT TRUMP|DONALD TRUMP|TRUMP)\s*[:.]", first_line, re.I
        ):
            default_spk = "OTHER"

        turns = parse_speaker_turns(body_text, default_speaker=default_spk)
        wcount = count_trump_words(turns)
        if wcount < min_trump_words:
            # Fallback if transcript had no explicit Trump label on an interview monologue
            if default_spk == "OTHER":
                turns_fb = parse_speaker_turns(body_text, default_speaker="TRUMP")
                if count_trump_words(turns_fb) >= min_trump_words and len(turns_fb) == 1:
                    turns = turns_fb
                    wcount = count_trump_words(turns)
        if wcount < min_trump_words:
            skipped_short += 1
            continue

        genre = normalize_genre(raw_genre, title=title)
        records.append(
            {
                "doc_id": str(row["doc_id"]),
                "source": "app",
                "genre": genre,
                "title": title or f"APP {genre}",
                "location": "",
                "speech_date": speech_date,
                "speech_timestamp_utc": ts_utc,
                "has_exact_time": False,
                "text": render_turns_text(turns),
                "turns_json": json.dumps(turns, ensure_ascii=False),
                "trump_word_count": int(wcount),
            }
        )

    logger.info(
        "Loaded %d APP spoken transcripts (skipped %d with <%d Trump words).",
        len(records),
        skipped_short,
        min_trump_words,
    )
    return records


def build_daily_twitter_samples(
    social_df: pd.DataFrame,
    min_words_per_day: int = 20,
) -> List[Dict[str, Any]]:
    """Bundle cleaned 2015-2021 tweets by UTC day as supervised TWITTER_DAILY train docs."""
    if social_df.empty:
        return []

    tw = social_df[
        (social_df["platform"] == "TWITTER")
        & (social_df["created_at_utc"] >= CUTOFFS.data_start_utc)
        & (social_df["created_at_utc"] <= CUTOFFS.train_end_utc)
    ].copy()
    if tw.empty:
        return []

    tw["day"] = tw["created_at_utc"].str.slice(0, 10)
    tw = tw.sort_values(["created_at_utc", "post_id"]).reset_index(drop=True)

    samples: List[Dict[str, Any]] = []
    for day, grp in tw.groupby("day", sort=True):
        lines: List[str] = []
        for _, r in grp.iterrows():
            txt = str(r["text"] or "").strip()
            if txt:
                lines.append(txt)
        if not lines:
            continue
        day_text = "\n".join(lines)
        if len(day_text.split()) < min_words_per_day:
            continue

        ts_utc = f"{day}T00:00:00Z"
        header = format_context_header(
            speech_date=str(day),
            speech_timestamp_utc=ts_utc,
            genre="TWITTER_DAILY",
            location="Twitter",
            title=f"Daily Twitter Posts ({day}, {len(lines)} tweets)",
            paired_posts=[],  # Zero self-duplication in header
        )
        recency_w = compute_recency_weight(ts_utc, split="train")
        turns = [{"speaker": "TRUMP", "text": day_text}]
        samples.append(
            {
                "sample_id": f"train_twday_{day}",
                "doc_id": f"twitter_daily_{day}",
                "source": "twitter_daily",
                "split": "train",
                "genre": "TWITTER_DAILY",
                "speech_date": str(day),
                "speech_timestamp_utc": ts_utc,
                "has_exact_time": False,
                "location": "Twitter",
                "title": f"Daily Twitter Posts ({day})",
                "recency_weight": recency_w,
                "context_header": header,
                "turns": turns,
                "trump_text": day_text,
                "context_post_ids": [],
                "max_context_timestamp_utc": None,
            }
        )

    logger.info("Built %d daily Twitter training bundles (2015-2021).", len(samples))
    return samples


def build_v2_corpus(
    processed_dir: Path,
    app_parquet: Path,
    out_dir: Path,
    lookback_hours: int = 168,
    max_posts: int = 20,
    strict_prior_day: bool = True,
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    existing_speeches = pd.read_parquet(processed_dir / "speeches_clean.parquet")
    social_df = pd.read_parquet(processed_dir / "social_clean.parquet")
    social_index = SocialIndex(social_df)

    # Combine existing cleaned speeches (govinfo_dcpd + trump_chronos) with new APP spoken transcripts
    base_records = existing_speeches.drop(columns=["split"], errors="ignore").to_dict(orient="records")
    app_records = load_app_spoken(app_parquet, min_trump_words=50)
    combined = base_records + app_records

    logger.info(
        "Running cross-source near-duplicate detection BEFORE splitting on %d docs (existing=%d, app=%d)...",
        len(combined),
        len(base_records),
        len(app_records),
    )
    deduped, dedup_stats = deduplicate_speeches(
        combined,
        day_window=2,
        jaccard_threshold=0.35,
        containment_threshold=0.60,
        ngram_n=5,
    )
    logger.info("v2 dedup result: %s", dedup_stats["dropped_by_pair"])

    # Assign strict chronological splits AFTER deduplication
    split_samples: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test_prospective": [],
    }
    excluded_buffer_count = 0
    post_counts_by_split: Dict[str, List[int]] = {k: [] for k in split_samples}
    words_by_split: Dict[str, int] = {k: 0 for k in split_samples}
    source_counts: Dict[str, Dict[str, int]] = {k: {} for k in split_samples}
    genre_counts: Dict[str, Dict[str, int]] = {k: {} for k in split_samples}

    for rec in deduped:
        ts_utc = str(rec["speech_timestamp_utc"])
        sp = assign_split(ts_utc)
        if sp is None:
            continue
        if sp == "excluded_buffer":
            excluded_buffer_count += 1
            continue
        if sp not in split_samples:
            continue

        doc_id = str(rec["doc_id"])
        genre = str(rec["genre"])
        source = str(rec["source"])
        speech_date = str(rec["speech_date"])
        has_exact_time = bool(rec["has_exact_time"])
        location = str(rec.get("location") or "")
        title = str(rec.get("title") or "")
        turns = json.loads(rec["turns_json"])
        trump_text = "\n\n".join(
            t["text"].strip() for t in turns if t.get("speaker") == "TRUMP" and t.get("text", "").strip()
        )
        if not trump_text:
            continue

        # Strictly prior-day post filtering (v2 spec: "Only include posts from before the speech date")
        effective_exact_time = False if strict_prior_day else has_exact_time
        paired_posts = social_index.query_strictly_preceding(
            speech_date=speech_date,
            speech_timestamp_utc=ts_utc,
            has_exact_time=effective_exact_time,
            lookback_hours=lookback_hours,
            max_posts=max_posts,
        )

        # Hard causality assertion: EVERY post strictly BEFORE speech_date 00:00:00Z!
        d_speech = dt.date.fromisoformat(speech_date)
        day_cutoff = dt.datetime(d_speech.year, d_speech.month, d_speech.day, 0, 0, 0, tzinfo=dt.timezone.utc)
        for p in paired_posts:
            p_dt = parse_utc(p["created_at_utc"])
            if strict_prior_day:
                assert p_dt < day_cutoff, f"Prior-day leakage on {doc_id}: {p['created_at_utc']} >= {day_cutoff.isoformat()}"
            else:
                assert p_dt < parse_utc(ts_utc), f"Causality leakage on {doc_id}"

        context_header = format_context_header(
            speech_date=speech_date,
            speech_timestamp_utc=ts_utc,
            genre=genre,
            location=location,
            title=title,
            paired_posts=paired_posts,
        )
        recency_w = compute_recency_weight(ts_utc, split=sp)
        idx = len(split_samples[sp])
        sample = {
            "sample_id": f"{sp}_{idx:05d}_{doc_id}",
            "doc_id": doc_id,
            "source": source,
            "split": sp,
            "genre": genre,
            "speech_date": speech_date,
            "speech_timestamp_utc": ts_utc,
            "has_exact_time": has_exact_time,
            "location": location,
            "title": title,
            "recency_weight": recency_w,
            "context_header": context_header,
            "turns": turns,
            "trump_text": trump_text,
            "context_post_ids": [str(p["post_id"]) for p in paired_posts],
            "max_context_timestamp_utc": str(paired_posts[-1]["created_at_utc"]) if paired_posts else None,
        }
        split_samples[sp].append(sample)
        post_counts_by_split[sp].append(len(paired_posts))
        words_by_split[sp] += len(trump_text.split())
        source_counts[sp][source] = source_counts[sp].get(source, 0) + 1
        genre_counts[sp][genre] = genre_counts[sp].get(genre, 0) + 1

    # Add 2015-2021 daily Twitter bundles strictly to TRAIN (sorted chronologically together)
    tw_bundles = build_daily_twitter_samples(social_df)
    tw_words = sum(len(s["trump_text"].split()) for s in tw_bundles)
    split_samples["train"].extend(tw_bundles)
    split_samples["train"].sort(key=lambda r: (r["speech_timestamp_utc"], r["doc_id"]))
    words_by_split["train"] += tw_words
    source_counts["train"]["twitter_daily"] = len(tw_bundles)
    genre_counts["train"]["TWITTER_DAILY"] = len(tw_bundles)

    # Save v2 JSONL files
    out_paths = {
        "train": out_dir / "sft_train_v2.jsonl",
        "val": out_dir / "sft_val_v2.jsonl",
        "test_prospective": out_dir / "eval_prospective_v2.jsonl",
    }
    file_sizes: Dict[str, int] = {}
    for sp, path in out_paths.items():
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for s in split_samples[sp]:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        file_sizes[path.name] = path.stat().st_size
        logger.info("Wrote %d samples -> %s (%.2f MB)", len(split_samples[sp]), path, path.stat().st_size / 1e6)

    report = {
        "version": "v2",
        "strict_prior_day_posts": strict_prior_day,
        "lookback_hours": lookback_hours,
        "max_posts": max_posts,
        "app_raw_loaded": len(app_records),
        "dedup_stats": {
            "input_count": dedup_stats["input_count"],
            "kept_count": dedup_stats["kept_count"],
            "dropped_count": dedup_stats["dropped_count"],
            "dropped_by_pair": dedup_stats["dropped_by_pair"],
        },
        "excluded_buffer_count": excluded_buffer_count,
        "twitter_daily_bundles_train": len(tw_bundles),
        "twitter_daily_words": tw_words,
        "counts_by_split": {k: len(v) for k, v in split_samples.items()},
        "avg_speech_context_posts": {
            k: round(sum(v) / max(1, len(v)), 2) for k, v in post_counts_by_split.items()
        },
        "source_counts_by_split": source_counts,
        "genre_counts_by_split": genre_counts,
        "trump_words_by_split": words_by_split,
        "approx_trump_tokens_by_split": {k: int(round(w * 1.33)) for k, w in words_by_split.items()},
        "output_sizes_mb": {k: round(v / 1e6, 2) for k, v in file_sizes.items()},
    }
    (out_dir / "v2_corpus_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (processed_dir / "v2_corpus_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    paths = ProjectPaths()
    p = argparse.ArgumentParser()
    p.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    p.add_argument("--app-parquet", type=Path, default=Path(r"F:\slf_cache\raw\app_trump_spoken.parquet"))
    p.add_argument("--out-dir", type=Path, default=Path(r"F:\slf_cache\v2_corpus"))
    p.add_argument("--lookback-hours", type=int, default=168)
    p.add_argument("--max-posts", type=int, default=20)
    args = p.parse_args()
    rep = build_v2_corpus(
        processed_dir=args.processed_dir,
        app_parquet=args.app_parquet,
        out_dir=args.out_dir,
        lookback_hours=args.lookback_hours,
        max_posts=args.max_posts,
        strict_prior_day=True,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
