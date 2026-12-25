"""Training set v4: v3 plus Trump's words from transcribed recordings.

Reads `media_docs.jsonl` from `slf.media.assemble` and the v3 files, then:
  1. Removes duplicate recordings of one event (several uploads, a clip inside a full stream),
     keeping public-domain sources, then podcast feeds, then the one with more of his words.
  2. Removes recordings of events the corpus already has in a human transcript (within 3 days of
     the header date or the publication date, half of the 5-grams shared). Human text wins.
  3. As a last guard, drops any training document whose text overlaps the validation or prospective
     sets (8-grams, 60%). Training recordings are all published before those sets begin, so this
     should never fire; the report counts it.
  4. Builds the posts header from posts strictly before the conservative header date.

Validation and prospective files are not changed. Recordings from those windows go to
`eval_extra_v4.jsonl`, a separate held-out set rich in interviews.

Writes to --processed-dir: sft_train_v4.jsonl, sft_train_v4_pre2015.jsonl (recordings from before
June 2015 too, train only), eval_extra_v4.jsonl, media_dropped_v4.jsonl, v4_corpus_report.json;
with --pilot-dir the 20% subsets v3_clean_train.jsonl, v4_train.jsonl, v4_pre2015_train.jsonl,
drawn with the same rule as the v3 pilots, so the v3_clean arm is the same set of documents.

Usage:
    python -m slf.media.build_v4 --processed-dir P --media-dir M [--pilot-dir D]
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from slf.config import CUTOFFS
from slf.data.build_corpus import SocialIndex, compute_recency_weight, format_context_header, parse_utc
from slf.data.build_v3_corpus import _read, _write, in_pilot, is_daily_bundle
from slf.data.clean_dedup import assign_split
from slf.media.overlap import ContainmentIndex, Shingler, containment

logger = logging.getLogger(__name__)

SOURCE_RANK = {"human_transcript": -1, "public_domain": 0, "rss": 1, "youtube": 2}


def media_split(doc: Mapping[str, Any]) -> Optional[str]:
    pub = str(doc.get("published_utc") or "")
    if not pub:
        return None
    sp = assign_split(pub)
    if sp is None:
        return "pre2015"
    return sp


def trump_text(turns: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(str(t["text"]).strip() for t in turns if t.get("speaker") == "TRUMP" and str(t.get("text", "")).strip())


def _dates(doc: Mapping[str, Any]) -> Tuple[dt.date, dt.date]:
    lo = dt.date.fromisoformat(str(doc["speech_date"])[:10])
    hi = dt.date.fromisoformat(str(doc.get("published_utc") or doc["speech_date"])[:10])
    return lo, max(lo, hi)


def _rank(doc: Mapping[str, Any]) -> Tuple[int, int]:
    m = doc.get("media") or {}
    if m.get("kind") == "human_transcript":
        r = SOURCE_RANK["human_transcript"]
    else:
        r = 0 if m.get("rights") == "public_domain" else SOURCE_RANK.get(str(m.get("kind")), 3)
    return r, -int(doc.get("trump_word_count", 0))


def dedup_media(docs: List[Dict[str, Any]], sh: Shingler, threshold: float = 0.5,
                day_window: int = 7) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    order = sorted(range(len(docs)), key=lambda i: _rank(docs[i]))
    hashes = {i: sh.hashes(trump_text(json.loads(docs[i]["turns_json"]))) for i in order}
    kept: List[int] = []
    dropped = []
    for i in order:
        lo_i, hi_i = _dates(docs[i])
        dup = None
        for j in kept:
            lo_j, hi_j = _dates(docs[j])
            if lo_i - dt.timedelta(days=day_window) > hi_j or lo_j - dt.timedelta(days=day_window) > hi_i:
                continue
            if containment(hashes[i], hashes[j]) >= threshold or containment(hashes[j], hashes[i]) >= threshold:
                dup = j
                break
        if dup is None:
            kept.append(i)
        else:
            dropped.append({"doc_id": docs[i]["doc_id"], "reason": "duplicate_recording", "kept": docs[dup]["doc_id"]})
    return [docs[i] for i in sorted(kept, key=lambda i: (docs[i]["speech_timestamp_utc"], docs[i]["doc_id"]))], dropped


def human_transcript_docs(app_parquet: Path) -> List[Dict[str, Any]]:
    """APP transcripts (e.g. the debates from `fetch_app --debates`) in the same shape as media docs."""
    from slf.data.build_v2_corpus import load_app_spoken

    out = []
    for r in load_app_spoken(app_parquet, min_trump_words=50):
        out.append({**r, "doc_id": f"{r['doc_id']}_v4", "published_utc": r["speech_timestamp_utc"],
                    "date_basis": "transcript_date", "transcript_origin": "human:app",
                    "media": {"kind": "human_transcript", "rights": "research_use", "medium": "transcript"}})
    return out


def build_v4(processed_dir: Path, media_dir: Path, base: str = "sft_train_v3_clean.jsonl",
             pilot_dir: Optional[Path] = None, pilot_fraction: float = 0.2,
             lookback_hours: int = 168, max_posts: int = 20,
             app_parquets: Sequence[Path] = ()) -> Dict[str, Any]:
    base_rows = _read(processed_dir / base)
    val = _read(processed_dir / "sft_val_v2.jsonl")
    prosp = _read(processed_dir / "eval_prospective_v2.jsonl")
    media = _read(media_dir / "media_docs.jsonl") if (media_dir / "media_docs.jsonl").exists() else []
    for ap in app_parquets:
        media += human_transcript_docs(Path(ap))
    n_in = len(media)
    social = SocialIndex(pd.read_parquet(processed_dir / "social_clean.parquet"))
    dropped: List[Dict[str, Any]] = []

    sh5 = Shingler(n=5)
    media = [d for d in media if d.get("speech_date") and d.get("published_utc")]
    media, d1 = dedup_media(media, sh5)
    dropped += d1

    # Existing human transcripts of the same events, by day
    existing = [r for r in base_rows + val + prosp if not is_daily_bundle(r.get("genre"))]
    by_day: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(existing):
        by_day[str(r["speech_date"])[:10]].append(i)
    ex_h: Dict[int, Any] = {}
    keep = []
    for d in media:
        h = sh5.hashes(trump_text(json.loads(d["turns_json"])))
        lo, hi = _dates(d)
        hit = None
        day = lo - dt.timedelta(days=3)
        while day <= hi + dt.timedelta(days=3) and hit is None:
            for i in by_day.get(day.isoformat(), []):
                if i not in ex_h:
                    ex_h[i] = sh5.hashes(str(existing[i].get("trump_text") or ""))
                if containment(h, ex_h[i]) >= 0.5 or containment(ex_h[i], h) >= 0.5:
                    hit = existing[i]["doc_id"]
                    break
            day += dt.timedelta(days=1)
        if hit:
            dropped.append({"doc_id": d["doc_id"], "reason": "already_in_corpus", "kept": hit})
        else:
            keep.append(d)
    media = keep

    # Last guard: training text must not overlap the held-out sets
    sh8 = Shingler(n=8)
    held = ContainmentIndex(sh8).add(str(r.get("trump_text") or "") for r in val + prosp).freeze()

    out: Dict[str, List[Dict[str, Any]]] = {"train": [], "pre2015": [], "val": [], "test_prospective": []}
    basis: Counter = Counter()
    for d in media:
        sp = media_split(d)
        if sp not in out:
            dropped.append({"doc_id": d["doc_id"], "reason": f"split_{sp}"})
            continue
        turns = json.loads(d["turns_json"])
        tt = trump_text(turns)
        if sp in ("train", "pre2015") and held.containment(sh8.hashes(tt)) >= 0.6:
            dropped.append({"doc_id": d["doc_id"], "reason": "overlaps_held_out_sets"})
            continue
        ts = d["speech_timestamp_utc"]
        posts = social.query_strictly_preceding(speech_date=d["speech_date"], speech_timestamp_utc=ts,
                                                has_exact_time=False, lookback_hours=lookback_hours, max_posts=max_posts)
        cut = parse_utc(ts)
        assert all(parse_utc(p["created_at_utc"]) < cut for p in posts), f"post after header date in {d['doc_id']}"
        split_name = "train" if sp == "pre2015" else sp
        out[sp].append({
            "sample_id": f"{split_name}_media_{d['doc_id']}",
            "doc_id": d["doc_id"], "source": d["source"], "split": split_name, "genre": d["genre"],
            "speech_date": d["speech_date"], "speech_timestamp_utc": ts, "has_exact_time": False,
            "location": d.get("location", ""), "title": d["title"],
            "recency_weight": compute_recency_weight(ts, split=split_name),
            "context_header": format_context_header(speech_date=d["speech_date"], speech_timestamp_utc=ts,
                                                    genre=d["genre"], location=d.get("location", ""),
                                                    title=d["title"], paired_posts=posts),
            "turns": turns, "trump_text": tt,
            "context_post_ids": [str(p["post_id"]) for p in posts],
            "max_context_timestamp_utc": str(posts[-1]["created_at_utc"]) if posts else None,
            "published_utc": d["published_utc"], "date_basis": d.get("date_basis"),
            "transcript_origin": d.get("transcript_origin"), "media": d.get("media"),
        })
        basis[d.get("date_basis")] += 1

    order = lambda r: (str(r.get("speech_timestamp_utc", "")), str(r.get("doc_id", "")))
    v4 = sorted(base_rows + out["train"], key=order)
    v4_pre = sorted(v4 + out["pre2015"], key=order)
    extra = sorted(out["val"] + out["test_prospective"], key=order)
    _write(processed_dir / "sft_train_v4.jsonl", v4)
    _write(processed_dir / "sft_train_v4_pre2015.jsonl", v4_pre)
    _write(processed_dir / "eval_extra_v4.jsonl", extra)
    _write(processed_dir / "media_dropped_v4.jsonl", dropped)

    def words(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        by: Dict[str, Counter] = defaultdict(Counter)
        for r in rows:
            by[str(r.get("speech_date", ""))[:4]][str(r.get("genre"))] += len(str(r.get("trump_text") or "").split())
        return {y: dict(c) for y, c in sorted(by.items())}

    report: Dict[str, Any] = {
        "base": base, "docs_in": n_in,
        "added": {k: len(v) for k, v in out.items()},
        "added_words": {k: sum(len(r["trump_text"].split()) for r in v) for k, v in out.items()},
        "dropped": dict(Counter(d["reason"] for d in dropped)),
        "date_basis": dict(basis),
        "base_words_by_year_genre": words(base_rows),
        "media_words_by_year_genre": words(out["train"] + out["pre2015"]),
        "eval_extra_by_genre": dict(Counter(r["genre"] for r in extra)),
        "train_words": {"v3_base": sum(len(str(r.get("trump_text") or "").split()) for r in base_rows),
                        "v4": sum(len(str(r.get("trump_text") or "").split()) for r in v4),
                        "v4_pre2015": sum(len(str(r.get("trump_text") or "").split()) for r in v4_pre)},
    }
    if pilot_dir is not None:
        pilot_dir.mkdir(parents=True, exist_ok=True)
        pick = lambda rows: [r for r in rows if in_pilot(str(r["doc_id"]), pilot_fraction)]
        arms = {"v3_clean": pick(base_rows), "v4": pick(v4), "v4_pre2015": pick(v4_pre)}
        for name, rows in arms.items():
            _write(pilot_dir / f"{name}_train.jsonl", rows)
        base_ids = {r["doc_id"] for r in arms["v3_clean"]}
        assert base_ids <= {r["doc_id"] for r in arms["v4"]}, "v4 pilot must contain every v3_clean pilot document"
        report["pilot"] = {k: {"docs": len(v), "words": sum(len(str(r.get("trump_text") or "").split()) for r in v)}
                           for k, v in arms.items()}
    (processed_dir / "v4_corpus_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--media-dir", type=Path, required=True)
    p.add_argument("--base", default="sft_train_v3_clean.jsonl")
    p.add_argument("--pilot-dir", type=Path, default=None)
    p.add_argument("--pilot-fraction", type=float, default=0.2)
    p.add_argument("--app-parquet", type=Path, nargs="*", default=[], help="Extra APP transcripts, e.g. app_trump_debates.parquet")
    a = p.parse_args()
    rep = build_v4(a.processed_dir, a.media_dir, a.base, a.pilot_dir, a.pilot_fraction, app_parquets=a.app_parquet)
    print(json.dumps({k: rep[k] for k in ("added", "added_words", "dropped", "train_words")}, indent=2))


if __name__ == "__main__":
    main()
