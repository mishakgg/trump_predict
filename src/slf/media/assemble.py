"""Turn transcribed recordings into corpus documents, after checking the pipeline against GPO.

Steps:
  1. Calibration pairs: government recordings whose words match a human transcript already in the
     corpus (same event, within 3 days, at least half of the n-grams shared).
  2. Reference voice from half of the pairs (the diarized speaker who says the transcript's TRUMP
     words), threshold `tau` from the other half (lowest tau with word precision >= 0.99).
     With fewer than 6 pairs, the reference falls back to the dominant speaker of his own speeches
     and `tau` must be given; the report says so.
  3. Every recording: speakers, words, quality gates, a conservative date, a genre.

Dates. A recording is often published after it was made, and the posts header must hold only posts
from before the event. So the header date is a lower bound on the event date:
  - live streams: the stream's start (US Eastern date)
  - official uploads: one day before publication
  - interviews, podcasts, radio: a date in the title or description within 60 days before
    publication, or else 14 days before publication
The split is decided by the publication time, and the document is dropped if the header date and
the publication fall in different splits.

Writes to --media-dir: media_docs.jsonl, media_rejected.jsonl, voice_reference.json,
calibration_report.json.

Usage:
    python -m slf.media.assemble --media-dir M --processed-dir P [--tau 0.6]
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from slf.data.clean_dedup import assign_split, count_trump_words, normalize_genre, render_turns_text
from slf.media.asr import read_json_gz
from slf.media.discover import _read_jsonl
from slf.media.overlap import Shingler, containment
from slf.media.speaker import (TRUMP, attribute_words, attribution_vs_reference, build_reference, choose_tau,
                               decide_speakers, dominant_speaker)
from slf.media.textnorm import style_stats

logger = logging.getLogger(__name__)

INTERVIEW_MEDIA = {"podcast", "tv", "radio", "x_spaces"}
_MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
_DATE_PATTERNS = [
    (re.compile(rf"\b({_MONTHS})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I), "mdy_name"),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{2}|\d{4})\b"), "mdy_num"),
]


def text_dates(text: str) -> List[dt.date]:
    out: List[dt.date] = []
    for rx, kind in _DATE_PATTERNS:
        for m in rx.finditer(text or ""):
            try:
                if kind == "mdy_name":
                    mo = _MONTHS.split("|").index(m.group(1).lower()) + 1
                    out.append(dt.date(int(m.group(3)), mo, int(m.group(2))))
                elif kind == "ymd":
                    out.append(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
                else:
                    y = int(m.group(3))
                    y = y + 2000 if y < 100 else y
                    out.append(dt.date(y, int(m.group(1)), int(m.group(2))))
            except ValueError:
                continue
    return out


def _eastern_date(iso: str) -> dt.date:
    t = dt.datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (t - dt.timedelta(hours=5)).date()


def header_date(rec: Mapping[str, Any]) -> Tuple[Optional[dt.date], str]:
    """Lower bound on the event's date, and how it was found."""
    pub = rec.get("published_utc")
    if rec.get("live_start_utc"):
        return _eastern_date(rec["live_start_utc"]), "live_start"
    if not pub:
        return None, "no_date"
    p = _eastern_date(pub)
    if rec.get("medium") not in ("official", "event_stream"):
        found = [d for d in text_dates(f"{rec.get('title', '')} {rec.get('description', '')}")
                 if p - dt.timedelta(days=60) <= d <= p]
        if found:
            return min(found), "date_in_text"
        return p - dt.timedelta(days=14), "published_minus_14d"
    return p - dt.timedelta(days=1), "published_minus_1d"


def media_doc(rec: Mapping[str, Any], asr: Mapping[str, Any], turns: List[Dict[str, str]],
              attr: Mapping[str, Any], decision: Mapping[str, Any]) -> Dict[str, Any]:
    hd, how = header_date(rec)
    title = str(rec.get("title") or "").strip()
    channel = str(rec.get("channel") or "").strip()
    genre = normalize_genre(str(rec.get("genre_hint") or ""), title=title)
    return {
        "doc_id": f"media_{rec['media_id']}",
        "source": f"media_{rec.get('medium', 'other')}",
        "genre": genre,
        "title": f"{title} ({channel})" if channel and channel.lower() not in title.lower() else title,
        "location": "",
        "speech_date": hd.isoformat() if hd else None,
        "speech_timestamp_utc": f"{hd.isoformat()}T00:00:00Z" if hd else None,
        "has_exact_time": False,
        "date_basis": how,
        "published_utc": rec.get("published_utc"),
        "text": render_turns_text(turns),
        "turns_json": json.dumps(turns, ensure_ascii=False),
        "trump_word_count": int(count_trump_words(turns)),
        "media": {k: rec.get(k) for k in ("media_id", "source_id", "kind", "url", "channel", "tier", "rights",
                                          "medium", "duration_s", "live_start_utc")},
        "attribution": {**{k: attr[k] for k in ("words", "trump_words", "other_words", "dropped_frac", "mean_logprob")},
                        "scores": decision["scores"], "trump_labels": decision["trump_labels"]},
        "transcript_origin": f"asr:{asr.get('model', '')}",
    }


def gate(rec: Mapping[str, Any], asr: Mapping[str, Any], decision: Mapping[str, Any], attr: Mapping[str, Any],
         turns: Sequence[Mapping[str, str]], min_trump_words: int = 300) -> Optional[str]:
    if not decision["trump_labels"]:
        return "no_trump_voice"
    if decision["ambiguous_labels"]:
        return "ambiguous_voice"
    if count_trump_words(turns) < min_trump_words:
        return "too_few_trump_words"
    if attr["dropped_frac"] > 0.35:
        return "too_many_dropped_words"
    if attr["mean_logprob"] < -0.8:
        return "low_asr_confidence"
    secs = asr.get("speaker_seconds") or {}
    total = sum(secs.values())
    trump_s = sum(secs.get(l, 0.0) for l in decision["trump_labels"])
    if rec.get("medium") in INTERVIEW_MEDIA and total > 0 and trump_s / total > 0.97:
        return "interview_with_one_voice"  # host and guest probably merged into one speaker
    hd, _ = header_date(rec)
    if hd is None:
        return "no_date"
    pub_split = assign_split(str(rec["published_utc"])) if rec.get("published_utc") else None
    hd_split = assign_split(f"{hd.isoformat()}T00:00:00Z")
    if pub_split != hd_split:
        return "split_straddle"
    if pub_split == "excluded_buffer":
        return "in_excluded_buffer"
    return None


# --------------------------------------------------------------------------- calibration against GPO

def _speech_docs(processed_dir: Path) -> List[Dict[str, Any]]:
    docs = []
    for name in ("sft_train_v3_clean.jsonl", "sft_val_v2.jsonl", "eval_prospective_v2.jsonl"):
        p = processed_dir / name
        for r in _read_jsonl(p):
            if str(r.get("genre", "")).upper().endswith("_DAILY") or not r.get("turns"):
                continue
            docs.append({"doc_id": r["doc_id"], "date": r["speech_date"], "turns": r["turns"], "source": r.get("source")})
    return docs


def find_calibration_pairs(asr_recs: Mapping[str, Dict[str, Any]], cands: Mapping[str, Dict[str, Any]],
                           docs: Sequence[Mapping[str, Any]], min_containment: float = 0.5,
                           day_window: int = 3) -> List[Dict[str, Any]]:
    sh = Shingler(n=5)
    by_day: Dict[str, List[int]] = {}
    for i, d in enumerate(docs):
        by_day.setdefault(str(d["date"])[:10], []).append(i)
    doc_h: Dict[int, np.ndarray] = {}
    pairs = []
    for mid, asr in asr_recs.items():
        rec = cands.get(mid) or {}
        if rec.get("rights") != "public_domain" or not rec.get("published_utc"):
            continue
        text = " ".join(s.get("text", "") for s in asr.get("segments") or [])
        h = sh.hashes(text)
        p = _eastern_date(rec.get("live_start_utc") or rec["published_utc"])
        best = (0.0, None)
        for off in range(-day_window, day_window + 1):
            for i in by_day.get((p + dt.timedelta(days=off)).isoformat(), []):
                if i not in doc_h:
                    doc_h[i] = sh.hashes(" ".join(t["text"] for t in docs[i]["turns"]))
                # share of the shorter text's n-grams found in the other
                c = max(containment(h, doc_h[i]), containment(doc_h[i], h))
                if c > best[0]:
                    best = (c, i)
        if best[1] is not None and best[0] >= min_containment:
            pairs.append({"media_id": mid, "doc_id": docs[best[1]]["doc_id"], "containment": round(best[0], 3),
                          "ref_turns": docs[best[1]]["turns"], "asr": asr})
    return pairs


def trump_embeddings_from_pairs(pairs: Iterable[Mapping[str, Any]], min_precision: float = 0.95,
                                min_tp: int = 100) -> List[List[float]]:
    out = []
    for pr in pairs:
        asr = pr["asr"]
        for lab, emb in (asr.get("speaker_embeddings") or {}).items():
            turns, _ = attribute_words(asr, [lab])
            m = attribution_vs_reference(turns, pr["ref_turns"])
            if m["tp"] >= min_tp and m["precision"] >= min_precision:
                out.append(emb)
    return out


def _half(mid: str) -> int:
    return int(hashlib.sha1(f"calib:{mid}".encode()).hexdigest()[:8], 16) % 2


def calibrate(asr_recs: Mapping[str, Mapping[str, Any]], cands: Mapping[str, Dict[str, Any]], processed_dir: Path,
              tau: Optional[float], target_precision: float = 0.99) -> Dict[str, Any]:
    pairs = find_calibration_pairs(asr_recs, cands, _speech_docs(processed_dir)) if processed_dir.exists() else []
    report: Dict[str, Any] = {"pairs": len(pairs)}
    if len(pairs) >= 6:
        a = [p for p in pairs if _half(p["media_id"]) == 0]
        b = [p for p in pairs if _half(p["media_id"]) == 1]
        embs = trump_embeddings_from_pairs(a)
        if len(embs) < 3:
            raise SystemExit(f"Only {len(embs)} reference voices found in {len(a)} calibration pairs: check the pairs")
        ref = build_reference(embs)
        report["reference_from"] = f"{len(a)} calibration pairs (half A)"
        sweep = choose_tau(b, ref["centroid"], np.round(np.arange(0.30, 0.91, 0.02), 2), target_precision)
        report["tau_sweep_on_half_B"] = sweep
        chosen = tau if tau is not None else sweep["tau"]
        # Held-out check on half B at the chosen tau, plus transcript style against GPO
        per, styles = [], []
        for p in b:
            dec = decide_speakers(p["asr"], ref["centroid"], chosen)
            turns, attr = attribute_words(p["asr"], dec["trump_labels"])
            m = attribution_vs_reference(turns, p["ref_turns"])
            per.append({"media_id": p["media_id"], "doc_id": p["doc_id"], **{k: round(v, 4) if isinstance(v, float) else v
                                                                             for k, v in m.items()}})
            asr_t = " ".join(t["text"] for t in turns if t["speaker"] == TRUMP)
            ref_t = " ".join(t["text"] for t in p["ref_turns"] if str(t.get("speaker")).upper() == TRUMP)
            styles.append((style_stats(asr_t), style_stats(ref_t)))
        report["held_out"] = per
        if styles:
            keys = [k for k in styles[0][0] if k != "words"]
            report["style_asr_vs_gpo"] = {k: {"asr": round(float(np.mean([s[0][k] for s in styles])), 2),
                                              "gpo": round(float(np.mean([s[1][k] for s in styles])), 2)} for k in keys}
    else:
        own = []
        for mid, asr in asr_recs.items():
            rec = cands.get(mid) or {}
            lab, share, secs = dominant_speaker(asr)
            if (rec.get("medium") in ("official", "event_stream") and rec.get("genre_hint") in ("SPEECH", "RALLY", "REMARKS")
                    and lab and share >= 0.75 and secs >= 300 and lab in (asr.get("speaker_embeddings") or {})):
                own.append(asr["speaker_embeddings"][lab])
        ref = build_reference(own)
        report["reference_from"] = f"dominant speaker of {len(own)} of his own speeches (fewer than 6 calibration pairs)"
        if tau is None:
            raise SystemExit("Fewer than 6 calibration pairs: transcribe more government footage or pass --tau")
        chosen = tau
        report["warning"] = "tau was not calibrated against human transcripts"
    report["tau"] = chosen
    report["reference"] = {k: v for k, v in ref.items() if k != "centroid"}
    return {"report": report, "reference": ref, "tau": chosen}


# --------------------------------------------------------------------------- main

def assemble(media_dir: Path, processed_dir: Path, tau: Optional[float] = None,
             min_trump_words: int = 300) -> Dict[str, Any]:
    cands = {r["media_id"]: r for r in _read_jsonl(media_dir / "candidates.jsonl")}
    paths = {p.name.split(".")[0]: p for p in sorted((media_dir / "asr").glob("*/*.json.gz"))}
    logger.info("%d transcribed recordings", len(paths))
    # Calibration needs government footage and the fallback needs his own speeches: load only those.
    calib_ids = [m for m in paths if (cands.get(m) or {}).get("medium") in ("official", "event_stream")]
    cal = calibrate({m: read_json_gz(paths[m]) for m in calib_ids}, cands, processed_dir, tau)
    (media_dir / "voice_reference.json").write_text(json.dumps(cal["reference"], indent=2), encoding="utf-8")
    (media_dir / "calibration_report.json").write_text(json.dumps(cal["report"], indent=2), encoding="utf-8")

    docs, rejects = [], []
    reasons: Counter = Counter()
    for mid, path in paths.items():
        rec = cands.get(mid)
        asr = read_json_gz(path)
        if rec is None:
            reasons["no_candidate_metadata"] += 1
            continue
        dec = decide_speakers(asr, cal["reference"]["centroid"], cal["tau"])
        turns, attr = attribute_words(asr, dec["trump_labels"])
        why = gate(rec, asr, dec, attr, turns, min_trump_words)
        if why:
            reasons[why] += 1
            rejects.append({"media_id": mid, "reason": why, "title": rec.get("title"), "scores": dec["scores"],
                            "trump_words": attr["trump_words"]})
            continue
        docs.append(media_doc(rec, asr, turns, attr, dec))
    docs.sort(key=lambda d: (d["speech_timestamp_utc"], d["doc_id"]))
    for name, rows in (("media_docs.jsonl", docs), ("media_rejected.jsonl", rejects)):
        with (media_dir / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"docs": len(docs), "trump_words": sum(d["trump_word_count"] for d in docs), "rejected": dict(reasons),
            "tau": cal["tau"], "calibration_pairs": cal["report"]["pairs"]}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--media-dir", type=Path, required=True)
    p.add_argument("--processed-dir", type=Path, required=True)
    p.add_argument("--tau", type=float, default=None, help="Override the calibrated threshold")
    p.add_argument("--min-trump-words", type=int, default=300)
    a = p.parse_args()
    print(json.dumps(assemble(a.media_dir, a.processed_dir, a.tau, a.min_trump_words), indent=2))


if __name__ == "__main__":
    main()
