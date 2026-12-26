"""List recordings from the catalog and keep the ones that may contain Trump speaking.

Writes `candidates.jsonl` (one row per kept recording, resumable) and `discovery_report.json`
(counts per source, the reasons items were dropped, and the sources that did not resolve).
Items from search seeds are kept with `approved: false`; set it to true in `review.csv` after
checking the uploader, then run `discover --apply-review`.

Run this on a normal home connection. If YouTube answers with a bot check, the run stops: it does
not retry through other routes.

Usage:
    python -m slf.media.discover --out-dir /path/media [--tiers 1 2] [--max-per-source 400]
    python -m slf.media.discover --out-dir /path/media --apply-review
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import email.utils
import hashlib
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import requests

from slf.media.catalog import SOURCES, Source, by_id, date_reason, length_reason, title_reason

logger = logging.getLogger(__name__)

USER_AGENT = "SLF-Research-MediaIndex/0.1 (academic speech forecasting; non-commercial)"
BLOCK_MARKERS = ("sign in to confirm", "confirm you're not a bot", "http error 429", "too many requests")


class BlockedError(RuntimeError):
    """The site asked for a bot check or rate-limited us. Stop; do not work around it."""


def media_id(kind: str, key: str) -> str:
    return hashlib.sha1(f"{kind}:{key}".encode()).hexdigest()[:16]


def _iso(ts: Optional[float]) -> Optional[str]:
    if ts is None:
        return None
    return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ymd(s: Optional[str]) -> Optional[str]:
    if not s or not re.fullmatch(r"\d{8}", str(s)):
        return None
    return f"{s[:4]}-{s[4:6]}-{s[6:8]}T00:00:00Z"


# --------------------------------------------------------------------------- podcasts (Apple + RSS)

def parse_duration(raw: Any) -> Optional[float]:
    """itunes:duration as seconds: '3723', '62:03' or '1:02:03'."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s)
    parts = s.split(":")
    if all(p.isdigit() for p in parts) and 2 <= len(parts) <= 3:
        secs = 0.0
        for p in parts:
            secs = secs * 60 + int(p)
        return secs
    return None


def parse_rss(xml_bytes: bytes) -> List[Dict[str, Any]]:
    root = ET.fromstring(xml_bytes)
    items: List[Dict[str, Any]] = []
    for it in root.iter("item"):
        def text(tag: str) -> str:
            el = it.find(tag)
            return (el.text or "").strip() if el is not None and el.text else ""

        enc = it.find("enclosure")
        url = enc.get("url") if enc is not None else None
        if not url:
            continue
        pub = text("pubDate")
        published = None
        if pub:
            try:
                published = email.utils.parsedate_to_datetime(pub).astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except (TypeError, ValueError):
                published = None
        dur = None
        for child in it:
            if child.tag.endswith("}duration") or child.tag == "duration":
                dur = parse_duration(child.text)
        items.append({
            "title": text("title"),
            "published_utc": published,
            "url": url,
            "guid": text("guid") or url,
            "page_url": text("link"),
            "duration_s": dur,
            "description": re.sub(r"<[^>]+>", " ", text("description"))[:2000],
            "audio_bytes": int(enc.get("length") or 0) if (enc.get("length") or "").isdigit() else None,
        })
    return items


def _name_overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(ta & tb) / max(1, len(ta))


def itunes_feed(name: str, session: requests.Session) -> Optional[Dict[str, str]]:
    r = session.get("https://itunes.apple.com/search",
                    params={"term": name, "media": "podcast", "entity": "podcast", "limit": 10}, timeout=30)
    r.raise_for_status()
    best, best_score = None, 0.0
    for res in r.json().get("results", []):
        if not res.get("feedUrl"):
            continue
        sc = _name_overlap(name, res.get("collectionName", ""))
        if sc > best_score:
            best, best_score = res, sc
    if best is None or best_score < 0.6:
        return None
    return {"feed_url": best["feedUrl"], "collection": best.get("collectionName", ""), "match": f"{best_score:.2f}"}


# --------------------------------------------------------------------------- YouTube (yt-dlp)

def _ydl(extra: Optional[Dict[str, Any]] = None):
    import yt_dlp  # optional dependency

    opts = {"quiet": True, "no_warnings": True, "skip_download": True, "ignoreerrors": False,
            "sleep_interval_requests": 1.0, "http_headers": {"User-Agent": USER_AGENT}}
    opts.update(extra or {})
    return yt_dlp.YoutubeDL(opts)


def _check_block(err: Exception) -> None:
    if any(m in str(err).lower() for m in BLOCK_MARKERS):
        raise BlockedError(str(err)) from err


def youtube_flat(url: str, limit: Optional[int]) -> List[Dict[str, Any]]:
    extra: Dict[str, Any] = {"extract_flat": "in_playlist"}
    if limit:
        extra["playlistend"] = int(limit)
    try:
        with _ydl(extra) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as e:  # yt-dlp raises DownloadError for everything
        _check_block(e)
        raise
    return [e for e in (info or {}).get("entries") or [] if e]


def youtube_details(video_url: str) -> Dict[str, Any]:
    try:
        with _ydl() as ydl:
            return ydl.extract_info(video_url, download=False) or {}
    except Exception as e:
        _check_block(e)
        raise


def youtube_record(src: Source, info: Dict[str, Any]) -> Dict[str, Any]:
    vid = info.get("id")
    url = info.get("webpage_url") or f"https://www.youtube.com/watch?v={vid}"
    published = _iso(info.get("timestamp")) or _ymd(info.get("upload_date"))
    live_start = _iso(info.get("release_timestamp")) if info.get("was_live") or info.get("live_status") == "was_live" else None
    return {
        "media_id": media_id("yt", str(vid)),
        "source_id": src.source_id,
        "kind": "youtube",
        "url": url,
        "page_url": url,
        "title": info.get("title") or "",
        "description": (info.get("description") or "")[:2000],
        "channel": info.get("channel") or info.get("uploader") or "",
        "channel_id": info.get("channel_id") or "",
        "published_utc": published,
        "live_start_utc": live_start,
        "duration_s": info.get("duration"),
    }


# --------------------------------------------------------------------------- main loop

def _base(src: Source) -> Dict[str, Any]:
    return {"tier": src.tier, "rights": src.rights, "medium": src.medium, "genre_hint": src.genre_hint,
            "needs_review": src.needs_review, "approved": not src.needs_review}


def _drop_reason(rec: Dict[str, Any], src: Source) -> Optional[str]:
    return (title_reason(rec.get("title", ""), src) or length_reason(rec.get("duration_s"), src)
            or date_reason(rec.get("published_utc"), src))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def discover(out_dir: Path, sources: Iterable[Source], max_per_source: Optional[int] = None,
             sleep_s: float = 1.5, seed_hits: int = 5) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_path = out_dir / "candidates.jsonl"
    have = {r["media_id"] for r in _read_jsonl(cand_path)}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    report: Dict[str, Any] = {"started_utc": _iso(time.time()), "sources": {}, "unresolved": {}, "stopped": None}
    drops: Dict[str, Counter] = defaultdict(Counter)

    youtube_blocked = False
    with cand_path.open("a", encoding="utf-8") as fout:
        for src in sources:
            kept = listed = 0
            if youtube_blocked and src.kind in ("youtube", "seed"):
                report["unresolved"][src.source_id] = "skipped: YouTube asked for a bot check earlier in this run"
                continue
            try:
                if src.kind == "podcast" or src.kind == "rss":
                    feed = {"feed_url": src.target, "collection": src.target} if src.kind == "rss" else itunes_feed(src.target, session)
                    if not feed:
                        report["unresolved"][src.source_id] = "no matching podcast on Apple"
                        continue
                    r = session.get(feed["feed_url"], timeout=60)
                    r.raise_for_status()
                    items = parse_rss(r.content)
                    listed = len(items)
                    for it in items[: max_per_source or None]:
                        rec = {"media_id": media_id("rss", it["guid"]), "source_id": src.source_id, "kind": "rss",
                               "channel": feed["collection"], "channel_id": feed["feed_url"], "live_start_utc": None, **it}
                        reason = _drop_reason(rec, src)
                        if reason:
                            drops[src.source_id][reason] += 1
                            continue
                        if rec["media_id"] in have:
                            continue
                        rec.update(_base(src))
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        have.add(rec["media_id"])
                        kept += 1
                elif src.kind in ("youtube", "seed"):
                    url = f"ytsearch{seed_hits}:{src.target}" if src.kind == "seed" else src.target
                    entries = youtube_flat(url, max_per_source)
                    listed = len(entries)
                    for e in entries:
                        flat = {"title": e.get("title") or "", "duration_s": e.get("duration")}
                        reason = title_reason(flat["title"], src) or length_reason(flat["duration_s"], src)
                        if reason:
                            drops[src.source_id][reason] += 1
                            continue
                        vid_url = e.get("url") or f"https://www.youtube.com/watch?v={e.get('id')}"
                        if media_id("yt", str(e.get("id"))) in have:
                            continue
                        time.sleep(sleep_s)
                        rec = youtube_record(src, youtube_details(vid_url))
                        reason = _drop_reason(rec, src)
                        if reason:
                            drops[src.source_id][reason] += 1
                            continue
                        rec.update(_base(src))
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        have.add(rec["media_id"])
                        kept += 1
                else:
                    raise ValueError(f"unknown source kind {src.kind}")
            except BlockedError as e:
                # Not retried or routed around: YouTube sources are skipped for the rest of this run,
                # podcast feeds carry on.
                youtube_blocked = youtube_blocked or src.kind in ("youtube", "seed")
                report["stopped"] = {"source": src.source_id, "error": str(e)[:300],
                                     "what_to_do": "Run YouTube discovery from a home connection; this run does not retry it."}
                logger.error("Blocked at %s: %s", src.source_id, e)
                if src.kind not in ("youtube", "seed"):
                    break
                continue
            except Exception as e:  # one bad source must not stop the others
                report["unresolved"][src.source_id] = f"{type(e).__name__}: {str(e)[:200]}"
                logger.warning("Source %s failed: %s", src.source_id, e)
                continue
            finally:
                report["sources"][src.source_id] = {"listed": listed, "kept": kept, "dropped": dict(drops[src.source_id])}
            logger.info("%s: listed %d, kept %d", src.source_id, listed, kept)
            time.sleep(sleep_s)

    rows = _read_jsonl(cand_path)
    write_review(out_dir, rows)
    report["candidates_total"] = len(rows)
    report["candidates_hours"] = round(sum(float(r.get("duration_s") or 0) for r in rows) / 3600, 1)
    report["awaiting_review"] = sum(1 for r in rows if not r.get("approved"))
    (out_dir / "discovery_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


REVIEW_COLS = ["media_id", "approved", "source_id", "channel", "published_utc", "duration_s", "title", "url"]


def write_review(out_dir: Path, rows: List[Dict[str, Any]]) -> None:
    """Items from search seeds, for a person to approve by uploader and title."""
    pending = [r for r in rows if r.get("needs_review")]
    path = out_dir / "review.csv"
    old = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            old = {r["media_id"]: r.get("approved", "") for r in csv.DictReader(f)}
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REVIEW_COLS)
        w.writeheader()
        for r in sorted(pending, key=lambda r: (r["source_id"], r.get("published_utc") or "")):
            row = {k: r.get(k, "") for k in REVIEW_COLS}
            row["approved"] = old.get(r["media_id"], "true" if r.get("approved") else "")
            w.writerow(row)


def apply_review(out_dir: Path) -> Dict[str, int]:
    path = out_dir / "review.csv"
    with path.open(encoding="utf-8") as f:
        decided = {r["media_id"]: str(r.get("approved", "")).strip().lower() in ("true", "yes", "1", "y")
                   for r in csv.DictReader(f)}
    cand_path = out_dir / "candidates.jsonl"
    rows = _read_jsonl(cand_path)
    n = 0
    for r in rows:
        if r.get("needs_review") and r["media_id"] in decided:
            r["approved"] = decided[r["media_id"]]
            n += int(r["approved"])
    tmp = cand_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(cand_path)
    return {"reviewed": len(decided), "approved": n}


def refilter(out_dir: Path) -> Dict[str, Any]:
    """Apply the current catalog rules to an existing candidates.jsonl, without listing sources again.

    Items that now fail get approved=false and a drop reason; nothing is deleted, so a rule change is
    reversible. Search-seed items keep their review decision.
    """
    known = by_id()
    path = out_dir / "candidates.jsonl"
    rows = _read_jsonl(path)
    reasons: Counter = Counter()
    for r in rows:
        src = known.get(r.get("source_id"))
        why = _drop_reason(r, src) if src is not None else "source_not_in_catalog"
        if why:
            r["approved"], r["dropped_reason"] = False, why
            reasons[why] += 1
        else:
            r.pop("dropped_reason", None)
            if not r.get("needs_review"):
                r["approved"] = True
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    kept = [r for r in rows if r.get("approved")]
    return {"candidates": len(rows), "approved": len(kept),
            "approved_hours": round(sum(float(r.get("duration_s") or 0) for r in kept) / 3600, 1),
            "dropped": dict(reasons),
            "approved_by_source": dict(Counter(r["source_id"] for r in kept))}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tiers", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--sources", nargs="+", default=None, help="Only these source ids")
    p.add_argument("--max-per-source", type=int, default=None)
    p.add_argument("--sleep", type=float, default=1.5)
    p.add_argument("--apply-review", action="store_true")
    p.add_argument("--refilter", action="store_true", help="Re-apply title rules to candidates.jsonl")
    a = p.parse_args()
    if a.refilter:
        print(json.dumps(refilter(a.out_dir), indent=2))
        return
    if a.apply_review:
        print(json.dumps(apply_review(a.out_dir)))
        return
    known = by_id()
    chosen = [known[s] for s in a.sources] if a.sources else [s for s in SOURCES if s.tier in a.tiers]
    rep = discover(a.out_dir, chosen, a.max_per_source, a.sleep)
    print(json.dumps({k: rep[k] for k in ("candidates_total", "candidates_hours", "awaiting_review", "unresolved", "stopped")}, indent=2))


if __name__ == "__main__":
    main()
