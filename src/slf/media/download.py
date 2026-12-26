"""Download the audio of approved candidates as 16 kHz mono Opus (about 14 MB per hour).

Podcast episodes come from the enclosure URL in their public feed. YouTube items go through yt-dlp,
audio only. Downloads are sequential with a pause between files, resume where they stopped, and stop
for good if a site asks for a bot check.

Usage:
    python -m slf.media.download --out-dir /path/media [--tiers 1 2] [--max-hours 50]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from slf.media.discover import BLOCK_MARKERS, USER_AGENT, BlockedError, _read_jsonl

logger = logging.getLogger(__name__)


SPLIT_RANK = {"train": 0, "val": 1, "test_prospective": 2, None: 3, "excluded_buffer": 4}


def priority_key(rec: Dict[str, Any]) -> tuple:
    """Order of work: tier, then training-period recordings (they can enter training), then newest first.

    Evaluation-period recordings only feed the extra held-out set, so they come after. The first Kaggle run
    (25 Dec 2026) went newest first and spent its whole 150-hour budget on Nov-Dec 2026 episodes.
    """
    from slf.data.clean_dedup import assign_split

    pub = str(rec.get("published_utc") or "")
    split = assign_split(pub) if pub else None
    if pub and split is None:
        split = "train"  # before June 2015: the pre-2015 arm, still training data
    return (int(rec.get("tier", 9)), SPLIT_RANK.get(split, 3), "".join(chr(255 - ord(c)) for c in pub))


def audio_path(out_dir: Path, mid: str) -> Path:
    return out_dir / "audio" / mid[:2] / f"{mid}.opus"


def to_opus(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part.opus")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
           "-c:a", "libopus", "-b:a", "32k", str(tmp)]
    subprocess.run(cmd, check=True)
    tmp.replace(dst)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_enclosure(url: str, dst: Path, session: requests.Session) -> None:
    with session.get(url, stream=True, timeout=120) as r:
        if r.status_code == 429:
            raise BlockedError(f"HTTP 429 from {url}")
        r.raise_for_status()
        with dst.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)


def fetch_youtube(url: str, tmp_dir: Path) -> Path:
    import yt_dlp

    opts = {"quiet": True, "no_warnings": True, "format": "bestaudio/best", "outtmpl": str(tmp_dir / "a.%(ext)s"),
            "noplaylist": True, "sleep_interval_requests": 1.0, "retries": 3}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except Exception as e:
        if any(m in str(e).lower() for m in BLOCK_MARKERS):
            raise BlockedError(str(e)) from e
        raise
    files = [p for p in tmp_dir.iterdir() if p.name.startswith("a.")]
    if not files:
        raise RuntimeError("yt-dlp wrote no file")
    return files[0]


def download_all(out_dir: Path, tiers: List[int], max_hours: Optional[float] = None, sleep_s: float = 8.0,
                 only: Optional[List[str]] = None, splits: Optional[List[str]] = None) -> Dict[str, Any]:
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is not installed")
    rows = [r for r in _read_jsonl(out_dir / "candidates.jsonl") if r.get("approved") and int(r.get("tier", 9)) in tiers]
    if only:
        rows = [r for r in rows if r["media_id"] in set(only)]
    # Cheapest information first: government footage, then the newest long-form media.
    if splits:
        from slf.data.clean_dedup import assign_split
        rows = [r for r in rows if (assign_split(str(r.get("published_utc") or "")) or "train") in set(splits)]
    rows.sort(key=priority_key)
    log_path = out_dir / "downloads.jsonl"
    done = {r["media_id"] for r in _read_jsonl(log_path) if r.get("status") == "ok"}
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    got_hours = 0.0
    stats = {"ok": 0, "skipped_existing": 0, "failed": 0, "stopped": None}
    youtube_blocked = False
    with log_path.open("a", encoding="utf-8") as log:
        for r in rows:
            mid = r["media_id"]
            if youtube_blocked and r["kind"] == "youtube":
                continue
            dst = audio_path(out_dir, mid)
            if (mid in done and dst.exists()) or (out_dir / "asr" / mid[:2] / f"{mid}.json.gz").exists():
                stats["skipped_existing"] += 1  # already downloaded, or already transcribed
                continue
            if max_hours is not None and got_hours >= max_hours:
                break
            entry: Dict[str, Any] = {"media_id": mid, "source_id": r["source_id"], "url": r["url"]}
            try:
                with tempfile.TemporaryDirectory() as td:
                    tdp = Path(td)
                    if r["kind"] == "rss":
                        raw = tdp / "enclosure"
                        fetch_enclosure(r["url"], raw, session)
                    else:
                        raw = fetch_youtube(r["url"], tdp)
                    to_opus(raw, dst)
                entry.update(status="ok", bytes=dst.stat().st_size, sha256=_sha256(dst))
                got_hours += float(r.get("duration_s") or 0) / 3600
                stats["ok"] += 1
            except BlockedError as e:
                # Not retried or routed around. A YouTube block skips the remaining YouTube items only.
                entry.update(status="blocked", error=str(e)[:300])
                log.write(json.dumps(entry) + "\n")
                stats["stopped"] = {"media_id": mid, "kind": r["kind"], "error": str(e)[:300]}
                logger.error("Blocked: %s. Not retrying.", e)
                if r["kind"] != "youtube":
                    break
                youtube_blocked = True
                continue
            except Exception as e:
                entry.update(status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")
                stats["failed"] += 1
                logger.warning("Failed %s: %s", mid, e)
            log.write(json.dumps(entry) + "\n")
            log.flush()
            time.sleep(sleep_s)
    stats["hours_this_run"] = round(got_hours, 1)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tiers", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--max-hours", type=float, default=None)
    p.add_argument("--sleep", type=float, default=8.0)
    p.add_argument("--only", nargs="+", default=None, help="Only these media ids")
    p.add_argument("--splits", nargs="+", default=None, choices=["train", "val", "test_prospective", "excluded_buffer"],
                   help="Only recordings published in these splits (default: all, training period first)")
    a = p.parse_args()
    print(json.dumps(download_all(a.out_dir, a.tiers, a.max_hours, a.sleep, a.only, a.splits), indent=2))


if __name__ == "__main__":
    main()
