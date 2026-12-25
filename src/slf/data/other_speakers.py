"""Speeches by other people in the same format, to see what the tuned models learned about Trump and what about transcripts.

    python -m slf.data.other_speakers biden --out biden.jsonl [--speeches 150]     official transcripts of another president
    python -m slf.data.other_speakers same-events --speeches eval.jsonl --out others.jsonl     everyone else in Trump's own transcripts

In both files the person of interest has the role TRUMP, because that is the role the scoring code reads. The header names
no speaker, so it is the same as for a Trump speech; posts are left out. For evaluation only, never for training.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import random
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

from slf.data.build_corpus import format_context_header
from slf.data.clean_dedup import load_govinfo_dcpd
from slf.data.download import USER_AGENT, _fetch_dcpd_pkg

logger = logging.getLogger(__name__)
SWAP = {"TRUMP": "OTHER", "OTHER": "TRUMP"}


def record(r: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    turns = r["turns"] if isinstance(r.get("turns"), list) else json.loads(r.get("turns") or r["turns_json"])
    meta = {k: str(r.get(k) or "") for k in ("speech_date", "speech_timestamp_utc", "genre", "location", "title")}
    return {"sample_id": f"{prefix}_{r['doc_id']}", "doc_id": f"{prefix}_{r['doc_id']}", "source": str(r["source"]), "split": prefix, **meta,
            "has_exact_time": bool(r["has_exact_time"]), "recency_weight": 1.0, "context_header": format_context_header(**meta, paired_posts=[]), "turns": turns,
            "trump_text": "\n\n".join(t["text"].strip() for t in turns if t["speaker"] == "TRUMP")}


def biden(n: int, years: List[int], tmp: Path, seed: int = 0) -> List[Dict[str, Any]]:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    packages: List[str] = []
    for y in years:
        r = s.get(f"https://www.govinfo.gov/sitemap/DCPD_{y}_sitemap.xml", timeout=60)
        r.raise_for_status()
        packages += sorted(set(re.findall(rf"DCPD-{y}\d{{5}}", r.text)))
    random.Random(seed).shuffle(packages)
    out: List[Dict[str, Any]] = []
    for i in range(0, len(packages), 200):  # most documents are not speeches, so fetch until there are enough
        with concurrent.futures.ThreadPoolExecutor(8) as ex:
            docs = [d for d in ex.map(lambda p: _fetch_dcpd_pkg(p, s, "Joseph R. Biden"), packages[i : i + 200]) if d]
        if docs:
            pd.DataFrame(docs).to_parquet(tmp, index=False)
            out += load_govinfo_dcpd(tmp, min_trump_words=300)[0]
        logger.info("%d documents read, %d speeches", i + 200, len(out))
        if len(out) >= n:
            break
    tmp.unlink(missing_ok=True)
    return [record(r, "biden") for r in out[:n]]


def same_events(path: Path, min_words: int = 40) -> List[Dict[str, Any]]:
    """Aides, guests, foreign leaders and reporters: same rooms and topics. Turns under `min_words` words stay as context only."""
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            turns = json.loads(r["turns"]) if isinstance(r["turns"], str) else r["turns"]
            turns = [{"speaker": SWAP[t["speaker"]] if len(t["text"].split()) >= min_words or t["speaker"] == "TRUMP" else "OTHER", "text": t["text"]} for t in turns]
            if any(t["speaker"] == "TRUMP" for t in turns):
                out.append(record({**r, "turns": turns}, "others"))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("which", choices=["biden", "same-events"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--speeches", default="150", help="biden: how many; same-events: the Trump speeches to take them from (jsonl)")
    p.add_argument("--years", type=int, nargs="+", default=[2022, 2023, 2024])
    a = p.parse_args()
    rows = biden(int(a.speeches), a.years, a.out.with_suffix(".tmp.parquet")) if a.which == "biden" else same_events(Path(a.speeches))
    with a.out.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} records, {sum(len(r['trump_text'].split()) for r in rows)} words, {pd.Series([r['genre'] for r in rows]).value_counts().to_dict()}")


if __name__ == "__main__":
    main()
