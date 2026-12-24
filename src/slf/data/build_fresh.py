"""Build a test set of speeches after 25 October 2026, the end of the reused prospective set.

    python -m slf.data.build_fresh --out DIR [--raw DIR] [--after 2026-10-25]

Same sources, cleaning and header code as `build_v2_corpus`, so records are drop-in replacements for
eval_prospective_v2.jsonl. Writes eval_fresh.jsonl and a manifest with its sha256; freeze it before scoring anything.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping

import pandas as pd
import requests

from slf.data.build_corpus import SocialIndex, format_context_header, parse_utc
from slf.data.clean_dedup import clean_truth_social_df, load_govinfo_dcpd
from slf.data.download import USER_AGENT, _fetch_dcpd_pkg

logger = logging.getLogger(__name__)


def new_packages(known: set, year: int = 2026) -> List[str]:
    r = requests.get(f"https://www.govinfo.gov/sitemap/DCPD_{year}_sitemap.xml", headers={"User-Agent": USER_AGENT}, timeout=60)
    r.raise_for_status()
    return sorted(p for p in set(re.findall(rf"DCPD-{year}\d{{5}}", r.text)) if p not in known)


def fetch(packages: List[str], workers: int = 8) -> pd.DataFrame:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    with concurrent.futures.ThreadPoolExecutor(workers) as ex:
        return pd.DataFrame([r for r in ex.map(lambda p: _fetch_dcpd_pkg(p, s), packages) if r])


def make_record(rec: Mapping[str, Any], social: SocialIndex) -> Dict[str, Any]:
    """The v2 record: posts from before the speech date only, same header text."""
    turns = rec["turns"] if "turns" in rec else json.loads(rec["turns_json"])
    posts = social.query_strictly_preceding(speech_date=str(rec["speech_date"]), speech_timestamp_utc=str(rec["speech_timestamp_utc"]),
                                            has_exact_time=False, lookback_hours=168, max_posts=20)
    cutoff = dt.datetime.combine(dt.date.fromisoformat(str(rec["speech_date"])), dt.time(), dt.timezone.utc)
    assert all(parse_utc(p["created_at_utc"]) < cutoff for p in posts), f"post after the cut-off for {rec['doc_id']}"
    return {
        "sample_id": f"fresh_{rec['doc_id']}", "doc_id": str(rec["doc_id"]), "source": str(rec["source"]), "split": "fresh", "genre": str(rec["genre"]),
        "speech_date": str(rec["speech_date"]), "speech_timestamp_utc": str(rec["speech_timestamp_utc"]), "has_exact_time": bool(rec["has_exact_time"]),
        "location": str(rec.get("location") or ""), "title": str(rec.get("title") or ""), "recency_weight": 1.0,
        "context_header": format_context_header(speech_date=str(rec["speech_date"]), speech_timestamp_utc=str(rec["speech_timestamp_utc"]), genre=str(rec["genre"]),
                                                location=str(rec.get("location") or ""), title=str(rec.get("title") or ""), paired_posts=posts),
        "turns": turns, "trump_text": "\n\n".join(t["text"].strip() for t in turns if t.get("speaker") == "TRUMP" and t.get("text", "").strip()),
        "context_post_ids": [str(p["post_id"]) for p in posts], "max_context_timestamp_utc": str(posts[-1]["created_at_utc"]) if posts else None,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", datefmt="%H:%M:%S")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, help="folder with govinfo_dcpd.parquet, to skip documents already downloaded; only read")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--after", default="2026-10-25")
    a = p.parse_args()
    fresh = a.out / "raw"
    fresh.mkdir(parents=True, exist_ok=True)
    known = set(pd.read_parquet(a.raw / "govinfo_dcpd.parquet", columns=["pkg_id"])["pkg_id"]) if a.raw else set()
    docs = fetch(new_packages(known))
    docs.to_parquet(fresh / "govinfo_dcpd.parquet", index=False)
    speeches, stats = load_govinfo_dcpd(fresh / "govinfo_dcpd.parquet")
    speeches = sorted((s for s in speeches if str(s["speech_date"]) > a.after), key=lambda s: (str(s["speech_timestamp_utc"]), str(s["doc_id"])))
    logger.info("new documents %d, spoken after %s: %d (%s)", len(docs), a.after, len(speeches), stats)

    from huggingface_hub import HfApi, hf_hub_download

    repo = "chrissoria/trump-truth-social"
    name = next(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    posts, _ = clean_truth_social_df(Path(hf_hub_download(repo, name, repo_type="dataset", force_download=True)))
    last_post, last_speech = str(posts["created_at_utc"].max()), str(speeches[-1]["speech_timestamp_utc"])
    logger.info("posts %d, latest %s; latest speech %s", len(posts), last_post, last_speech)
    social = SocialIndex(posts.sort_values(["created_at_utc", "post_id"]).reset_index(drop=True))
    rows = [make_record(s, social) for s in speeches]
    stale = [r["doc_id"] for r in rows if not r["max_context_timestamp_utc"] or (pd.Timestamp(r["speech_date"], tz="UTC") - pd.Timestamp(r["max_context_timestamp_utc"])).days >= 3]
    path = a.out / "eval_fresh.jsonl"
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    d = pd.DataFrame(rows)
    manifest = {"speeches": len(rows), "first": d["speech_date"].min(), "last": d["speech_date"].max(), "genres": d["genre"].value_counts().to_dict(),
                "trump_words": int(d["trump_text"].str.split().str.len().sum()), "latest_post": last_post, "speeches_with_posts_older_than_3_days": len(stale),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (a.out / "eval_fresh_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
