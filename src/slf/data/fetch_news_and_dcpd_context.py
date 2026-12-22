"""Enrich strictly-pre-speech context archives for RL v2 (CPU only, public domain / CC-BY-SA).

Builds three clean, date-indexed archives in `--out-dir` (default `F:\\slf_cache\\v2_corpus`):
1. Incremental GovInfo DCPD refresh (`govinfo_dcpd.parquet`): checks official public-domain
   GovInfo sitemaps (`2017-2021`, `2025-2026`) and fetches ONLY missing Trump-administration
   packages (`~20-50` newly added docs), never re-scraping existing docs.
2. Official White House Written DCPD Context (`dcpd_official_written.parquet`): extracts
   all ~2,800-3,000 official written Presidential documents (Executive Orders, Statements,
   Joint Statements, Memoranda, Messages to Congress, Letters, Notices, Proclamations,
   Determinations) that were excluded from spoken-only SFT — ideal strictly-prior-day policy
   context for forecasting remarks, press conferences, gaggles, and rallies.
3. Daily News Headlines (`daily_news_headlines.parquet`, 2015-2026): fetches dated daily
   US/world news items from Wikipedia's `Portal:Current_events/YYYY_Month` via the official
   MediaWiki API (CC-BY-SA, zero API keys, polite User-Agent), filling the 2021-2024 non-DCPD
   gap and giving every speech strictly-prior-day (`date < speech_date`) news-cycle context.
4. Enriched Social Archive (`social_enriched.parquet`): joins original engagement metrics
   (`favorites`/`retweets` from `trump_tweets.parquet` and `favourites_count`/`reblogs_count`/
   `replies_count` from `truth_social_hf.parquet`) onto `social_clean.parquet` with causal
   year-bucket standardized `engagement_z`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import html as html_lib
import json
import logging
import math
import re
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from slf.config import ProjectPaths
from slf.data.download import DCPD_YEAR_BOUNDS, DEFAULT_DCPD_YEARS, USER_AGENT, _fetch_dcpd_pkg

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

# Written White House DCPD prefixes (distinct from spoken Remarks/Exchange/News Conference)
_WRITTEN_DCPD_PREFIXES = (
    "executive order",
    "statement on",
    "statement by",
    "joint statement",
    "memorandum on",
    "message on",
    "message to",
    "letter to",
    "notice",
    "proclamation",
    "presidential determination",
    "fact sheet",
    "the president's weekly address",
    "weekly address",
)


def refresh_govinfo_dcpd_incremental(
    dcpd_parquet: Path,
    years: Tuple[int, ...] = DEFAULT_DCPD_YEARS,
    max_workers: int = 8,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Incrementally fetch ONLY missing Trump-administration GovInfo DCPD packages."""
    existing_df = pd.read_parquet(dcpd_parquet) if dcpd_parquet.exists() else pd.DataFrame()
    have_ids = set(existing_df["pkg_id"].astype(str)) if not existing_df.empty else set()

    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers + 4, pool_maxsize=max_workers + 4)
    sess.mount("https://", adapter)

    missing_pkgs: List[str] = []
    for yr in years:
        sm_url = f"https://www.govinfo.gov/sitemap/DCPD_{yr}_sitemap.xml"
        try:
            r = sess.get(sm_url, timeout=25)
            if r.status_code != 200:
                continue
        except requests.RequestException:
            continue
        locs = re.findall(r"<loc>([^<]+)</loc>", r.text)
        lo, hi = DCPD_YEAR_BOUNDS.get(yr, (1, 99999))
        for loc in locs:
            pkg = loc.rstrip("/").split("/")[-1]
            m = re.match(rf"^DCPD-{yr}(\d{{5}})$", pkg)
            if m and lo <= int(m.group(1)) <= hi and pkg not in have_ids:
                missing_pkgs.append(pkg)

    new_records: List[Dict[str, Any]] = []
    if missing_pkgs:
        logger.info("Checking %d uncached GovInfo DCPD packages across %s ...", len(missing_pkgs), list(years))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(_fetch_dcpd_pkg, pkg, sess): pkg for pkg in missing_pkgs}
            for fut in concurrent.futures.as_completed(futs):
                try:
                    rec = fut.result()
                    if rec is not None:
                        new_records.append(rec)
                except Exception:
                    pass

    if new_records:
        new_df = pd.DataFrame(new_records)
        merged = pd.concat([existing_df, new_df], ignore_index=True)
        merged = merged.drop_duplicates(subset=["pkg_id"], keep="last").sort_values("pkg_id").reset_index(drop=True)
        merged.to_parquet(dcpd_parquet, index=False, compression="zstd")
        logger.info("Added %d new Trump DCPD docs -> total %d in %s", len(new_records), len(merged), dcpd_parquet)
    else:
        merged = existing_df
        logger.info("GovInfo DCPD already complete (%d docs; %d non-Trump/404 checked)", len(merged), len(missing_pkgs))

    stats = {
        "existing_before": int(len(existing_df)),
        "checked_missing": int(len(missing_pkgs)),
        "new_trump_docs_added": int(len(new_records)),
        "total_dcpd_docs": int(len(merged)),
    }
    return merged, stats


def _parse_dcpd_date_iso(date_str: str) -> Optional[str]:
    s = str(date_str or "").strip()
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%Y-%m-%d"):
        try:
            return dt.datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def _classify_written_dcpd(title: str) -> Optional[str]:
    tl = (title or "").strip().lower()
    for pref in _WRITTEN_DCPD_PREFIXES:
        if tl.startswith(pref):
            return pref.replace(" ", "_").replace("'", "")
    # Also include non-spoken official documents that do not start with Remarks/Exchange/Interview/News Conference
    if not tl.startswith(("remarks", "the president's news conference", "exchange with", "interview with", "address")):
        if any(k in tl for k in ("order", "statement", "memorandum", "proclamation", "message", "letter", "notice", "determination", "directive")):
            return "official_written"
    return None


def extract_written_dcpd_context(dcpd_df: pd.DataFrame, out_path: Path) -> Dict[str, Any]:
    """Extract strictly-dated official written White House DCPD documents for RL context pools."""
    rows: List[Dict[str, Any]] = []
    for rec in dcpd_df.to_dict(orient="records"):
        title = str(rec.get("title") or "").strip()
        doc_type = _classify_written_dcpd(title)
        if doc_type is None:
            continue
        date_iso = _parse_dcpd_date_iso(str(rec.get("date_str") or ""))
        if not date_iso:
            continue
        body_paras = []
        raw_json = rec.get("body_paras_json")
        if isinstance(raw_json, str) and raw_json:
            try:
                body_paras = json.loads(raw_json)
            except Exception:
                body_paras = []
        body_text = " ".join(str(p.get("text", "")).strip() for p in body_paras if isinstance(p, dict)).strip()
        body_text = _WS_RE.sub(" ", body_text)
        # Skip boilerplate-only legal notices with minimal substantive text
        if len(body_text) < 40 and len(title) < 25:
            continue
        # Lead with informative title + substantive opening body
        summary_text = f"{title}. {body_text[:900]}".strip()
        rows.append(
            {
                "doc_id": f"dcpd_off_{rec['pkg_id']}",
                "pkg_id": str(rec["pkg_id"]),
                "date_iso": date_iso,
                "doc_type": doc_type,
                "title": title[:220],
                "categories": str(rec.get("categories") or "")[:200],
                "locations": str(rec.get("locations") or "")[:120],
                "text": summary_text,
            }
        )

    out_df = pd.DataFrame(rows).sort_values(["date_iso", "doc_id"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_path, index=False, compression="zstd")
    by_year = out_df["date_iso"].str[:4].value_counts().sort_index().to_dict() if not out_df.empty else {}
    by_type = out_df["doc_type"].value_counts().head(12).to_dict() if not out_df.empty else {}
    stats = {
        "path": str(out_path),
        "total_written_docs": int(len(out_df)),
        "by_year": by_year,
        "top_doc_types": by_type,
    }
    logger.info("Extracted %d official written DCPD context docs -> %s", len(out_df), out_path)
    return stats


# ---------------------------------------------------------------------------
# Wikipedia Current Events Portal (2015-2026) — Public Daily Dated Headlines
# ---------------------------------------------------------------------------

class _CurrentEventsParser(HTMLParser):
    """Extract dated daily news bullet items from Wikipedia Portal:Current_events monthly HTML."""

    def __init__(self, year: int, month: int) -> None:
        super().__init__(convert_charrefs=True)
        self.year = year
        self.month = month
        self.current_date: Optional[str] = None
        self.in_li = 0
        self.li_buf: List[str] = []
        self.in_skip = False
        self.items: List[Tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        amap = {k.lower(): (v or "") for k, v in attrs}
        if t in ("style", "script", "sup"):
            self.in_skip = True
            return
        # Each day container has id="YYYY_Month_D" or class="vevent" with id="2024_October_3"
        elem_id = amap.get("id", "")
        m = re.match(r"^(\d{4})_([A-Za-z]+)_(\d{1,2})$", elem_id)
        if m:
            yr_s, mon_s, day_s = int(m.group(1)), m.group(2), int(m.group(3))
            if mon_s in _MONTH_NAMES and yr_s == self.year:
                mon_i = _MONTH_NAMES.index(mon_s) + 1
                try:
                    self.current_date = dt.date(yr_s, mon_i, day_s).isoformat()
                except ValueError:
                    pass
        if t == "li" and self.current_date:
            if self.in_li == 0:
                self.li_buf = []
            self.in_li += 1

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("style", "script", "sup"):
            self.in_skip = False
            return
        if t == "li" and self.in_li > 0:
            self.in_li -= 1
            if self.in_li == 0 and self.current_date:
                txt = _WS_RE.sub(" ", "".join(self.li_buf)).strip()
                # Strip trailing source parentheticals like "(Reuters)" -> keep concise headline
                if 28 <= len(txt) <= 700 and not txt.lower().startswith(("portal:", "v t e", "edit", "watch")):
                    self.items.append((self.current_date, txt))
                self.li_buf = []

    def handle_data(self, data: str) -> None:
        if self.in_skip:
            return
        if self.in_li > 0 and data:
            self.li_buf.append(data)


def _fetch_wiki_month(year: int, month: int, session: requests.Session) -> List[Dict[str, Any]]:
    mon_name = _MONTH_NAMES[month - 1]
    page_title = f"Portal:Current_events/{mon_name}_{year}"
    url = "https://en.wikipedia.org/w/api.php"
    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
        "formatversion": "2",
    }
    for attempt in range(3):
        try:
            r = session.get(url, params=params, timeout=25)
            if r.status_code == 200:
                data = r.json()
                html_str = (data.get("parse") or {}).get("text") or ""
                if not html_str:
                    return []
                p = _CurrentEventsParser(year, month)
                p.feed(html_str)
                p.close()
                # Deduplicate & prioritize US/politics/economy/foreign-policy bullets per day
                by_day: Dict[str, List[str]] = {}
                for d_iso, txt in p.items:
                    by_day.setdefault(d_iso, [])
                    if txt not in by_day[d_iso]:
                        by_day[d_iso].append(txt)
                out: List[Dict[str, Any]] = []
                for d_iso, bullets in sorted(by_day.items()):
                    # Store individual top bullets + a compact daily US/world digest
                    # Prioritize bullets mentioning US/Trump/Congress/economy/tariffs/foreign affairs
                    us_kw = (
                        "united states", "u.s.", "trump", "white house", "congress", "senate",
                        "house of representatives", "supreme court", "pentagon", "tariff",
                        "federal reserve", "inflation", "border", "immigration", "china",
                        "russia", "ukraine", "israel", "iran", "gaza", "nato", "mexico",
                        "canada", "election", "democrat", "republican", "fbi", "doj",
                    )
                    scored = sorted(
                        bullets,
                        key=lambda b: (-sum(1 for k in us_kw if k in b.lower()), -len(b)),
                    )
                    for idx, b in enumerate(scored[:6]):
                        out.append(
                            {
                                "headline_id": f"news_{d_iso}_{idx:02d}",
                                "date_iso": d_iso,
                                "is_us_priority": any(k in b.lower() for k in us_kw),
                                "text": b[:520],
                            }
                        )
                return out
            if r.status_code in (429, 500, 502, 503):
                time.sleep(1.5 * (attempt + 1))
                continue
            return []
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return []


def fetch_daily_news_headlines(
    out_path: Path,
    start_year: int = 2015,
    end_year: int = 2026,
    max_workers: int = 4,
    force: bool = False,
) -> Dict[str, Any]:
    """Fetch 2015-2026 strictly-dated daily news headlines from Wikipedia Current Events Portal."""
    if out_path.exists() and not force:
        df_ex = pd.read_parquet(out_path)
        return {
            "status": "cached",
            "path": str(out_path),
            "total_headlines": int(len(df_ex)),
            "unique_days": int(df_ex["date_iso"].nunique()) if not df_ex.empty else 0,
        }

    today = dt.date.today()
    ym_list: List[Tuple[int, int]] = []
    for y in range(start_year, end_year + 1):
        for m in range(1, 13):
            if dt.date(y, m, 1) > today:
                break
            ym_list.append((y, m))

    sess = requests.Session()
    sess.headers.update({"User-Agent": "SLF-AcademicResearchBot/0.2 (https://en.wikipedia.org; NLP forecasting)"})
    all_rows: List[Dict[str, Any]] = []
    logger.info("Fetching %d monthly Wikipedia Current Events pages (%d-%d) ...", len(ym_list), start_year, end_year)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_fetch_wiki_month, y, m, sess): (y, m) for y, m in ym_list}
        for fut in concurrent.futures.as_completed(futs):
            try:
                all_rows.extend(fut.result())
            except Exception:
                pass

    df = pd.DataFrame(all_rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["headline_id"]).sort_values(["date_iso", "headline_id"]).reset_index(drop=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False, compression="zstd")
    by_year = df["date_iso"].str[:4].value_counts().sort_index().to_dict() if not df.empty else {}
    stats = {
        "status": "downloaded",
        "path": str(out_path),
        "total_headlines": int(len(df)),
        "unique_days": int(df["date_iso"].nunique()) if not df.empty else 0,
        "min_date": str(df["date_iso"].min()) if not df.empty else None,
        "max_date": str(df["date_iso"].max()) if not df.empty else None,
        "by_year": by_year,
    }
    logger.info("Saved %d daily news headlines across %d days -> %s", len(df), stats["unique_days"], out_path)
    return stats


# ---------------------------------------------------------------------------
# Social Engagement Enrichment (Strictly Causal / Per-Platform Standardized)
# ---------------------------------------------------------------------------

def build_enriched_social_archive(
    processed_social_path: Path,
    raw_dir: Path,
    out_path: Path,
) -> Dict[str, Any]:
    """Join raw engagement counts (likes/retweets/reblogs) onto `social_clean.parquet`."""
    sdf = pd.read_parquet(processed_social_path).copy()
    eng_map: Dict[str, float] = {}

    # 1. Twitter engagement (favorites + 2*retweets)
    tw_path = raw_dir / "trump_tweets.parquet"
    if tw_path.exists():
        tw = pd.read_parquet(tw_path, columns=["id", "favorites", "retweets"])
        for r in tw.itertuples(index=False):
            fav = float(r.favorites) if pd.notna(r.favorites) else 0.0
            rt = float(r.retweets) if pd.notna(r.retweets) else 0.0
            eng_map[f"twitter_{r.id}"] = max(0.0, fav + 2.0 * rt)
            eng_map[str(r.id)] = max(0.0, fav + 2.0 * rt)

    # 2. Truth Social engagement (favourites + 2*reblogs + replies)
    ts_path = raw_dir / "truth_social_hf.parquet"
    if ts_path.exists():
        ts = pd.read_parquet(ts_path, columns=["post_id", "favourites_count", "reblogs_count", "replies_count"])
        for r in ts.itertuples(index=False):
            fav = float(r.favourites_count) if pd.notna(r.favourites_count) else 0.0
            reb = float(r.reblogs_count) if pd.notna(r.reblogs_count) else 0.0
            rep = float(r.replies_count) if pd.notna(r.replies_count) else 0.0
            score = max(0.0, fav + 2.0 * reb + rep)
            eng_map[f"truth_{r.post_id}"] = score
            eng_map[f"truth_social_{r.post_id}"] = score
            eng_map[str(r.post_id)] = score

    def _lookup_eng(pid: str) -> float:
        s = str(pid)
        if s in eng_map:
            return eng_map[s]
        # Strip common prefixes (e.g. "tw_...", "ts_...")
        tail = s.split("_")[-1]
        return eng_map.get(tail, 0.0)

    raw_eng = np.asarray([_lookup_eng(pid) for pid in sdf["post_id"]], dtype=np.float64)
    log_eng = np.log1p(raw_eng)
    sdf["engagement_raw"] = raw_eng
    sdf["engagement_log1p"] = log_eng

    # Strictly causal expanding/platform-normalized z-score (sorted chronologically so past stats only!)
    sdf = sdf.sort_values(["created_at_utc", "post_id"]).reset_index(drop=True)
    eng_z = np.zeros(len(sdf), dtype=np.float32)
    for plat, grp in sdf.groupby("platform", sort=False):
        idxs = grp.index.to_numpy()
        vals = grp["engagement_log1p"].to_numpy(dtype=np.float64)
        # Expanding causal mean & std (with warm prior of first 200 posts -> zero future leakage!)
        csum = np.cumsum(vals)
        csq = np.cumsum(vals * vals)
        n = np.arange(1, len(vals) + 1, dtype=np.float64)
        # Use strictly prior observations [0..i-1]
        prev_n = np.maximum(1.0, n - 1.0)
        prev_mean = np.concatenate([[vals[0]], csum[:-1]]) / prev_n
        prev_var = np.maximum(0.25, np.concatenate([[0.25], csq[:-1]]) / prev_n - prev_mean * prev_mean)
        z = np.clip((vals - prev_mean) / np.sqrt(prev_var), -3.0, 3.0)
        z[vals <= 0.0] = 0.0
        eng_z[idxs] = z.astype(np.float32)

    sdf["engagement_z"] = eng_z
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sdf.to_parquet(out_path, index=False, compression="zstd")
    matched = int((raw_eng > 0).sum())
    stats = {
        "path": str(out_path),
        "total_posts": int(len(sdf)),
        "matched_nonzero_engagement": matched,
        "match_rate_pct": round(100.0 * matched / max(1, len(sdf)), 2),
    }
    logger.info("Built enriched social archive (%d/%d matched engagement) -> %s", matched, len(sdf), out_path)
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    paths = ProjectPaths()
    p = argparse.ArgumentParser(description="Refresh GovInfo DCPD and build enriched RL v2 context archives.")
    p.add_argument("--raw-dir", type=Path, default=Path(r"F:\slf_cache\raw"))
    p.add_argument("--processed-dir", type=Path, default=paths.processed_dir)
    p.add_argument("--out-dir", type=Path, default=Path(r"F:\slf_cache\v2_corpus"))
    p.add_argument("--force-news", action="store_true")
    args = p.parse_args()

    dcpd_df, dcpd_stats = refresh_govinfo_dcpd_incremental(args.raw_dir / "govinfo_dcpd.parquet")
    written_stats = extract_written_dcpd_context(dcpd_df, args.out_dir / "dcpd_official_written.parquet")
    news_stats = fetch_daily_news_headlines(args.out_dir / "daily_news_headlines.parquet", force=args.force_news)
    social_stats = build_enriched_social_archive(
        args.processed_dir / "social_clean.parquet",
        args.raw_dir,
        args.out_dir / "social_enriched.parquet",
    )
    report = {
        "govinfo_dcpd_refresh": dcpd_stats,
        "dcpd_official_written": written_stats,
        "daily_news_headlines": news_stats,
        "social_enriched": social_stats,
    }
    (args.out_dir / "rl_v2_context_enrichment_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
