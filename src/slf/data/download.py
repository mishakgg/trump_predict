"""Download raw corpora for Speaker-Specific Language Forecasting (SLF).

Supports:
1. Roll Call Factbase (`arianpasquali/rollcall-factbase-trump-discourses`, gated HF repo;
   uses `HF_TOKEN` when available and degrades gracefully with transparent logging when
   unauthenticated).
2. TRUMP-CHRONOS (`parisaslanidis/populism-trump-chronos`, 713 rally speeches 2015-2025).
3. Trump Twitter Archive (`fschlatt/trump-tweets`, 2009-2021).
4. Truth Social Archive (`chrissoria/trump-truth-social`, 2022-2026 with GDELT indicators;
   plus optional fallback to `stiles/trump-truth-social-archive` GitHub CSV).
5. U.S. Government Publishing Office (GPO) Daily Compilation of Presidential Documents
   (`govinfo.gov/sitemap/DCPD_*_sitemap.xml`, U.S. federal public domain, 2017-2021 &
   2025-2026), providing multi-genre spoken transcripts with official speaker labels,
   locations, categories, and start-time notes across train, validation, and post-March 3,
   2026 prospective test periods.

Usage:
    python -m slf.data.download --raw-dir F:\\slf_cache\\raw
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import html as html_lib
import json
import logging
import os
import re
import shutil
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
from tqdm import tqdm

from slf.config import ProjectPaths, SOURCES

logger = logging.getLogger(__name__)

USER_AGENT = "SLF-Research-DataPipeline/0.1 (academic NLP forecasting)"
DEFAULT_DCPD_YEARS = (2017, 2018, 2019, 2020, 2021, 2025, 2026)

# Conservative numeric package-ID bounds for presidential transition years so we avoid
# downloading non-Trump documents while still strictly checking the document header text.
DCPD_YEAR_BOUNDS: Dict[int, Tuple[int, int]] = {
    2017: (55, 99999),      # Inauguration Jan 20, 2017 (~DCPD-201700058)
    2021: (1, 65),          # End of 1st term Jan 20, 2021 (~DCPD-202100054)
    2025: (95, 99999),      # 2nd term inauguration Jan 20, 2025 (~DCPD-202500105)
}

_DATE_LINE_RE = re.compile(
    r"^(January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},\s+\d{4}$"
)
_BARE_PAGE_NUM_RE = re.compile(r"^\d{1,3}$")


class _DCPDHTMLParser(HTMLParser):
    """Parse GPO DCPD HTML (both 2017-2019 Acrobat HTML 3.2 and 2020-2026 XHTML)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._in_skip = False
        self._in_para = False
        self._para_tag = ""
        self._para_class = ""
        self._italic_depth = 0
        self._para_is_italic_base = False
        self._roman_span_depth = 0
        self._current_runs: List[Tuple[bool, str]] = []
        self.paragraphs: List[Dict[str, Any]] = []

    def _current_is_italic(self) -> bool:
        if self._roman_span_depth > 0:
            return False
        return self._para_is_italic_base or (self._italic_depth > 0)

    def _flush_para(self) -> None:
        if not self._in_para:
            return
        merged: List[Tuple[bool, str]] = []
        for is_it, txt in self._current_runs:
            if not txt:
                continue
            if merged and merged[-1][0] == is_it:
                merged[-1] = (is_it, merged[-1][1] + txt)
            else:
                merged.append((is_it, txt))
        full_text = re.sub(r"\s+", " ", "".join(t for _, t in merged)).strip()
        if full_text:
            self.paragraphs.append(
                {
                    "tag": self._para_tag,
                    "cls": self._para_class,
                    "text": full_text,
                    "runs": [(it, re.sub(r"\s+", " ", t)) for it, t in merged if t.strip()],
                }
            )
        self._in_para = False
        self._para_tag = ""
        self._para_class = ""
        self._italic_depth = 0
        self._para_is_italic_base = False
        self._roman_span_depth = 0
        self._current_runs = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        if t in ("style", "script", "head"):
            self._in_skip = True
            return
        if self._in_skip:
            return
        if t in ("p", "h1", "h2", "h3"):
            self._flush_para()
            self._in_para = True
            self._para_tag = t
            self._para_class = attr_map.get("class", "").strip().lower()
            # In 2020-2026 DCPD XHTML, .s1 and .s2 are italicized paragraph styles
            self._para_is_italic_base = self._para_class in ("s1", "s2")
            self._italic_depth = 0
            self._roman_span_depth = 0
            self._current_runs = []
            return
        if not self._in_para:
            return
        if t in ("i", "em"):
            self._italic_depth += 1
        elif t == "span":
            cls = attr_map.get("class", "").strip().lower()
            if cls == "p":
                self._roman_span_depth += 1
        elif t == "br":
            self._current_runs.append((False, " "))

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("style", "script", "head"):
            self._in_skip = False
            return
        if self._in_skip:
            return
        if t in ("p", "h1", "h2", "h3"):
            self._flush_para()
            return
        if not self._in_para:
            return
        if t in ("i", "em") and self._italic_depth > 0:
            self._italic_depth -= 1
        elif t == "span" and self._roman_span_depth > 0:
            self._roman_span_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_skip or not self._in_para:
            return
        if data:
            self._current_runs.append((self._current_is_italic(), data))

    def close(self) -> None:
        self._flush_para()
        super().close()


def parse_dcpd_html(pkg_id: str, html_bytes: bytes, url: str, president: str = "Donald J. Trump") -> Optional[Dict[str, Any]]:
    """Extract structured metadata and speech paragraphs from a GPO DCPD HTML document."""
    html_text = html_bytes.decode("utf-8", errors="replace")
    parser = _DCPDHTMLParser()
    parser.feed(html_text)
    parser.close()
    paras = parser.paragraphs
    if len(paras) < 4:
        return None

    # Find administration header & verify the president
    admin_idx = -1
    admin_line = ""
    for i, p in enumerate(paras[:6]):
        if p["text"].startswith("Administration of "):
            admin_idx = i
            admin_line = p["text"]
            break
    if admin_idx == -1 or president not in admin_line:
        return None

    # Title and Date follow Administration header
    title = ""
    date_str = ""
    body_start = admin_idx + 1
    for i in range(admin_idx + 1, min(len(paras), admin_idx + 8)):
        txt = paras[i]["text"]
        if _DATE_LINE_RE.match(txt):
            date_str = txt
            body_start = i + 1
            break
        elif not title:
            title = txt
        else:
            title = f"{title} {txt}".strip()

    if not date_str or not title:
        return None

    # Locate editorial footer (NOTE:, Categories:, Locations:, Names:, Subjects:, DCPD Number:)
    footer_start = len(paras)
    note_lines: List[str] = []
    categories = ""
    locations = ""
    in_footer_field: Optional[str] = None

    for i in range(body_start, len(paras)):
        txt = paras[i]["text"]
        if re.match(r"^NOTE\s*:", txt):
            footer_start = min(footer_start, i)
            in_footer_field = "note"
            note_lines.append(txt)
        elif txt.startswith("Categories:"):
            footer_start = min(footer_start, i)
            in_footer_field = "categories"
            categories = txt[len("Categories:") :].strip()
        elif txt.startswith("Locations:"):
            footer_start = min(footer_start, i)
            in_footer_field = "locations"
            locations = txt[len("Locations:") :].strip()
        elif txt.startswith(("Names:", "Subjects:", "DCPD Number:")):
            footer_start = min(footer_start, i)
            in_footer_field = "other"
        elif in_footer_field == "note" and not _BARE_PAGE_NUM_RE.match(txt):
            note_lines.append(txt)
        elif in_footer_field == "categories" and not _BARE_PAGE_NUM_RE.match(txt):
            categories = f"{categories} {txt}".strip()
        elif in_footer_field == "locations" and not _BARE_PAGE_NUM_RE.match(txt):
            locations = f"{locations} {txt}".strip()

    body_paras = paras[body_start:footer_start]

    # Filter out PDF page numbers, GPO topic subheadings (purely italic paragraphs without
    # a speaker label), and standalone GPO editorial "[At this point, ...]" annotations.
    cleaned_body_paras: List[Dict[str, Any]] = []
    for p in body_paras:
        txt = p["text"].strip()
        if not txt or _BARE_PAGE_NUM_RE.match(txt):
            continue
        # Skip GPO editorial bracketed summaries like "[At this point, ...]"
        if re.match(r"^\[At (?:this|his) point,.*\]$", txt, flags=re.IGNORECASE):
            continue
        # Check if paragraph is a post-hoc GPO editorial topic subheading:
        # In 2020-2026 XHTML, topic subheadings have cls == "s1".
        # In 2017-2019 HTML, topic subheadings are purely italic without ending sentence punctuation
        # and are short (< 140 chars) and do not contain speaker dialogue.
        if p["cls"] == "s1":
            continue
        runs = p["runs"]
        all_italic = bool(runs) and all(it for it, _ in runs)
        if all_italic and len(txt) < 140 and not txt.endswith((".", "?", "!", '"', "”", "]")):
            continue
        cleaned_body_paras.append({"text": txt, "runs": runs})

    note_text = " ".join(note_lines).strip()
    return {
        "pkg_id": pkg_id,
        "url": url,
        "administration": admin_line,
        "title": html_lib.unescape(title),
        "date_str": date_str,
        "categories": categories,
        "locations": locations,
        "note_text": note_text,
        "body_paras_json": json.dumps(cleaned_body_paras, ensure_ascii=False),
        "body_char_count": sum(len(p["text"]) for p in cleaned_body_paras),
    }


def _find_repo_data_file(api: HfApi, repo_id: str, preferred_exts: Tuple[str, ...]) -> Optional[str]:
    files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
    for ext in preferred_exts:
        matches = [f for f in files if f.lower().endswith(ext)]
        if matches:
            # Prefer train shard if multiple
            train_matches = [f for f in matches if "train" in f.lower()]
            return sorted(train_matches or matches)[0]
    return None


def download_hf_dataset(
    api: HfApi,
    repo_id: str,
    dest_path: Path,
    preferred_exts: Tuple[str, ...] = (".parquet", ".csv"),
    token: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Download primary data file from a Hugging Face dataset repo into dest_path."""
    if dest_path.exists() and not force:
        return {
            "repo_id": repo_id,
            "status": "cached",
            "path": str(dest_path),
            "size_bytes": dest_path.stat().st_size,
        }

    try:
        filename = _find_repo_data_file(api, repo_id, preferred_exts)
        if not filename:
            return {"repo_id": repo_id, "status": "no_data_file_found"}
        logger.info("Downloading %s/%s -> %s", repo_id, filename, dest_path)
        local_cached = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            repo_type="dataset",
            token=token,
        )
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local_cached, dest_path)
        return {
            "repo_id": repo_id,
            "filename": filename,
            "status": "downloaded",
            "path": str(dest_path),
            "size_bytes": dest_path.stat().st_size,
        }
    except GatedRepoError as exc:
        logger.warning(
            "Dataset %s is gated on Hugging Face and requires an authenticated HF_TOKEN "
            "with granted access. Skipping cleanly without bypassing auth. (%s)",
            repo_id,
            str(exc).splitlines()[0],
        )
        return {
            "repo_id": repo_id,
            "status": "gated_unavailable",
            "error": str(exc).splitlines()[0],
        }
    except HfHubHTTPError as exc:
        logger.warning("HTTP error downloading %s: %s", repo_id, exc)
        return {
            "repo_id": repo_id,
            "status": "http_error",
            "error": str(exc).splitlines()[0],
        }


def download_stiles_truth_csv(dest_path: Path, force: bool = False) -> Dict[str, Any]:
    """Download Stiles GitHub Truth Social archive CSV (fallback / supplement)."""
    if dest_path.exists() and not force:
        return {
            "url": SOURCES.truth_social_github_csv,
            "status": "cached",
            "path": str(dest_path),
            "size_bytes": dest_path.stat().st_size,
        }
    logger.info("Downloading %s -> %s", SOURCES.truth_social_github_csv, dest_path)
    r = requests.get(
        SOURCES.truth_social_github_csv,
        headers={"User-Agent": USER_AGENT},
        timeout=90,
    )
    r.raise_for_status()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(r.content)
    return {
        "url": SOURCES.truth_social_github_csv,
        "status": "downloaded",
        "path": str(dest_path),
        "size_bytes": dest_path.stat().st_size,
    }


def _fetch_dcpd_pkg(pkg_id: str, session: requests.Session, president: str = "Donald J. Trump") -> Optional[Dict[str, Any]]:
    url = f"https://www.govinfo.gov/content/pkg/{pkg_id}/html/{pkg_id}.htm"
    for attempt in range(3):
        try:
            r = session.get(url, timeout=20)
            if r.status_code == 200:
                return parse_dcpd_html(pkg_id, r.content, url, president)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return None
        except requests.RequestException:
            time.sleep(1.5 * (attempt + 1))
    return None


def download_govinfo_dcpd(
    dest_path: Path,
    years: Tuple[int, ...] = DEFAULT_DCPD_YEARS,
    max_workers: int = 8,
    force: bool = False,
) -> Dict[str, Any]:
    """Download Trump-administration GPO DCPD documents from official GovInfo sitemaps."""
    if dest_path.exists() and not force:
        df_existing = pd.read_parquet(dest_path, columns=["pkg_id", "date_str"])
        return {
            "source": "govinfo_dcpd",
            "status": "cached",
            "path": str(dest_path),
            "rows": int(len(df_existing)),
            "size_bytes": dest_path.stat().st_size,
        }

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers + 4, pool_maxsize=max_workers + 4)
    session.mount("https://", adapter)

    candidate_pkgs: List[str] = []
    sitemap_counts: Dict[str, int] = {}
    for year in years:
        sm_url = f"https://www.govinfo.gov/sitemap/DCPD_{year}_sitemap.xml"
        logger.info("Fetching GovInfo sitemap: %s", sm_url)
        r = session.get(sm_url, timeout=30)
        if r.status_code != 200:
            logger.warning("Sitemap %s returned HTTP %s", sm_url, r.status_code)
            continue
        locs = re.findall(r"<loc>([^<]+)</loc>", r.text)
        lo, hi = DCPD_YEAR_BOUNDS.get(year, (1, 99999))
        year_pkgs: List[str] = []
        for loc in locs:
            pkg = loc.rstrip("/").split("/")[-1]
            m = re.match(rf"^DCPD-{year}(\d{{5}})$", pkg)
            if not m:
                continue
            seq = int(m.group(1))
            if lo <= seq <= hi:
                year_pkgs.append(pkg)
        year_pkgs.sort()
        sitemap_counts[str(year)] = len(year_pkgs)
        candidate_pkgs.extend(year_pkgs)

    logger.info(
        "Fetching %d candidate GovInfo DCPD packages across years %s (workers=%d)...",
        len(candidate_pkgs),
        list(years),
        max_workers,
    )

    records: List[Dict[str, Any]] = []
    failed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(_fetch_dcpd_pkg, pkg, session): pkg for pkg in candidate_pkgs}
        for fut in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="GovInfo DCPD",
            unit="doc",
        ):
            try:
                rec = fut.result()
                if rec is not None:
                    records.append(rec)
            except Exception as exc:  # pragma: no cover - defensive network guard
                failed += 1
                logger.debug("Error parsing DCPD %s: %s", futures[fut], exc)

    records.sort(key=lambda r: r["pkg_id"])
    df = pd.DataFrame(records)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest_path, index=False, compression="zstd")
    logger.info(
        "Saved %d Trump-administration DCPD docs -> %s (%.2f MB)",
        len(df),
        dest_path,
        dest_path.stat().st_size / 1e6,
    )
    return {
        "source": "govinfo_dcpd",
        "status": "downloaded",
        "path": str(dest_path),
        "years": list(years),
        "sitemap_candidate_counts": sitemap_counts,
        "trump_admin_docs_saved": int(len(df)),
        "failed_fetches": failed,
        "size_bytes": dest_path.stat().st_size,
    }


def run_download(
    raw_dir: Path,
    dcpd_years: Tuple[int, ...] = DEFAULT_DCPD_YEARS,
    skip_dcpd: bool = False,
    include_stiles: bool = False,
    force: bool = False,
    dcpd_workers: int = 8,
) -> Dict[str, Any]:
    """Execute full raw dataset acquisition into `raw_dir`."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    raw_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    token = os.environ.get("HF_TOKEN") or None
    manifest: Dict[str, Any] = {
        "downloaded_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "raw_dir": str(raw_dir),
        "hf_home": os.environ.get("HF_HOME", ""),
        "datasets": {},
    }

    manifest["datasets"]["factbase"] = download_hf_dataset(
        api,
        SOURCES.factbase_hf,
        raw_dir / "factbase.parquet",
        preferred_exts=(".parquet", ".csv"),
        token=token,
        force=force,
    )
    manifest["datasets"]["trump_chronos"] = download_hf_dataset(
        api,
        SOURCES.trump_chronos_hf,
        raw_dir / "trump_chronos.csv",
        preferred_exts=(".csv", ".parquet"),
        token=token,
        force=force,
    )
    manifest["datasets"]["trump_tweets"] = download_hf_dataset(
        api,
        SOURCES.twitter_hf,
        raw_dir / "trump_tweets.parquet",
        preferred_exts=(".parquet", ".csv"),
        token=token,
        force=force,
    )
    truth_res = download_hf_dataset(
        api,
        SOURCES.truth_social_hf,
        raw_dir / "truth_social_hf.parquet",
        preferred_exts=(".parquet", ".csv"),
        token=token,
        force=force,
    )
    manifest["datasets"]["truth_social_hf"] = truth_res

    if include_stiles or truth_res.get("status") not in ("downloaded", "cached"):
        manifest["datasets"]["truth_social_stiles"] = download_stiles_truth_csv(
            raw_dir / "truth_social_stiles.csv",
            force=force,
        )

    if not skip_dcpd:
        manifest["datasets"]["govinfo_dcpd"] = download_govinfo_dcpd(
            raw_dir / "govinfo_dcpd.parquet",
            years=dcpd_years,
            max_workers=dcpd_workers,
            force=force,
        )

    manifest_path = raw_dir / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Wrote download manifest to %s", manifest_path)
    return manifest


def main(argv: Optional[List[str]] = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    paths = ProjectPaths()
    parser = argparse.ArgumentParser(description="Download SLF raw datasets.")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=paths.raw_dir,
        help="Destination directory for raw files (recommended: F:\\slf_cache\\raw).",
    )
    parser.add_argument(
        "--dcpd-years",
        type=str,
        default=",".join(str(y) for y in DEFAULT_DCPD_YEARS),
        help="Comma-separated years for GovInfo DCPD transcripts.",
    )
    parser.add_argument("--skip-dcpd", action="store_true", help="Skip GovInfo DCPD download.")
    parser.add_argument(
        "--include-stiles",
        action="store_true",
        help="Also download Stiles GitHub Truth Social archive CSV.",
    )
    parser.add_argument("--dcpd-workers", type=int, default=8, help="Concurrent workers for GovInfo.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args(argv)

    years = tuple(int(y.strip()) for y in args.dcpd_years.split(",") if y.strip())
    manifest = run_download(
        raw_dir=args.raw_dir,
        dcpd_years=years,
        skip_dcpd=args.skip_dcpd,
        include_stiles=args.include_stiles,
        force=args.force,
        dcpd_workers=args.dcpd_workers,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
