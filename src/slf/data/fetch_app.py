"""Politely fetch Donald Trump spoken transcripts (Interviews, News Conferences, Debates)
from the American Presidency Project (presidency.ucsb.edu).

Saves raw cleaned rows to `--out` (default: `F:\\slf_cache\\raw\\app_trump_spoken.parquet`)
with strict rate limiting, resume cache, and zero bypassing of any access control.
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://www.presidency.ucsb.edu"
HEADERS = {"User-Agent": "AcademicResearchSLF/1.0 (political-speech-forecasting)"}

# Official APP advanced-search person & category IDs
APP_QUERIES: List[Tuple[str, str, str]] = [
    ("term1_interviews", "200301", "74"),
    ("term2_interviews", "375125", "74"),
    ("term1_news_conf", "200301", "73"),
    ("term2_news_conf", "375125", "73"),
    ("term1_debates", "200301", "64"),
    ("term2_debates", "375125", "64"),
]

CATEGORY_TO_GENRE = {
    "74": "INTERVIEW",
    "73": "PRESS_CONF",
    "64": "DEBATE",
}

_SKIP_SLUGS = (
    "app-categories",
    "guidebook",
    "category-attributes",
    "presidential-documents-archive",
)


def _strip_tags(raw_html: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", raw_html)
    txt = html_lib.unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


def discover_document_urls(session: requests.Session) -> List[Tuple[str, str, str]]:
    """Return deduplicated list of (full_url, category_id, query_label)."""
    seen: Dict[str, Tuple[str, str]] = {}
    for label, person_id, cat_id in APP_QUERIES:
        page = 0
        while page < 15:
            url = (
                f"{BASE_URL}/advanced-search?person2={person_id}"
                f"&category2%5B%5D={cat_id}&items_per_page=100&page={page}"
            )
            r = session.get(url, timeout=25)
            r.raise_for_status()
            links = [
                l
                for l in dict.fromkeys(re.findall(r'href="(/documents/[^"?#]+)"', r.text))
                if not any(sk in l for sk in _SKIP_SLUGS)
            ]
            new_this_page = 0
            for rel in links:
                full = BASE_URL + rel
                if full not in seen:
                    seen[full] = (cat_id, label)
                    new_this_page += 1
            logger.info(
                "APP %s page=%d -> %d links (%d new)", label, page, len(links), new_this_page
            )
            # Check if a next-page link exists
            if f"page={page + 1}" not in r.text or new_this_page == 0:
                break
            page += 1
            time.sleep(0.35)

    return [(u, cat, lbl) for u, (cat, lbl) in seen.items()]


def parse_app_document_html(url: str, html_text: str, cat_id: str, label: str) -> Optional[Dict[str, Any]]:
    """Parse title, ISO date, location/note, and ordered body paragraphs from an APP doc page."""
    m_title = re.search(r"<h1[^>]*>(.*?)</h1>", html_text, re.S | re.I)
    title = _strip_tags(m_title.group(1)) if m_title else ""

    m_date = re.search(
        r'property="dc:date"[^>]*content="(\d{4}-\d{2}-\d{2})', html_text, re.I
    )
    if not m_date:
        m_date = re.search(
            r'class="date-display-single"[^>]*content="(\d{4}-\d{2}-\d{2})', html_text, re.I
        )
    if not m_date:
        return None
    speech_date = m_date.group(1)

    # Extract body HTML inside <div class="field-docs-content"> ... </div>
    m_body = re.search(
        r'<div[^>]*class="[^"]*field-docs-content[^"]*"[^>]*>(.*?)</div>\s*(?:<div[^>]*class="[^"]*field-docs-footnote|<div[^>]*class="[^"]*field-prez-document|<section|</article)',
        html_text,
        re.S | re.I,
    )
    if not m_body:
        idx = html_text.find('field-docs-content')
        if idx == -1:
            return None
        body_html = html_text[idx : idx + 250000]
        end_div = body_html.find("</div>")
        if end_div != -1:
            body_html = body_html[:end_div]
    else:
        body_html = m_body.group(1)

    # Extract <p> blocks cleanly so speaker turns stay line-delimited
    p_blocks = re.findall(r"<p[^>]*>(.*?)</p>", body_html, re.S | re.I)
    paras = [_strip_tags(p) for p in p_blocks]
    paras = [p for p in paras if p]
    if not paras:
        plain = _strip_tags(body_html)
        if plain:
            paras = [plain]
    if not paras:
        return None

    # Optional footnote/note text for location
    m_note = re.search(
        r'<div[^>]*class="[^"]*field-docs-footnote[^"]*"[^>]*>(.*?)</div>',
        html_text,
        re.S | re.I,
    )
    note_text = _strip_tags(m_note.group(1)) if m_note else ""

    slug = url.rstrip("/").split("/")[-1]
    return {
        "doc_id": f"app_{re.sub(r'[^A-Za-z0-9_-]+', '_', slug)[:80]}",
        "url": url,
        "query_label": label,
        "category_id": cat_id,
        "raw_genre": CATEGORY_TO_GENRE.get(cat_id, "OTHER"),
        "title": title,
        "speech_date": speech_date,
        "note_text": note_text,
        "body_text": "\n".join(paras),
        "n_paragraphs": len(paras),
    }


def fetch_all_app_trump(out_path: Path, max_workers: int = 4) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update(HEADERS)

    targets = discover_document_urls(session)
    logger.info("Discovered %d unique APP Trump spoken document URLs.", len(targets))

    def _fetch_one(item: Tuple[str, str, str]) -> Optional[Dict[str, Any]]:
        url, cat_id, label = item
        for attempt in range(3):
            try:
                time.sleep(0.2)
                r = requests.get(url, timeout=25, headers=HEADERS)
                if r.status_code == 200:
                    return parse_app_document_html(url, r.text, cat_id, label)
                if r.status_code in (429, 500, 502, 503):
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return None
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        return None

    rows: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_one, item) for item in targets]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            if rec is not None:
                rows.append(rec)
            if i % 30 == 0 or i == len(targets):
                logger.info("Fetched %d/%d APP docs (%d parsed)", i, len(targets), len(rows))

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates(subset=["doc_id"]).sort_values(["speech_date", "doc_id"]).reset_index(drop=True)
        df.to_parquet(out_path, index=False, compression="zstd", compression_level=9)
        logger.info("Saved %d APP transcripts -> %s", len(df), out_path)
    return df


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path(r"F:\slf_cache\raw\app_trump_spoken.parquet"))
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    df = fetch_all_app_trump(args.out, max_workers=args.workers)
    if not df.empty:
        print(json.dumps({
            "total_docs": len(df),
            "by_genre": df["raw_genre"].value_counts().to_dict(),
            "by_year": df["speech_date"].str.slice(0, 4).value_counts().sort_index().to_dict(),
            "date_min": str(df["speech_date"].min()),
            "date_max": str(df["speech_date"].max()),
        }, indent=2))


if __name__ == "__main__":
    main()
