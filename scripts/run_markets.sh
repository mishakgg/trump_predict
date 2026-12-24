#!/usr/bin/env bash
# Usage: bash scripts/run_markets.sh fresh|listing|bench|all [project folder on Drive]
# Reads data/processed and data/raw; writes only to data/markets.
set -uo pipefail
STEP=${1:-all}
ROOT=${2:-/content/drive/MyDrive/speaker-language-forecasting}
cd "$(dirname "$0")/.."
export PYTHONPATH=src
OUT=$ROOT/data/markets; IN=$ROOT/data/processed
mkdir -p "$OUT/fresh"
find_file() { find "$ROOT/data" -name "$1" -not -path "*/markets/*" | head -1; }
NEWS=$(find_file daily_news_headlines.parquet); POSTS=$(find_file social_enriched.parquet); DCPD=$(find_file govinfo_dcpd.parquet)
echo "news: $NEWS | posts: $POSTS | transcripts: $DCPD"
if [[ $STEP == fresh || $STEP == all ]]; then
  python -m slf.data.build_fresh --raw "$(dirname "$DCPD")" --out "$OUT/fresh" 2>&1 | tee "$OUT/fresh.log"
fi
if [[ $STEP == listing || $STEP == all ]]; then
  python -m slf.markets.run_listing --processed "$IN" --news "$NEWS" --posts "$POSTS" --markets "$OUT/markets.parquet" --out "$OUT" --platform both 2>&1 | tee "$OUT/listing.log"
fi
if [[ $STEP == bench || $STEP == all ]]; then
  python -m slf.markets.benchmark --matched "$OUT/matched_markets_both.parquet" --prices "$OUT/prices.parquet" --processed "$IN" --news "$NEWS" --posts "$POSTS" --out "$OUT" 2>&1 | tee "$OUT/bench.log"
fi
