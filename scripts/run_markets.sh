#!/usr/bin/env bash
# Usage: [ROOT=project folder on Drive] bash scripts/run_markets.sh status|table|fresh|listing|why|bench|all [options for the listing test]
# Reads data/processed and data/raw; writes only to data/markets.
set -uo pipefail
STEP=${1:-all}; shift || true
ROOT=${ROOT:-/content/drive/MyDrive/speaker-language-forecasting}
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1
OUT=$ROOT/data/markets; IN=$ROOT/data/processed
mkdir -p "$OUT/fresh"
find_file() { find "$ROOT/data" -name "$1" -not -path "*/markets/*" | head -1; }
NEWS=$(find_file daily_news_headlines.parquet); POSTS=$(find_file social_enriched.parquet)
echo "news: $NEWS | posts: $POSTS"
if [[ $STEP == status ]]; then
  ls -la "$OUT"; pgrep -af slf.markets | cut -c1-90
  python -c "import json; print(len(json.load(open('$OUT/prices_done.json'))), 'markets with prices')"
fi
if [[ $STEP == table ]]; then
  python - "$OUT/market_benchmark.json" <<'PY'
import json, sys
for h, r in json.load(open(sys.argv[1])).items():
    for w in ("all", "kalshi", "polymarket"):
        x = r if w == "all" else r.get(w, {})
        if "price" in x:
            print(f"{h} {w}: {x['markets']} markets, {x['events']} events")
            print("  brier", " ".join(f"{a[:7]} {v['brier']:.4f}" for a, v in x.items() if isinstance(v, dict) and "brier" in v and not a.startswith("blend")))
            for a, v in x.items():
                if isinstance(v, dict) and "gain_vs_price_fixed" in v and a.startswith("blend"):
                    print("  {} {:+.4f} [{:+.4f}, {:+.4f}] | vs price {:+.4f} [{:+.4f}, {:+.4f}]".format(a, *v["gain_vs_price_fixed"], *v.get("gain_vs_price", [float("nan")] * 3)))
PY
fi
if [[ $STEP == fresh || $STEP == all ]]; then
  python -m slf.data.build_fresh --out "$OUT/fresh" 2>&1 | tee "$OUT/fresh.log"
fi
if [[ $STEP == listing || $STEP == all ]]; then
  python -m slf.markets.run_listing --processed "$IN" --news "$NEWS" --posts "$POSTS" --markets "$OUT/markets.parquet" --out "$OUT" "$@" 2>&1 | tee "$OUT/listing.log"
fi
if [[ $STEP == why || $STEP == all ]]; then
  python -m slf.markets.mechanism --pairs "$OUT/same_forecast_pairs_both.parquet" --matched "$OUT/matched_markets_both.parquet" --processed "$IN" --out "$OUT/mechanism_followup.json" 2>&1 | tee "$OUT/why.log"
fi
if [[ $STEP == bench || $STEP == all ]]; then
  python -m slf.markets.benchmark --matched "$OUT/matched_markets_both.parquet" --prices "$OUT/prices.parquet" --markets "$OUT/markets.parquet" --processed "$IN" --news "$NEWS" --posts "$POSTS" --out "$OUT" $([[ -f $OUT/sims.parquet ]] && echo --extra "$OUT/sims.parquet") 2>&1 | tee "$OUT/bench.log"
fi
