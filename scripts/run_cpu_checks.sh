#!/usr/bin/env bash
# Checks that need no GPU. Usage: [ROOT=project folder on Drive] bash scripts/run_cpu_checks.sh controls late quotes
# Reads the matched contracts and the saved token losses; writes only to data/markets and outputs/eval/level_up.
set -uo pipefail
R=${ROOT:-/content/drive/MyDrive/speaker-language-forecasting}
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
P=$R/data/processed; M=$R/data/markets; E=$R/outputs/eval/level_up
TEST=$P/eval_prospective_v2.jsonl; VAL=$P/sft_val_v2.jsonl; TRAIN=$P/sft_train_v2.jsonl
for s in "$@"; do echo "=== $(date -u +%H:%M) UTC | $s"; case $s in
controls)  # why are listed words said more often?
  python -m slf.markets.controls --pairs "$M/same_forecast_pairs_both.parquet" --matched "$M/matched_markets_both.parquet" --processed "$P" --out "$M/controls.json" ;;
late)  # the phrase memory when transcripts arrive days or months after the speech
  python -m slf.eval.token_mix --models 27b="$E/27b_test,$E/27b_fit" 9b="$E/9b_test,$E/9b_fit" --val "$VAL" --memory "$TRAIN" "$VAL" "$TEST" --late 7 30 60 --out "$E/mixing_late.json" ;;
quotes)  # the quote check against a baseline that was trained on the people at his events
  [ -s "$E/others_train.jsonl" ] || python -m slf.data.other_speakers same-events --speeches "$TRAIN" --out "$E/others_train.jsonl"
  python -m slf.eval.quote_check --trump "$E/base9_test" "$E/9b_test" --others biden="$E/base9_biden,$E/9b_biden" same_events="$E/base9_same_events,$E/9b_same_events" \
    --style-trump "$VAL" --style-others "$E/others_train.jsonl" --out "$E/quote_check_hard.json" ;;
*) echo "unknown stage $s"; exit 1 ;;
esac || echo "FAILED: $s"; done; echo "=== $(date -u +%H:%M) UTC | done"
