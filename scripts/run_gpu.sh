#!/usr/bin/env bash
# GPU runs for ideas 2, 4, 6, 7, 8. An L4 (24 GB) scores tokens in 4-bit; the simulations need an A100 or G4.
# Usage: bash scripts/run_gpu.sh <stage> [stage ...]     stages: vllm others losses9 losses27 reports sims bert
# Reads data/ and outputs/checkpoints; writes only to outputs/eval/level_up and data/markets. Finished speeches are skipped on a rerun.
set -uo pipefail
R=${ROOT:-/content/drive/MyDrive/speaker-language-forecasting}
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
P=$R/data/processed; C=$R/outputs/checkpoints; M=$R/data/markets; E=$R/outputs/eval/level_up; V=${VLLM_PYTHON:-/content/vllm_env/bin/python}
mkdir -p "$E"
quiet() { grep --line-buffered -vE "HTTP Request|FutureWarning|warnings.warn|HF_TOKEN|Loading weights|[1-9] of|[1-9]/[0-9]+ " || true; }  # every tenth speech is enough
say() { echo "=== $(date -u +%H:%M) UTC | $*" | tee -a "$E/progress.log"; }
stage() { local name=$1; shift; say "$name"; "$@" 2>&1 | quiet; local st=${PIPESTATUS[0]}; [ "$st" = 0 ] || say "FAILED: $name"; return "$st"; }
adapter() { for a in best_adapter final_adapter; do [ -d "$1/$a" ] && { echo "$1/$a"; return; }; done; echo "missing adapter in $1" >&2; exit 1; }
A9=$(adapter "$C/v2_sft_qwen35_9b_base") || exit 1
A27=$(adapter "$C/v3_sft_qwen35_27b") || exit 1
TEST=$P/eval_prospective_v2.jsonl; VAL=$P/sft_val_v2.jsonl; TRAIN=$P/sft_train_v2.jsonl
N_TEST=${N_TEST:-150}; N_VAL=${N_VAL:-60}; N_OTHERS=${N_OTHERS:-120}; N_SPEECHES=${N_SPEECHES:-40}; N_SIMS=${N_SIMS:-64}; SIM_MINUTES=${SIM_MINUTES:-90}
M9=(--model-id "${BASE9:-Qwen/Qwen3.5-9B-Base}"); M27=(--model-id "${BASE27:-Qwen/Qwen3.5-27B}"); W=${WORK:-/content}
# 24 GB cards: 4-bit weights for every model, so the comparisons stay like for like. Outputs go to folders of their own.
GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | awk '{print int($1/1000)}'); GB=${GB:-0}
PREC=${PREC:-$([ "$GB" -ge 40 ] && echo bf16 || echo 4bit)}
[ "$PREC" = 4bit ] && { python -c "import bitsandbytes" 2>/dev/null || pip install -q bitsandbytes; }
echo "GPU memory ${GB} GB, precision $PREC"
score() { local out=$1 file=$2 n=$3; shift 3; stage "token losses $out" python -m slf.eval.token_losses score --speeches "$file" --max-docs "$n" --out-dir "$E/$out" --precision "$PREC" "$@"; }

for s in "$@"; do case $s in
vllm)
  [ "$GB" -ge 40 ] || continue  # only the simulations use it
  [ -x "$V" ] || { python -m venv /content/vllm_env 2>/dev/null || { pip install -q uv && uv venv --seed /content/vllm_env; }; }
  stage "vLLM environment" /content/vllm_env/bin/pip install -q vllm==0.35.0 peft==0.22.0 scipy scikit-learn pandas ;;
others)
  [ -s "$E/biden.jsonl" ] || stage "Biden transcripts" python -m slf.data.other_speakers biden --out "$E/biden.jsonl" --speeches 200
  [ -s "$E/same_events.jsonl" ] || stage "other people in Trump's transcripts" python -m slf.data.other_speakers same-events --speeches "$TEST" --out "$E/same_events.jsonl" ;;
losses9)
  head -n "$N_OTHERS" "$E/biden.jsonl" > $W/biden_eval.jsonl; tail -n +$((N_OTHERS + 1)) "$E/biden.jsonl" > "$E/biden_style_train.jsonl"
  score 9b_test "$TEST" "$N_TEST" "${M9[@]}" --adapter "$A9"
  # Only to fit the mixing weights. This period is too short for a wrong-date header, and mixing does not need one.
  score 9b_fit "$VAL" "$N_VAL" "${M9[@]}" --adapter "$A9" --conditions correct
  score base9_test "$TEST" "$N_TEST" "${M9[@]}" --conditions no_posts
  for o in biden same_events; do
    f=$E/$o.jsonl; [ $o = biden ] && f=$W/biden_eval.jsonl
    score "9b_$o" "$f" "$N_OTHERS" "${M9[@]}" --adapter "$A9" --conditions no_posts
    score "base9_$o" "$f" "$N_OTHERS" "${M9[@]}" --conditions no_posts
  done ;;
losses27)
  score 27b_test "$TEST" "$N_TEST" "${M27[@]}" --adapter "$A27"
  score 27b_fit "$VAL" "$N_VAL" "${M27[@]}" --adapter "$A27" --conditions correct ;;
reports)
  python -c "import spacy; spacy.load('en_core_web_sm')" 2>/dev/null || { pip install -q spacy && python -m spacy download -q en_core_web_sm; }
  for m in 9b 27b; do [ -d "$E/${m}_test" ] && stage "header gain by word class, $m" python -m slf.eval.token_losses analyze --dir "$E/${m}_test" --out "$E/word_classes_$m.json"; done
  stage "mixing" python -m slf.eval.token_mix --models 27b="$E/27b_test,$E/27b_fit" 9b="$E/9b_test,$E/9b_fit" --val "$VAL" --memory "$TRAIN" "$VAL" "$TEST" --out "$E/mixing.json"
  stage "quote check" python -m slf.eval.quote_check --trump "$E/base9_test" "$E/9b_test" --others biden="$E/base9_biden,$E/9b_biden" same_events="$E/base9_same_events,$E/9b_same_events" \
    --style-trump "$VAL" --style-others "$E/biden_style_train.jsonl" --out "$E/quote_check.json" ;;
sims)
  [ "$GB" -ge 40 ] || [ "${BACKEND:-vllm}" = torch ] || { say "sims need a GPU with at least 40 GB, this one has $GB; skipped"; continue; }
  S=(--speeches "$E/sim_ids.jsonl" --history "$VAL" "$TRAIN" "${M9[@]}" --adapter "$A9" --merged-dir $W/merged_9b --out-dir "$E/sims_9b" --min-words 300 --n-sims "$N_SIMS")
  [ -s "$E/sim_ids.txt" ] || stage "speeches with markets" python -m slf.markets.from_sims pick --matched "$M/matched_markets_both.parquet" --processed "$P" --out "$E/sim_ids.txt" --max-speeches "$N_SPEECHES" || continue
  stage "merge the adapter" python -m slf.sim.simulate "${S[@]}" --merge-only || continue
  stage "count tokens" python -m slf.sim.simulate "${S[@]}" --doc-ids "$E/sim_ids.txt" --dry-run || continue
  stage "simulate" "$V" -m slf.sim.simulate "${S[@]}" --doc-ids "$E/sim_ids.txt" --backend "${BACKEND:-vllm}" --max-minutes "$SIM_MINUTES"
  ls "$E"/sims_9b/*.jsonl.gz > /dev/null 2>&1 || { say "no simulations, skipping their reports"; continue; }
  stage "simulations to contracts" python -m slf.markets.from_sims convert --matched "$M/matched_markets_both.parquet" --processed "$P" --sims "$E/sims_9b" --out "$M/sims.parquet"
  [ -f "$M/same_forecast_pairs_both.parquet" ] && stage "do simulations prefer listed words" python -m slf.markets.from_sims explain --pairs "$M/same_forecast_pairs_both.parquet" --sims "$E/sims_9b" --out "$E/sims_9b_listed_words.json"
  stage "simulations against mention rates" python -m slf.sim.score --speeches "$TEST" --history "$VAL" "$TRAIN" --terms results/corpus_audits/keyword_bank.json --sims "$E/sims_9b" --min-words 300 --out "$E/sims_9b_report.json"
  stage "market benchmark with simulations" bash scripts/run_markets.sh bench ;;
bert)
  [ -f "$M/sims.parquet" ] || stage "market benchmark with public titles" bash scripts/run_markets.sh bench
  stage "listing test with the similar-word control" bash scripts/run_markets.sh listing ;;
*) echo "unknown stage $s"; exit 1 ;;
esac; done
say "done: $*"
