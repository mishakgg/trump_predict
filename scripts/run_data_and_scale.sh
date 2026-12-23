#!/usr/bin/env bash
# Data fix -> 4B pilot -> 27B. Usage: run_data_and_scale.sh <project root on Drive>
# Every stage writes its result to Drive and is skipped when that result exists, so after a disconnect
# rerun the same notebook cell. Run it from a CELL: Colab disconnects runtimes with no running cell.
#   MAX_27B_CU   stop before 27B training if the benchmark projects more Colab units (default 220)
#   CU_PER_HOUR  rate of the attached GPU (default 9.5, Colab G4)
set -euo pipefail
R=$1; P=$R/data/processed; D=$R/data/pilot_v3; C=$R/outputs/checkpoints; E=$R/outputs/eval/v3
MAX_27B_CU=${MAX_27B_CU:-220}; CU_PER_HOUR=${CU_PER_HOUR:-9.5}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
mkdir -p "$D" "$E"
quiet() { grep --line-buffered -vE "HTTP Request|kernels-community|Using function/layer|FutureWarning|warnings.warn|HF_TOKEN" || true; }
say() { echo "=== $(date -u +%H:%M) UTC | $*" | tee -a "$E/progress.log"; }
adapter() { for a in best_adapter final_adapter; do [ -d "$1/$a" ] && { echo "$1/$a"; return; }; done; echo "missing adapter in $1" >&2; exit 1; }
SEQ=(--max-seq-len 8192 --overlap-tokens 2048 --max-header-tokens 1536 --post-dropout 0.25 --recency-weighting
     --val-path "$P/sft_val_v2.jsonl" --use-liger auto --save-steps 50 --eval-steps 150 --max-val-chunks 120
     --resume-from-checkpoint auto --cu-per-hour "$CU_PER_HOUR")
EVAL=(--root "$R" --max-seq-len 8192 --stride 2048 --val-max-docs 0 --include-prospective --prospective-max-docs 120
      --skip-year-audit --with-header-only --max-header-tokens 1536)

# 1. Training set v3 and the 20% pilot subsets
if [ ! -f "$D/v3_full_train.jsonl" ]; then
  say "building v3 training set"
  python -m slf.data.build_v3_corpus --processed-dir "$P" --pilot-dir "$D" 2>&1 | quiet
fi

# 2. 4B pilots: same speeches, three training sets
for arm in v2 v3_clean v3_full; do
  out=$C/v3pilot_4b_$arm
  [ -f "$out/training_summary.json" ] && continue
  say "4B pilot $arm"
  python -m slf.training.sft_lora --model 4b-base --precision bf16 --train-path "$D/${arm}_train.jsonl" \
    --output-dir "$out" "${SEQ[@]}" 2>&1 | quiet
done
if ! python -c "import json,sys; sys.exit(0 if len(json.load(open('$E/pilot_4b_eval.json'))['arms'])==3 else 1)" 2>/dev/null; then
  say "scoring the 4B pilots"
  python -m slf.eval.eval_v2_protocol "${EVAL[@]}" --out "$E/pilot_4b_eval.json" --arms \
    "v2=Qwen/Qwen3.5-4B-Base@$(adapter $C/v3pilot_4b_v2)" \
    "v3_clean=Qwen/Qwen3.5-4B-Base@$(adapter $C/v3pilot_4b_v3_clean)" \
    "v3_full=Qwen/Qwen3.5-4B-Base@$(adapter $C/v3pilot_4b_v3_full)" 2>&1 | quiet
fi
python -m slf.eval.compare_arms --report "$E/pilot_4b_eval.json" --ref v2 --out "$E/pilot_4b_compare.json" \
  --choose-out "$E/train_set_choice.json"
CHOICE=$(python -c "import json; print(json.load(open('$E/train_set_choice.json'))['choice'])")
case $CHOICE in v2) TRAIN=$P/sft_train_v2.jsonl;; v3_clean) TRAIN=$P/sft_train_v3_clean.jsonl;; v3_full) TRAIN=$P/sft_train_v3.jsonl;; esac
say "training set for 27B: $CHOICE"

# 3. 27B: measure speed first, train only within the budget, then score against the 9B
B=$C/sft_qwen35_27b_bench; O=$C/v3_sft_qwen35_27b
if [ ! -f "$B/benchmark_report.json" ]; then
  say "27B speed benchmark"
  python -m slf.training.sft_lora --model 27b --precision bf16 --train-path "$TRAIN" --output-dir "$B" \
    --batch-size 1 --grad-accum 14 "${SEQ[@]}" --benchmark-steps 12 2>&1 | quiet
fi
PROJ=$(python -c "import json; print(json.load(open('$B/benchmark_report.json'))['projected_colab_cus_1_epoch'])")
say "27B projected cost for one epoch: $PROJ Colab units (cap $MAX_27B_CU)"
if python -c "import sys; sys.exit(0 if $PROJ <= $MAX_27B_CU else 1)"; then
  if [ ! -f "$O/training_summary.json" ]; then
    say "27B training"
    python -m slf.training.sft_lora --model 27b --precision bf16 --train-path "$TRAIN" --output-dir "$O" \
      --batch-size 1 --grad-accum 14 "${SEQ[@]}" 2>&1 | quiet
  fi
  say "scoring 27B against 9B"
  python -m slf.eval.eval_v2_protocol "${EVAL[@]}" --out "$E/scale_eval.json" --arms \
    "9b_sft_v2=Qwen/Qwen3.5-9B-Base@$(adapter $C/v2_sft_qwen35_9b_base)" \
    "27b_sft=Qwen/Qwen3.5-27B@$(adapter $O)" \
    "27b_no_sft=Qwen/Qwen3.5-27B" 2>&1 | quiet
  python -m slf.eval.compare_arms --report "$E/scale_eval.json" --ref 9b_sft_v2 --out "$E/scale_compare.json"
else
  say "STOPPED before 27B training: over the cap. Rerun with MAX_27B_CU=<units> to go ahead."
fi
say "QUEUE DONE"
