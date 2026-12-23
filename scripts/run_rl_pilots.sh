#!/usr/bin/env bash
# RL pilots on one L4, in order. Usage: run_rl_pilots.sh <project root on Drive>. Finished stages are skipped and
# interrupted ones resume. Start it from a notebook CELL (`!bash ...`): Colab disconnects runtimes with no running cell.
set -u
R=$1; A=$R/outputs/checkpoints/v2_sft_qwen35_9b_base/best_adapter
K=$R/data/keyword_rl; F=$R/data/rl_v2_fixed; M=Qwen/Qwen3.5-9B-Base
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1
mkdir -p "$K" "$F/runs"
log() { tee -a "$1" | grep --line-buffered -vE "HTTP Request|kernels|warn|Warning|HF_TOKEN"; }  # full log on Drive, short one in the cell

for method in bce grpo; do
  grep -q '"last+rates"' "$K/${method}_summary.json" 2>/dev/null && continue
  python -m slf.rl.keyword_pilot --method $method --steps 120 --eval-every 60 \
    --n-dev 160 --n-val-late 250 --n-test 300 \
    --adapter-path "$A" --processed-dir "$R/data/processed" --out-dir "$K" 2>&1 | log "$K/$method.log"
done

WS=$F/diagnostics/9b_base_train_ws
[ -f "$WS/singleton_gains.jsonl" ] || python -m slf.rl.reward --rl-dir "$F" --model-id $M --adapter-path "$A" \
  --model-tag 9b_base_v2 --precision 4bit --batch-size 4 --splits rl_train --max-states-per-split 96 \
  --out-dir "$WS" 2>&1 | log "$F/singletons.log"
N=V2_hybrid_2r6rl
[ -f "$F/runs/$N/grpo_summary.json" ] || python -m slf.rl.train_grpo_v2 --rl-dir "$F" --run-name $N \
  --model-id $M --adapter-path "$A" --model-tag 9b_base_v2 --out-dir "$F/runs/$N" --precision 4bit \
  --forecaster-batch-size 4 --k 8 --anchor-recent-k 2 --group-size 6 --tau 0.70 --adv-noise-floor 0.0005 \
  --beta-ent 0.005 --lr-head 3e-3 --batch-states 4 --epochs 2 --max-train-states 288 --max-val-states-per-split 40 \
  --eval-every-states 144 --warm-start-gains "$WS/singleton_gains.jsonl" --warm-start-epochs 5 --freeze-backbone \
  --seed 43 2>&1 | log "$F/runs/$N.log"
echo "QUEUE DONE $(date)" | tee -a "$K/queue.log"
