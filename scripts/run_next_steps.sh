#!/usr/bin/env bash
# 1 frontier benchmark -> 2 gated context encoder -> 3 term forecasting with the 27B.
# On an 80 GB A100 or a G4 it runs everything. On a smaller GPU (L4) it skips the 27B stages; rerun on an
# A100 later to add them.
# Usage: run_next_steps.sh <project root on Drive>. Finished work is skipped and interrupted work resumes.
# OPENAI_API_KEY comes from the environment (Colab Secrets). It is never printed or written to disk.
set -uo pipefail
R=$1; P=$R/data/processed; C=$R/outputs/checkpoints; E=$R/outputs/eval; Q=$E/frontier_v2; K=$R/data/keyword_rl_27b
GPT54_CAP=${GPT54_CAP:-250000}; MINI_CAP=${MINI_CAP:-2500000}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
mkdir -p "$Q" "$K"
quiet() { grep --line-buffered -vE "HTTP Request|kernels-community|Using function/layer|FutureWarning|warnings.warn|HF_TOKEN" || true; }
say() { echo "=== $(date -u +%H:%M) UTC | $*" | tee -a "$Q/progress.log"; }
adapter() { for a in best_adapter final_adapter; do [ -d "$1/$a" ] && { echo "$1/$a"; return; }; done; echo "missing adapter in $1" >&2; exit 1; }
A27=$(adapter "$C/v3_sft_qwen35_27b") || exit 1
A9=$(adapter "$C/v2_sft_qwen35_9b_base") || exit 1
B=(python -m slf.eval.frontier_benchmark)
stage() { local name=$1; shift; say "$name"; "$@" 2>&1 | quiet; [ "${PIPESTATUS[0]}" = 0 ] || say "FAILED: $name (continuing)"; }

VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
big() { [ "${VRAM:-0}" -gt 70000 ]; }
big && REF=27b_sft || { REF=9b_sft; say "GPU has ${VRAM} MB: the 27B stages are skipped, rerun on an A100 or G4 for them"; }

# --- 1. Frontier benchmark ---------------------------------------------------------------------
stage "1 build questions" "${B[@]}" build --dir "$Q" --speeches "$P/eval_prospective_v2.jsonl" --n 1000
stage "1 n-gram baseline" "${B[@]}" ngram --dir "$Q" --train "$P/sft_train_v2.jsonl"
if [ -n "${OPENAI_API_KEY:-}" ]; then
  # The first questions come from different speeches, so GPT-5.4 gets as many of them as its cap allows
  stage "1 gpt-5.4 (cap $GPT54_CAP tokens)" "${B[@]}" api --dir "$Q" --name gpt-5.4 --model-id gpt-5.4 --max-tokens-total "$GPT54_CAP"
  stage "1 gpt-5.4-mini (cap $MINI_CAP tokens)" "${B[@]}" api --dir "$Q" --name gpt-5.4-mini --model-id gpt-5.4-mini --max-tokens-total "$MINI_CAP"
else
  say "1 no OPENAI_API_KEY in Colab Secrets: GPT models skipped. Add it and rerun this cell."
fi
big && stage "1 27B" "${B[@]}" local --dir "$Q" --name 27b_sft --model-id Qwen/Qwen3.5-27B --adapter "$A27"
stage "1 9B" "${B[@]}" local --dir "$Q" --name 9b_sft --model-id Qwen/Qwen3.5-9B-Base --adapter "$A9"
big && stage "1 27B without fine-tuning" "${B[@]}" local --dir "$Q" --name 27b_no_sft --model-id Qwen/Qwen3.5-27B
big && stage "1 27B, long context" "${B[@]}" local --dir "$Q" --name 27b_sft_full --model-id Qwen/Qwen3.5-27B --adapter "$A27" --context full
stage "1 report" "${B[@]}" report --dir "$Q" --ref "$REF"
! big || [ -f "$E/head_to_head_27b_vs_frontier.json" ] || stage "1 27B on the old question set" \
  python -m slf.eval.eval_slice_head_to_head --model 27b --adapter-dir "$A27" --root "$R" --skip-base

# --- 2. Gated context encoder (stops by itself before RL if the encoder does not help) -----------
# Once the gate has failed there is nothing left to run: credits for a context without effect are noise.
if grep -q '"gate_passed": false' "$R/outputs/bridge_pilot/eval.json" 2>/dev/null; then
  say "2 gated context encoder: already evaluated, gate failed, skipped"
else
  stage "2 gated context encoder" python -m slf.bridge.run_pilot --root "$R"
fi

# --- 3. Term forecasting: supervised, 6,000 examples instead of 480, larger held-out sets --------
! big || grep -q '"last+rates"' "$K/bce_summary.json" 2>/dev/null || stage "3 term forecasting with the 27B" \
  python -m slf.rl.keyword_pilot --method bce --model-id Qwen/Qwen3.5-27B --adapter-path "$A27" --precision bf16 \
  --train-since 2018-01-01 --steps 375 --rows-per-step 16 --lr 3e-5 --eval-every 125 \
  --n-dev 400 --n-val-late 800 --n-test 1500 --processed-dir "$P" --out-dir "$K"
big && say "QUEUE DONE" || say "L4 PART DONE: disconnect the runtime, then rerun on an A100 or G4 for the 27B"
