#!/usr/bin/env bash
# GPT-6.2 Sol on the fixed next-word questions, then the reports. No GPU needed.
# Usage: run_frontier_extra.sh <project root on Drive>. OPENAI_API_KEY comes from the environment.
# The cap leaves room below $2 for a timed-out call that is billed but never returns. Reruns share the same cap.
set -uo pipefail
Q=$1/outputs/eval/frontier_v2; cd "$(dirname "$0")/.."; export PYTHONPATH=src PYTHONUNBUFFERED=1
B=(python -m slf.eval.frontier_benchmark); CAP=${SOL_USD_CAP:-1.90}
SOL=(api --dir "$Q" --name gpt-6.2-sol --model-id gpt-6.2-sol --reasoning-effort low --max-output-tokens 1000 --price-in 2 --price-out 10 --max-usd "$CAP")
[ -s "$Q/questions.jsonl" ] || { echo "no questions in $Q"; exit 1; }
echo "=== trial: 5 questions"; "${B[@]}" "${SOL[@]}" --limit 5 || exit 1
echo "=== all questions, stops at \$$CAP"; "${B[@]}" "${SOL[@]}"
echo "=== all speeches"; "${B[@]}" report --dir "$Q" --ref 9b_sft
echo "=== speeches from 1 June 2026, after Sol's knowledge cutoff"; "${B[@]}" report --dir "$Q" --ref 9b_sft --after 2026-06-01
echo "=== SOL DONE"
