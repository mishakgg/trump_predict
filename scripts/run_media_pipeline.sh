#!/usr/bin/env bash
# Recordings -> v4 training set -> 4B pilots. Usage: run_media_pipeline.sh <project root on Drive> [asr|pilot|all]
# Stage "asr" transcribes, calibrates and builds v4 (needs faster-whisper and pyannote.audio); stage "pilot" trains
# and scores the 4B pilots (needs the training stack). Run them in separate sessions if the two stacks conflict.
# Expects $ROOT/data/media/{candidates.jsonl,downloads.jsonl,audio/} from discover + download, and HF_TOKEN set
# for an account that accepted the pyannote model terms. Every stage is skipped when its result exists, so
# after a disconnect rerun the same cell.
#   MAX_ASR_CU   stop before transcribing everything if the timing run projects more Colab units (default 60)
#   CU_PER_HOUR  rate of the attached GPU (default 2.73, Colab L4)
#   ASR_MODEL    faster-whisper model (default large-v3)
#   TAU          override the calibrated voice threshold (only if calibration had too few pairs)
#   SKIP_ASR=1   transcripts were made elsewhere (notebook 08 on Kaggle): skip step 1, no GPU or HF_TOKEN needed
set -euo pipefail
R=$1; STAGE=${2:-all}; P=$R/data/processed; M=$R/data/media; D=$R/data/pilot_v4; C=$R/outputs/checkpoints; E=$R/outputs/eval/v4
MAX_ASR_CU=${MAX_ASR_CU:-60}; CU_PER_HOUR=${CU_PER_HOUR:-2.73}; ASR_MODEL=${ASR_MODEL:-large-v3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
mkdir -p "$D" "$E"
quiet() { grep --line-buffered -vE "HTTP Request|kernels-community|Using function/layer|FutureWarning|warnings.warn|HF_TOKEN" || true; }
say() { echo "=== $(date -u +%H:%M) UTC | $*" | tee -a "$E/progress.log"; }
adapter() { for a in best_adapter final_adapter; do [ -d "$1/$a" ] && { echo "$1/$a"; return; }; done; echo "missing adapter in $1" >&2; exit 1; }
if [ "$STAGE" != pilot ]; then
if [ "${SKIP_ASR:-0}" = 1 ]; then
  say "SKIP_ASR=1: using the transcripts already in $M/asr ($(find "$M/asr" -name '*.json.gz' | wc -l) files)"
else
[ -n "${HF_TOKEN:-}" ] || { echo "HF_TOKEN is not set" >&2; exit 1; }

# 1. Timing run on 3 recordings, then the rest only within the budget
if [ ! -f "$M/asr_timing.json" ]; then
  say "ASR timing run ($ASR_MODEL)"
  python -m slf.media.asr --media-dir "$M" --model "$ASR_MODEL" --limit 3 | tee "$M/asr_timing.json"
fi
PROJ=$(python - "$M" "$CU_PER_HOUR" <<'PY'
import json, sys, pathlib
m, rate = pathlib.Path(sys.argv[1]), float(sys.argv[2])
t = json.loads((m / "asr_timing.json").read_text())
ok = [r for r in map(json.loads, open(m / "downloads.jsonl")) if r.get("status") == "ok"]
cands = {json.loads(x)["media_id"]: json.loads(x) for x in open(m / "candidates.jsonl")}
hours = sum(float(cands.get(r["media_id"], {}).get("duration_s") or 0) for r in ok) / 3600
rtf = max(float(t.get("realtime_factor") or 1), 1.0)
print(round(hours / rtf * rate, 1))
PY
)
say "ASR projected cost for all downloaded audio: $PROJ Colab units (cap $MAX_ASR_CU)"
if python -c "import sys; sys.exit(0 if $PROJ <= $MAX_ASR_CU else 1)"; then
  python -m slf.media.asr --media-dir "$M" --model "$ASR_MODEL" 2>&1 | quiet
else
  say "over the ASR cap: transcribing nothing more. Raise MAX_ASR_CU or run on Kaggle (docs/media_corpus.md)"
fi
fi

# 2. Calibrate against GPO transcripts, identify his voice, build documents
if [ ! -f "$M/media_docs.jsonl" ]; then
  say "assembling documents"
  python -m slf.media.assemble --media-dir "$M" --processed-dir "$P" ${TAU:+--tau "$TAU"} 2>&1 | quiet
fi
python - "$M" <<'PY'
import json, sys, pathlib
r = json.loads((pathlib.Path(sys.argv[1]) / "calibration_report.json").read_text())
print("calibration pairs:", r["pairs"], "| tau:", r["tau"], "|", r["reference_from"])
held = r.get("held_out") or []
if held:
    tp = sum(h["tp"] for h in held); fp = sum(h["fp"] for h in held); ref = sum(h["ref_trump_words"] for h in held)
    print(f"held-out word precision {tp / max(1, tp + fp):.4f}, recall {tp / max(1, ref):.4f} on {len(held)} recordings")
    if tp / max(1, tp + fp) < 0.99:
        sys.exit("Held-out precision is below 0.99: other people's words would enter training. Stopping.")
PY

# 3. v4 training set and pilot subsets
if [ ! -f "$D/v4_train.jsonl" ]; then
  say "building v4"
  DEB=$R/data/raw/app_trump_debates.parquet
  [ -f "$DEB" ] || python -m slf.data.fetch_app --debates --out "$DEB" 2>&1 | quiet || say "APP debates fetch failed: continuing without them"
  python -m slf.media.build_v4 --processed-dir "$P" --media-dir "$M" --pilot-dir "$D" \
    $([ -f "$DEB" ] && echo --app-parquet "$DEB") 2>&1 | quiet
fi

fi
[ "$STAGE" = asr ] && { say "asr stage done"; exit 0; }

# 4. 4B pilots on the same speeches: v3_clean (reused if the v3 pilot already trained it), v4, v4_pre2015
SEQ=(--max-seq-len 8192 --overlap-tokens 2048 --max-header-tokens 1536 --post-dropout 0.25 --recency-weighting
     --val-path "$P/sft_val_v2.jsonl" --use-liger auto --save-steps 50 --eval-steps 150 --max-val-chunks 120
     --resume-from-checkpoint auto --cu-per-hour "$CU_PER_HOUR")
OLD=$R/data/pilot_v3/v3_clean_train.jsonl
if [ -f "$OLD" ] && cmp -s <(python -c "import json,sys;[print(json.loads(l)['doc_id']) for l in open(sys.argv[1])]" "$OLD" | sort) \
                        <(python -c "import json,sys;[print(json.loads(l)['doc_id']) for l in open(sys.argv[1])]" "$D/v3_clean_train.jsonl" | sort) \
   && [ -f "$C/v3pilot_4b_v3_clean/training_summary.json" ]; then
  BASE_CKPT=$C/v3pilot_4b_v3_clean; say "reusing the v3 pilot's v3_clean adapter (same documents)"
else
  BASE_CKPT=$C/v4pilot_4b_v3_clean
fi
for arm in v3_clean v4 v4_pre2015; do
  out=$C/v4pilot_4b_$arm; [ "$arm" = v3_clean ] && out=$BASE_CKPT
  [ -f "$out/training_summary.json" ] && continue
  [ "$arm" = v4_pre2015 ] && cmp -s "$D/v4_train.jsonl" "$D/v4_pre2015_train.jsonl" && { say "no pre-2015 documents: skipping that arm"; continue; }
  say "4B pilot $arm"
  python -m slf.training.sft_lora --model 4b-base --precision bf16 --train-path "$D/${arm}_train.jsonl" \
    --output-dir "$out" "${SEQ[@]}" 2>&1 | quiet
done

# 5. Score on validation, prospective and the extra interview set; apply the pre-set rule
ARMS=("v3_clean=Qwen/Qwen3.5-4B-Base@$(adapter $BASE_CKPT)" "v4=Qwen/Qwen3.5-4B-Base@$(adapter $C/v4pilot_4b_v4)")
[ -f "$C/v4pilot_4b_v4_pre2015/training_summary.json" ] && ARMS+=("v4_pre2015=Qwen/Qwen3.5-4B-Base@$(adapter $C/v4pilot_4b_v4_pre2015)")
say "scoring the media pilots"
python -m slf.eval.eval_v2_protocol --root "$R" --max-seq-len 8192 --stride 2048 --val-max-docs 0 --include-prospective \
  --prospective-max-docs 120 --skip-year-audit --with-header-only --max-header-tokens 1536 \
  --extra-path "$P/eval_extra_v4.jsonl" --extra-max-docs 120 --out "$E/pilot_4b_eval.json" --arms "${ARMS[@]}" 2>&1 | quiet
python -m slf.eval.compare_arms --report "$E/pilot_4b_eval.json" --ref v3_clean --out "$E/pilot_4b_compare.json" \
  --choose-out "$E/train_set_choice.json" --rule media
say "done: $(cat "$E/train_set_choice.json")"
