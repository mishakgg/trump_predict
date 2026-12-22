# Training plan v2 — 9B run and recipe update

Context: the 4B SFT v1 run (Qwen/Qwen3.5-4B, post-trained checkpoint, bf16 LoRA on L4) reached val bpb 0.741, down from 0.861 before SFT; the 9B before SFT scored 0.827. SFT gained ~3.5× more than doubling model size. The v1 run took 438 steps, 7.8 h and 21.3 CUs at 2.73 CU/h on an L4.

## Fixed recipe (identical for 4B and 9B)
- **Start checkpoint:** the Base checkpoints (Qwen3.5-4B-Base / 9B-Base), loaded text-only.
- **Context:** 8K windows with ~2K overlap. The overlap is masked context, so each token is supervised exactly once. Use 16K only if the benchmark shows it fits.
- **Header (masked):** date, location, event type, and the 10–20 most recent posts (~1–1.5K tokens). Only include posts from before the speech date. Drop the posts in ~25% of examples.
- **Data:** speeches, plus tweets 2015–2021 bundled by day, plus APP interviews and news conferences (Trump's turns supervised only). Genre tag on every document. Near-duplicate removal across sources before splitting. The same date cutoff for every source.
- **Hyperparameters:** LoRA targets and rank as in v1. Peak LR 1–1.5e-4 for the 9B (2e-4 for the 4B). 3% warmup, cosine to 10% of peak. 1 epoch. ~55–65K tokens per step.
- **Recency weighting:** decided by the 4B pilots (step 3).
- **Efficiency:** fused linear cross-entropy on, if Qwen3.5 supports it. Use spare GPU memory for a larger micro-batch. Quiet the kernel-loader logs.

## Steps in order
1. **Evaluation protocol** (forward passes only). Chronological rally-only validation set. Sliding-window scoring with up to 8K tokens of earlier text. Report with-header and without-header views, and per-year bpb. Score 4B-Base, 9B-Base and the v1 4B adapter.
   - Check: do the Base models look suspiciously good on 2025 speeches? If so, that suggests contamination.
2. **Hardware benchmark.** 50 steps of the 9B in bf16 on a G4 vs. 4-bit QLoRA on an L4. Pick by CUs per epoch. If L4 QLoRA wins, run the 4B in QLoRA too.
3. **4B pilots.** New recipe on ~20% of the data, run with and without recency weighting.
   - This debugs the windowing, masking and post filtering.
   - It shows how much Base vs. post-trained matters.
   - It decides recency weighting.
   - Freeze the recipe after this step.
4. **9B-Base, full run.** One epoch with the frozen recipe.
5. **4B-Base, full final run.** Same frozen recipe, so the size comparison is fair.
6. **Downstream evaluation.** Next-word top-1/top-5, continuation metrics, keyword-mention probabilities with a post-hoc calibrator (Brier, ECE), frontier-model baselines.
7. **Optional.** RL for context selection on the 9B with the forecaster frozen. A one-off 27B SFT run on a G4 as a scaling point.
