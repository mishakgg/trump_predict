# Speaker-Specific Language Forecasting: Unified Project & Experiment Specification

## 1. Project Overview

This project investigates whether speaker-tuned open-weight language models from a single model family (**`Qwen3.5`: `4B`, `9B`, and `27B`**) can match or outperform general-purpose frontier LLMs in forecasting the future speech of a specific individual—using Donald Trump's public speeches, press appearances, and social-media streams as the primary case study.

Rather than stopping at stylistic imitation, the project evaluates **calibrated, multi-horizon language forecasting** under strict chronological and pretraining-cutoff constraints, testing both **parameter scaling (`4B → 9B → 27B`)** and **post-SFT reinforcement learning (`9B SFT + RL` vs. `9B SFT + Retrieval` vs. `27B SFT`)**.

### Research Questions
1. **Scale vs. Specialization (RQ1):** Across the `Qwen3.5` family (`4B`, `9B`, `27B`), can speaker-tuned BF16 LoRA models outperform frontier LLMs on next-word precision, tokenizer-agnostic bits-per-byte (vs. open-weight large models), and calibrated keyword-mention forecasting?
2. **Horizon Sensitivity (RQ2):** How does relative model performance vary from immediate next-word prediction to remainder-of-speech keyword occurrence across incremental replay (`t = 0%, 25%, 50%, 75%`)?
3. **Cross-Modal & Event Conditioning (RQ3):** How much do short-lag written posts (Twitter 2015–2021, Truth Social 2022–2026) and structured event metadata (`date`, `location`, `genre`) improve forecasting precision?
4. **RL vs. Scale (RQ4):** Does a smaller speaker-tuned model augmented with RL (`9B SFT + RL` context selection and/or Brier-reward `Dr. GRPO`) close or surpass the gap to a 3× larger `27B SFT` model and a strong non-RL retrieval control?

---

## 2. Core Datasets & Strict Leakage Hygiene

### A. Spoken Corpora (Deduplicated & Loss-Masked)
* **Primary Multi-Genre Corpus — Roll Call Factbase (`arianpasquali/rollcall-factbase-trump-discourses`):** 3,925 public communications (~112M chars) spanning **June 16, 2015 – February 9, 2026** across 12 genres (speeches, rallies, remarks, interviews, press conferences, press gaggles). Non-Trump turns (reporters, moderators, interlocutors) remain in input context and are **loss-masked (`labels = -100`)**.
* **Rally Benchmark Corpus — `TRUMP-CHRONOS` (`parisaslanidis/populism-trump-chronos`):** 713 rally/CPAC/convention speeches (656,136 sentences, June 2015 – April 2025), merged and fuzzy-deduplicated against Factbase (`±2 day` window + MinHash/n-gram Jaccard) to prevent cross-source leakage.
* **Prospective Leak-Free Evaluation Set (`>= March 3, 2026`):** Post-`Qwen3.5` release speeches, pressers, and remarks paired strictly with pre-speech Truth Social posts (`t_context < t_speech_start` UTC). Stratified by genre (Rallies vs. Pressers/Remarks/Interviews).

### B. Short-Lag Written Streams (Cross-Modal Context)
* **Trump Twitter Archive (`fschlatt/trump-tweets`):** Sliced to **June 2015 – Jan 8, 2021** (~41K original posts after dropping retweets/URLs), tagged `<TWITTER>`.
* **Truth Social Archive (`chrissoria/trump-truth-social` / `stiles/trump-truth-social-archive`):** **Feb 2022 – 2026** original posts (HTML/URLs cleaned, ReTruths removed, bundled GDELT geopolitical indicators retained), tagged `<TRUTH_SOCIAL>`.
* **Dark Gap Handling (`Jan 9, 2021 – Feb 20, 2022`):** Explicitly marked with `<NO_RECENT_POSTS>` (serving as natural classifier-free conditioning dropout).

### C. Strict Temporal Splits (Aligned to `Qwen3.5` Releases)
`Qwen3.5-27B` released **Feb 24, 2026**; `Qwen3.5-4B` & `Qwen3.5-9B` released **Mar 2, 2026**:
* **Train Split:** `2015-06-01` through `2025-10-31` (exponential recency weighting emphasizing 2022–2025).
* **Validation & Calibration Split:** `2025-11-01` through `2026-02-09` (used for hyperparameter selection, Platt/temperature scaling, and log-odds stacking).
* **Buffer (Excluded):** `2026-02-10` through `2026-03-02` (bridges model release window).
* **Prospective Test Split:** `>= 2026-03-03` (100% post-pretraining-cutoff for all `Qwen3.5` models).
* **Timestamp Rule:** Every context item obeys strict UTC `t_context < t_speech_start`. Where a speech lacks an exact start time, context is capped at `speech_date - 1 day (23:59:59Z)` to prevent same-day post-speech leakage.

---

## 3. Five-Arm Experimental Design

| Arm | Model & Precision | Purpose |
|---|---|---|
| **Baselines** | N-gram, Historical/Recency Keyword Frequency, Frontier LLMs (OpenAI/Anthropic/Google) | External lower & upper bounds |
| **Arm 1** | `Qwen3.5-4B` — 16-bit BF16 LoRA SFT | Compact SLM anchor (RQ1) |
| **Arm 2** | `Qwen3.5-9B` — 16-bit BF16 LoRA SFT | Mid-size anchor (RQ1) |
| **Arm 3** | `Qwen3.5-9B` SFT + Heuristic/BM25/Embedding Retrieval | Non-RL context control (RQ3) |
| **Arm 4** | `Qwen3.5-9B` SFT + RL *(Context-Selection Policy + Brier-Reward `Dr. GRPO`)* | Isolates RL gain vs. retrieval & scale (RQ4) |
| **Arm 5** | `Qwen3.5-27B` — 16-bit BF16 LoRA SFT *(single full run)* | Isolates 3× parameter scale (RQ1/RQ4) |
| *(Phase 2 Control)* | `Other-Politicians-LoRA` (APP contrast speeches) | Separates speaker signal from political genre adaptation |

### Zero-Cost Diagnostic Gate (Run First on Colab `G4`, ~2 CUs)
Before committing full SFT runs, evaluate base `Qwen3.5-4B`, `9B`, and `27B` on ~20 held-out speeches across **both** unconditional perplexity/BPB **and** context-conditioned keyword/topic forecasting (followed by an optional 10%-data mini-SFT check if scale trends are ambiguous).

---

## 4. Evaluation Suite

| Forecasting Task | Primary Metrics | Parity Notes |
|---|---|---|
| Next-word prediction | Top-1, Top-5 accuracy | Comparable across all local & API models |
| Next-token predictability | Teacher-forced Log Loss & Bits-per-Byte (BPB) | Identical tokenizer across `Qwen3.5` (`4B`/`9B`/`27B`) + open-weight large baselines via `vLLM` |
| Remainder-of-speech keyword mention (`t = 0%, 25%, 50%, 75%`) | Brier score, Log Loss, ECE, Precision@K, PR-AUC | Hindsight-free train-derived keyword bank; evaluated raw & Platt/log-odds calibrated |
| Real-time viability | Tokens/sec, incremental replay latency, CU cost | Measured on `G4` / `L4` with `vLLM` prefix caching |

---

## 5. Compute Plan (Google AI Pro: `790.39` CUs + Local/Kaggle)

* **Local / Kaggle (`0` CUs):** Data download, cleaning, fuzzy deduplication, UTC pairing, keyword task generation, leakage audits, and statistical/retrieval baselines.
* **Google Colab Pro `G4 GPU` (RTX PRO 6000 Blackwell `sm_120`, 96 GB GDDR7, ~9–10 CU/hr):**
  * Full **16-bit BF16 LoRA** on `Qwen3.5` (`4B`, `9B`, `27B`) with vision encoder frozen, `<think>` mode disabled for next-token SFT, sequence packing, and chunked cross-entropy (avoiding 4-bit DeltaNet quantization loss).
  * Estimated combined SFT cost for all 3 sizes (1 epoch): **~60–120 CUs** (~8–15% of budget), leaving **~650+ CUs** for evaluation, calibration, contrast control, and Stage 2 RL.
  * LoRA checkpoints persisted automatically to Google Drive every 250–500 steps.
