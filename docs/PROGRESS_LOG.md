# Detailed Experimental & Engineering Progress Log (`trump_predict`)

**Last Updated:** 2026-12-22
**Hardware:** Google Colab Pro — NVIDIA L4 (`22.5 GB` VRAM, `2.73 CU/hr`) + Local CPU pipeline
**Strict Scientific Hygiene Rules Enforced Throughout:**
- Cross-source near-duplicate detection (`govinfo_dcpd > app > trump_chronos`) executed **before** chronological splitting.
- Strictly-prior-day context cutoff (`item_date < speech_date`, `min_age_days >= 1`) asserted automatically across every SFT header and every RL candidate pool (`0` leakage violations).
- Prospective test split (`eval_prospective_v2.jsonl`, `2026-03-03` → `2026-10-25`) is strictly post-`Qwen3.5` release (`2026-02-26/27`) and **never** touched during training, hyperparameter selection, or RL gate decisions.
- All RL confidence intervals use **speech-level cluster bootstrap** (1,000 resamples over speeches, not correlated mid-speech states).

---

## Phase 1: Corpus Construction & Temporal Auditing (`v1 → v2`)

### Raw Sources Acquired
1. **GovInfo GPO Daily Compilation of Presidential Documents (`govinfo_dcpd`, public domain):** `5,421` official Trump-administration documents across `2017–2021` and `2025–2026` (`99.9%+` sitemap coverage).
   - `2,407` spoken documents (`REMARKS`, `GAGGLE`, `PRESS_CONF`, `SPEECH`, `RALLY`) included in SFT.
   - `3,011` official written White House documents (`755` Proclamations, `495` Executive Orders, `503` Messages, `428` Statements/Joint Statements, `263` Memoranda, `206` Letters, `189` Notices, `74` Determinations, `49` Weekly Addresses) extracted into `dcpd_official_written.parquet` for Arm A v2 RL context pools.
2. **TRUMP-CHRONOS (`parisaslanidis/populism-trump-chronos`):** `713` rally transcripts (`2015–2025`).
3. **American Presidency Project (`src/slf/data/fetch_app.py`):** `169` spoken Trump transcripts (`65` interviews, `102` news conferences, `2` debates); deduplication dropped `109` exact overlaps with `govinfo_dcpd` and retained `60` net-new unique docs (expanding train interviews `8 → 64`).
4. **Trump Twitter Archive (`fschlatt/trump-tweets`, `2009–2021`):** `56,571` raw tweets → cleaned original posts + `1,990` daily bundles (`TWITTER_DAILY`, `563,315` words) for train SFT.
5. **Truth Social Archive (`chrissoria/trump-truth-social`, `2022–2026`):** `38,377` posts with engagement counts (`favourites_count`, `reblogs_count`, `replies_count`). Merged with Twitter `favorites`/`retweets` into `social_enriched.parquet` (`39,688 / 39,723 = 99.91%` matched, causal expanding standardized `engagement_z`).
6. **Wikipedia Current Events Portal (`2015-01-01` → `2026-12-23`, CC-BY-SA):** `25,772` dated daily US/world news headlines across `4,375` unique days (`daily_news_headlines.parquet`), filling the 2021–2024 non-DCPD gap and giving every speech strictly-prior-day news-cycle context in Arm A v2.

### Final v2 SFT Splits (`results/corpus_audits/v2_corpus_report.json`)
| Split | Date Range | Docs | Approx. Trump Tokens | Avg. Context Posts |
|---|---|---:|---:|---:|
| `sft_train_v2.jsonl` | `2015-06` → `2025-10-31` | `4,741` (`2,751` spoken + `1,990` Twitter daily) | `15,932,835` | `19.78` |
| `sft_val_v2.jsonl` | `2025-11-02` → `2026-02-06` | `107` (`106` DCPD + `1` APP) | `602,531` | `20.00` |
| `eval_prospective_v2.jsonl` | `2026-03-03` → `2026-10-25` | `299` (100% post-`Qwen3.5` release) | `1,644,908` | `20.00` |

---

## Phase 2: Base Evaluation, Contamination Audit & SFT Engineering Fixes

### Contamination Audit (`results/base_and_sft/v2_step1_eval_protocol.json`)
Evaluated `Qwen3.5-4B-Base` and `Qwen3.5-9B-Base` with 8K/2K sliding windows across per-year train/val/post-Mar-3-2026 buckets:
- `Qwen3.5-9B-Base` without header: `REMARKS_2025_val = 0.77201` bpb vs. guaranteed post-release `REMARKS_2026_post_mar3 = 0.7687` bpb → **confirmed zero 2025 val contamination.**

### Critical Training Engineering Fixes (`src/slf/training/sft_lora.py`)
1. **Eliminated `prepare_model_for_kbit_training()` FP32 bloat:** Keeping embeddings, `lm_head`, and RMSNorms in BF16 + enabling **`LigerFusedLinearCrossEntropyLoss(reduction='none')`** for recency-weighted loss cut `9B-Base` 4-bit QLoRA on L4 from `25.1 hrs / 68.4 CUs / 20.6 GB` (`312 tok/s`) down to **`12.45 hrs / 33.99 CUs / 17.03 GB` (`630–671 tok/s`)**.
2. **Fixed micro-batch `loss / grad_accum` short-document overweighting bug:** Replacing naive micro-batch averaging with exact step-level token-weighted normalization (`step_weight_denom`) yielded an immediate **`−0.0182` BPB gain** (`0.7900 → 0.7719` on 40-doc 8K eval in Step 3B pilots).
3. **Recency weighting ablation (`v2_step3_pilots_eval.json`):** Recency ON beat OFF (`0.7827` vs. `0.7842` bpb).
4. **4-bit QLoRA vs. BF16 LoRA ablation (`v2_step3b_pilots_eval.json`):** On 20% v2 data (`4B-Base`), `4-bit` fixed (`0.77185` bpb) stayed within `0.0033` bpb of `bf16` fixed (`0.76852` bpb), validating 4-bit QLoRA for the full `9B-Base` run.

---

## Phase 3: Full SFT & Frontier Benchmarks

### Full 1-Epoch `Qwen3.5-9B-Base` SFT (`results/base_and_sft/v2_sft_9b_base_training_summary.json`)
- **Config:** 8K/2K overlap windows, `--max-header-tokens 1536`, `--post-dropout 0.25`, recency weighting ON, cosine LR with `0.1` floor, `bs=2, ga=7` (`~57.7K` tokens/step), `454` steps, `12.45 hrs`, `33.99 CUs`, `17.03 GB` peak VRAM.
- **Full 107-doc Val Trajectory (`606,875` Trump tokens):**
  - Step 150: `loss=2.11139 | PPL=8.26 | BPB=0.73264`
  - Step 300: `loss=2.07432 | PPL=7.96 | BPB=0.71977`
  - **Step 450 (`best_adapter`):** **`loss=2.06088 | PPL=7.8529 | BPB=0.71511`**
  - Step 454 (`final_adapter`): `loss=2.06093 | PPL=7.8532 | BPB=0.71513`

### Unified Speech Evaluation (`8K` Sliding Window; 40 Val + 40 Leak-Free `Mar–Oct 2026` Prospective)
| Model | Val BPB (With / No Header) | Val PPL | Val Rallies BPB | Val NW Top-1 / Top-5 | Prosp. BPB (With / No Header) | Prosp. PPL | Prosp. Rallies BPB | Prosp. NW Top-1 / Top-5 |
|---|---|---|---|---|---|---|---|---|
| `Qwen3.5-4B-Base` (Base) | `0.82477` / `0.82794` | `10.71` | `0.79633` | `41.4%` / `69.8%` | — | — | — | — |
| `Qwen3.5-9B-Base` (Base) | `0.79353` / `0.79607` | `9.79` | `0.76573` | `42.5%` / `71.3%` | `0.80078` / `0.80327` | `9.87` | `0.79452` | `42.4%` / `71.0%` |
| `4B-Base` SFT Pilot (`4-bit`, 20% v2) | `0.77185` / `0.77496` | `9.20` | `0.73148` | `43.8%` / `72.4%` | — | — | — | — |
| `4B-Base` SFT Pilot (`bf16`, 20% v2) | `0.76852` / `0.77180` | `9.11` | `0.72716` | `44.0%` / `72.5%` | — | — | — | — |
| `v1 4B` SFT (`Qwen3.5-4B`, 100% v1) | `0.74752` / `0.75113` | `8.58` | `0.69954` | `45.1%` / `73.5%` | `0.75296` / `0.75682` | `8.61` | `0.74438` | `45.2%` / `73.3%` |
| **`9B-Base` SFT (`4-bit`, 100% v2)** | **`0.72474`** / **`0.72794`** | **`8.03`** | **`0.67731`** | **`46.1%` / `74.7%`** | **`0.73055`** / **`0.73386`** | **`8.08`** | **`0.72107`** | **`46.2%` / `74.4%`** |

### Frontier Head-to-Head (`results/frontier_benchmarks/head_to_head_v2_9b_base_vs_frontier.json`)
- **20-speech prospective BPB:** `9B-Base` SFT = **`0.7341` (`PPL 8.12`)**, continuation token Top-1 `50.9%` / Top-5 `78.0%`.
- **Next-word slice (`n=160`):** `41.2%` Top-1 / `67.5%` Top-5; on the paired `GPT-5.4` slice (`n=24`), `9B-Base` SFT hit **`58.3%` Top-1 / `79.2%` Top-5** vs. `GPT-5.4`'s `54.2%` / `79.2%`.
- **Keyword-mention slice (`n=400`, 50/50 balanced, zero keyword SFT):** Raw Brier `0.2367` (`ECE 0.0464`) → Platt `0.2350` (`ECE 0.0391`) → **Stacker `0.2294` (`ECE 0.0256`, PR-AUC `0.6728`, P@20% `76.2%`)**; paired `GPT-5.4` (`n=56`): Stacker Brier `0.2135`, PR-AUC `0.7514`, P@20% `90.9%`.

---

## Phase 4: RL Pilot — Arm A v1 (Completed Across All 3 Models)

### Setup & Leakage Audit (`results/rl_v1/`)
- **Pools:** `330` speeches, `11,016` items (`4,536` Twitter + `4,509` Truth Social + `1,971` opening-only prior speech excerpts; median `34`/speech; `0` leakage violations, `min_age_days=1`).
- **Disjoint Splits:** `rl_train` (`195` rallies / `1,778` states), `rl_val_historical` (`28` rallies / `268` states across `2016–2019`, `2020–2022`, `2023–2025`), `rl_val_chrono` (`50` docs / `292` states), `rl_prospective_locked` (`50` docs / `282` states, untouched during training/selection).
- **Step 3 Singleton Kill-Criterion (`4b_pilot`, 80 val states):** `best_minus_recent = +0.006284` bpb (`95% CI [+0.003914, +0.009846]`) — **passed the `0.002` bpb bar by >3×**, positive in all 4 eras.
- **Leakage Guard Fix Before A3:** Restricted `warm_start_policy_from_singletons` strictly to `rl_train` states (`64` train-only states) so validation labels never touched any policy.
- **Total Arm A v1 Compute:** `~20.25 CUs` (`A1_k4`, `A2_k8`, train singletons, `A3_warmstart_k8`, plus all 6 Val & Locked Prospective confirmations across `9B-Base`, `v1 4B`, and `4B-Base` pilot).

### Arm A v1 Complete Results Table (Val = 80 states / 58 speeches; Locked Prosp. = 80 states / 35 speeches)
| Forecaster | Split | No Posts | Most Recent `k=4` | Most Recent `k=8` | Embed `k=8` | Oracle `k=8` (4B-ranked) | `A1_k4` (GRPO) | `A2_k8` (GRPO) | `A3_warmstart_k8` | Best RL Δ vs. Recent (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `4B-Base` pilot | Val | `0.80963` | `0.80743` | `0.80648` | `0.80631` | `0.80018` (`+0.00631*`) | `0.80746` | `0.80646` | **`0.80639`** | `+0.00009` `[-0.00505, +0.00350]` |
| `v1 4B` SFT | Val | `0.77450` | `0.77195` | **`0.77117`** | `0.77156` | `0.76670` (`+0.00447*`) | `0.77252` | `0.77192` | `0.77156` | `-0.00039` `[-0.00566, +0.00295]` |
| **`9B-Base` SFT** | Val | `0.75610` | `0.75381` | `0.75293` | `0.75300` | `0.74920` (`+0.00374*`) | `0.75240` | `0.75155` | **`0.75119`** | **`+0.00174`** `[-0.00282, +0.00516]` *(2016–19: `+0.00894*`; 2020–22: `+0.00333*`)* |
| `4B-Base` pilot | **Prosp. 2026** | `0.79487` | `0.79409` | `0.79340` | `0.79063` | — | `0.79149` | **`0.79053`** | `0.79196` | **`+0.00287*`** `[+0.00148, +0.00448]` |
| `v1 4B` SFT | **Prosp. 2026** | `0.76621` | `0.76555` | `0.76523` | `0.76272` | — | `0.76350` | **`0.76296`** | `0.76413` | **`+0.00227*`** `[+0.00089, +0.00395]` |
| **`9B-Base` SFT** | **Prosp. 2026** | `0.74484` | `0.74444` | `0.74386` | `0.74174` | — | `0.74261` | **`0.74186`** | `0.74269` | **`+0.00200*`** `[+0.00084, +0.00323]` |

### Key Takeaways & Bottlenecks Identified in Arm A v1
1. **Unanimous statistically significant out-of-time transfer on `Mar–Oct 2026`:** All three models gained `+0.0020` to `+0.0029` bpb over `most_recent_k8` (`CI_lo > 0`).
2. **Stronger `4B → 9B` positive transfer:** `A3_warmstart_k8` nearly doubled `most_recent_k8`'s gain over empty context on `9B-Base` SFT (`+0.00491` vs. `+0.00316`, recovering `71%` of oracle gain over empty) and learned almost the exact oracle source mix (`49%` Truth Social, `31%` prior speech excerpts, `20%` Twitter, median age `2.0d`).
3. **Four concrete bottlenecks fixed in Arm A v2:**
   - v1's `prior_speech_excerpt` only used the first 640 boilerplate greeting characters of each speech; v1 also lacked official White House written DCPD docs and daily news headlines.
   - v1 trained RL only on rallies while `96%` of val was White House remarks/gaggles/press conferences.
   - Unconstrained policies dropped breaking 1-day-old posts in `2023–2025` (`-0.008` to `-0.013` bpb).
   - v1 trained against `4B-Base` pilot (`20%` data) with SmoothL1 warm-start and unfloored GRPO advantage normalization.

---

## Phase 5: RL Optimization — Arm A v2 (In Progress on L4; Stage 1–2 Complete)

### Upgrades Engineered (`src/slf/rl/{candidates_v2,policy_v2,train_grpo_v2,run_pilot_v2}.py`)
1. **Enriched 5-Source Topical-Chunk Pools (`518` speeches, `22,587` items, median `46`/speech, `0` leakage violations):**
   - `twitter` (`7,127`) & `truth_social` (`5,160`) with causal standardized `engagement_z`
   - `prior_speech_excerpt` (`5,158`) indexed from **`14,235` substantive mid-speech topic chunks** (skipping greeting boilerplate)
   - `news_headline` (`3,108`) from `25,772` daily 2015–2026 Wikipedia Current Events headlines
   - `dcpd_official` (`2,034`) from `3,011` official written White House GovInfo DCPD orders/statements/memoranda
2. **Multi-Genre RL Training (`390` speeches / `2,683` states):** `1,800` RALLY + `569` DCPD REMARKS + `144` PRESS_CONF + `96` GAGGLE + `41` INTERVIEW + `33` SPEECH (exact v1 val & locked prospective splits preserved 1:1).
3. **15-Feature `FeatureFusedCrossEncoderPolicy`:** Fuses z-normalized `BAAI/bge-reranker-base` score + **dense `BAAI/bge-small-en-v1.5` cosine similarity** + live-prefix BM25 + continuous/binary recency + 5-source one-hot + `engagement_z` + same-state match via a residual interaction MLP (`lr_head=3e-4`, `lr_backbone=1e-5`).
4. **Hybrid Recency Anchoring (`anchor_recent_k ∈ {0, 2, 4}`)** + **Direct `9B-Base` SFT ListNet KL Warm-Start** + **Signal-Floored GRPO (`adv_noise_floor=0.002`, `tau=1.25`, `clip=2.5`)**.

### Stage 1 Verified Results (`results/rl_v2/rl_v2_baselines_9b_base.json` & `results/rl_v2/rl_v2_9b_val_singleton_summary.json`)
- **True `9B-Base` SFT Val Singleton Diagnostic (80 states, `3,604` passes):** `best_minus_recent = +0.005465` bpb (`[+0.00305, +0.00901]`), positive in all 4 buckets; best-item mix: `prior_speech_excerpt 39`, `truth_social 21`, `twitter 12`, `news_headline 5`, `dcpd_official 3`.
- **True `9B-Base` SFT Oracle Ceiling Jumped +38%:**
  - `singleton_oracle_k4`: **`0.74651` bpb (`+0.00562*` vs. `most_recent_k4`, `[+0.00386, +0.00754]`, PASSES `>=0.005` gate 3/3 eras!)**
  - `singleton_oracle_k8`: **`0.74627` bpb (`+0.00519*` vs. `most_recent_k8`, `[+0.00361, +0.00715]`, PASSES `>=0.005` gate 3/3 eras!)** — `15.3%` of optimal selections are from the brand-new `news_headline` (`9.5%`) and `dcpd_official` (`5.8%`) archives!
- **4-Recent Anchoring Eliminated `2023–2025` Regression:** `hybrid_recent4_embed_k8` jumped to **`0.75064` bpb** (`+0.00082` over `most_recent_k8`, turning `2023–2025` from `-0.01158` to `+0.00003` and hitting `+0.00142*` `[+0.00010, +0.00312]` on `2025–2026_val`).
- **Stage 2 (`9b_base_train_ws`, 96 multi-genre train states):** Completed `19:47Z`.
- **Stage 3a (`V2_free_k8`, `anchor=0`, `results/rl_v2/rl_v2_V2_free_k8_summary.json`):** Completed `21:56Z` (`128.6m`, `4,104` 9B forward calls, `1,880` cache hits):
  - **`2025–2026_val` (`33` speeches / `40` states): `+0.001853*` bpb (`[+0.000152, +0.004140]`)**, significantly beating both `most_recent_k8` and `hybrid_recent4_embed_k8` (`+0.00142*`)!
  - Overall mean dragged to `0.75170` (`-0.00025`) solely by the 7-speech `2023–2025` bucket (`-0.00738`) because `anchor_recent_k=0` dropped breaking Truth Social posts (`27%` social vs. `68%` prior speeches) — directly validating why `anchor_recent_k ∈ {2, 4}` is essential.
- **Stage 3b (`V2_hybrid_2r6rl`) OOM Diagnosis & Optimization:** Unfrozen `bge-reranker-base` backward pass over 46 candidates spiked to `21.78 / 22.03 GiB` VRAM (`734 MiB` OOM) AND raw `bge-reranker` init (`-0.00220` bpb) started worse than dense `bge-small` (`+0.00082`). Fixed in `policy_v2.py` / `train_grpo_v2.py` / `run_pilot_v2.py` by adding `--freeze-backbone` (caching CE scores, saving `~10 GB` VRAM), dense-anchored head init (`beta_dense=1.5, alpha=0.25`, backward-compatible with saved `V2_free_k8`), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, and sharper MLP GRPO (`batch_states=4`, `lr_head=3e-3`, `tau=0.70`, `adv_noise_floor=0.0005`, `beta_ent=0.005`). Resuming `V2_hybrid_2r6rl` → `V2_hybrid_4r4rl` → Stage 4 → Priorities #1–#5 now.

---

## Phase 6: Planned Post-Stage-4 Precision Roadmap (Priorities #1–#5)

Results will be appended here and committed to GitHub as each stage completes:
- [ ] **Arm A v2 Stages 3–4:** Direct-`9B` GRPO (`V2_free_k8`, `V2_hybrid_2r6rl`, `V2_hybrid_4r4rl`, + ListNet-only ablation) confirmed on `9B-Base` SFT & `v1 4B` SFT (Val + Locked Prospective 2026).
- [ ] **Priority #4 — Dynamic Live-Prefix Retrieval:** Full-archive per-checkpoint BM25 + dense retrieval (`< speech_date`) → Arm A v2 RL reranking.
- [ ] **Priority #1 — EM / Context-Aligned SFT Refinement (`9B-Base`):** Low-LR continuation SFT teaching `9B-Base` to attend natively to `<DCPD_OFFICIAL>`, `<NEWS_HEADLINE>`, and `<PRIOR_SPEECH_EXCERPT>` + LoRA Checkpoint Soup (SWA).
- [ ] **Priority #2 — Arm C (Keyword-Mention Forecasting):** Calibrated BCE head + causal historical term priors (`C1`) vs. Reason-then-Forecast Brier-GRPO (`C2`) on `9B-Base` SFT + Arm A v2 context.
- [ ] **Priority #3 — Larger / Cross-Family Base Model & Probability Ensembling:** 5-min base BPB screen (`Qwen3-14B-Base`, `Mistral-Small-24B-Base-2501`, optional `Qwen3.5-35B-A3B-Base` on A100) → SFT + log-linear ensembling with `9B-Base` SFT.
- [ ] **Priority #5 — Causal Test-Time Adaptation (TTT) + Dynamic Temperature Scaling** on long rallies (`>= 4,000` tokens).

---

## 2026-12-25: Training set v4 from recordings (code only)

- New package `src/slf/media/` (discover, download, asr, assemble, build_v4), runner
  `scripts/run_media_pipeline.sh`, notebook `07_media_corpus.ipynb`, design and rules in
  [media_corpus.md](media_corpus.md). 11 CPU tests in `tests/test_media_pipeline.py`.
- Why: v2 train has 64 interviews and 2 debates, and nothing unscripted from 2021-2024 except rallies.
- Sources: White House footage (calibration against GPO), RSBN event streams, his own channel,
  26 podcast and radio feeds, 25 reviewed search seeds, and the APP debates category.
- Roll Call Factbase is not used in any form: its robots.txt blocks AI-training crawlers.
- `eval_v2_protocol --extra-path` scores an extra held-out set (`eval_extra_v4.jsonl`), and
  `compare_arms --rule media` applies the pilot rule fixed in the doc.
- Nothing has been downloaded or transcribed yet.

---

## 2026-12-25: Word markets, header gains, quote check, model mixing

Results only. The code and full write-ups are in PR #20 (`docs/word_markets.md`) and PR #23 (`docs/extensions.md`).
Raw reports: `results/level_up/`. Intervals are 95% and resample whole speeches or events. The model runs used an L4 with
4-bit weights for every model, on 150 evenly spaced prospective speeches (`720,301` Trump tokens), so compare them only
with each other. No model was trained.

### Forecasts against betting prices (`market_benchmark.json`)
Brier score on "will Trump say X" contracts from Kalshi and Polymarket; lower is better.

| Time before the event | Contracts (events) | Price | Our history forecast | Best blend against the price |
|---|---:|---:|---:|---|
| Midnight before | `4,473` (`144`) | `0.1733` | `0.2173` | `+0.0018` `[-0.0007, +0.0042]` |
| 24 hours | `1,317` (`30`) | `0.1583` | `0.2156` | `-0.0004` `[-0.0060, +0.0046]` |
| 3 hours | `4,282` (`120`) | `0.1683` | `0.2245` | `-0.0004` `[-0.0025, +0.0017]` |
| 1 hour | `4,545` (`123`) | `0.1651` | `0.2243` | `-0.0001` `[-0.0021, +0.0017]` |

**Null result: nothing beats the market price.** Two false gains were caught on the way: Kalshi prices read 100 times too
small, and event titles written after the speech.

### Does betting change what he says? (`listing_test_both.json`, `mechanism_followup.json`)
Percentage points, listed word against a control word, covered speech against 14 earlier periods. Elkobi and Karell report
such a jump and read it as an effect of betting.

| | Other form of the word | Similar word (BERT) |
|---|---|---|
| All listings | `+17.8` `[13.1, 22.1]` | `+9.2` `[7.5, 11.0]` |
| First listing of each word | `+25.2` `[16.1, 33.7]` | `+17.1` `[14.1, 20.1]` |
| Unlisted words picked by our listing rule, same speeches | `+1.1` `[-1.3, 3.5]` | `-1.2` `[-2.5, 0.2]` |
| Rule-picked words in 2017-2020, before these markets | `-0.8` `[-2.5, 0.7]` | `-1.7` `[-2.9, -0.5]` |

- The jump replicates, and choosing timely words does not explain it.
- Same speech, same forecast: listed words are said `12.5` points `[11.0, 14.0]` more often than unlisted ones.
- The details do not look like words said to settle bets: single mentions do not rise (`+0.4` `[-0.6, 1.5]`), five or more
  do (`+4.7` `[3.8, 5.6]`), and more money does not mean a larger excess (`-2.3` points per tenfold `[-4.9, 0.2]`).
- **Open:** no excess at 2024 campaign rallies (`-1.5` `[-5.1, 2.0]`), a clear one at rallies as president (`+11.3`
  `[8.4, 14.3]`; `+10.2` `[6.4, 14.1]` at the campaign's mix of forecasts). *Mostly explained below.*

### Where recent posts help (`word_classes_27b.json`, `word_classes_9b.json`)
- Correct header against no posts: `+0.0020` BPB `[0.0017, 0.0024]` for the 27B, `+0.0017` `[0.0014, 0.0020]` for the 9B.
- First mentions in a speech are `16%` of the tokens and carry `64%` of the 27B's gain (`59%` for the 9B). First mention of
  a place: `0.140` bits per token `[0.098, 0.186]`; later mentions: `0.012`.

### What tuning taught the 9B, and a quote check (`quote_check.json`)
- BPB saved by tuning: Trump `+0.077`, other people in the same transcripts `-0.005`, Biden `-0.021`.
- AUC, Trump against other people at the same events, 60 tokens: `0.913` `[0.891, 0.931]`; a letter-pattern baseline gets
  `0.856` `[0.833, 0.877]`. Against Biden, whom the baseline was trained on, the baseline is as good or better.
  *Superseded below: a baseline trained on the right people ties.*

### Mixing models and a phrase memory (`mixing.json`)
Weights fitted on 60 validation speeches.

| | BPB | Gain over the 27B |
|---|---:|---|
| `27B` | `0.6961` | — |
| `27B` + memory of the training speeches | `0.6957` | `+0.0004` `[0.0003, 0.0005]` |
| `27B` + memory of all earlier speeches | `0.6934` | `+0.0027` `[0.0019, 0.0036]` |
| `27B` + `9B` | `0.6917` | `+0.0044` `[0.0042, 0.0045]` |
| **`27B` + `9B` + memory of all earlier speeches** | **`0.6896`** | **`+0.0065`** `[0.0057, 0.0073]` |

The memory of all earlier speeches needs each transcript within a day; official ones take about two months (*see below for
late transcripts*). No test speech is a near-copy of an earlier one.

### Not run yet
- [ ] Simulated speeches as word forecasts, and whether a model that knows nothing about the bets also prefers the listed
  words. Needs a GPU with 40 GB or more.
- [ ] Models for other speakers, and a quote check against fakes written by our own 27B.

---

## 2026-12-25, evening: Checks that need no GPU

Code: `slf/markets/controls.py`, `scripts/run_cpu_checks.sh`. Raw reports: `results/level_up/controls.json`,
`quote_check_hard.json`, `mixing_late.json`. Full text: `docs/word_markets.md`, `docs/extensions.md`.

### Listed words most likely rise because they belong to the event
Contracts pay on what Trump says, so an effect of betting should be his alone. Extra chance that 300 words contain a listed
word, against unlisted words with the same forecast and the 14 events before (`112` events, `3,247` words), in points:

| Trump | Guests and officials | Mostly reporters | Trump minus guests | Trump minus all others |
|---|---|---|---|---|
| `+1.7` `[1.3, 2.2]` | `+2.2` `[1.5, 3.1]` | `+1.6` `[-0.0, 3.3]` | `-0.7` `[-1.4, 0.0]` | `+0.4` `[-0.3, 1.1]` |

- The same with samples of `150` and `600` words. Counting only mentions before the other side's first one, guests still
  gain `+1.0` `[0.5, 1.4]`, but he is ahead by `+0.8` `[0.1, 1.4]`; he usually opens the event.
- Words never listed before gain most (`+24.7` `[21.2, 28.0]`), words listed for 20 or more earlier speeches least (`+7.9`
  `[5.7, 10.0]`). Learning which words pay would give the opposite.
- Words added to a list 6 hours later or more gain as much as its first words (`+1.8` `[-1.9, 5.4]`).
- The rally puzzle was mostly our forecast. Matched on use at his last 14 rallies, both periods show a jump: campaign `+6.7`
  `[3.0, 10.5]`, presidency `+10.1` `[7.1, 12.8]`.
- This does not prove that betting never changes a word: up to `1.1` points at 300 words stays possible, and the guest test
  does not cover rallies.

### Quote check: a fair rival ties, both together win
Rival trained on the guests, officials and reporters of his earlier events. AUC against such people, 60 tokens: ours `0.913`
`[0.891, 0.931]`, rival `0.914` `[0.893, 0.932]`, mean of both `0.953` `[0.934, 0.967]`. The earlier win was over a rival that
had only seen Biden.

### Mixing with late transcripts
`27B` + `9B` + memory, gain over the `27B`: next day `+0.0065`, 7 days `+0.0059` `[0.0054, 0.0065]`, 30 days `+0.0054`
`[0.0050, 0.0057]`, 60 days (official transcripts) `+0.0051` `[0.0048, 0.0054]`.
