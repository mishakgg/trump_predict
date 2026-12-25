# `trump_predict` — Speaker-Specific Language Forecasting (SLF)

Chronological, strictly leak-free language and keyword-mention forecasting for a single high-volume political speaker (**Donald J. Trump**, 2015–2026), combining:
1. **Multi-source chronological corpora** (GovInfo GPO Daily Compilation of Presidential Documents `2017–2021` & `2025–2026`, TRUMP-CHRONOS rallies, American Presidency Project interviews/debates/news conferences, Twitter 2009–2021, Truth Social 2022–2026, and 2015–2026 daily news headlines) with hard cross-source deduplication and strictly-prior-day (`item_date < speech_date`) leakage audits.
2. **Long-context Supervised Fine-Tuning (SFT)** on `Qwen3.5-4B`, `Qwen3.5-4B-Base`, `Qwen3.5-9B-Base`, and `Qwen3.5-27B` (8K/2K sliding windows, BF16-native 4-bit QLoRA, or plain BF16 LoRA for the 27B, + Liger fused linear cross-entropy + exact token-weighted gradient accumulation + recency weighting).
3. **Reinforcement Learning for Pre-Speech Context Selection (Arm A v1 & Arm A v2)** via Plackett–Luce GRPO over a frozen calibrated SFT forecaster, optimizing next-segment bits-per-byte (BPB) directly without distorting calibration.
4. **Frontier & Statistical Benchmarking** against `GPT-5.4`, `GPT-5.4-mini`, `Gemini 3.1 Pro`, and classical n-gram/BM25/linear baselines on strictly post-model-release (`Mar–Oct 2026`) prospective speeches.

---

## Repository Structure

```text
trump_predict/
├── README.md                          # Overview, headline tables, reproduction guide
├── pyproject.toml                     # Package configuration & dependencies
├── docs/                              # Careful chronological progress logs & design specs
│   ├── PROGRESS_LOG.md                # Full experiment & engineering log (Data → SFT → RL → Priorities 1-5)
│   ├── PROJECT_SPEC.md                # Original problem specification & research questions (RQ1–RQ4)
│   ├── training-plan-v2.md            # SFT v2 training plan & hardware optimization spec
│   └── rl_pilot_plan.md               # RL context-selection & keyword-Brier pilot design + decision gates
├── notebooks/                         # End-to-end Google Colab notebooks (exact executed runs)
│   ├── 00_setup_and_diagnostic.ipynb  # Primary Colab runner (Setup, SFT v1/v2, Benchmarks, RL v1 & RL v2)
│   ├── 01_train_sft_qwen35.ipynb      # Standalone Qwen3.5 SFT notebook
│   ├── 02_evaluate_and_calibrate.ipynb# Evaluation & post-hoc calibration notebook
│   ├── 03_rl_context_and_brier.ipynb  # RL context selection & Brier calibration notebook
│   ├── 04_gemini_comparison.ipynb     # Frontier Gemini/GPT comparison notebook
│   ├── 05_gated_context_encoder.ipynb # Gated context encoder pilot (see docs/gated_context_encoder.md)
│   ├── 07_media_corpus.ipynb          # Training set v4 from recordings (see docs/media_corpus.md)
│   ├── 08_kaggle_asr.ipynb            # Transcription step of 07 on Kaggle's 2x T4
│   ├── 07_word_markets.ipynb          # Betting markets on his words (see docs/word_markets.md)
│   └── 08_token_losses_and_simulation.ipynb # Header gains, quote check, mixing, simulations (see docs/extensions.md)
├── src/slf/                           # Clean Python package (`speaker-language-forecasting`)
│   ├── config.py                      # Model IDs, chronological cutoffs, paths
│   ├── data/                          # Downloaders (GovInfo DCPD, APP, News, HF), dedup, corpus builders
│   ├── training/                      # SFT LoRA trainer (Liger fused CE, token-weighted grad accum) + EM refinement & LoRA soup
│   ├── baselines/                     # Statistical & BM25/retrieval baselines
│   ├── eval/                          # 8K sliding-window eval, frontier head-to-head, base screening/ensembling, causal TTT
│   └── rl/                            # Arm A v1 & v2 (5-source pools, 15-feature policy, ListNet+GRPO), dynamic retrieval, Arm C keywords
│   (also src/slf/bridge/: gated context encoder, gate credits, search agent)
│   (also src/slf/media/: recordings -> Whisper + diarization -> Trump voice ID -> training set v4)
├── tests/                             # Automated CPU unit tests (44 tests — leakage guards, metrics, RL math, post-Stage-4 modules)
├── models/                            # SFT-trained LoRA adapter weights (tracked via Git LFS)
│   ├── sft_qwen35_27b_v3/             # Full 1-epoch Qwen3.5-27B SFT, the best model (best_adapter + config/history)
│   ├── sft_qwen35_9b_base_v2/         # Full 1-epoch Qwen3.5-9B-Base v2 SFT (best_adapter + config/history)
│   ├── sft_qwen35_4b_v1/              # Full 1-epoch Qwen3.5-4B v1 SFT (final_adapter + config/history)
│   └── sft_qwen35_4b_base_v2_pilot/   # 20%-data Qwen3.5-4B-Base v2 pilot (final_adapter + config/history)
└── results/                           # Verified JSON artifacts, corpus audits, and plots
    ├── corpus_audits/                 # Dedup stats, v1/v2 corpus reports, RL v1/v2 leakage audits
    ├── base_and_sft/                  # Base protocol, hardware benchmarks, SFT training curves & evals
    ├── frontier_benchmarks/           # Paired GPT-5.4 / GPT-5.4-mini / Gemini 3.1 Pro comparisons
    ├── rl_v1/                         # Arm A v1 diagnostics, baselines, A1–A3 runs, Val & Prosp. confirms
    ├── rl_v2/                         # Arm A v2 5-source diagnostics, baselines, & live Stage 3–4 outputs
    ├── level_up/                      # Word markets, header gains by word class, quote check, model mixing
    └── figures/                       # Publication-ready diagnostic & RQ3 plots
```

---

## Headline Results So Far

### 1. Base vs. SFT Speech Forecasting (8K Sliding Window; Lower BPB/PPL = Better)

| Model / Stage | Training Corpus | Val BPB (40 docs) | Val PPL | Val Rallies BPB | Val Next-Word Top-1 / Top-5 | Prospective BPB (`Mar–Oct 2026`, 40 docs) | Prospective PPL | Prospective Rallies BPB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B-Base` (Base) | None | `0.82477` | `10.71` | `0.79633` | `41.4%` / `69.8%` | — | — | — |
| `Qwen3.5-9B-Base` (Base) | None | `0.79353` | `9.79` | `0.76545` | `42.5%` / `71.3%` | `0.80078` | `9.87` | `0.79452` |
| `4B-Base` SFT Pilot (`4-bit`) | 20% v2 (90 steps) | `0.77185` | `9.20` | `0.73148` | `43.8%` / `72.4%` | — | — | — |
| `4B-Base` SFT Pilot (`bf16`) | 20% v2 (90 steps) | `0.76852` | `9.11` | `0.72716` | `44.0%` / `72.5%` | — | — | — |
| `v1 4B` SFT (`Qwen3.5-4B`) | 100% v1 (1 epoch) | `0.74752` | `8.58` | `0.69954` | `45.1%` / `73.5%` | `0.75296` | `8.61` | `0.74438` |
| **`9B-Base` SFT (`4-bit` QLoRA)** | **100% v2 (1 epoch, 454 steps)** | **`0.72474`** *(107-doc full val: `0.71511`)* | **`8.03`** *(full val: `7.85`)* | **`0.67731`** | **`46.1%` / `74.7%`** | **`0.73055`** | **`8.08`** | **`0.72107`** |

**`Qwen3.5-27B` SFT is the best model.** Scored with a different protocol from the table above (SFT header, all documents), so compare only within this table:

| Model | Val BPB (107 docs) | Val PPL | Val Next-Word Top-1 / Top-5 | Prospective BPB (120 docs) | Prospective PPL | Prospective Next-Word Top-1 / Top-5 | Prospective gain vs. 9B (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| `Qwen3.5-27B` (no SFT) | `0.8935` | `13.13` | `41.8%` / `69.6%` | `0.8926` | `12.82` | `42.0%` / `69.4%` | `-0.2006` `[-0.2133, -0.1880]` |
| `9B-Base` SFT (`4-bit`, v2 data) | `0.7171` | `7.90` | `46.5%` / `75.0%` | `0.7345` | `8.16` | `46.3%` / `74.4%` | — |
| **`27B` SFT (`bf16`, v3_clean data)** | **`0.6786`** | **`7.07`** | **`48.4%` / `76.9%`** | **`0.6954`** | **`7.30`** | **`48.2%` / `76.3%`** | **`+0.0374`** `[+0.0359, +0.0388]` |

The two SFT models also differ in training data, the header fix and precision, so the gain is not purely model size. Files: `results/base_and_sft/v3_27b_vs_9b_eval.json` and `v3_27b_vs_9b_compare.json`; notes in [docs/CODE_REVIEW_2026-12-23.md](docs/CODE_REVIEW_2026-12-23.md). The 27B has not been run on the frontier or keyword benchmarks below.

- **Frontier paired next-word test (`n=24` paired with `GPT-5.4`):** `9B-Base` SFT achieved **`58.3%` Top-1 / `79.2%` Top-5**, beating `GPT-5.4` (`54.2%` / `79.2%`).
- **Keyword-mention forecasting (`n=400`, 50/50 balanced, zero keyword SFT):** `9B-Base` SFT achieved **`0.2294` Stacker Brier**, **`0.0256` ECE** (best calibrated across all tested models), `0.6728` PR-AUC, and `76.2%` P@20%.

### 2. RL Context Selection — Arm A v1 (Completed) & Arm A v2 Stage 1

*384-token next-segment BPB on frozen forecasters (`95%` speech-cluster bootstrap CI; `*` = CI strictly `> 0` vs. `most_recent_k`).*

| Forecaster | Split | No Posts | Most Recent `k=8` | Embedding `k=8` | `A1_k4` (GRPO) | `A2_k8` (GRPO) | `A3_warmstart_k8` | Best RL Δ vs. Recent (95% CI) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `4B-Base` pilot | Val (80 st / 58 sp) | `0.80963` | `0.80648` | `0.80631` | `0.80746` | `0.80646` | **`0.80639`** | `+0.00009` `[-0.00505, +0.00350]` |
| `v1 4B` SFT | Val (80 st / 58 sp) | `0.77450` | **`0.77117`** | `0.77156` | `0.77252` | `0.77192` | `0.77156` | `-0.00039` `[-0.00566, +0.00295]` |
| **`9B-Base` SFT** | Val (80 st / 58 sp) | `0.75610` | `0.75293` | `0.75300` | `0.75240` | `0.75155` | **`0.75119`** | **`+0.00174`** `[-0.00282, +0.00516]` *(2016–19: `+0.00894*`, 2020–22: `+0.00333*`)* |
| `4B-Base` pilot | **Locked Prosp. 2026** | `0.79487` | `0.79340` | `0.79063` | `0.79149` | **`0.79053`** | `0.79196` | **`+0.00287*`** `[+0.00148, +0.00448]` |
| `v1 4B` SFT | **Locked Prosp. 2026** | `0.76621` | `0.76523` | `0.76272` | `0.76350` | **`0.76296`** | `0.76413` | **`+0.00227*`** `[+0.00089, +0.00395]` |
| **`9B-Base` SFT** | **Locked Prosp. 2026** | `0.74484` | `0.74386` | `0.74174` | `0.74261` | **`0.74186`** | `0.74269` | **`+0.00200*`** `[+0.00084, +0.00323]` |

**Arm A v2 Stage 1 (5-source enriched pool: GovInfo official written orders/statements + 25,772 daily news headlines + topical mid-speech chunks + engagement-enriched social posts):**
- True `9B-Base` SFT oracle ceiling jumped **+38%**: **`+0.00562` bpb (`k=4`)** and **`+0.00519` bpb (`k=8`, `[+0.00361, +0.00715]`)**, passing the `0.005` gate across all 3 historical eras + `+0.00670` bpb on `2025–2026_val`.
- New 4-recent anchored hybrid baseline (`hybrid_recent4_embed_k8`) eliminated the `2023–2025` recency regression (`-0.0116 → +0.00003`), achieving **`0.75064` bpb** (`+0.00082` over `most_recent_k8`) before any v2 RL training. Direct-`9B` GRPO Stages 3–4 are currently running.

### 3. Outside Benchmarks & Uses of the Trained Models (25 Dec 2026)

No model was trained for these. Details and intervals: [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md); raw reports: `results/level_up/`; code: `src/slf/markets/`, `src/slf/eval/`, `src/slf/sim/`.

| Question | Result |
|---|---|
| Do our word forecasts beat betting prices? | **No.** Best blend against the price: `+0.0018` Brier `[-0.0007, +0.0042]` at midnight before the event, `-0.0001` `[-0.0021, +0.0017]` one hour before |
| Do words rise when people can bet on them? | Yes, `+17.8` points `[13.1, 22.1]`. But guests at the same events, whose words settle no bet, say them more as well (`+2.2` `[1.5, 3.1]` in 300 words, Trump `+1.7` `[1.3, 2.2]`), so the words most likely just fit the event |
| Where do recent posts help? | On first mentions: `16%` of the tokens, `64%` of the 27B's gain. The total gain is small (`+0.0020` BPB) |
| Can it tell his words from others'? | AUC `0.913` `[0.891, 0.931]` on 60 tokens against people at the same events. A simple classifier trained on such people ties (`0.914`); both together reach **`0.953`** `[0.934, 0.967]` |
| Does combining models help? | `27B` + `9B` + a memory of all earlier speeches: **`+0.0065`** BPB `[0.0057, 0.0073]` over the `27B` alone; `+0.0051` with transcripts two months late |

![Who says the words people bet on](results/figures/04_who_says_listed_words.png)

---

## Quick Verification & Reproduction

```bash
# Install editable package & run unit tests (37 core tests run standalone; 44/44 with corpus)
pip install -e .
pytest -q
```

### Loading the SFT LoRA Adapters (Git LFS)

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "Qwen/Qwen3.5-9B-Base"
tok = AutoTokenizer.from_pretrained(base_id)
base = AutoModelForCausalLM.from_pretrained(base_id, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, "models/sft_qwen35_9b_base_v2/best_adapter")
```

See [models/README.md](models/README.md) for all four adapter cards and [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md) for the complete chronological research log, bug fixes, compute accounting, and upcoming post-Stage-4 roadmap (Priorities #1–#5).
