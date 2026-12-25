# Code review findings (2026-12-23)

Review of commit `daac907`. Written so that whoever picks this up next, human or agent, can see what
was found, how sure we are, what is fixed and what is still open.

**How it was checked:** every source module read (constant word lists and notebook boilerplate skimmed); key claims re-run on CPU with this repo's own functions
or a tiny random model; reported numbers re-read from `results/`. **Not checked:** anything that needs
a GPU or the corpus files, which are not in the repo. That includes how Liger and bitsandbytes behave
during training, and real token counts.

Confidence: **Ran** = reproduced by running code or read from a results file. **Read** = follows from
the code, effect size not measured. **Estimate** = calculated, not measured.

## Update: checked on the real corpus and an L4 (2026-12-23)

- **F7 confirmed.** With the Qwen3.5 tokenizer, 97% of 2025 training headers and 94-100% of val headers
  exceed 1,536 tokens. The old code dropped the newest 4.5 of 20 posts on average. The 9B adapter was
  trained that way.
- **O2 is real but small.** In the old val pools, 44 items broke the date rule, in 6 of 78 speeches.
- **O21 is large for early tweets.** 51% of 2015 tweets and 14% of 2016 tweets in the corpus start with a
  quoted `"@user`, so other people's words are trained as Trump's. After 2016 it is about 0%.
- **Unused data.** About 12,700 Truth Social posts from 2022 to Oct 2025 (up to ~640k words) appear only in
  headers, never as training targets. Factbase contributed 0 documents because its Hugging Face repo needs
  approved access.
- **O1 and O4 fixed (PR #5).** On rebuilt data (`data/rl_v2_fixed`), 40 held-out states, frozen 9B SFT:
  no selector tested beats the plain SFT header. The best, 2 recent posts + 6 by embedding, gains +0.0003
  BPB over it, CI [-0.0014, +0.0019]. Selection among short snippets has little left to win.

### Keyword pilot, supervised control (`rl/keyword_pilot.py --method bce`, 120 steps, 480 rows, one seed)

Brier, lower is better. Same rows for every method.

| Method | val_late (250 rows) | test (300 rows) |
|---|---|---|
| Mention rates only (no LLM) | 0.2286 | 0.2323 |
| 9B SFT before training | 0.2423 | 0.2444 |
| 9B after supervised training | 0.2305 | 0.2338 |
| Trained 9B + mention rates | 0.2285 | 0.2276 |

Nothing clearly beats the mention rates: the best combination gains 0.0047 on test, CI [-0.008, +0.017].
Training raised test PR-AUC from 0.608 to 0.723 but made the model overconfident (ECE 0.068 to 0.122), and dev
got worse (0.254 to 0.308). 

### Keyword pilot, GRPO

First attempt (`--kl-beta 0.02`, lost to a Colab disconnect after step 30). Before training it scored Brier 0.2547
on val_late and 0.2702 on test, worse than mention rates. By step 30 the reward spread within a group had
fallen from 0.42 to 0.015 and KL to SFT had risen to 4.2 nats: the policy was collapsing to near-identical answers.

Second attempt (`--kl-beta 0.1`, `--adv-floor 0.1`, 120 steps, one seed), finished 2026-12-23 12:11 UTC. Settings
were chosen from the first training log, not from held-out scores. No collapse: reward spread stayed at 0.06-0.34, KL
peaked at 3.4 nats and ended at 1.6.

| Method | val_late Brier | test Brier | test gain vs rates [95% CI] | test PR-AUC |
|---|---|---|---|---|
| Mention rates only | 0.2286 | 0.2323 | - | 0.685 |
| Before GRPO | 0.2626 | 0.2674 | -0.0351 [-0.0552, -0.0152] | 0.640 |
| After GRPO | 0.2530 | 0.2506 | -0.0183 [-0.0339, -0.0031] | 0.677 |
| After GRPO + rates | 0.2309 | 0.2288 | +0.0035 [-0.0097, +0.0157] | 0.693 |
| Supervised + rates (above) | 0.2285 | 0.2276 | +0.0047 [-0.008, +0.017] | 0.720 |

Paired Brier changes [95% speech-bootstrap CI], positive is better:

| Comparison | val_late | test |
|---|---|---|
| GRPO, before to after | +0.0096 [-0.0072, +0.0282] | +0.0168 [+0.0016, +0.0318] |
| Supervised, before to after | +0.0118 [-0.0114, +0.0357] | +0.0106 [-0.0130, +0.0344] |
| Supervised better than GRPO by | +0.0225 [-0.0013, +0.0453] | +0.0168 [-0.0046, +0.0415] |

GRPO improved the model detectably on test only, and the result is still clearly worse than mention rates alone. The
supervised loss scored better in both sets for about a tenth of the training time, but that difference is not
conclusive. Combined with the rates, neither adds a detectable gain.

### Context selector, hybrid GRPO on corrected data (`rl_v2_fixed/runs/V2_hybrid_2r6rl`)

2 newest posts + 6 chosen, frozen 9B SFT, 576 state visits, one seed. Held-out speeches only, gain in BPB:

| Checkpoint | BPB | Gain vs plain SFT header [95% CI] |
|---|---|---|
| Start | 0.71903 | +0.0004 [-0.0015, +0.0024] |
| After supervised warm start | 0.71894 | +0.0005 [-0.0011, +0.0020] |
| `best_val` (picked on val) | 0.71958 | -0.0001 [-0.0010, +0.0006] |
| End of GRPO | 0.71994 | -0.0005 [-0.0014, +0.0003] |

RL did not improve the selector, and no checkpoint beats the header the model gets for free. The gate fails. With the
heuristic selectors above also at about zero, this line (short snippets, fixed pool) should stop.

### 27B and training data v3 (`scripts/run_data_and_scale.sh`, finished 2026-12-24 06:37 UTC)

All documents scored with the SFT header. Gains are per-document means with 95% bootstrap CIs, positive is better.

| Model | val BPB (107) | Gain vs 9B | prospective BPB (120) | Gain vs 9B |
|---|---|---|---|---|
| 9B-Base SFT, v2 data | 0.7171 | - | 0.7345 | - |
| **27B SFT, v3_clean data** | **0.6786** | +0.0362 [+0.0341, +0.0379] | **0.6954** | +0.0374 [+0.0359, +0.0388] |
| 27B, no SFT | 0.8935 | -0.2107 [-0.2227, -0.1980] | 0.8926 | -0.2006 [-0.2133, -0.1880] |

452 steps, 9.4 h on an A100, peak 63 GB. The 27B also differs from the 9B in data (v3_clean), the header fix and
precision (bf16 against 4-bit), so the gain is not purely model size. The 27B start point is post-trained; no 27B base
model is public.

4B pilots, 20% of the data, gain vs v2:

| Training set | val | prospective |
|---|---|---|
| v3_clean (no quote tweets) | -0.0014 [-0.0020, -0.0009] | -0.0002 [-0.0009, +0.0005] |
| v3_full (+ Truth Social days) | -0.0026 [-0.0034, -0.0017] | -0.0035 [-0.0043, -0.0028] |

Neither data change helped on speeches. Truth Social days made them worse. v3_clean was used for the 27B because the
script's rule keeps it unless it is clearly worse on prospective. That rule reads the prospective set, so the set is
not untouched for this choice; the effect is tiny next to the 27B gain.

## Fixed

| ID | Problem | Where | Confidence | Fix |
|---|---|---|---|---|
| F1 | Arm C2 crashed on its first real update: tokens generated under `inference_mode` were reused in backprop. C2 is on by default, so TTT, EM and ensembling never ran. | `rl/arm_c_keywords.py` | Ran (tiny model) | PR #1 |
| F2 | C2 trained the **base** model: activating `kw_grpo` alone switches the SFT adapter off. | `rl/arm_c_keywords.py` | Ran (tiny model) | same |
| F3 | The EM stage passed `--model 9b_base`; the parser only accepts `9b-base`. | `rl/run_post_stage4.py` | Ran | same |
| F4 | The verdict is written as `best_run` but was read as `best_run_name`, so `V2_hybrid_4r4rl` was always used. | `rl/run_post_stage4.py` | Ran | same |
| F5 | Only 12 of 40 chronological val states had a dynamic pool; the rest were dropped silently. | `rl/dynamic_retrieval.py` | Ran | same |
| F6 | TTT and ensemble scoring cut the prompt after appending `[TRUMP]: `, so long headers lost the tag. | `eval/causal_ttt.py`, `eval/screen_and_ensemble.py` | Read | PR #2 |
| F7 | Headers over the cap lost their **newest** posts and closing tag, because posts are stored oldest first. | `training/sft_lora.py` | Ran | same |
| O2 | Late US speeches get the next UTC date, so same-evening news, documents and speeches counted as "prior day" and passed the audit. | `rl/candidates*.py`, `rl/dynamic_retrieval.py` | Ran | PR #4 |
| O3 | The RL prompt differed from SFT: other speakers removed, line breaks flattened, an extra space token before the target. | `rl/states.py`, `rl/reward.py` | Ran | PR #4 |

**F7 reach (Estimate):** from file sizes, Truth Social-era headers average about 2,000 tokens against
the 1,536 cap, so this probably affected many training headers in the 9B run. The reported 107-doc val
BPB (0.71511) used the old truncation, so it is not strictly comparable with val BPB from fixed code.
The 40-doc protocol does not truncate headers and is unaffected.

## Open: affects conclusions

| ID | Problem | Where | Confidence | Suggested fix |
|---|---|---|---|---|
| ~~O1~~ (fixed, PR #5) | `rl_val_historical` comes from `sft_train_v2`, so the 9B was trained on those speeches. This covers all three era buckets in the gate. `rl_train` rewards have the same problem. | `rl/states.py` | Read | Hold them out of SFT, or gate only on speeches after 2025-10-31 |
| O3b | News, White House and prior-speech source tags never appeared in SFT headers. This is what remains of O3 after PR #4. | `rl/reward.py` | Read | Train on such headers (EM stage) before relying on those sources |
| ~~O4~~ (fixed, PR #5) | No baseline uses the real SFT header size (up to 20 posts); only k=4 and k=8. | `rl/eval.py` | Read | Add `most_recent_k20` |
| O5 | The singleton kill test is close to automatic: the most recent post is in the pool, so best minus recent is never negative. | `rl/reward.py` | Read | Choose the item on half of the target and score it on the other half |
| O6 | The scorer shows the header only in the first 8K window; training repeats it in every window. Probably understates the header gain (~0.003 BPB). | `eval/replay.py`, `eval/eval_slice_head_to_head.py` | Read | Repeat the capped header per window, then re-score every model |
| O7 | Next-word probes are lowercased with punctuation removed, unlike SFT data. | `baselines/frontier.py` | Ran | Cut the prefix from the raw text |
| O8 | Local models are scored on the first token of a word; API models on whole words. | `eval/eval_slice_head_to_head.py` | Read | Decode whole words for local models |
| O9 | Keyword tasks are sampled about 50/50, so Brier and ECE do not reflect real mention rates. They also use v1 headers and a 1,200-character prefix. | `data/keyword_tasks.py` | Ran | Also report a naturally distributed set built from v2 |
| O10 | `TITLE:` is in every header, and archive titles can describe what was said. | `data/build_corpus.py` | Read | Ablate titles or replace them with pre-event information |
| O11 | Notebook 03's five-arm table puts Arm 4b **val** scores beside other arms' **test** scores. | `notebooks/03_rl_context_and_brier.ipynb` | Read | Score every arm on one split |

## Open: training and RL quality

| ID | Problem | Where | Confidence | Suggested fix |
|---|---|---|---|---|
| O12 | Recency weighting was chosen before the gradient-accumulation fix, on one seed, with a 0.0014 BPB gap. | step 3 pilots | Ran | Rerun on/off with fixed code |
| O13 | The policy query (up to 384 words) plus item can exceed 512 tokens; truncation cuts the end, which is the latest speech. | `rl/policy.py`, `rl/policy_v2.py` | Read | Truncate the query from the left |
| O14 | Subsets are sampled under one dropout mask and scored under another. | `rl/train_grpo.py`, `rl/train_grpo_v2.py` | Read | Turn dropout off for both |
| O15 | Hybrid warm-start uses gains over an empty context, not over the anchored posts. | `rl/train_grpo_v2.py` | Read | Recompute gains with the anchor included |
| O16 | Val picks the checkpoint and is then reported, on about 80 states. | `rl/train_grpo*.py` | Read | Separate selection and reporting sets |
| O17 | C2's log-prob average includes padding after EOS, its "KL" is a squared log-prob difference, and C1 and C2 are gated on different test subsets (1,200 vs 300). | `rl/arm_c_keywords.py` | Read | Mask after EOS; use one shared test set |
| O18 | Arm C "historical rates" come from the balanced task sample, not real mention rates. | `rl/arm_c_keywords.py` | Ran | Count mentions over full speeches |
| O19 | `engagement_z` uses final like counts, which were not known at speech time. | `data/fetch_news_and_dcpd_context.py` | Read | Drop the feature or describe it as non-causal |
| O20 | Undated speeches are stored as `T00:00:00Z`, so the notebook 02 retriever can return one from later the same day. | `baselines/retrieval.py` | Ran | Use `has_exact_time` |
| O21 | Quote tweets (`"@user: ...`) are not filtered, so other people's words are trained as Trump's. | `data/clean_dedup.py` | Ran (prevalence unknown) | Filter or mask the quoted part |
| O22 | News conferences without an opening speaker label start as `TRUMP`. | `data/build_v2_corpus.py` | Ran (few docs) | Default to `OTHER`, as for interviews |
| O23 | On resume, history and elapsed time restart and RNG state is not restored. The reported runs were not resumed. | `training/sft_lora.py` | Read | Restore all three |

## Next-word benchmark against GPT models (2026-12-25)

1,000 fixed questions from 298 speeches, 2026-03-03 to 2026-10-25. Every model sees the same context: the
event header, the 5 newest posts and the last 1,500 characters. Whole-word scoring, 95% CI by speech.

| Model | Questions | Top-1 | Top-5 | 9B SFT minus model, top-1, same questions |
|---|---|---|---|---|
| 9B SFT | 1,000 | 46.8% | 73.2% | reference |
| GPT-6.2 Sol, low reasoning | 952 | 46.8% | 72.0% | -0.3 points [-3.0, +2.8] |
| GPT-5.4 | 280 | 38.2% | 60.4% | +7.5 points [+2.1, +12.9] |
| GPT-5.4-mini | 1,000 | 30.2% | 53.3% | +16.6 points [+13.6, +19.5] |
| n-gram | 1,000 | 22.6% | 41.2% | +24.2 points [+21.1, +27.5] |

GPT-5.4 stopped at its 250,000-token cap (247,890 used); mini used 886,839. This replaces the old
24-question comparison.

**The 9B ties GPT-6.2 Sol; it does not beat it.** Sol's knowledge cutoff is 1 June 2026, inside the test period,
but it is also level on speeches from that date on: -0.4 points [-4.1, +3.1] on 667 questions. Sol stopped at its
dollar cap ($1.86 of $1.90) and used about 22 output tokens per question. So say "clearly better than GPT-5.4,
level with GPT-6.2 Sol", not "beats frontier models".

Limits: GPT-5.4 ran without reasoning, Sol was not tried at higher effort, the untuned 9B was not asked these
questions, and the 27B still needs an A100 or G4. Files: `outputs/eval/frontier_v2` on Drive.

## Claims to soften in the README and progress log

All figures are from `results/`.

- **Keyword forecasting:** a recency-weighted frequency baseline scores Brier **0.2243** on the same 400
  tasks, ahead of the 9B SFT stacker (0.2294) and the 9B base stacker (0.2318). No CI was computed.
- **"Beats GPT-5.4" next-word:** 14 vs 13 correct out of 24, and the untrained 9B base gets the same
  58.3% / 79.2%, so this does not show an SFT effect.
- **Arm A v1:** it failed its own gate, and the verdict file says to stop RL. On prospective data,
  embedding k=8 matches or beats the best RL policy for the 9B (0.74174 vs 0.74186) and v1 4B (0.76272
  vs 0.76296). On 9B val, random k=8 (0.75234) beats most-recent k=8 (0.75293).
- **"+38% oracle ceiling":** the v1 oracle was ranked by the 4B and the v2 oracle by the 9B.
- **"Locked" prospective set:** it has been evaluated repeatedly. Treat it as a dev set.
- **"Confirmed zero contamination":** based on 3 documents per bucket.
- **Small samples:** val rallies are 4 speeches; the 2016-2019 RL gain uses 15 states from 10 speeches.
- **9B vs v1 4B is not a size comparison:** data, starting checkpoint and precision all differ.
- **`models/README.md`** lists v1 4B as 4-bit; its `run_config.json` says bf16.

## Checked and found fine

Loss masking, overlap masking, token-weighted gradient accumulation, the chronological split, header
post causality (posts are strictly before 00:00 UTC), the Plackett-Luce log-probability, the
speech-level bootstrap, and the Brier/ECE/BPB metric code.

The test suite passes, but the 7 leakage tests skip without the corpus, and they only cover v1 files.

## Suggested order

1. Merge PR #1, PR #2 and PR #4, then update the copy of the code on Drive (Colab runs that one).
2. Move the old `data/rl_v2` folder aside and rebuild it. Old RL scores, singleton gains and policies
   are not comparable with, or valid for, the new states.
3. Rerun RL baselines only, adding k=20 (O4). Continue RL only if it can clearly beat embedding
   retrieval. Read the historical buckets with care until O1 is fixed.
4. Fix O6 and re-score the existing models. No retraining is needed.
5. Rerun the 20% 4B pilot with fixed headers, recency on and off (O12), before another 9B run.
