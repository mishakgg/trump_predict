# RL Pilot Plan: Context Selection for Speaker-Specific Speech Forecasting

Project: `trump_predict` (speaker-language-forecasting)
Status: planned to run while the 9B-Base SFT (step 4) trains
Goal of the pilot: **decide which RL formalization, if any, is worth a full run.** These are not final results.

---

## 1. Why RL here, and where it does not belong

SFT with cross-entropy already directly minimizes log loss, a proper scoring rule. So RL should not touch the forecaster's next-token distribution. Doing that would sharpen probabilities and damage calibration (RQ4).

RL is useful only where there is **a decision with no supervised target**. In this project that decision is:

> At checkpoint *t* in a speech, which pieces of available, strictly pre-speech context should the forecaster read?

There is no labelled "correct set of posts", but there is an exact, dense, free reward: how much the chosen context improves the frozen forecaster's likelihood of what Trump actually says next.

This setup has three properties that make it a good pilot:

- The forecaster stays **frozen**, so calibration and the SFT results are untouched.
- The reward is **dense and verifiable**: one forward pass per sampled selection.
- It answers **RQ3** directly: which recent written posts actually preview spoken content, beyond simple recency.

---

## 2. Arms

| Arm | What is learned | Reward | Priority |
|---|---|---|---|
| **A. Context selection over archives** | A small policy picks *k* items from a candidate pool built from your own time-stamped archives | Δ log-likelihood of the next real segment under the frozen forecaster | **Main pilot** |
| **B. Frontier gatherer + learned selector** | Same policy as A; the candidate pool is built by a frontier model querying the same archives | Same as A | Only if A passes |
| **C. Reason, then forecast keywords** | The forecaster (LoRA) writes a short rationale, then probabilities for K keywords | Negative Brier score once the speech resolves | Only if compute remains |

**Not piloted:** RL on continuations with a ROUGE or BERTScore reward. It optimizes point forecasts at the cost of calibration, and minimum Bayes risk decoding gets most of the gain without training.

---

## 3. Shared setup

### 3.1 Frozen forecaster

- **Pilot:** the 4B-Base pilot adapter from step 3 (recency-weighted, token-weighted gradient accumulation, 4-bit). It's cheap to score with, and pilots only need to *rank* designs.
- **Confirmation:** re-run the winning configuration's evaluation with the 9B-Base adapter once step 4 finishes.

### 3.2 Splits

| Split | Use | Rule |
|---|---|---|
| Train speeches (~200 rallies sampled from the train split) | RL training states | Rallies only, so the pilot matches the evaluation genre |
| Val docs (107) | Configuration choice, early stopping | Allowed for decisions |
| Prospective docs (299) | Final evaluation only | **Never used for any pilot decision** |

### 3.3 States (checkpoints)

A **state** is one point inside one speech:

```
state = (speech_id, date, location, event_type,
         prefix_tokens,      # speech text before checkpoint t
         target_tokens,      # next segment of real speech
         candidate_ids)      # pool of eligible context items
```

- Checkpoints every ~800 tokens of speech, skipping the first 400 tokens. That gives about 8–10 states per speech.
- **Prefix:** truncated to the last 2,048 tokens for the pilot, which keeps scoring cheap. The full 6K version is a later ablation.
- **Target:** the next 384 tokens, the segment the reward is measured on.
- About 200 speeches × 8 states ≈ **1,600 training states**.

### 3.4 Candidate items

Each item is **source text with a timestamp**, never a summary:

```json
{
  "item_id": "ts_2024-10-03_0412",
  "source": "truth_social | twitter_daily | gdelt_headline | prior_speech_excerpt",
  "timestamp": "2024-10-03T22:14:00-04:00",
  "text": "...",
  "n_tokens": 87
}
```

- **Eligibility:** `timestamp < 00:00 local time on the speech date`. This is the same strictly-prior-day rule as the SFT header, so the training and evaluation formats match.
- **Pool size:** 20–40 items per speech. For example: the 25 most recent original posts, plus 5–10 GDELT headlines, plus 3–5 excerpts from earlier speeches in the same state.
- Truncate each item to 160 tokens and deduplicate near-identical items.
- The pool is **per speech**, so it is shared across that speech's checkpoints. What changes between checkpoints is the prefix, so the policy can choose different items as the speech moves through topics.

### 3.5 Prompt format for scoring

Use the same layout as SFT, so the forecaster sees what it was trained on:

```
<date>…</date> <loc>…</loc> <type>rally</type> <genre>speech</genre>
<posts> [selected items, in timestamp order] </posts>
<speech> [prefix] [target ← loss measured here only]
```

Items always go in timestamp order, never in selection order. Otherwise the reward would depend on an ordering the forecaster never saw in training.

---

## 4. Arm A in detail

### 4.1 Reward

For a state *s* and selection *S*:

```
NLL(S) = mean bits-per-byte of target_tokens given header + S + prefix

R(s, S) = NLL(∅) − NLL(S) − λ · tokens(S) / 1000
```

- `NLL(∅)` is the no-posts context. It is computed once per state and cached.
- λ is the token-cost penalty: start at 0 with a fixed *k*, then sweep λ ∈ {0.002, 0.005} if fixed-*k* works.
- Report rewards in **bits per byte**, the same unit as the SFT tables.

The group-relative advantage in §4.3 cancels the `NLL(∅)` term inside each group. It's kept only so rewards are interpretable when you log them.

### 4.2 Policy

The pilot needs a scorer that's cheap to run and quick to train:

- **Model:** a small cross-encoder, 100–400M parameters (any small embedding or reranker model with a linear scoring head).
- **Input per item:** `[metadata] [last 512 tokens of prefix] [SEP] [item text]`, giving a scalar score `s_i`.
- **Initialization:** the pretrained reranker as-is. Optionally warm-start with one pass of supervised regression on the singleton gains from §5, step 3.

Using a LoRA on the 4B with a scoring head is the heavier alternative. Only try it if the small scorer passes the gate but plateaus.

### 4.3 Sampling and the GRPO update

**Subset sampling (Plackett–Luce).** Sample *k* items without replacement in proportion to `exp(s_i / τ)`. The Gumbel top-*k* trick does this in one step:

```python
def sample_subset(scores, k, tau=1.0):
    g = -torch.log(-torch.log(torch.rand_like(scores)))
    order = torch.topk(scores / tau + g, k).indices
    return order

def subset_logprob(scores, order, tau=1.0):
    s = scores / tau
    logp, mask = 0.0, torch.zeros_like(s, dtype=torch.bool)
    for idx in order:
        logp = logp + s[idx] - torch.logsumexp(s.masked_fill(mask, -1e9), 0)
        mask[idx] = True
    return logp
```

This gives an exact log-probability for the sampled subset, which the policy gradient needs.

**GRPO step for one state:**

1. Score all candidates: `scores = policy(state)`.
2. Draw G = 8 subsets.
3. Compute rewards `R_1..R_G` with the frozen forecaster, batched.
4. Advantage: `A_j = (R_j − mean(R)) / (std(R) + 1e-6)`.
5. Loss: `−mean_j(A_j · logp_j) − β_ent · H(softmax(scores))`.

The entropy bonus β_ent ≈ 0.01 prevents early collapse onto one item. No KL term is needed: the policy is a new, small model, not a language model whose output text should stay close to a reference.

**Hyperparameters to start with:** k ∈ {4, 8}, G = 8, τ = 1.0, policy LR 1e-5 (cross-encoder), batch of 16 states per update, 2–3 epochs over the 1,600 states.

### 4.4 Baselines (all with the same frozen forecaster and the same *k*)

| Baseline | What it tests |
|---|---|
| No posts | Whether context helps at all |
| Random *k* | A floor for selection |
| **Most recent *k*** (the current SFT header) | **The bar to beat**: does selection add anything beyond recency? |
| Embedding top-*k* (cosine between the last 512 prefix tokens and each item) | Whether RL beats cheap retrieval |
| Singleton-oracle top-*k* (uses each item's measured gain, so it sees the target) | A rough upper bound; not deployable |

### 4.5 Metrics

- **Primary:** next-segment bpb gain over *most recent k*, on val states. Use a **speech-level bootstrap** for the 95% CI (resample speeches, not states), because states within a speech are correlated.
- **Secondary:**
  - bpb on the full remainder of the speech with the selected context fixed at the checkpoint
  - keyword-mention Brier score using that context
  - mean tokens selected
  - selection latency per checkpoint
- **Diagnostics:**
  - the source mix of selected items (Truth Social, tweets, headlines, speech excerpts)
  - the age of selected items in days
  - the policy entropy over training

### 4.6 Decision gate

Arm A **passes** if, on val:

- the gain over *most recent k* is at least **0.005 bpb**, with the 95% speech-bootstrap CI excluding 0, **and**
- the gain holds in at least two of three year buckets (2016–2019, 2020–2022, 2023–2025).

If it fails, stop RL and record a negative RQ3 result: *recency already captures most of the useful written context.* That is publishable and saves the compute for the downstream evaluation.

---

## 5. Implementation steps

The file layout follows the existing `slf` package.

### Step 1 — Candidate pools (CPU only)
`slf/rl/candidates.py`
- Build a timestamp index over the Truth Social, Twitter-daily, GDELT and speech-excerpt tables.
- For each speech: filter `timestamp < speech_date 00:00 local`, deduplicate, truncate, and write `pools/{speech_id}.jsonl`.
- **Audit:** assert that no item has `timestamp ≥` the speech date, and log the pool sizes. Reuse the same leakage checks as the v2 corpus audit.

### Step 2 — States
`slf/rl/states.py`
- Tokenize each sampled speech with the forecaster's tokenizer.
- Cut checkpoints (§3.3) and write `states/{split}.parquet` with prefix and target token IDs plus the pool reference.

### Step 3 — Reward service and singleton diagnostic
`slf/rl/reward.py`
- `score(state, item_ids) -> bpb`: builds the §3.5 prompt, runs a batched forward pass with no gradients, and returns loss on the target tokens only.
- Cache results keyed by `(state_id, frozenset(item_ids))`.
- **Diagnostic, run before any RL:** on 50 val speeches, compute each item's singleton gain `NLL(∅) − NLL({i})`.
  - **Kill criterion:** if the best singleton gain beats the most recent item's gain by less than ~0.002 bpb on average, selection has little room to help. Stop here.
  - This also gives warm-start labels for the policy and the singleton-oracle baseline.

### Step 4 — Baselines
`slf/rl/eval.py`
- Evaluate no-posts, random-*k*, recent-*k*, embedding-*k* and singleton-oracle-*k* on val states for k ∈ {4, 8}.
- Produce the reference table that every RL run is compared against.

### Step 5 — Policy and GRPO trainer
`slf/rl/policy.py`, `slf/rl/train_grpo.py`
- The cross-encoder scorer (§4.2) with the Plackett–Luce sampler and log-probability (§4.3).
- Training loop: each batch of states → G subsets per state → one batched reward call → GRPO loss.
- Log: mean reward, reward std within groups, policy entropy, selected-source mix, val gain every 200 states.
- Checkpoint the best policy by val gain over recent-*k*.

### Step 6 — Pilot runs
Configurations, each capped at ~10–15 CUs:

| Run | k | λ | Warm start | Purpose |
|---|---|---|---|---|
| A1 | 4 | 0 | none | Smallest working configuration |
| A2 | 8 | 0 | none | Does a larger budget help? |
| A3 | best k | 0 | singleton regression | Does warm-starting speed things up? |
| A4 | variable | 0.005 | best of above | Learn when to select less |

Apply the decision gate (§4.6) after A1–A3. Run A4 only if A passes.

### Step 7 — Confirmation on the 9B
- Freeze the best policy and evaluate it with the **9B-Base adapter** as the forecaster on val.
- Check whether the gain carries over across forecaster sizes. This makes a useful paper result either way.

### Step 8 — Arm B (only if A passes)
`slf/rl/frontier_pool.py`
- Give the frontier model the event metadata and a **search tool over your own BM25 index**, restricted to before the speech date. **No live web search** for historical speeches.
- The model returns **item IDs only**, plus its own ranking. Requiring IDs makes it extract rather than summarize, and lets you re-check every timestamp automatically.
- Cache one pool per speech: `pools_frontier/{speech_id}.jsonl`.
- Retrain the Arm A policy on these pools. Add the **frontier model's own top-*k*** as a baseline. The main comparison is learned selection vs. frontier ranking.
- Optional extra row: the frontier model forecasting the keywords directly with the same items, which separates better information from a better forecaster.

### Step 9 — Arm C (only if compute remains)
- First train a **BCE head** on the frozen SFT model: pooled hidden state at checkpoint *t* → K keyword-mention probabilities. This is cheap and sets the bar.
- Then GRPO on the 4B LoRA: a rationale of at most 128 tokens, then K probabilities. Reward = −mean Brier score over K. A KL penalty to the SFT model with β ≈ 0.05. Same grouped advantages.
- **Keywords:** a fixed list of K = 20–30 terms, chosen from training-split frequency or historical mention-market terms. Label = the term appears in the speech remainder after *t*.
- **Pass only if** it beats BCE head + post-hoc calibrator on both Brier score and ECE.

---

## 6. Compute estimate (pilot, 4B forecaster, L4)

These are rough figures. Measure them on 50 states before committing.

| Item | Forward tokens | Estimate |
|---|---|---|
| Singleton diagnostic (50 speeches × 8 states × ~30 items) | ~12K passes × ~2.6K tokens ≈ 31M | ~1.5–3 h |
| Baselines (val, 5 methods × 2 values of k) | ~8–9K passes ≈ 25M | ~1–2.5 h |
| One GRPO epoch (1,600 states × G=8) | ~12.8K passes × ~3K tokens ≈ 38M | ~2–4 h |
| Full arm (2–3 epochs + val checks) | — | ~6–12 h ≈ **15–30 CUs** |

Ways to stay within the budget:
- Batch the G subsets of one state together.
- Cache rewards for repeated subsets.
- Keep the pilot prefix at 2K tokens.
- Run the singleton diagnostic first so a dead end costs about 3 hours, not a full arm.

The policy's own compute is negligible next to the forecaster's scoring passes.

---

## 7. Risks and how they're handled

| Risk | Mitigation |
|---|---|
| Leakage through same-day posts | Strictly-prior-day filter, the same as the SFT header; automated timestamp assertion on every pool |
| Overfitting the selection to a few speeches | Speech-level bootstrap CIs; per-year breakdown; prospective set untouched |
| The policy collapses to "most recent items" | That would show the gate failing, and it's a valid result. The entropy bonus and source-mix logging make it visible |
| Mismatch between the training format and the scoring format | Same header layout as SFT, items in timestamp order |
| Gains that are only an artifact of the 4B | Confirm with the 9B forecaster (step 7) |
| The frontier model's memory of 2025 events (Arm B) | It only ranks archive item IDs; it never writes context text |

---

## 8. Deliverables

- [ ] Candidate pools plus the leakage audit log
- [ ] Singleton-gain diagnostic plot (gain distribution; best vs. most recent)
- [ ] Baseline table (§4.4) for k = 4 and 8
- [ ] RL pilot table: A1–A4 vs. baselines, with CIs and per-year columns
- [ ] Source and age analysis of selected items (the RQ3 figure)
- [ ] 9B confirmation row
- [ ] A go / no-go decision on Arm B and Arm C, written into `training-plan-v2.md` step 7
