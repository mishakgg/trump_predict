# Gated context encoder and credit for a search agent

Code: `src/slf/bridge/`. Run: `notebooks/05_gated_context_encoder.ipynb`. Status: built and tested on
CPU with a tiny random Qwen3.5. The first
Colab run finished `headroom` and then ran out of memory in training (fixed by recomputing layers).

## Why this, given the negative selector results

`CODE_REVIEW_2026-12-23.md` found that no selector beats the plain header on held-out speeches. This
pilot changes what was left untested instead of repeating it:

| | Selector work | This pilot |
|---|---|---|
| Target | next 384 tokens of a speech | one Truth Social post, with no text before it |
| Context the forecaster was trained to read | posts only | posts, news, White House documents, speeches |
| Items per target | 8 short snippets | about 40, plus a learned weight for each |

About 12,700 Truth Social posts up to Oct 2025 were never SFT targets for the v1 4B forecaster.

## Encoder

Each item passes through a frozen sentence encoder and becomes 8 vectors with source and age. A gate
in (0, 1) weights it. Four cross-attention layers feed the items into the frozen forecaster. Layer
gates start at 0, so the model starts out identical to the SFT model.

Attention scores are cosines with a capped temperature next to a fixed null slot. This is needed for
the credits: with ordinary attention, training sharpened the scores until path credits missed 97% of
the gain in the toy world. With the cap they miss 4%, and the encoder also fits better.

**Leakage rule:** an item is usable only after its `avail` time. Posts: one hour after posting. Dated
items: midnight US Eastern at the end of their date. Near-copies of recent posts are not targets.
Wikipedia headlines can be edited after their date, which this rule cannot see.

**Splits:** encoder training to Jun 2025, agent Jul-Oct 2025, val Nov 2025 - 9 Feb 2026, test from
3 Mar 2026. The test period has been used in earlier experiments, so it is not an untouched test set.

## Gates

1. `headroom`: does context as plain text help on posts at all? Informative, does not stop the run.
2. `eval`: on val, the encoder must beat **no context** and a **placebo** (same parameters, trained on
   contexts from unrelated times) and **16 recent posts as plain text**, each with a 95% CI above 0. Otherwise the RL
   stage does not start. The third condition was added on 2026-12-25, after `headroom` and before any encoder result.
3. For practical value it must also beat `posts + placebo` when recent posts are in the header.

## Headroom on val posts (v1 4B, 500 posts, plain-text context, no training)

| Context | BPB | Gain over none |
|---|---|---|
| none | 1.0083 | - |
| 8 recent posts | 0.9883 | +0.0200 [+0.0131, +0.0274] |
| news only | 1.0181 | -0.0098 [-0.0114, -0.0085] |
| White House documents only | 1.0195 | -0.0113 [-0.0131, -0.0097] |
| speech excerpts only | 1.0256 | -0.0173 [-0.0192, -0.0157] |
| all sources, including 16 posts | 0.9668 | +0.0415 [+0.0299, +0.0546] |
| all sources, wrong dates | 0.9968 | +0.0115 [+0.0068, +0.0163] |

Correctly dated context beats wrong-date context by +0.0300 [+0.0195, +0.0421], so context matters far more for posts
than it did for speeches. The gain over 8 posts comes from more posts, not from news: 16 posts alone reach 0.9640, better
than the 0.9668 of the same 16 posts plus all other sources (`sources` stage).

| Added to 16 posts | Gain over 16 posts alone |
|---|---|
| news | -0.0003 [-0.0010, +0.0004] |
| White House documents | -0.0022 [-0.0028, -0.0016] |
| speech excerpts | -0.0036 [-0.0048, -0.0025] |
| all three | -0.0028 [-0.0040, -0.0017] |

The v1 4B was never trained to read these sources as text, so this does not rule out that the encoder can use them.

## Credit rules for the search agent

The agent runs up to 6 searches (source x lookback x newest/similar) or stops. All methods get the
same number of forecaster passes. A backward pass counts as two.

| Method | Credit for a search | Known work |
|---|---|---|
| `group` | episode gain minus group mean | GRPO without per-group std |
| `turn_gain` | exact gain when it was run | IGPO (arXiv 2510.14967) |
| `gate_path` | integrated gradients over the gates | same equation as InMem (arXiv 2612.28931), there for selection without RL |
| `gate_sweep` | exact gain, plus an estimate for every search NOT run | combination not found so far; needs a proper search |

`gate_path` is biased for whole searches: later searches change the credit of earlier ones. Fixing
that by integrating search by search gives each search exactly its turn gain, so for an agent that
acts one search at a time it adds cost and nothing else. It is kept as a baseline.

`gate_sweep` uses the gates for what turn gains cannot do. With candidate gates at 0, one backward
pass gives a first-order value for all 16 searches at a state. They enter as an action-dependent
control variate (as in Q-Prop), and the exact turn gain corrects the search that was run, so poor
estimates add noise but no bias (apart from the clipping of extreme advantages).

## Toy results (`results/bridge_toy/two_causes.json`)

Tiny random Qwen3.5; a post depends on yesterday's news and yesterday's official document, everything
else is a distractor. Best return needs two searches. 3 seeds, return after 8,000 forecaster passes:

| Method | Return (mean, sd over seeds) | Updates |
|---|---|---|
| random search | 3.70 | - |
| `group` | **4.88** (0.04) | 152 |
| `turn_gain` | 4.80 (0.04) | 74 |
| `gate_sweep` | 4.74 (0.04) | 20 |
| `gate_path` | 4.46 (0.49) | 10 |

The simplest method wins at equal compute. `gate_sweep` learns most per update but each update costs
more. The toy has large, clean rewards; whether lower variance pays off with the small, noisy gains of
real posts is what the pilot measures.

Credits compared with exact Shapley values (20 examples): path with 8 points r = 0.83, sum error 4%;
a single gradient r = 0.39, sum error 101%; removing one item at a time r = 0.90, sum error 55%.
