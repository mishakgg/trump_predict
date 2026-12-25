# Extensions: where the models gain, who they know, and what mixing adds

All numbers come from saved token losses, one file per speech, on the prospective test speeches (150 of them, evenly
spaced, 720,301 tokens of Trump). Intervals are 95% and resample whole speeches. The runs used an L4 GPU with 4-bit
weights for every model, so compare arms on this page with each other, not with the full-precision tables elsewhere.

## Recent posts help where he brings something up for the first time

Each speech is scored three times: with its own header, with the posts removed (`no_posts`), and with posts from another
speech at least 60 days away (`wrong_date`). The word classes were fixed before any gain was seen.

| Gain of the right posts, bits per byte | over no posts | over posts of the wrong date |
|---|---|---|
| 27B | 0.0020 [0.0017, 0.0024] | 0.0013 [0.0010, 0.0017] |
| 9B | 0.0017 [0.0014, 0.0020] | 0.0013 [0.0010, 0.0016] |

That is about 0.3% of the loss: real, but small. It is not spread evenly. Gain over `no_posts` for the 27B, in bits per token:

| | first mention in the speech | later mentions |
|---|---|---|
| Places | 0.140 [0.098, 0.186] | 0.012 [0.002, 0.024] |
| People and organisations | 0.065 [0.045, 0.086] | 0.005 [-0.003, 0.014] |
| Other nouns | 0.042 [0.033, 0.051] | 0.006 [0.002, 0.009] |
| Other content words | 0.020 [0.016, 0.025] | 0.004 [0.002, 0.006] |
| Numbers | 0.014 [0.007, 0.023] | 0.007 [0.002, 0.013] |
| Function words | 0.019 [0.014, 0.025] | 0.003 [0.003, 0.004] |

First mentions are 16% of the tokens and carry 64% of the gain (59% for the 9B). The same pattern holds against
`wrong_date` (63% and 59%), so it comes from posts of the right days and not from having any posts at all. Once a topic is
open, the speech itself tells the model more than the posts do.

A small negative result: posts make the 9B slightly worse at the first stage note of a speech (-0.016 [-0.027, -0.005]).

## Tuning taught the model Trump, not speeches in general

Change in bits per byte from tuning the 9B, scored without posts:

| | gain from tuning | speeches |
|---|---|---|
| Trump | +0.077 [0.075, 0.079] | 150 |
| Other people in the same transcripts | -0.005 [-0.008, -0.001] | 120 |
| Biden | -0.021 [-0.025, -0.017] | 120 |

None of the gain carries over to Biden or to the reporters and officials who speak at the same events.

## Did he say it? A quote check

Score of a passage: how many bits tuning saves on it. AUC is the chance that a Trump passage scores above another one.
The baseline is a letter-pattern classifier trained on earlier Trump and Biden speeches; our score sees no other speaker.

| Passage | against Biden: ours | baseline | against others at the same events: ours | baseline |
|---|---|---|---|---|
| 15 tokens | 0.833 [0.821, 0.847] | 0.839 [0.824, 0.854] | 0.804 [0.788, 0.821] | 0.755 [0.735, 0.774] |
| 30 tokens | 0.889 [0.877, 0.899] | 0.906 [0.893, 0.918] | 0.863 [0.845, 0.879] | 0.804 [0.781, 0.825] |
| 60 tokens | 0.932 [0.923, 0.942] | 0.959 [0.950, 0.967] | 0.913 [0.891, 0.931] | 0.856 [0.833, 0.877] |
| 120 tokens | 0.962 [0.955, 0.969] | 0.982 [0.975, 0.987] | 0.931 [0.902, 0.955] | 0.888 [0.859, 0.913] |
| 240 tokens | 0.985 [0.980, 0.990] | 0.993 [0.987, 0.997] | 0.950 [0.907, 0.980] | 0.920 [0.885, 0.948] |

- Against Biden, whom the baseline was trained on, the simple baseline is as good or better.
- Against people it has never seen, in the same rooms and on the same topics, our score is better up to 60 tokens. At 120
  and 240 tokens the intervals overlap. A baseline trained on such speakers would be a harder rival; we have not built one.
- The untuned model matters: the tuned model's probability alone reaches only 0.62 to 0.82.
- This says how well a passage *sounds* like him. It is not proof that he said it, and it has not been tested against
  people or models who imitate him on purpose.

## Mixing models and a phrase memory: better, with no new training

A mixture needs only the probability each model gave to the token that was said. The phrase memory counts which token
followed the same last 1-16 tokens in his earlier speeches. "Frozen" memory holds the training speeches; "live" memory
also holds every speech from before the test speech's day. Weights were fitted on 60 validation speeches and tested on the
150 test speeches.

| | bits per byte | gain over the 27B alone |
|---|---|---|
| 27B | 0.6961 | |
| 9B | 0.7290 | -0.0329 [-0.0336, -0.0321] |
| 27B + frozen memory | 0.6957 | +0.0004 [0.0003, 0.0005] |
| 27B + live memory | 0.6934 | +0.0027 [0.0019, 0.0036] |
| 27B + 9B | 0.6917 | +0.0044 [0.0042, 0.0045] |
| 27B + 9B + live memory | **0.6896** | **+0.0065 [0.0057, 0.0073]** |

- Adding the much weaker 9B (weight 0.22) helps twice as much as recent posts do (0.0020).
- Counting phrases from the training speeches adds almost nothing: the 27B already knows them. What helps is speeches given
  since training.
- Not a leak: no test speech shares more than 3% of its 12-word phrases with any single earlier speech. The closest pairs
  are campaign rallies a few days apart.
- Live memory assumes that yesterday's transcript is available today. Official transcripts take about two months, so real
  use needs a faster source.
- The gain is 0.9% of the loss. It has not been tested on word forecasts.
