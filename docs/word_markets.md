# Word markets: does betting change what he says, and can we forecast it?

Polymarket and Kalshi let people bet on whether Trump says a given word in a given speech. Elkobi and Karell
(*How Prediction Markets Influence Politics*) find that listed words become more likely in the covered speech, and read
this as an effect of the betting. This page tests that reading, then compares our forecasts with market prices.

## Data

- 23,163 settled or open contracts on Trump's words (Kalshi 13,444, Polymarket 9,719), June 2024 to December 2026.
- 325 market events match one of 229 official transcripts. On those, the transcript gives the same answer as the
  platform's settlement for 97.2% of 8,047 contracts. Match rule: score at least 1.0 and agreement at least 0.8.
- Monthly, nickname, company, country and Truth Social markets are left out: they do not belong to one speech.

## 1. The effect is real as a pattern

Listed word against a control form that does not settle the contract (*tariff* / *tariffed*), covered speech against 14
earlier periods, in percentage points with 95% intervals that resample speeches:

| | words | change against control | also against other speeches of the day |
|---|---|---|---|
| All listings | 883 | +17.8 [13.1, 22.1] | +23.6 [17.5, 29.6] |
| First listing of each word | 220 | +25.2 [16.1, 33.7] | +31.6 [19.6, 44.9] |
| Unlisted words picked by our listing rule, same speeches | 1,995 | +1.9 [-0.5, 4.2] | +4.7 [0.8, 8.4] |
| Words picked by the rule in 2017-2020, before such markets | 3,606 | +0.6 [-0.9, 2.2] | +2.6 [0.4, 4.7] |

The paper reports +27.1 for its other-form control, so this replicates. The rule (AUC 0.90 on held-out speeches, using only
what was known before the speech) does **not** reproduce the jump in years without markets. Our first guess, that choosing
timely words explains the effect by itself, is not supported by this test.

Within one speech, listed words are said 12.5 points [11.0, 14.1] more often than unlisted words with the same forecast
(50.6% against 38.2%; 6,721 words, 229 speeches). In the day's other speeches the same words show +1.0 [-0.5, 2.4].

## 2. Why? The details fit "the words belong to the event" better than "he says them because of the bets"

| If he said words to settle bets ... | What we see |
|---|---|
| ... one mention is enough, so single mentions should rise | Exactly one mention: +0.6 [-0.4, 1.7]. Five or more: +4.5 [3.6, 5.4] |
| ... a said word would more often be said just once | 29.7% in covered speeches, 35.2% for the same words in similar uncovered ones: -5.5 [-7.8, -3.3] |
| ... "Iran 5+ times" would end just above five more often than just below | Just made it: 44.4%, against 46.0% at made-up thresholds: -1.6 [-10.5, 7.6]. Only 207 contracts are close enough, so this test is weak |
| ... more money should mean a larger effect | Within a speech, ten times the money: -2.3 [-4.9, 0.2] |

Two results do not fit the simple story, and stay open:

- Rallies show no excess during the 2024 campaign (-1.5 [-5.1, 2.0], 37 speeches) and a clear one during the presidency
  (+11.3 [8.4, 14.3], 32 speeches). That could mean that he or his staff learned about the markets, or that the people
  who write the lists got better at it.
- Listed words are chosen by people who know more about the event than our forecast does. The 12.5 points are therefore an
  upper limit for any effect of betting, not an estimate of it.

A direct check is under way: speeches simulated by a model that knows the event but nothing about the bets. If it also
prefers the listed words, that share of the excess is only about the event.

## 3. Forecasts against prices

*Filled in after the run with titles that were public before the event.*

## Mistakes caught on the way

- Kalshi's historical address answers in dollars, its live address in cents. The first benchmark run divided 12,627
  markets by 100 and showed a large false gain over the price. Fixed in `pull._dollars`, with a test.
- Transcript titles are written after the event. Everything compared with prices uses the market's own title.

## Run it

`notebooks/07_word_markets.ipynb` (no GPU), or `bash scripts/run_markets.sh fresh|listing|why|bench`.
