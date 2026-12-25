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

Change from 14 earlier periods to the covered speech, listed word against a control word, in percentage points with 95%
intervals that resample speeches. The two controls are the paper's: another form of the word that does not settle the
contract (*tariff* / *tariffed*), and the word BERT finds most likely in the same sentences.

| | other form | similar word (BERT) |
|---|---|---|
| All listings | +17.8 [13.1, 22.1] (883 words) | +9.2 [7.5, 11.0] (6,824) |
| First listing of each word | +25.2 [16.1, 33.7] (220) | +17.1 [14.1, 20.1] (1,658) |
| Unlisted words picked by our listing rule, same speeches | +1.1 [-1.3, 3.5] (2,002) | -1.2 [-2.5, 0.2] (6,989) |
| Words picked by the rule in 2017-2020, before such markets | -0.8 [-2.5, 0.7] (3,467) | -1.7 [-2.9, -0.5] (9,881) |

Also set against his other speeches of the same day:

| | other form | similar word (BERT) |
|---|---|---|
| All listings | +23.6 [17.5, 29.6] | +9.5 [6.9, 12.0] |
| First listing of each word | +31.6 [19.6, 44.9] | +16.1 [10.8, 21.4] |
| Unlisted words picked by our listing rule, same speeches | +3.9 [0.0, 7.6] | +1.6 [-0.5, 3.8] |
| Words picked by the rule in 2017-2020, before such markets | +2.4 [0.0, 4.5] | +0.1 [-1.4, 1.6] |

The paper reports +25.7 and +27.1 with the other form and +14.0 and +13.1 with the similar word, so both results
replicate. The rule (AUC 0.90 on held-out speeches, using only what was known before the speech) does **not** reproduce the
jump in years without markets, with either control. The draw of 2017-2020 words matters little: five draws give -0.8 to
+1.9 with the other form. Our first guess, that choosing timely words explains the effect by itself, is not supported.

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
  (+11.3 [8.4, 14.3], 32 speeches). The mix of likely and unlikely words does not explain it: at the campaign's mix of
  forecasts the presidency still shows +10.2 [6.4, 14.1]. It could mean that he or his staff learned about the markets, or
  that the people who write the lists got better at it.
- Listed words are chosen by people who know more about the event than our forecast does. The 12.5 points are therefore an
  upper limit for any effect of betting, not an estimate of it.

A direct check is under way: speeches simulated by a model that knows the event but nothing about the bets. If it also
prefers the listed words, that share of the excess is only about the event.

## 3. Forecasts against prices

Brier score (lower is better) on the same contracts. `history` uses only what was public before the event: his past speeches,
posts, the news, and the market's own title. `settled` is how often earlier contracts on the word paid out. A blend joins
these with the price; weights come from earlier months only. The last column resamples events.

| Time before the event | contracts (events) | price | history | settled | best blend against the price |
|---|---|---|---|---|---|
| Midnight before | 4,473 (144) | 0.1733 | 0.2173 | 0.2243 | +0.0018 [-0.0007, 0.0042] |
| 24 hours | 1,317 (30) | 0.1583 | 0.2156 | 0.2069 | -0.0004 [-0.0060, 0.0046] |
| 3 hours | 4,282 (120) | 0.1683 | 0.2245 | 0.2233 | -0.0004 [-0.0025, 0.0017] |
| 1 hour | 4,545 (123) | 0.1651 | 0.2243 | 0.2227 | -0.0001 [-0.0021, 0.0017] |

**Nothing here beats the market price.** Our forecasts alone are far worse than the price, and adding them to it changes
nothing that the data can show. The hint at midnight (+0.0018) also rests on picking the best of three blends. Whether
whole simulated speeches do better is still untested.

`.github/workflows/live_forecasts.yml` writes down a forecast for every open contract each morning and commits it, so the
commit time shows that it came before the event. It starts when this branch is on `main`. Settings:
`configs/live_forecast.json`, fitted on contracts up to October 2026. After the result above, expect it to track the price,
not to beat it; its value is a public record that cannot be tuned afterwards.

## Mistakes caught on the way

- Kalshi's historical address answers in dollars, its live address in cents. The first benchmark run divided 12,627
  markets by 100 and showed a large false gain over the price. Fixed in `pull._dollars`, with a test.
- Transcript titles are written after the event. With them, the midnight blend seemed to improve on the recalibrated price
  (+0.0031 [0.0008, 0.0055]). With the market's own title this becomes +0.0023 [-0.0001, 0.0045], and +0.0016
  [-0.0010, 0.0040] against the raw price. Everything compared with prices now uses the market's own title.

## Run it

`notebooks/07_word_markets.ipynb` (no GPU), or `bash scripts/run_markets.sh fresh|listing|why|bench`.
