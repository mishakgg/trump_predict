# Word markets: does betting change what he says, and can we forecast it?

Polymarket and Kalshi let people bet on whether Trump says a given word in a given speech. Elkobi and Karell
(*How Prediction Markets Influence Politics*) find that listed words become more likely in the covered speech, and read
this as an effect of the betting. This page tests that reading, then compares our forecasts with market prices.

**In short:** the jump is real, but guests and officials at the same events, whose words settle no contract here, show it as
much as he does. The simplest reading is that the words belong to the event. And no forecast of ours beats the price.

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

Within one speech, listed words are said 12.5 points [11.0, 14.0] more often than unlisted words with the same forecast
(50.6% against 38.2%; 6,722 words, 229 speeches). In the day's other speeches the same words show +1.0 [-0.4, 2.2].

## 2. Why? Most likely because the words belong to the event

Two stories can explain the jump: the listed words fit the event, or he says them because people bet on them. Each test
below was chosen because the two stories predict different things.

### Guests, whose words settle no contract, say the listed words more, too

Contracts pay on what *he* says. If he said words for the bets, the jump would be his alone. So we ask how much more often
listed words come up in his speech, and in the speech of the other people at the same event. Both are measured as the
chance that 300 words of theirs contain the word, against unlisted words with the same forecast and against the 14 events
before (112 events, 3,247 words; points, 95% intervals over events).

| | 150 words | 300 words | 600 words |
|---|---|---|---|
| Trump | +0.9 [0.6, 1.2] | **+1.7 [1.3, 2.2]** | +3.7 [2.8, 4.6] |
| Guests and officials (turns of 40 words or more) | +1.2 [0.7, 1.7] | **+2.2 [1.5, 3.1]** | +4.3 [2.7, 6.0] |
| Mostly reporters (shorter turns) | +0.3 [-0.5, 1.1] | +1.6 [-0.0, 3.3] | +4.9 [1.5, 8.8] |
| Trump minus guests | -0.4 [-0.9, 0.1] | -0.7 [-1.4, 0.0] | -1.0 [-2.2, 0.4] |
| Trump minus all others | +0.4 [-0.0, 0.8] | +0.4 [-0.3, 1.1] | +0.4 [-0.9, 1.7] |

Word for word, guests show at least as large a jump as he does. Elkobi and Karell expect reporters to pick up listed words,
so reporters cannot decide between the stories; guests and officials can. They are not only echoing him: counting only
mentions made before his first one, their jump is still +1.0 [0.5, 1.4]. By that count he is ahead of them (his mentions
before their first one: +1.8 [1.4, 2.2]; difference +0.8 [0.1, 1.4]). He usually opens the event and speaks longest, which
favours him there, so we do not read this as an effect of betting, but it is the one number that points that way.

![Who says the listed words](../results/figures/04_who_says_listed_words.png)

### Other predictions of the betting story fail as well

| If he said words for the bets ... | What we see |
|---|---|
| ... words need time to reach him, so late additions should gain less | Added 6 hours after the first words of a list or later, against the first words of the same list: +1.8 [-1.9, 5.4] |
| ... he would learn which words keep coming back, so they should gain more | The opposite. Never listed before: +24.7 [21.2, 28.0]. Listed for 20 or more earlier speeches: +7.9 [5.7, 10.0]. Within a speech: -8.2 [-10.5, -6.1] per tenfold earlier listings |
| ... one mention is enough, so single mentions should rise | Exactly one mention: +0.4 [-0.6, 1.5]. Five or more: +4.7 [3.8, 5.6] |
| ... a said word would more often be said just once | 29.7% in covered speeches, 35.2% for the same words in similar uncovered ones: -5.5 [-7.8, -3.3] |
| ... "Iran 5+ times" would end just above five more often than just below | Just made it: 44.4%, against 46.0% at made-up thresholds: -1.6 [-10.5, 7.6]. Only 207 contracts are close enough, so this test is weak |
| ... more money should mean a larger effect | Within a speech, ten times the money: -2.3 [-4.9, 0.2] |

### The rally puzzle was mostly our forecast

With the forecast as yardstick, listed words showed no excess at 2024 campaign rallies (-1.5 [-5.1, 2.0]) but a clear one at
rallies as president (+11.3 [8.4, 14.3]). That looked like learning. Matched instead on how often he used each word at his
last 14 rallies, both periods show it: campaign +6.7 [3.0, 10.5] (389 words), presidency +10.1 [7.1, 12.8] (1,073 words).

### What this does and does not show

- The jump is real, and choosing timely words from public signals does not reproduce it. But whoever writes the lists knows
  the event: its guests, its topic, its news. That is the simplest explanation for a jump that shows up equally in people
  whose words settle nothing.
- It does not prove that betting never changes a word. At 300 words, a difference between him and all others of up to 1.1
  points remains possible. The guest test covers events with guests, so not rallies or solo speeches.
- A further check is open: speeches simulated by a model that knows the event but nothing about the bets.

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

`notebooks/07_word_markets.ipynb` (no GPU), or `bash scripts/run_markets.sh fresh|listing|why|bench`, then
`bash scripts/run_cpu_checks.sh controls` for the tests with guests, late words and past rallies.
