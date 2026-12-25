# Trump markets that are not about single words

Pulled on 25 December 2026. Code: `scripts/survey_trump_actions.py`, `src/slf/markets/actions.py`. Numbers: `results/level_up/trump_action_markets.json`.

- **Prices run a little high.** A week before the deadline the average price was 18.6% and 15.8% happened (+2.8 points [1.4, 4.2], 1,805 contracts, 605 events).
- **Only in thin markets.** In events with several answers and under $10k traded the gap is +7.6 points [4.3, 10.9]. Over $100k it is -2.5 [-6.3, 0.4]. Plain yes-or-no questions show none (-0.2 [-2.4, 1.8]).
- **How often he mentions a topic adds nothing** once the price is corrected: +0.0001 Brier [-0.0007, 0.0008].
- **Closest fit to the speaker models:** "Who will Trump publicly insult / praise by ...?", 39 events and 636 settled contracts. Topic-word counts do not help there either (-0.0032 [-0.0100, 0.0048]); a detector of insults and praise by name is untested.

The price is read at a moment fixed in advance and the deadline must have passed. Counting back from the real closing time would leak the answer, because a market closes early exactly when the thing happens. The split by money traded was chosen after the first result, and the cost of buying and selling is not subtracted.
