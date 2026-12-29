# Public benchmark for deal-in prediction

56,381 questions from 4,000 games (hanchan) between AI players. Each question is a moment at which a player has just
drawn; for each opponent and each tile the player holds, a reading model gives the probability that the opponent can win
on that tile if it is discarded now. The results below are those of Table 12 of the
[tile-reading paper](../paper/tile-reading/paper.md).

## Results

| | Riichi | Open hand, early | Open hand, late |
|---|---|---|---|
| **Information gained relative to the rule table** (bits per 10,000 rows, 99% interval) | | | |
| Our reading model | 115.6 (102.3 to 128.9) | 62.6 (53.5 to 71.6) | 244.2 (225.0 to 263.4) |
| PXR | 118.8 (101.9 to 135.8) | 63.0 (53.4 to 72.6) | 241.8 (220.3 to 263.2) |
| Miai | 107.1 (93.4 to 120.9) | 59.6 (51.0 to 68.3) | 237.8 (218.6 to 256.9) |
| **Rate at which a tile that deals in is rated more dangerous than one that does not, within the same hand; ties count one half** | | | |
| Rule table | 61.5% | 61.0% | 63.8% |
| Our reading model | 65.7% | 69.5% | 74.7% |
| PXR | 66.3% | 71.9% | 76.0% |
| Miai | 65.7% | 69.1% | 74.9% |

The **rule table** says how often an opponent can win on a tile, by suji, kabe and visible copies, counted on human
games ([`rule_table.json`](rule_table.json)). A row is one tile and one opponent. An open hand is early with at most six
discards and late with seven or more. The probabilities of every model are first calibrated in the same way on the games
of 21 December; the games of 22 to 24 December are scored. Hands of opponents that are themselves versions of PXR or
Miai are not scored, so that no program is tested on its own relatives. The games were played after PXR and Miai had
been published; our reading model was trained on human games only.

## Source and licence

The games are ranked game records of **RiichiLab** (<https://riichi.dev>), published under **CC BY 4.0**
(<https://creativecommons.org/licenses/by/4.0/>). All four players at every table are AI bots. The files in this folder
are offered under the same licence.

Changes made:

- four-player games of 21 to 24 December 2026 without disconnections or penalties were taken (1,000 per day), and
  moments in them were chosen by hash (see `riichiaudit.benchmark.build`);
- the other players' starting hands and draws are hidden (written `?`);
- bot names, bot ids and game ids are removed and games are numbered 0 to 3999;
- answer keys computed from the full records, a flag for opponents that are bots of the PXR or Miai families, and the
  answers of our models were added.

## Files

| File | Contents |
|---|---|
| `questions.jsonl.gz` | one question per line: `i` (question number), `seat`, `ev` (the mjai events of the hand (kyoku) that this seat can see, ending with its draw) |
| `key.npz` | the answer key; per question: `truth` [3, 34] (which tiles each opponent would win on), `gen` (bit r: tile already safe against opponent r), `ost` (bit 0: riichi; the rest: number of open melds), `cuts` (opponents' discards so far), `kinds` (the groups for which the question was chosen: bit 0 riichi, 1 open hand early, 2 open hand late; question 3015 has none and is not scored), `family` (opponent is a PXR- or Miai-based bot), `game` (game number), `day` (day of December 2026) |
| `rule_table.json` | the rule table: 2,560 rates with the names of the cells |
| `answers/rule_table.npz` | the answers of the rule table, as written by `riichiaudit.benchmark.rule_table` |
| `answers/counting_model.npz`, `answers/combinations_only.npz` | the wait-pattern counting model (`../counting_model/`), and the same with every multiplier one, as written by `riichiaudit.benchmark.count_patterns` |
| `answers/our_reader.npz` | our reading model, as written by `riichiaudit.benchmark.answer` |
| `published_scores.json` | the published scores, including those of PXR and Miai, whose answers are not distributed |

Every answer file has `q` (question), `kind` (a tile the player holds, 0-33 for 1m-9m, 1p-9p, 1s-9s, E S W N P F C) and
`p` [rows, 3], the deal-in probability against each opponent in turn order.

## Scoring

```bash
python -m riichiaudit.benchmark.score                      # the rule table and our two models, compared with the published scores
python -m riichiaudit.benchmark.score --answers mine.npz   # another model as well
python -m riichiaudit.benchmark.rule_table                 # the answers of the rule table, computed again
python -m riichiaudit.benchmark.count_patterns             # the answers of the wait-pattern counting model, computed again
python -m riichiaudit.benchmark.answer --out ours.npz      # the answers of our reading model from its weights (PyTorch)
```

Another model is scored by answering the same rows as the files above (`q`, `kind`, `p`) or by giving the whole array
`p` [56381, 3, 34]. The recalibration, the metric, the intervals and the share of our reading model's information are
described in [`src/riichiaudit/benchmark/score.py`](../src/riichiaudit/benchmark/score.py). Answers that are not
probabilities, or that belong to other rows, are refused. The programs never write over the published files: `--out`
needs a name of your own, and `--limit`, which answers only the first questions for a quick look, cannot be combined
with it.

`riichiaudit.benchmark.build` makes questions of the same form from other game records in mjai format; its description
explains how the answers of the models are added and scored. The calibration games and the test games must be different
ones, and every new set of questions needs a new folder. A group with fewer than two scored games has no interval
("too few games"), and the shares are not defined where our own model gains nothing over the base level ("our model
gains too little").
