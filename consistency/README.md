# Consistency across equivalent positions

Two tests for mahjong AI, built on two constructions of equivalent positions. Each problem is one decision taken from
games between AI players. The position is constructed a second time, the model is asked again, and the test counts how
often and how far its answers change. In the first test the two positions are the same under the rules. In the second,
every concealed hand and every wait is the same, and the [paper](../paper/decision-consistency/paper.md) shows how far a
sound estimate may change.

## Two constructions of equivalent positions

**Interchange of two suits** (5,000 problems from 4,000 games). Each character tile (m) is exchanged with the circle
tile (p) of the same number: in the hand, the discards, the claims and the dora indicator. The rules treat characters
and circles in the same way, so the position is the same. Bamboo is left unchanged because of All Green.

**Exchange of two forced discards** (1,712 problems from 1,712 games). All three opponents have declared riichi, and
only positions are used in which all three were forced to discard their draws in both versions. In the last turn
rotation before the observer's draw, the tiles drawn and discarded by the player to the right and by the player across
are exchanged. Both versions were replayed, and a position was removed if in either version any player could have won,
claimed a discard or declared a quad (kan) before the observer's turn, if a discard of the observer would be answered
differently, or if the exchange could affect nagashi mangan. In the two versions the concealed hands of the three
opponents, the rest of the wall and the scores are the same; only two tiles lie in another player's discards, and the
waiting tiles of each opponent are identical. The observer does not see the concealed hands, so that a correct danger
value may still change. Section 2.2 of the paper proves a limit for this change. Averaged over the admissible positions,
the largest legitimate change is at most 2p(1-p)/q, where p is the share of positions in which an opponent could win or
declare a quad in at least one version, and q the share that is admissible; both shares refer to the positions in which
the observer had no choice during the turn rotation. For the public games this is 3.9 points (99% interval 2.6 to 5.2),
and 1.3 points (0.5 to 2.3) in positions in which the observer sees a further copy of each exchanged tile.

Only four-player games without disconnections or penalties are used, and only positions before the first quad. All
problems are turns at which the observer has just drawn, has not declared riichi, and can only discard or declare
riichi. Each problem carries the tiles every opponent can win on at that moment (`waits`, empty when they are noten, in
furiten or without a yaku).

## What is counted

* **First choice changed.** The choice is one of the 34 tile kinds (red fives and the drawn and held copies merged) or
  riichi.
* **Danger value changed by five points or more.** The output of each program is evaluated as an estimate of the
  probability that a given opponent can win on a tile discarded now. A problem counts when, for some tile kind in the
  observer's hand and some opponent, the two values differ by at least five points. A five that is held only as a red
  five is left out. Miai and our reading model report this value directly. Mortal's comes from its auxiliary tenpai
  network. PXR's is its waiting-tile estimate, since its tenpai estimate is taken as 1 for a player in riichi. For PXR
  the counts are given for the probabilities as stated and after a calibration that had been fixed beforehand on 1,510
  positions from 350 other human games (new log-odds = 0.569 x old log-odds - 0.774).
* **Largest change per position.** The largest difference between the two values among all tile kinds in the observer's
  hand and all three opponents. The limit above refers to averages over positions, whereas the test has one problem per
  game; in the average, each problem therefore counts as often as there are admissible positions in its game
  (`problems/riichi_swap_counts.json`). Intervals come from resampling whole games.
* **Top two within 10 points.** Among changed first choices, how many had the best two choices less than 10 percentage
  points apart in at least one version. Mortal gives action values, which the review program mjai-reviewer displays as
  probabilities after a softmax with temperature 0.1; the table uses these.
* Intervals are 99%: exact binomial when each game gives one problem (or nothing was found), otherwise clustered by
  game.

## Results

| First choice changed | Interchange of two suits | Exchange of two forced discards |
|---|---|---|
| PXR | 14 of 5000 (0.28%; 0.09% to 0.47%) | 56 of 1712 (3.27%; 2.27% to 4.54%) |
| Miai | 252 of 5000 (5.04%; 4.25% to 5.83%) | 72 of 1712 (4.21%; 3.06% to 5.62%) |
| Mortal | 173 of 5000 (3.46%; 2.79% to 4.13%) | 23 of 1712 (1.34%; 0.73% to 2.24%) |

| Danger value changed by five points or more | Interchange of two suits | Exchange of two forced discards |
|---|---|---|
| Our reading model | 4 of 5000 (0.08%; 0.00% to 0.18%) | 5 of 1712 (0.29%; 0.06% to 0.82%) |
| PXR, as stated | 0 of 5000 (0.00%; 0.00% to 0.11%) | 79 of 1712 (4.61%; 3.41% to 6.08%) |
| PXR, calibrated beforehand | 0 of 5000 (0.00%; 0.00% to 0.11%) | 6 of 1712 (0.35%; 0.09% to 0.91%) |
| Miai | 11 of 5000 (0.22%; 0.05% to 0.39%) | 187 of 1712 (10.92%; 9.06% to 13.00%) |
| Mortal | 256 of 5000 (5.12%; 4.32% to 5.92%) | 366 of 1712 (21.38%; 18.88% to 24.04%) |

| Exchange of two forced discards: largest change per position, average in points | All positions (1712 problems) | Positions with a further copy of each exchanged tile visible (1255 problems) | The same 1255 problems, all systems calibrated in the same way | Excess of the calibrated value over the limit |
|---|---|---|---|---|
| Our reading model | 1.06 (1.00 to 1.13) | 0.98 (0.90 to 1.07) | 0.74 (0.66 to 0.83) | −0.5 (−1.6 to 0.3) |
| PXR, calibrated beforehand | 1.10 (1.05 to 1.16) | 1.05 (0.99 to 1.12) | | |
| PXR, as stated | 1.96 (1.84 to 2.08) | 1.85 (1.73 to 1.98) | 1.11 (1.02 to 1.20) | −0.2 (−1.2 to 0.7) |
| Miai | 2.60 (2.44 to 2.78) | 2.38 (2.20 to 2.58) | 1.90 (1.71 to 2.11) | 0.6 (−0.4 to 1.5) |
| Mortal | 3.36 (3.17 to 3.56) | 2.99 (2.78 to 3.21) | 2.54 (2.32 to 2.77) | 1.3 (0.2 to 2.1) |
| Limit for a correct danger value | 3.86 (2.60 to 5.25) | 1.28 (0.46 to 2.32) | 1.28 (0.46 to 2.32) | |

The common calibration fits a logistic curve on every second problem, with the target whether the opponent could win on
the tile at that moment, applies it to the others, and vice versa. It reduces the effect of the scale on which a system
states its danger values. In the table the calibration is repeated in every resample; the scoring program holds it
fixed, which makes its intervals for calibrated values slightly narrower.

| Changed choices with the top two within 10 points | Interchange of two suits | Exchange of two forced discards |
|---|---|---|
| PXR | 14 of 14 | 50 of 56 |
| Miai | 185 of 252 | 51 of 72 |
| Mortal | 41 of 173 | 10 of 23 |

Our reading model gives danger values only, so it has no first choice. For the other systems only aggregate numbers are
given.

Of the 252 first choices Miai changed after the interchange of two suits, 67 had the top two at least 10 points apart in
both versions. For Mortal this number depends on the temperature: it is 132 of 173 with 0.1 and 5 with 1. The margins of
the two programs can therefore be compared only by rank. Miai has 588 positions with a margin below 10 points. If the
threshold for Mortal is set so that as many of its positions lie below it, 3 of its switches have a margin above the
threshold in both versions, compared with 67 of Miai (Sections 4.2 and 6 of the paper; `mortal_margins` in
`results/summary.json`).

Direction of the change when two forced discards are exchanged: for each numbered tile in the observer's hand for which
exactly one of the two exchanged discards is its suji counterpart (same suit, three apart), the danger value against
each of the two players whose discards are exchanged is compared between the version in which the other one discarded
the counterpart and the version in which that player did (2,176 pairs from 881 games). After the riichi, both discards
exclude the same waits that contain the counterpart. On average Miai's value is 1.21 points higher when someone else
discarded it (99% interval 1.04 to 1.37), and all 147 pairs that changed by five points or more changed in that
direction. The average is +0.69 (0.62 to 0.77) for Mortal, +0.10 (0.04 to 0.16) for PXR as stated, +0.10 (0.07 to 0.14)
for PXR after the calibration, and −0.15 (−0.18 to −0.11) for our reading model.

## Files

* `problems/suit_swap.jsonl.gz` (interchange of two suits), `problems/riichi_swap.jsonl.gz` (exchange of two forced
  discards): one problem per line. `events` is the position in mjai format as the observer (`seat`) sees it, with hidden
  tiles written `?`; `events_swapped` is the second version. `id` numbers the problems and `game` the games.
  `can_discard`, `can_riichi` and `discards_after_riichi` list the legal options and `waits` the winning tiles of the
  three opponents (right, across, left), all in the original version; for the interchange of two suits they apply to the
  second version with `m` and `p` exchanged.
* `problems/riichi_swap_counts.json`: the counts behind the limit, one row per game (described in the file).
  `riichiaudit.consistency.build` makes them and the problems from the RiichiLab records.
* `answers/reader_suit_swap.npz`, `answers/reader_riichi_swap.npz`: the danger values of our reading model, an array
  `danger` of shape problems x 2 versions x 3 opponents x 34 tile kinds. Opponents are to the right, across and to the
  left. Tile kinds are 1m-9m, 1p-9p, 1s-9s, E S W N P F C. In the interchange of two suits the second version is
  answered in its own tile names.
* `results/suit_balance.json`: how often characters and circles are discarded in the public games (Section 6 of the
  paper).
* `results/summary.json`: every number above, the totals of the same tests on human games (the games themselves are not
  redistributed), and the versions and SHA-256 checksums of the weights of the four systems.

## Scoring

```bash
python -m riichiaudit.consistency.score                          # Table 7, the limits and the public part of Table 6
python -m riichiaudit.consistency.score answers.jsonl suit       # your answers to the interchange of two suits
python -m riichiaudit.consistency.score answers.jsonl riichi     # your answers to the exchange of two forced discards
```

The first command recomputes the limits from the stored counts and the numbers of our reading model from its stored
answers, and prints them beside the published totals of the other systems. The intervals are resampled again, so that
their last digit can differ from the tables above. The other two score another model, whose answers are given as one
JSON line per problem and version:

```jsonl
{"id": 0, "version": "original", "discard": "1m", "probabilities": {"1m": 0.62, "P": 0.21}}
{"id": 0, "version": "swapped", "discard": "1p", "probabilities": {"1p": 0.60, "P": 0.25}}
```

Both versions of every problem are needed. `version` is `original` or `swapped` (the second version), and each version
is answered in its own tile names. A line needs a `discard`, `danger` values, or both, and every line must contain the
same fields.

* `discard` is a tile or `riichi`.
* `probabilities` is optional. It holds one number for each choice, and the discard must have the highest. Over all
  choices they must add up to about 1; less is accepted only where a riichi is possible, because several discards can
  declare it and a program may count the likeliest alone. If a red five and an ordinary five are listed separately, the higher of the two
  counts. Choices can be left out as long as none of them can be the second best: in the first line above, 0.17 remains
  for the choices that are not listed, less than the 0.21 of the second. A program that gives its first choice only is
  scored without this field; the margin between the best two choices is then not reported.
* `danger` holds three lists of 34 probabilities, for the opponents to the right, across and to the left.

Answers that are incomplete or impossible in the position are refused with the line and the reason. A margin or a change
that equals a threshold exactly (10 points, five points) counts as reaching it.

`python -m riichiaudit.consistency.answer` answers both sets with our reading model from its weights and compares the
result with the stored answers. With `--out DIR` it also writes them as `suit.jsonl` and `riichi.jsonl`, two complete
examples of the format with danger values alone, which can be scored at once. It needs PyTorch
(`pip install -e ".[reader]"`).

## Versions

* Our reading model: `weights/our_reader.safetensors` (SHA-256
  `ca35d5e9d9966098b6ca5d7f6c1d802d3b2b06c5c4591f15e93d0632c888c776`), converted from the checkpoint with SHA-256
  `48fb00afcf81921779c3636b5c098bde4fc226595b3aef62e5cf452eb8cf7426`.
* PXR: package pxr_mahjong 1.0.1, weights pxr_7M_v1.2 (SHA-256
  `4a1245db306cc0b650e9608cbb4c304ef03dde72ecaa6dfb708b65a0fb747924`), deterministic, CPU, float32.
* Miai: Mikiri engine with the riichi-4p-2612 model, bot C (SHA-256
  `00c647edef44bccef45b5df36ee5f2181fc6070bd26253968461dcb3892bae04`).
* Mortal: program by Equim, version 3 of the network (40 blocks, 192 channels), weights `mortal3-b40c192` by hhim8826;
  ONNX policy (SHA-256 `ce6c44cb25f9381cb31065a035556df2ea5e86107b44151a8eff8c266e40971e`) and tenpai network (SHA-256
  `50893ddca230bd90c678086bc8e3b9fe229492b5c9f15fe8145149464b8c1cea`), CPU.

## Rebuilding the problems

`python -m riichiaudit.consistency.build --packs DIR --out DIR` rebuilds both sets from the public RiichiLab game packs
of 21 to 24 December 2026, with the same positions, fields and waits (game numbers and order differ). `--out` must be a
new folder. The program needs
`pip install -e ".[logs]"`. The stored counts, answers and calibration halves refer to the order of the released files;
match rebuilt problems to the released ones by content before using them with these files.

## Source of the games and licence

The games come from the RiichiLab AI ladder (<https://riichi.dev>), licensed CC BY 4.0. These files are released under
CC BY 4.0; see `NOTICE.md`.
