# Wait-pattern counting model

The model of Section 4.1 of the [tile-reading paper](../paper/tile-reading/paper.md), a reading model without a neural
network. A tile is dangerous because an opponent may be waiting for it, and every wait has one of a small number of
forms. For an opponent who is tenpai, the model weighs each of the 113 wait patterns (two-sided, closed, edge, triplet
and pair waits) by the number of ways the pattern can still be held from the unseen tiles, and by fitted multipliers for
what the players have discarded and claimed, the turn, the dora and the value tiles. The share of a tile is the weight
of the patterns that wait for it divided by the weight of all patterns.

| File | Contents |
|---|---|
| `parameters.json` | two sets of 1,725 parameters, for opponents in riichi and for opponents with claimed tiles, with the name of every row, column and category, and the formula |
| `example.json` | the constructed position of Appendix H of the paper, as a list of events |

The model is `src/riichiaudit/benchmark/wait_patterns.py`; `src/riichiaudit/benchmark/count_patterns.py` makes it answer
the public benchmark.

## The worked example of Appendix H

```bash
python -m riichiaudit.recounts.worked_example
```

It prints the remaining suji of the position and, for each tile that is not certain to be safe, the danger by the mental
arithmetic of Section 4.1 and the share in the counting model (Table H2 of the paper).

## Checking it on the public benchmark

```bash
python -m riichiaudit.benchmark.count_patterns                        # compares with the stored answers
python -m riichiaudit.benchmark.count_patterns --combinations-only    # every multiplier one
python -m riichiaudit.benchmark.score                                 # the scores, beside those of our reading model
```

They need NumPy only; answering the 56,381 questions takes about 15 seconds and scoring about 10. Both sets of answers
are also stored in `benchmark/answers/`. The rule table, `benchmark/rule_table.json`, says how often an opponent can win
on a tile, by suji, kabe and visible copies.

| Opponent | Share of our reading model's information beyond the safe tiles: combinations only, % | Share: counting model, % | Counting model: extra bits per 10000 rows over the rule table | Counting model: tiles that deal in rated more dangerous than tiles that do not, within the same hand, % |
|---|---|---|---|---|
| in riichi | 49.2 (45.3 to 53.2) | 84.6 (81.4 to 87.9) | 73.1 (59.7 to 86.4) | 64.5 |
| open hand, at most six discards | 18.4 (13.9 to 23.1) | 38.7 (32.1 to 45.6) | −42.0 (−51.7 to −32.4) | 69.5 |
| open hand, seven or more discards | 24.9 (21.9 to 27.8) | 60.2 (56.6 to 63.8) | 82.6 (63.7 to 101.4) | 73.4 |

99% intervals; the definitions are in `src/riichiaudit/benchmark/score.py`. The model gives the share of a tile among
the waiting tiles and does not estimate whether a player with claimed tiles is tenpai. The shares are calibrated for
each group of opponents separately; the bits over the rule table use, as for every model on the benchmark, one
calibration for all open hands.

## Parameters

* Each set has 1,725 parameters: evidence (24 rows × 60), pattern class by turn (20 × 5), power of the number of
  combinations (5), value tiles (5 × 3), unseen copies of the waiting tiles (5 × 9), and the yaku and the style shown by
  the claimed tiles (20 × 3 each).
* Entries for situations that cannot occur (claims by a player in riichi, for example) are zero. 1,040 entries of the
  riichi set and 1,206 of the open set can enter a computation (`riichiaudit.benchmark.wait_patterns.can_occur`).
* They were fitted on human games on Mahjong Soul: the riichi set on opponents in riichi, the open set on opponents with
  claimed tiles and at least seven discards.
* All parameters of a set were fitted together. The model with its evidence switched off (`Book.evidence_switched_off`)
  is therefore not the model of base frequencies in Section 4.1, whose parameters were fitted again without any evidence
  and are not included here.

## Licence

The parameters are under the Model Weights License ([`LICENSE-WEIGHTS`](../LICENSE-WEIGHTS)), which excludes the
analysis of matches that are still being played, except by their hosts.
