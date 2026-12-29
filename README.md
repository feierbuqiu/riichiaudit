# RiichiAudit

**An evidence-based study of tile reading in riichi mahjong, and tests of the AI programs that advise on it.**

Advice about riichi mahjong usually rests on authority: a strong player, a book or an AI program says so. This
repository holds two papers that test such advice, and everything they release.

| | |
|---|---|
| **[Tile Reading in Riichi Mahjong: An Evidence-Based Method, Eight Dimensions, and a Theoretical Limit](paper/tile-reading/paper.md)** | What can be inferred about the hidden tiles from what everyone sees, how far this can go, and what it is worth. Claims are tested by proof or enumeration, by counts on 1.52 million human games, or by playing the same position out in two ways on the same wall. |
| **[A Gold-Standard Test for Decision Hallucinations in Riichi Mahjong AI: Consistency across Equivalent Positions](paper/decision-consistency/paper.md)** | Whether a program judges the same position consistently. The position is presented in two equivalent forms and the answers are compared; neither an expert nor a stronger program is needed. |

Both papers are by feierbuqiu (2026). They are written in GitHub Markdown and read best here on GitHub, which renders
their formulas.

![Eight dimensions of tile reading](paper/tile-reading/figures/fig03_eight_dimensions.png)

*Figure 3 of the first paper: one principal result for each of the eight dimensions of tile reading.*

## Main results

### Tile reading

- **One principle explains most of the danger of a tile.** The danger is approximately proportional to the summed
  weights of the wait patterns that the tile completes. The weight of a pattern depends on how often players hold it,
  on the combinations that the unseen tiles leave for it, and on what the discards reveal. Against a riichi, a model
  that contains only this principle and about a thousand parameters recovers 85% of what our neural network adds to a
  knowledge of the safe tiles and the general situation.
- **Reading rules persist.** Of 12,869 fine-grained rules established in one half of the games, 96.2% are established
  again in the other half.
- **Suji is only as good as its origin.** Against a single riichi, a 1, 2, 3, 7, 8 or 9 deals in 3.1% of the time if the
  riichi player discarded its suji counterpart before the riichi, and 2.8% if another player discarded it afterwards. If
  another player discarded it only before the riichi, the rate is 8.6%, no better than the 7.8% without suji.
- **Reading has a limit, and the proof is short.** At a simplified table with known habits, even the best possible
  method names a waiting tile at the moment of riichi in an estimated 15.3 to 15.9% of cases only. Against human
  players, a different table whose limit cannot be computed, the best rate measured is 16.3%.
- **Reading is worth rank points.** When the estimates that a strong AI makes of the opponents' hands are shifted
  towards what suji, kabe and visible copies alone would give, it loses 10.1 rank points per game at the rank of Saint 1
  on Mahjong Soul (99% interval 7.4 to 12.8). A control that leaves most of the reading intact costs 3.4.
- **When to push.** With one opponent in riichi, the hand one step from tenpai and a safe tile available, a dangerous
  tile is worth pushing on average up to a danger of about 7%; two steps from tenpai, only up to about 1%.
- **Claims do not shift the luck of the draw.** A wall arranged in advance and a random choice at each draw give every
  course of a hand the same probability, whoever claims what. The paper proves it, and 10.3 million recorded draws
  agree.
- **The directions of a published push/fold table hold up.** Of the 1,296 cells in the table of *New Scientific
  Mahjong*, 429 have sufficient data. The replays support 297 of the 415 that favour a chasing riichi in both halves of
  the data and clearly reverse none in both. The 14 cells that favour folding are too small to be confirmed. After
  adjustment for the value of the hands, the gain of the chasing riichi is about 200 points smaller than in the book.

Claims that did not survive testing are listed with the reasons in [Appendix
E](paper/tile-reading/paper.md#appendix-e-withdrawn-claims).

### Consistency of AI programs

The numbers refer to human games, which are not redistributed. On the public games in this repository, the numbers of
the first item are 252, 173 and 14 of 5,000.

- **Two of the three public programs tested, Miai and Mortal, depend on the names of the suits.** The rules treat
  characters and circles alike. When the two suits are interchanged throughout a game, Miai nevertheless changes its
  recommendation in 281 of 5,000 positions and Mortal in 188. PXR does so in 16, all of them between two dragon tiles
  with practically identical ratings.
- **Some of these changes are contradictions.** In 137 of 10,000 positions, or one in 73, Miai prefers one move by at
  least ten percentage points before the interchange and a different one by at least ten points after it. The paper
  calls this a decision hallucination.
- **A recommendation with a small margin often changes.** The recommendation of Miai changes in 52% of the positions in
  which its first choice leads by less than one percentage point, and in 0.7% of those in which it leads by at least
  fifty. For Mortal, whose percentages are those that the review program mjai-reviewer displays, 44% of the
  recommendations change at a margin of 10 to 25 points, against about 10% for Miai, and 14% still change at 50 to 90.
- **Danger values can depend on who discarded a tile.** After three riichi, two forced discards are exchanged, and the
  rules limit how far the probability of a win may change on average. In positions in which a further copy of each
  exchanged tile is visible, the largest change in the danger values of Mortal and Miai exceeds this limit on average.
  After a common calibration, the 99% interval of the excess lies above zero for both in human games, and for Mortal
  alone in games between programs.
- **The dependence on the suits can be avoided by design.** PXR processes the three suits with the same parameters, and
  the only changes left after the interchange are between moves with practically identical ratings.

## Quick start

Python 3.12 or later. A clone downloads about 110 MB, most of it the weights of our reading model.

```bash
git clone https://github.com/feierbuqiu/riichiaudit.git
cd riichiaudit
pip install -e .

python -m riichiaudit.tiles.wall_equivalence    # a fixed wall and random draws: equal probabilities on a small wall
python -m riichiaudit.recounts.worked_example   # the worked example of the tile-reading paper, danger by mental arithmetic
python -m riichiaudit.benchmark.score           # the public benchmark, checked against the published scores
python -m riichiaudit.benchmark.count_patterns  # a model without a neural network answers the benchmark
python -m riichiaudit.consistency.score         # the two consistency tests: Table 7 of the second paper
```

These commands need only NumPy and take less than half a minute each. To test a program of your own:

```bash
python -m riichiaudit.benchmark.score --answers mine.npz        # format: benchmark/README.md
python -m riichiaudit.consistency.score answers.jsonl suit      # format: consistency/README.md
python -m riichiaudit.consistency.score answers.jsonl riichi
```

Our reading model needs PyTorch and also runs on a CPU:

```bash
pip install -e ".[reader]"
python -m riichiaudit.benchmark.answer --limit 2000     # answers the benchmark and compares with the stored answers
python -m riichiaudit.consistency.answer --limit 200    # the same for the consistency tests
```

## Repository layout

| Folder | Contents |
|---|---|
| [`paper/`](paper/) | the two papers with their figures, figure data and plotting programs |
| [`benchmark/`](benchmark/) | the public benchmark for deal-in prediction: questions, answer key, answers of our two models, scores |
| [`consistency/`](consistency/) | the two tests on equivalent positions: problems, answers of our reading model, aggregated results of all programs |
| [`weights/`](weights/) | the weights of our reading model and of the habit models |
| [`counting_model/`](counting_model/) | the parameters of the wait-pattern counting model, with their meaning, and the worked example |
| [`recounts/`](recounts/) | independent counts of numbers in the tile-reading paper: results, input formats, two irregularities of the records |
| [`src/riichiaudit/`](src/riichiaudit/) | the Python package |
| [`rust/`](rust/) | kernels for shanten and enumeration, and the program that infers hands from playing habits |
| [`tests/`](tests/) | tests that run without any human game records |

| Package | Purpose | Installation |
|---|---|---|
| `riichiaudit.tiles` | shanten, waits, hand value, the enumeration of 1-shanten hands, checks about the wall, and a rule for the waits that are possible after a claim | `pip install -e ".[tiles]"` |
| `riichiaudit.recounts` | the recounts of the tile-reading paper, for game records that you supply as the Parquet tables described in [`recounts/README.md`](recounts/README.md) | `pip install -e ".[recounts]"` |
| `riichiaudit.benchmark` | scoring and answering the benchmark; building questions of the same kind from other records; the wait-pattern counting model | `pip install -e .` (answering: `".[reader]"`; building: `".[logs]"`) |
| `riichiaudit.consistency` | scoring and answering the two tests; rebuilding their problems from the RiichiLab records | the same |
| `riichiaudit.reader` | our reading model: inference from mjai events, and training on game records that you supply | `pip install -e ".[reader]"` (training: `".[reader,logs]"`) |
| `riichiaudit.logs` | replay and repair of mjai logs, legality checks of edited positions | `pip install -e ".[logs]"` |
| `riichiaudit.rules` | reading rules written as conditions, tested with intervals resampled by game; effect estimators | `pip install -e ".[rules]"` (rule ensemble: `".[rules,boost]"`) |
| `riichiaudit.guards` | safeguards for long studies: frozen records, receipts, a register of dependencies, a breaker for retired functions | `pip install -e .` |

The tests run with `pip install -e ".[test,reader]"` followed by `pytest`. The shanten kernel, which `riichiaudit.tiles`
and parts of `riichiaudit.logs` use, is compiled on first use and needs a [Rust toolchain](https://rustup.rs); without
one its test is skipped. The figures are drawn with `pip install -e ".[figures]"`. The other Rust programs are built as
described in [`rust/README.md`](rust/README.md).

What can be reproduced, and how, is stated for every table and figure in [Appendix F of the first
paper](paper/tile-reading/paper.md#appendix-f-reproduction-map) and [Appendix B of the
second](paper/decision-consistency/paper.md#appendix-b-reproduction-map).

## Not included

- **Human game records.** None are redistributed, and no account is named. Figures counted on them are given as
  aggregated results; the programs in `riichiaudit.recounts` repeat many of the counts on tables that you supply; a
  converter from other record formats is not included.
- **Answers of other programs.** For Miai, Mortal and PXR only aggregated results are given, apart from one position
  that the second paper discusses. The programs are available from their authors; the references of the papers contain
  the links.

## Responsible use

- This work, its models and their weights are meant for the review of finished games, for training and for research.
  Please do not use them for assistance during a game or for automated play. The licence of the weights forbids the
  analysis of games in progress.
- Please cite the paper when you use the code, the data or the results.

This project is independent of every game platform and its operator.

## Licences

| Material | Licence |
|---|---|
| source code | MIT ([`LICENSE`](LICENSE)) |
| papers, figures and figure data (`paper/`) | CC BY-ND 4.0, with permission to publish faithful translations ([`paper/LICENSE.md`](paper/LICENSE.md)) |
| benchmark, consistency problems and results of the recounts (`benchmark/`, `consistency/`, `recounts/results/`) | CC BY 4.0 |
| model weights (`weights/`), parameters of the wait-pattern counting model | [`LICENSE-WEIGHTS`](LICENSE-WEIGHTS), which excludes the analysis of games in progress |
| third-party packages | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |

## Citation

Please cite the paper that you use.

```bibtex
@misc{feierbuqiu2026tilereading,
  author       = {feierbuqiu},
  title        = {Tile Reading in Riichi Mahjong: An Evidence-Based Method, Eight Dimensions, and a Theoretical Limit},
  year         = {2026},
  howpublished = {\url{https://github.com/feierbuqiu/riichiaudit/blob/main/paper/tile-reading/paper.md}}
}

@misc{feierbuqiu2026consistency,
  author       = {feierbuqiu},
  title        = {A Gold-Standard Test for Decision Hallucinations in Riichi Mahjong AI: Consistency across Equivalent Positions},
  year         = {2026},
  howpublished = {\url{https://github.com/feierbuqiu/riichiaudit/blob/main/paper/decision-consistency/paper.md}}
}
```

## Use of AI tools

This project was directed by the author and carried out with extensive use of large language models from Anthropic,
OpenAI and Google, employed side by side. The models wrote most of the code, ran the analyses and drafted the texts.
The author posed the questions, set the standards of evidence, decided what to report and what to withdraw, and
reviewed the results. The rules of confirmatory tests were fixed in writing before the data were examined, and the
principal results were recomputed by a second program. Each paper describes this in its statement on AI tools.

## Contact

Questions, corrections and requests: please [open an issue](https://github.com/feierbuqiu/riichiaudit/issues).
Please do not put game records, account names or game identifiers in an issue; a synthetic example is enough to show a
problem.

## Acknowledgements

The games between programs come from [RiichiLab](https://riichi.dev), which publishes them under CC BY 4.0. We thank the
authors of Miai, Mortal and PXR for making their programs public.
