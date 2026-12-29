# RiichiAudit

[![tests](https://github.com/feierbuqiu/riichiaudit/actions/workflows/tests.yml/badge.svg)](https://github.com/feierbuqiu/riichiaudit/actions/workflows/tests.yml)

**An evidence-based study of tile reading in riichi mahjong (Japanese mahjong), and tests of the AI programs that advise
on it.**

Advice about riichi mahjong usually rests on authority: a strong player, a book or an AI program says so. This
repository holds two papers that test such advice, and everything they release.

| Paper | Question |
|---|---|
| **[Tile Reading in Riichi Mahjong: An Evidence-Based Method, Eight Dimensions, and a Theoretical Limit](paper/tile-reading/paper.md)** | What can be inferred about the hidden tiles from what everyone sees, how far this can go, and what it is worth. Claims are tested by proof or enumeration, by counts on 1.52 million human games, or by playing the same position out in two ways on the same wall. |
| **[A Gold-Standard Test for Decision Hallucinations in Riichi Mahjong AI: Consistency across Equivalent Positions](paper/decision-consistency/paper.md)** | Whether a program judges the same position consistently. The position is presented in two equivalent forms and the answers are compared; neither an expert nor a stronger program is needed. |

Both papers are by feierbuqiu (2026). They can be read here on GitHub or as
[web pages](https://feierbuqiu.github.io/riichiaudit/).

![Eight dimensions of tile reading](paper/tile-reading/figures/fig03_eight_dimensions.png)

*Figure 3 of the first paper: one principal result for each of the eight dimensions of tile reading. The paper states
the conditions of each.*

## Where to start

| Readers | Starting point |
|---|---|
| Players | the [principal rules for use at the table](paper/tile-reading/paper.md#10-implications-and-conclusion) (Table 42 of the first paper) and the [eight dimensions of reading](paper/tile-reading/paper.md#3-eight-dimensions-of-tile-reading) |
| Developers of mahjong programs | the [public benchmark](benchmark/) for deal-in prediction and the two [consistency tests](consistency/), which score the answers of any program |
| Researchers with game logs of their own | the [recounts](recounts/), which repeat many of the counts on mjai logs, and the [training code](weights/README.md#training) of our reading model |
| Readers who wish to check a result | the [degrees of reproducibility](#reproducing-the-results) below and the reproduction map of each paper |

## Main results

### Tile reading

- **Against a riichi, one principle explains most of the danger of a tile.** The probability that a tile deals in is
  approximately proportional to the summed weights of the wait patterns that it completes. The weight of a pattern
  depends on how often players hold it, on the combinations that the unseen tiles leave for it, and on what the discards
  reveal. A model that contains only this principle and about a thousand parameters recovers 85% of what our neural
  network adds to a knowledge of the safe tiles and the general situation.
- **Reading rules persist.** Of 12,869 fine-grained rules established in one half of the games, 96.2% are established
  again in the other half.
- **Suji is only as good as its origin.** Against a single riichi, a 1, 2, 3, 7, 8 or 9 deals in 3.1% of the time if the
  riichi player discarded its suji counterpart before the riichi, and 2.8% if another player discarded it afterwards. If
  another player discarded it only before the riichi, the rate is 8.6%, no better than the 7.8% without suji.
- **Reading has a provable limit.** At a simplified table with known habits, even the best possible method names a
  waiting tile at the moment of riichi in only an estimated 15.3 to 15.9% of cases. For human players the limit cannot
  be computed; the best rate measured is 16.3%, with four models combined. The two tables have different players, so
  that the figures cannot be compared.
- **Reading is worth rank points.** Among four copies of a strong AI, a seat whose estimates of the opponents' hands are
  shifted towards what suji, kabe and visible copies alone would give loses 10.1 rank points per game (99% interval 7.4
  to 12.8), by the rank table of Mahjong Soul for Saint 1. A control, shifted towards other estimates with about four
  fifths of the original information, costs 3.4.
- **When to push.** With one opponent in riichi, the hand one step from tenpai and a safe tile available, discarding a
  dangerous tile to continue the attack is better on average than stepping back up to a danger of about 7%; two steps
  from tenpai, only up to about 1%.
- **Claims do not shift the luck of the draw.** A wall arranged in advance and a random choice at each draw give every
  course of a hand the same probability, whoever claims what. The paper proves it, and 10.3 million recorded draws
  agree.
- **A published push/fold table largely holds up.** Of the 1,296 cells in the table of *New Scientific Mahjong*, 429
  have sufficient data. Of these, 415 favour a chasing riichi; the replays support 297 of them in both halves of the
  data and clearly reverse none in both. The 14 cells that favour folding contain too few positions to be confirmed.
  After adjustment for the value of the hands and for the wins of a folding player, which the book does not count, the
  gain of the chasing riichi is about 200 points smaller than in the book.

Statements of our own that did not survive a second examination are listed with the reasons in
[Appendix E](paper/tile-reading/paper.md#appendix-e-withdrawn-claims).

### Consistency of AI programs

The numbers refer to positions from human games, which are not redistributed; points are percentage points.

- **Two of the three public programs tested, Miai and Mortal, depend on the names of the suits.** The rules treat
  characters and circles alike. When the two suits are interchanged throughout a game, Miai nevertheless changes its
  recommendation in 281 of 5,000 positions and Mortal in 188. PXR does so in 16, all of them between two dragon tiles
  with practically identical ratings.
- **Some of these changes are contradictions.** In 137 of 10,000 positions (two sets of 5,000), or one in 73, Miai
  prefers one move by at least ten points before the interchange and a different one by at least ten points after it.
  The paper calls this a decision hallucination.
- **A recommendation with a small margin often changes.** The recommendation of Miai changes in 52% of the positions in
  which its first choice leads by less than one point, and in 0.7% of those in which it leads by at least fifty. For
  Mortal, whose percentages are those that the review program mjai-reviewer displays, 44% of the recommendations change
  at a margin of 10 to 25 points, against about 10% for Miai, and 14% still change at 50 to 90.
- **Danger values can depend on who discarded a tile.** All three opponents have declared riichi, and the tiles just
  discarded by two of them are exchanged; every hand and every wait remains the same. The paper proves how far a correct
  danger value may change at most. Where a further copy of each exchanged tile is visible, this limit averages 0.7
  points, whereas the largest change averages 3.0 points for Mortal and 2.4 for Miai. The excess remains after a common
  calibration; in games between programs, this holds for Mortal alone.
- **The dependence on the suits can be avoided by design.** PXR processes the three suits with the same parameters, and
  the only changes left after the interchange are between moves with practically identical ratings.

On the 5,000 public positions in this repository, the interchange changes the recommendation of Miai in 252, of Mortal
in 173 and of PXR in 14.

## Quick start

Python 3.12 or later and Git 2.30 or later (the repository uses SHA-256 object names). A clone downloads about 110 MB,
most of it the weights of our reading model. The programs read their data and weights from the clone; it should
therefore be kept and installed in editable mode (`-e`), as shown here.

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
| [`recounts/`](recounts/) | independent counts of numbers in the tile-reading paper: results, how to repeat them on other game logs, two irregularities of the records |
| `src/riichiaudit/` | the Python package |
| [`rust/`](rust/) | kernels for shanten and enumeration, and the program that infers hands from playing habits |
| `tests/` | tests that run without any human game records |

| Package | Purpose | Installation |
|---|---|---|
| `riichiaudit.tiles` | shanten, waits, hand value, the enumeration of 1-shanten hands, checks about the wall, and a rule for the waits that are possible after a claim | `pip install -e ".[tiles]"` |
| `riichiaudit.recounts` | the recounts of the tile-reading paper, for mjai logs that you supply ([`recounts/README.md`](recounts/README.md)) | `pip install -e ".[recounts,logs]"` |
| `riichiaudit.benchmark` | scoring and answering the benchmark; building questions of the same kind from other records; the wait-pattern counting model | `pip install -e .` (answering: `".[reader]"`; building: `".[logs]"`) |
| `riichiaudit.consistency` | scoring and answering the two tests; rebuilding their problems from the RiichiLab records | the same |
| `riichiaudit.reader` | our reading model: inference from mjai events, and training on game records that you supply | `pip install -e ".[reader]"` (training: `".[reader,logs]"`) |
| `riichiaudit.logs` | replay and repair of mjai logs, legality checks of edited positions | `pip install -e ".[logs]"` |
| `riichiaudit.rules` | reading rules written as conditions, tested with intervals resampled by game; effect estimators | `pip install -e ".[rules]"` (rule ensemble: `".[rules,boost]"`) |
| `riichiaudit.guards` | safeguards for long studies: records of what was fixed in advance, checks of resumed runs, a register of what rests on what, an error when a withdrawn function is called | `pip install -e .` |

The tests run with `pip install -e ".[test,reader,boost]"` followed by `pytest` (without `boost` those of the rule
ensemble are skipped); on GitHub they run under Linux after every change, and they have been run under Windows as well.
The shanten kernel, which `riichiaudit.tiles` and parts of `riichiaudit.logs` use, is compiled on first use and needs a
[Rust toolchain](https://rustup.rs); without one its test is skipped. To redraw the figures, install `".[figures]"` and
run the program `make_figures.py` in `paper/*/figure-data/`. The other Rust programs are built as described in
[`rust/README.md`](rust/README.md).

## Reproducing the results

[Appendix F of the first paper](paper/tile-reading/paper.md#appendix-f-reproduction-map) and
[Appendix B of the second](paper/decision-consistency/paper.md#appendix-b-reproduction-map) state for every table and
figure which program or file belongs to it and to which of these degrees it can be reproduced:

| Degree in the appendices | What the repository contains | Examples |
|---|---|---|
| Reproducible from the repository | the program and all its inputs | proofs and enumerations, the limits of the consistency tests on public games |
| Redrawn | the program and the data of the figure | the figures |
| Reproducible with the public RiichiLab records | the program; RiichiLab offers the records for download | the problems of the consistency tests |
| Program and aggregated results | the program, which needs game records of your own, and its results on the data of the paper | the counts in [`recounts/`](recounts/) |
| Partly reproducible | one of the above for a part, the numbers for the remainder | the benchmark: our models can be scored again, PXR and Miai are given as scores |
| Aggregated results only | the numbers | tables that rest on human games, on simulated hands or on the answers of other programs |

## Not included

- **Human game records.** None are redistributed, and no account is named. Figures counted on them are given as
  aggregated results; the programs in `riichiaudit.recounts` repeat many of the counts on mjai logs that you supply.
- **Answers of other programs.** For Miai, Mortal and PXR only aggregated results are given, apart from one position
  that the second paper discusses. The programs are available from their authors; the references of the papers contain
  the links.

## Responsible use

- This work, its models and their weights are meant for the review of finished games, for training and for research.
  Please do not use them for assistance during a game or for automated play. The licence of the weights forbids the
  analysis of games in progress, by players and by others alike. Only the host of a game, that is, the operator of the
  platform or the organiser of the event, may analyse it live, for example for a broadcast, and must keep the results
  from the players until the game has ended.

This project is independent of every game platform and its operator.

## Licences

| Material | Licence |
|---|---|
| source code | MIT ([`LICENSE`](LICENSE)) |
| papers, figures and figure data (`paper/`) | CC BY-ND 4.0, with permission to publish faithful translations ([`paper/LICENSE.md`](paper/LICENSE.md)) |
| benchmark, consistency problems and results of the recounts (`benchmark/`, `consistency/`, `recounts/results/`) | CC BY 4.0 |
| model weights (`weights/`), parameters of the wait-pattern counting model | [`LICENSE-WEIGHTS`](LICENSE-WEIGHTS), which excludes the analysis of games in progress, except by their hosts |
| third-party packages | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |

## Citation

Please cite the paper that you use; for the benchmark, the consistency problems, the model or the programs, cite the
repository as well. Release 1.0.0 is archived on Zenodo, whose record states the DOI.

```bibtex
@misc{feierbuqiu2026tilereading,
  author       = {feierbuqiu},
  title        = {Tile Reading in Riichi Mahjong: An Evidence-Based Method, Eight Dimensions, and a Theoretical Limit},
  year         = {2026},
  version      = {1.0.0},
  howpublished = {\url{https://github.com/feierbuqiu/riichiaudit/blob/main/paper/tile-reading/paper.md}}
}

@misc{feierbuqiu2026consistency,
  author       = {feierbuqiu},
  title        = {A Gold-Standard Test for Decision Hallucinations in Riichi Mahjong AI: Consistency across Equivalent Positions},
  year         = {2026},
  version      = {1.0.0},
  howpublished = {\url{https://github.com/feierbuqiu/riichiaudit/blob/main/paper/decision-consistency/paper.md}}
}

@software{feierbuqiu2026riichiaudit,
  author       = {feierbuqiu},
  title        = {RiichiAudit: Tile Reading in Riichi Mahjong and Consistency Tests for Mahjong AI},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {Zenodo},
  url          = {https://github.com/feierbuqiu/riichiaudit}
}
```

## Use of AI tools

This project was directed by the author and carried out with extensive use of large language models from Anthropic,
OpenAI and Google, employed side by side. The models wrote most of the code, ran the analyses and drafted the texts. The
author posed the questions, set the standards of evidence, decided what to report and what to withdraw, and reviewed the
results. The rules of confirmatory tests were fixed in writing before the data were examined, and the principal results
were recomputed by a second program. Each paper describes this in its statement on AI tools.

## Contact

Questions, corrections and requests: please [open an issue](https://github.com/feierbuqiu/riichiaudit/issues). Please do
not put game records, account names or game identifiers in an issue; a synthetic example is enough to show a problem.

## Acknowledgements

The games between programs come from [RiichiLab](https://riichi.dev), which publishes them under CC BY 4.0. We thank the
authors of Miai, Mortal and PXR for making their programs public.
