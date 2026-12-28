# RiichiAudit

**Consistency tests, a public benchmark and a reading model for riichi mahjong AI.**

Players of riichi mahjong increasingly review their games with AI programs and tend to treat a decision that differs
from the program's recommendation as an error. This is justified only if the program judges the same position
consistently. The paper in this repository tests that assumption: it presents the same position to a program in two
equivalent forms and compares the answers. Neither an expert nor a stronger program is needed.

**Paper:** [A Gold-Standard Test for Decision Hallucinations in Riichi Mahjong AI: Consistency across Equivalent Positions](paper/decision-consistency/paper.md) (feierbuqiu, 2026).

The repository also contains everything the paper releases: the two tests with 6,712 public pairs of positions, which
any riichi mahjong program can take, and our own tile-reading model with its weights and training code. The model
estimates from the public events of a hand how likely each opponent is to win on each tile.

Two further items accompany the reading model and are not part of the paper: a public benchmark of 56,381 positions,
which measures how good such estimates are, and a small model without a neural network that estimates danger by counting
wait patterns.

![Results of the two tests](paper/decision-consistency/figures/fig2_results.png)

*Figure 2 of the paper: results of the two tests on human games and on public games between programs, with 99%
intervals.*

## Main results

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
  fifty. The percentages that the review program mjai-reviewer displays for Mortal require larger margins: with 10 to
  25 points 44% of the recommendations change, and with 50 to 90 points still 14%.
- **Danger values can depend on who discarded a tile.** A danger value is a program's estimate of the probability that
  an opponent can win on a tile. After three riichi, two forced discards are exchanged, and the rules limit how far
  this probability may change on average. In positions in which a further copy of each exchanged tile is visible, the
  largest change in the danger values of Mortal and Miai exceeds this limit on average. After a common calibration, the
  99% interval of the excess lies above zero for both in human games, and for Mortal alone in games between programs.
- **The dependence on the suits can be avoided by design.** PXR processes the three suits with the same parameters,
  and the only changes left after the interchange are between moves with practically identical ratings. In our own
  reading model, which was trained with randomly permuted suits, the interchange changed a danger value by five
  percentage points or more in 18 of 15,000 positions.

## Quick start

Python 3.12 or later. A clone downloads about 105 MB, most of it the weights of our reading model.

```bash
git clone https://github.com/feierbuqiu/riichiaudit.git
cd riichiaudit
pip install -e .

python -m riichiaudit.consistency.score         # the two tests: Table 7 of the paper and the limits of Section 6
python -m riichiaudit.benchmark.score           # the public benchmark, checked against the published scores
python -m riichiaudit.benchmark.count_patterns  # a model without a neural network answers the benchmark
```

These commands need only NumPy and take less than half a minute each. To test a program of your own:

```bash
python -m riichiaudit.consistency.score answers.jsonl suit      # format: consistency/README.md
python -m riichiaudit.consistency.score answers.jsonl riichi
python -m riichiaudit.benchmark.score --answers mine.npz        # format: benchmark/README.md
```

Our reading model needs PyTorch and also runs on a CPU:

```bash
pip install -e ".[reader]"
python -m riichiaudit.consistency.answer --limit 200    # answers the tests and compares with the stored answers
python -m riichiaudit.benchmark.answer --limit 2000     # the same for the benchmark
```

## Repository layout

| Folder | Contents |
|---|---|
| [`paper/`](paper/) | the paper with its figures, figure data and plotting program |
| [`consistency/`](consistency/) | the two tests: problems, answers of our reading model, aggregated results of all programs |
| [`benchmark/`](benchmark/) | the public benchmark for deal-in prediction: questions, answer key, answers of our two models, scores |
| [`weights/`](weights/) | the weights of our reading model |
| [`counting_model/`](counting_model/) | the parameters of the wait-pattern counting model, with their meaning |
| [`src/riichiaudit/`](src/riichiaudit/) | the Python package |
| [`tests/`](tests/) | tests that run without any game records |

| Package | Purpose | Installation |
|---|---|---|
| `riichiaudit.consistency` | scoring and answering the two tests; rebuilding their problems from the RiichiLab records | `pip install -e .` (answering: `".[reader]"`; rebuilding: `".[logs]"`) |
| `riichiaudit.benchmark` | scoring and answering the benchmark; building questions of the same kind from other records; the wait-pattern counting model | the same |
| `riichiaudit.reader` | our reading model: inference from mjai events, and training on game records that you supply | `pip install -e ".[reader]"` (training: `".[reader,logs]"`) |

The tests run with `pip install -e ".[test,reader]"` followed by `pytest`.
[Appendix B of the paper](paper/decision-consistency/paper.md#appendix-b-reproduction-map) states for every table and
figure what can be reproduced, and how.

## Not included

- **Human game records.** None are redistributed, and no account is named. Figures counted on them are given as
  aggregated results.
- **Answers of other programs.** For Miai, Mortal and PXR only aggregated results are given, apart from one position that
  the paper discusses. The programs are available from their authors; the references of the paper contain the links.

## Responsible use

- This work, its models and their weights are meant for the review of finished games, for training and for research.
  Please do not use them for assistance during a game or for automated play. The licence of the weights forbids the
  analysis of games in progress.
- Please cite the paper when you use the code, the tests or the results.

This project is independent of every game platform and its operator.

## Licences

| Material | Licence |
|---|---|
| source code | MIT ([`LICENSE`](LICENSE)) |
| paper, figures and figure data (`paper/`) | CC BY-ND 4.0, with permission to publish faithful translations ([`paper/LICENSE.md`](paper/LICENSE.md)) |
| benchmark and consistency problems (`benchmark/`, `consistency/`) | CC BY 4.0 |
| weights of our reading model, parameters of the wait-pattern counting model | [`LICENSE-WEIGHTS`](LICENSE-WEIGHTS), which excludes the analysis of games in progress |
| third-party packages | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |

## Citation

```bibtex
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
principal results were computed twice, by programs that share no code. The paper describes this in its statement on AI
tools.

## Contact

Questions, corrections and requests: please [open an issue](https://github.com/feierbuqiu/riichiaudit/issues).
Please do not put game records, account names or game identifiers in an issue; a synthetic example is enough to show a
problem.

## Acknowledgements

The games between programs come from [RiichiLab](https://riichi.dev), which publishes them under CC BY 4.0. We thank the
authors of Miai, Mortal and PXR for making their programs public.
