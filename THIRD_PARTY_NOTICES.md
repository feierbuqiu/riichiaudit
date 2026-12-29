# Third-party notices

Nothing of other projects is copied into this repository except the data named below. The programs use these packages,
installed separately:

| Package | Licence |
|---|---|
| [NumPy](https://numpy.org) | BSD-3-Clause |
| [PyTorch](https://pytorch.org) | BSD-3-Clause |
| [mahjong](https://github.com/MahjongRepository/mahjong) | MIT |
| [RiichiEnv](https://pypi.org/project/riichienv/) | Apache-2.0 |
| [Matplotlib](https://matplotlib.org) | Matplotlib licence (based on the PSF licence) |
| [Apache Arrow (pyarrow)](https://arrow.apache.org) | Apache-2.0 |
| [DuckDB](https://duckdb.org) | MIT |
| [pandas](https://pandas.pydata.org), [SciPy](https://scipy.org), [scikit-learn](https://scikit-learn.org), [statsmodels](https://www.statsmodels.org) | BSD-3-Clause |
| [LightGBM](https://github.com/microsoft/LightGBM) | MIT |
| [XGBoost](https://github.com/dmlc/xgboost) | Apache-2.0 |
| [PyYAML](https://pyyaml.org) | MIT |
| [pytest](https://pytest.org) | MIT |

The Rust programs use only the standard library.

## Data

The game records behind `benchmark/` and `consistency/problems/` are those of AI players on
[RiichiLab](https://riichi.dev), published under CC BY 4.0. The changes made to them are listed in
[`benchmark/README.md`](benchmark/README.md) and [`consistency/NOTICE.md`](consistency/NOTICE.md). No endorsement by the
original authors is implied. These two folders and the aggregated results in `recounts/results/`, which contain no
third-party data, are released under CC BY 4.0 as well.

The names of other mahjong programs (Miai, Mortal, PXR) are used only to report how they behaved; none of their code or
weights is distributed here.
