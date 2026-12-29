# Model weights

| File | Size | SHA-256 |
|---|---|---|
| `our_reader.safetensors` | 83,233,560 bytes | `ca35d5e9d9966098b6ca5d7f6c1d802d3b2b06c5c4591f15e93d0632c888c776` |
| `habits/discard_habit.n4` | 217,832 bytes | `0fc804d6b2fce56650a9e0a4561b5de98a786f78725c222847f99d39fd47c40f` |
| `habits/riichi_habit.txt` | 548,251 bytes | `83c924575cd66c36dcf9bd5173bbaca6bdd97961fd578978835fda9bb5bc707f` |

All of them were trained on human games from Mahjong Soul. The files hold numbers only, so that loading them runs no
code.

## Our reading model

`our_reader.safetensors` is the model called "our model" in the [papers](../paper/), a transformer with 20.8 million
parameters. It reads the public events of a hand in sequence, as one player sees them, and returns for each opponent

* the probability, for each of the 34 kinds of tile, that the opponent can win on it,
* the probability, for each kind of tile, that it is among the opponent's waiting tiles, and
* the probability that the opponent is tenpai.

It does not choose moves. It was trained on 410,280 games, with the three suits of every hand permuted at random in each
training step. None of the positions in `consistency/` or `benchmark/` was used in training; they come from games
between programs. The two outputs that were trained in addition for Section 5.9 of the tile-reading paper, the claim and
the release probabilities, are not included.

The settings of the network are in the metadata of the file, and the definition is in
[`src/riichiaudit/reader/net.py`](../src/riichiaudit/reader/net.py).

```python
from riichiaudit.reader import view
from riichiaudit.reader.live import Reader

reader = Reader()                                                   # these weights, on the CPU
batch = view.pack([view.look(events, seat, view.ROOMS["throne"])])  # mjai events of one hand, others' tiles written "?"
danger, waits, tenpai = reader.ask(batch)                           # [1, 3, 34], [1, 3, 34], [1, 3]
```

Opponents are in turn order after the player: right, across, left. Tile kinds are 1m-9m, 1p-9p, 1s-9s, E S W N P F C.

## Training

A model of this kind can be trained on game logs of your own, complete mjai logs with the tiles of all four players:

```bash
pip install -e ".[reader,logs]"
python -m riichiaudit.reader.pack --logs LOGS --out data/packed   # LOGS: a folder or a zip, one file per game
python -m riichiaudit.reader.train --packs data/packed --run data/run --name mine --minutes 4320
python -m riichiaudit.benchmark.answer --weights data/run/mine.pt --out mine.npz
python -m riichiaudit.benchmark.score --answers mine.npz
```

Git ignores the folder `data/`. Other logs need new folders for the packed games and for the run; a run that was started
with other games is refused.

The settings of the published network are the defaults and need a graphics card with 12 GB;
`--dev cpu --d 64 --enc 2 --dec 1 --h 4 --ff 128` trains a small one on a processor. The options are described in
[`train.py`](../src/riichiaudit/reader/train.py).

## The habit models

The two files in `habits/` describe how human players discard and when they declare riichi. The program
[`rust/habit`](../rust/README.md) uses them in two ways (Sections 4.5 and 6.2 of the tile-reading paper): it infers the
concealed hand of a riichi player from the discards, and it plays the constructed table on which the limit of reading
was estimated.

* `discard_habit.n4`: a small network; which of fourteen tiles would a player discard?
* `riichi_habit.txt`: boosted trees in LightGBM's text format; would a player whose discard leaves the hand tenpai
  declare riichi?

```bash
cd rust && cargo build --release -p habit && cd ..
H="rust/target/release/habit"; D="weights/habits/discard_habit.n4 weights/habits/riichi_habit.txt"
$H sim $D table.bin 20 4 1                     # 20 riichi at the constructed table: positions, and the true waits beside them
$H post table.bin $D answers.f32 4 4096 512 1  # the probability that each kind of tile is waited on, for each position
```

`sim` writes positions in the format that `post` reads, and the waits themselves in `table.bin.waits`. `answers.f32`
holds 38 numbers for each position. The first 34 are the probabilities that the kinds of tile are waited on; since a
hand can wait on several kinds, they add up to the expected number of kinds and not to 1. The last four are diagnostics
of the calculation.

```python
import numpy as np

rows = np.fromfile("answers.f32", dtype="<f4").reshape(-1, 38)
waited_on, diagnostics = rows[:, :34], rows[:, 34:]
truth = np.fromfile("table.bin.waits", dtype="<u8")[:, None] >> np.arange(34, dtype=np.uint64) & 1   # 1: waited on
```

Without arguments the program lists its commands and what they write.

## Licence

The weights are under the Model Weights License ([`LICENSE-WEIGHTS`](../LICENSE-WEIGHTS)). It allows any use, including
commercial use, except the analysis of matches that are still being played. The operator of a platform or the organiser
of an event may analyse its own matches live, for example for a broadcast, as long as the results do not reach the
players before the end of the match.
