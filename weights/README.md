# Weights of our reading model

| File | Size | SHA-256 |
|---|---|---|
| `our_reader.safetensors` | 83,233,560 bytes | `ca35d5e9d9966098b6ca5d7f6c1d802d3b2b06c5c4591f15e93d0632c888c776` |

This is the model called "our model" in the [paper](../paper/decision-consistency/paper.md), a transformer with 20.8
million parameters. It reads the public events of a hand in sequence, as one player sees them, and returns for each
opponent

* the probability, for each of the 34 kinds of tile, that the opponent can win on it,
* the probability, for each kind of tile, that it is among the opponent's waiting tiles, and
* the probability that the opponent is tenpai.

It does not choose moves. It was trained on 410,280 human games from Mahjong Soul, with the three suits of every hand
permuted at random in each training step. None of the positions in `consistency/` or `benchmark/` was used in training;
they come from games between programs.

The file holds numbers only, so that loading it runs no code. The settings of the network are in its metadata, and the
definition is in [`src/riichiaudit/reader/net.py`](../src/riichiaudit/reader/net.py).

```python
from riichiaudit.reader import view
from riichiaudit.reader.live import Reader

reader = Reader()                                                   # these weights, on the CPU
batch = view.pack([view.look(events, seat, view.ROOMS["throne"])])  # mjai events of one hand, others' tiles written "?"
danger, waits, tenpai = reader.ask(batch)                           # [1, 3, 34], [1, 3, 34], [1, 3]
```

Opponents are in turn order after the player: right, across, left. Tile kinds are 1m-9m, 1p-9p, 1s-9s, E S W N P F C.

## Licence

The weights are under the Model Weights License ([`LICENSE-WEIGHTS`](../LICENSE-WEIGHTS)). It allows any use, including
commercial use, except the analysis of matches that are still being played.
