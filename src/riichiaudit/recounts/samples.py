"""Two small checks on the samples behind the paper.

    python -m riichiaudit.recounts.samples --games games.npz --weights weights.npz --moments DIR --wall analysis.json

1. Per player and game, how many discards are made facing a riichi and facing an open hand: the weights of the sampled
   moments, summed and divided by the games and by two, must give the numbers counted directly from the records.
2. How many games our reading model was trained, tuned and tested on, and which share of the rows of the wall table
   is in its test half.

Files: ``games.npz`` has ``role`` (0 train, 1 select, 2 test) and ``room`` (1 Jade, 0 Throne) per game;
``weights.npz`` has ``index`` (sorted moment numbers) and ``w``; ``DIR`` holds
``pub_{jade,throne}_{riichi,open}_r2.npz`` with ``Q[:, 0]`` = moment number; ``analysis.json`` has a list
``wall_clues_turn9`` of rows with ``split`` and ``n_rows``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from riichiaudit.recounts import common as C


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--moments", type=Path, required=True)
    parser.add_argument("--wall", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("."))
    args = parser.parse_args(argv)
    games = np.load(args.games)
    weights = np.load(args.weights)
    facing = {}
    for kind in ("riichi", "open"):
        for room, code in (("jade", 1), ("throne", 0)):
            index = np.load(args.moments / f"pub_{room}_{kind}_r2.npz")["Q"][:, 0]
            n = int(((games["role"] == 2) & (games["room"] == code)).sum())
            at = np.searchsorted(weights["index"], index)
            if not (weights["index"][at] == index).all():
                raise ValueError("moments without a weight")
            facing[f"{kind}, {room.capitalize()}"] = {"games": n, "sampled_moments": len(index),
                                                     "per_player_per_game": round(float(weights["w"][at].sum() / n / 2),
                                                                                  2)}
    role = games["role"]
    rows = json.loads(args.wall.read_text(encoding="utf-8"))["wall_clues_turn9"]
    n = {s: sum(x["n_rows"] for x in rows if x["split"] == s) for s in ("disc", "test")}
    report = {"discards_facing_a_player_per_game": facing,
              "reader_games": {"train": int((role == 0).sum()), "select": int((role == 1).sum()),
                               "test": int((role == 2).sum())},
              "wall_table_test_half_percent": round(100 * n["test"] / sum(n.values()), 2)}
    C.write(args.out, "samples", report, full=True)


if __name__ == "__main__":
    main()
