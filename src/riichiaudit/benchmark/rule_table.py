"""Answer the public benchmark with the rule table, the reference level of its scores.

    python -m riichiaudit.benchmark.rule_table                          compares with the stored answers
    python -m riichiaudit.benchmark.rule_table --data DIR --out FILE    answers other questions of the same form

The rule table (``benchmark/rule_table.json``) gives the rate at which an opponent can win on a tile that the player
holds, counted on human games.  A number tile is described by its distance from the end of the suit, by the number of
two-sided waits that can still win on it, and by its visible copies; an honour by its visible copies.  A two-sided wait
is excluded when its other end is safe against the opponent (suji) or when all four copies of a tile that it contains
are visible (kabe).  There is a table for each state of the opponent and each of four stages of the wall, one set for
positions with a player in riichi and one for the others.  Tiles already safe against the opponent get 0.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from riichiaudit.benchmark import DATA_DIR, questions, refuse_published
from riichiaudit.reader import view as views

TABLE = Path(__file__).resolve().parents[3] / "benchmark" / "rule_table.json"
WALL = (18, 30, 42)  # the stages of the wall: at most 17 tiles left, 18 to 29, 30 to 41, 42 or more


def two_sided_waits(visible: np.ndarray, safe: np.ndarray) -> np.ndarray:
    """[positions, 34]: how many two-sided waits can still win on each kind of tile."""
    left = np.zeros(visible.shape, int)
    for suit in (0, 9, 18):
        for n in range(9):
            k = suit + n
            for other, held in ((n - 3, (n - 2, n - 1)), (n + 3, (n + 1, n + 2))):
                if 0 <= other <= 8:
                    left[:, k] += ~safe[:, suit + other] & (visible[:, [suit + h for h in held]] < 4).all(1)
    return left


def answer(batch: dict, numbers: np.ndarray, honours: np.ndarray) -> np.ndarray:
    """[positions, 3 opponents, 34 kinds]: the rates for a batch from ``view.pack``."""
    n = len(batch["vis"])
    state = batch["ost"].astype(int)
    riichi, melds = state & 1 > 0, state >> 1
    opponent = np.where(riichi, 0, np.where(melds == 0, 4, np.minimum(melds, 3)))
    situation = np.where(riichi.any(1), 0, 1)
    wall = np.digitize(batch["misc"][:, 7].astype(int), WALL)
    visible = batch["vis"].astype(int)
    copies = np.clip(visible, 1, 4) - 1
    place = np.arange(27) % 9
    distance = np.minimum(place, 8 - place)
    row = np.arange(n)[:, None]
    out = np.zeros((n, 3, 34))
    for r in range(3):
        safe = batch["gen"].astype(int) >> r & 1 > 0
        s, o, w = situation[:, None], opponent[:, r, None], wall[:, None]
        out[:, r, :27] = numbers[s, o, distance[None], two_sided_waits(visible, safe)[:, :27], copies[:, :27], w]
        out[:, r, 27:] = honours[s, o, copies[:, 27:], w]
        out[:, r][row, np.arange(34)[None]] *= ~safe
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=DATA_DIR, help="folder with questions.jsonl.gz")
    parser.add_argument("--out", type=Path, help="write the answers (question, tile held, three probabilities)")
    args = parser.parse_args(argv)
    refuse_published(parser, args.out)
    table = json.loads(TABLE.read_text(encoding="utf-8"))
    numbers, honours = (np.array(table[part]["rates"]) for part in ("number_tiles", "honours"))
    items, start, columns = questions(args.data), 0, []
    while some := list(itertools.islice(items, 4096)):
        batch = views.pack([views.look(x["ev"], x["seat"], views.ROOMS["throne"]) for x in some])
        q, kind = np.nonzero(batch["hand"])
        columns.append((q + start, kind, answer(batch, numbers, honours)[q, :, kind]))
        start += len(some)
    q, kind, p = (np.concatenate(x) for x in zip(*columns))
    print(f"{start} questions, {len(q)} tiles answered")
    stored = args.data / "answers" / "rule_table.npz"
    if stored.exists():
        with np.load(stored) as z:
            same = np.array_equal(q, z["q"]) and np.array_equal(kind, z["kind"])
            print(f"rows as stored: {same}; largest difference from the stored answers: {np.abs(p - z['p']).max():.2g}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, q=q.astype(np.int32), kind=kind.astype(np.int8), p=p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
