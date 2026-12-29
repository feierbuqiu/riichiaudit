"""How often is an open hand tenpai after a run of drawn tiles discarded at once?

    python -m riichiaudit.recounts.tsumogiri_run --base DIR

The numbers behind Section 5.1 and Table D1 of the tile-reading paper.  Every discard of a player with open melds counts
once.  The run is the number of tiles discarded directly from the draw up to and including this one; a discard from the
hand, or after a claim, sets it to zero.  Results are given by the number of other players in riichi, the number of open
melds and the number of discards made, as [percent tenpai, discards, half-width of the 99% interval]; the intervals
leave out one of twenty groups of games at a time.

Reads ``seat_history`` of the layout described in ``recounts/README.md``; only test games.  ``--exclude FILE`` names a
text file with game ids to leave out, one per line.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from riichiaudit.recounts import common as C

GROUPS = 20
RIICHI = ("no riichi", "one player in riichi", "two or more in riichi")
MELDS = ("one open meld", "two open melds", "three or more open melds")
BANDS = ("discards 4-6", "discards 7-9", "discards 10-12", "discards 13-15")
RUNS = ("0", "1", "2", "3", "4 or more")
SHAPE = (GROUPS, len(RIICHI), len(MELDS), len(BANDS), len(RUNS), 2)
COLUMNS = ["game_id", "source", "split", "kyoku_idx", "seat", "riichi_accept_event_idx", "d_event_idx", "d_tsumogiri",
           "d_tenpai", "d_n_open_melds"]


def flat(column) -> tuple[np.ndarray, np.ndarray]:
    """The values of a list column in one array, and where the list of each row starts and ends."""
    a = column.combine_chunks()
    offsets = a.offsets.to_numpy()
    return a.flatten().to_numpy(zero_copy_only=False), offsets - offsets[0]


def one(path: Path, exclude: frozenset = frozenset()) -> dict[str, np.ndarray]:
    t = pq.read_table(path, columns=COLUMNS).sort_by([("game_id", "ascending"), ("kyoku_idx", "ascending"),
                                                      ("seat", "ascending")])
    game, n = t["game_id"].to_pylist(), t.num_rows
    assert n % 4 == 0 and (t["seat"].to_numpy().reshape(-1, 4) == np.arange(4)).all(), "four seats per hand expected"
    use = np.array([s == "test" and g not in exclude for s, g in zip(t["split"].to_pylist(), game)])
    group = np.array([int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % GROUPS for g in game])
    source = np.array(t["source"].to_pylist())
    accepted = np.array([np.inf if x is None else x for x in t["riichi_accept_event_idx"].to_pylist()]).reshape(-1, 4)

    event, offsets = flat(t["d_event_idx"])
    drawn, tenpai, melds = (flat(t[c])[0] for c in ("d_tsumogiri", "d_tenpai", "d_n_open_melds"))
    row = np.repeat(np.arange(n), np.diff(offsets))
    start, index = offsets[:-1][row], np.arange(len(event))
    number = index - start + 1
    run = index - np.maximum.accumulate(np.where(drawn.astype(bool), start - 1, index))
    before = accepted[row // 4] < event[:, None]
    before[index, row % 4] = False
    riichi = before.sum(1)

    keep = use[row] & (melds > 0) & (number >= 4) & (number <= 15)
    key = np.ravel_multi_index((group[row], np.minimum(riichi, 2), np.clip(melds, 1, 3).astype(int) - 1,
                                np.clip((number - 4) // 3, 0, 3), np.minimum(run, 4), tenpai.astype(int)), SHAPE)
    return {s: np.bincount(key[keep & (source[row] == s)], minlength=int(np.prod(SHAPE))) for s in np.unique(source)}


def percent(cell: np.ndarray) -> list:
    """cell[group, tenpai or not] -> [percent, discards, half-width]."""
    total = cell.sum(0).astype(float)
    rest = total - cell
    without = 100 * rest[:, 1] / np.maximum(rest.sum(1), 1)
    half = 2.861 * np.sqrt((GROUPS - 1) / GROUPS * ((without - without.mean()) ** 2).sum())   # t with 19 degrees
    return [round(100 * total[1] / total.sum(), 2), int(total.sum()), round(float(half), 2)]


def main(argv=None):
    args = C.arguments(__doc__, parts=0, argv=argv,
                       extra=[C.EXCLUDE])
    exclude = C.excluded(args)
    total: dict[str, np.ndarray] = {}
    paths = sorted((args.base / "seat_history").glob("*.parquet"))
    if args.parts:                                                   # a trial run on part of the files
        paths = [paths[i] for half in C.halves(len(paths)) for i in C.spread(half, args.parts)]
    with ProcessPoolExecutor(args.procs) as pool:
        for part in pool.map(partial(one, exclude=exclude), paths, chunksize=8):
            for source, counts in part.items():
                total[source] = total.get(source, 0) + counts
    report = {}
    for source, counts in sorted(total.items()):
        table = counts.reshape(SHAPE)
        report[C.room_name(source)] = {
            r: {m: {b: {z: percent(table[:, i, j, k, q])
                        for q, z in enumerate(RUNS) if table[:, i, j, k, q].sum() >= 300}
                    for k, b in enumerate(BANDS)}
                for j, m in enumerate(MELDS)}
            for i, r in enumerate(RIICHI[:2])}
    C.write(args.out, "tsumogiri_run", report, full=not args.parts)


if __name__ == "__main__":
    main()
