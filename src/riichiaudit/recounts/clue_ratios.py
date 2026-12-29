"""Table of seven clues: how much does each multiply the chance that a tile is waited on by a two-sided shape, or by a
gukei one?

    python -m riichiaudit.recounts.clue_ratios --base DIR

A second method beside the paper's Poisson regression on real discards: at the moment a riichi is accepted (the
riichi player, closed hand), and after each discard of an open-meld player (seven or more discards, nobody in
riichi), every number tile the player has not discarded and not all of which are visible is classed as a winning tile
or not (hands in furiten cannot win on any tile), through a two-sided shape or through a gukei one (closed, edge,
triplet or pair wait).  Tiles alike in everything else are compared cell by cell and the cells are combined by
Mantel-Haenszel (99% interval after Greenland and Robins).  Alike means: rank (mirrored), number of suji sides already
passed, two-sided shapes still possible, copies visible, discards so far, live suji lines on the whole table, and
which of the other six clues are present.  A tile is waited on two-sided when the hand, without one two-sided pattern
for it, is complete groups and one pair.
"""

from __future__ import annotations

import time
from functools import partial

import numpy as np

from riichiaudit.recounts import common as C
from riichiaudit.recounts.common import KIND

SIZE = (5, 3, 3, 4, 3, 4) + (2,) * 7        # the cell dimensions above, then one yes/no per clue
CLUES = ("early discard, 1 away", "early discard, 2 away", "early discard, 4 away", "dora is 2 (8): the 3 (7)",
         "dora is 1 (9): the 2, 3 (8, 7)", "red five discarded: 3 and 7", "red five discarded: 1 and 9")
WHO = ("riichi", "open hand")


def two_sided(hand, t):
    """Can tile t be waited on through a two-sided shape?"""
    n = t % 9 + 1
    for a, b, possible in ((t + 1, t + 2, n <= 6), (t - 2, t - 1, n >= 4)):
        if possible and hand[a] and hand[b]:
            rest = list(hand)
            rest[a] -= 1
            rest[b] -= 1
            if C.is_complete(rest):
                return True
    return False


def part(base, exclude, job):
    who, piece = job
    mine_col = "hand13_n34" if who == "riichi" else "hand_n34"
    cols = ["source", "seat", "river_len", "river_tile", "river_flag", "public_seen_n34", mine_col, "dora_markers"]
    cols += ["wait_mask", "furiten", "melds_n"] if who == "riichi" else ["yaku_ron_mask", "furiten", "n_riichi_others",
                                                                         "n_open_melds"]
    table = "riichi_samples" if who == "riichi" else "open_samples"
    t = C.test_rows(base, table, piece, cols, exclude)
    n = t.num_rows
    if not n:
        return None
    a = np.arange(n)
    room = t["source"][0].as_py()

    def column(name, *shape):
        return np.asarray(t[name].combine_chunks().flatten()).reshape((n,) + shape)

    seat = t["seat"].to_numpy().astype(int)
    length = column("river_len", 4)[a, seat].astype(int)
    if who == "riichi":
        keep = column("melds_n", 4)[a, seat] == 0
    else:
        keep = (t["n_riichi_others"].to_numpy() == 0) & (length >= 7)
    rivers = column("river_tile", 4, 32)[a, seat].astype(int)
    flags = column("river_flag", 4, 32)[a, seat].astype(int)
    seen = column("public_seen_n34", 34).astype(int)
    hand = column(mine_col, 34)
    markers = column("dora_markers", 5)[:, 0].astype(int)
    if who == "riichi":
        wait = C.ron_kinds(t, "wait_mask")      # a riichi is a yaku for every waiting tile
    else:
        wait = C.ron_kinds(t)                   # with a yaku for the tile, and not in furiten
    position = np.arange(32)[None]
    live = position < length[:, None]
    kinds = np.where(live, KIND[np.clip(rivers, 0, 36)], -1)
    from_hand = live & ((flags & 1) == 0)
    # "early" discards are those before the last discard from the hand
    last = np.where(from_hand.any(1), 31 - from_hand[:, ::-1].argmax(1), 0)
    early_at = live & (position < last[:, None])
    own = np.zeros((n, 34), bool)
    early = np.zeros((n, 34), bool)
    red = np.zeros((n, 3), bool)
    for c in range(32):
        u = live[:, c]
        own[a[u], kinds[u, c]] = True
        u = early_at[:, c]
        early[a[u], kinds[u, c]] = True
        for s in range(3):
            red[:, s] |= live[:, c] & (rivers[:, c] == 34 + s)
    dora_kind = KIND[np.clip(markers, 0, 36)]
    dora = np.where(dora_kind < 27, dora_kind // 9 * 9 + (dora_kind % 9 + 1) % 9, -1)

    def pad(x):
        return np.pad(x[:, :27].reshape(n, 3, 9), ((0, 0), (0, 0), (4, 4)))

    discarded, early_discarded = pad(own), pad(early)
    all_four = np.pad((seen[:, :27] >= 4).reshape(n, 3, 9), ((0, 0), (0, 0), (4, 4)), constant_values=True)
    # live suji lines on the whole table (0 to 18)
    lines = sum((~own[:, s * 9 + x] & ~own[:, s * 9 + x + 3]).astype(int) for s in range(3) for x in range(6))
    out = [np.zeros(int(np.prod(SIZE)), np.int64) for _ in range(3)]          # tiles, two-sided waits, gukei waits
    via_two_sided = np.zeros((n, 27), bool)
    for r in np.flatnonzero(keep & wait[:, :27].any(1)):
        h = hand[r].tolist()
        for x in np.flatnonzero(wait[r, :27]):
            via_two_sided[r, x] = two_sided(h, int(x))
    for s in range(3):
        for i in range(9):
            tile = s * 9 + i
            number = i + 1
            q = i + 4
            cand = keep & ~own[:, tile] & (seen[:, tile] < 4)
            up = number <= 6
            down = number >= 4
            passed = ((discarded[:, s, q + 3].astype(int) if up else 0)
                      + (discarded[:, s, q - 3].astype(int) if down else 0))
            alive = (((~discarded[:, s, q + 3] & ~all_four[:, s, q + 1] & ~all_four[:, s, q + 2]).astype(int)
                      if up else 0)
                     + ((~discarded[:, s, q - 3] & ~all_four[:, s, q - 1] & ~all_four[:, s, q - 2]).astype(int)
                        if down else 0))

            def at(d):
                return early_discarded[:, s, q + d] | early_discarded[:, s, q - d]

            dora_number = dora - s * 9 + 1
            same_suit = (dora >= s * 9) & (dora < s * 9 + 9)
            clues = [at(1), at(2), at(4),
                     same_suit & (((dora_number == 2) & (number == 3)) | ((dora_number == 8) & (number == 7))),
                     same_suit
                     & (((dora_number == 1) & (number in (2, 3))) | ((dora_number == 9) & (number in (8, 7)))),
                     red[:, s] & (number in (3, 7)), red[:, s] & (number in (1, 9))]
            index = np.ravel_multi_index(
                [np.full(n, min(number, 10 - number) - 1), np.broadcast_to(passed, n), np.broadcast_to(alive, n),
                 np.clip(seen[:, tile], 0, 3), np.digitize(length, (8, 11)), np.digitize(lines, (7, 10, 13))]
                + [f.astype(int) for f in clues], SIZE)
            hit = wait[:, tile]
            two = hit & via_two_sided[:, tile]
            for z, m in zip(out, (cand, cand & two, cand & hit & ~two)):
                z += np.bincount(index[m], minlength=len(z))
    return who, room, out


def mantel_haenszel(n, events, axis):
    """Tiles with the clue against tiles without it, cell by cell: [ratio, 99% low, high, events, tiles with clue]."""
    tiles = np.moveaxis(n.reshape(SIZE), axis, 0).reshape(2, -1).astype(float)
    hits = np.moveaxis(events.reshape(SIZE), axis, 0).reshape(2, -1).astype(float)
    ok = (tiles[0] > 0) & (tiles[1] > 0)
    n0, n1, b, a = tiles[0, ok], tiles[1, ok], hits[0, ok], hits[1, ok]
    total = n0 + n1
    r_sum, s_sum = (a * n0 / total).sum(), (b * n1 / total).sum()
    counts = [int(a.sum()), int(n1.sum())]
    if not r_sum or not s_sum:
        return [None, None, None, *counts]
    ratio = r_sum / s_sum
    v = (((a + b) * n1 * n0 - a * b * total) / total ** 2).sum() / (r_sum * s_sum)
    return [round(ratio, 5), round(ratio * np.exp(-2.576 * v ** .5), 5), round(ratio * np.exp(2.576 * v ** .5), 5),
            *counts]


def main(argv=None):
    args = C.arguments(__doc__, parts=60, argv=argv, extra=[C.EXCLUDE])
    start = time.time()
    picks = C.chosen_parts(args)
    # there are many more open hands: the stored results use every third part file for them
    fewer = picks[::3] if args.parts == args.usual_parts and len(picks) == 2 * args.parts else picks
    jobs = [("riichi", p) for p in picks] + [("open hand", p) for p in fewer]
    total = {}
    with C.workers(args.procs) as pool:
        for who, room, out in C.not_empty(pool.map(partial(part, args.base, C.excluded(args)), jobs)):
            z = total.setdefault((who, C.room_name(room)), [np.zeros_like(x) for x in out])
            for i, x in enumerate(out):
                z[i] += x
    report = {}
    for who in WHO:
        for room in sorted(r for w, r in total if w == who):
            n, two, gukei = total[who, room]
            report[f"{who}, {room}"] = {c: {"two_sided": mantel_haenszel(n, two, 6 + i),
                                             "gukei": mantel_haenszel(n, gukei, 6 + i)}
                                         for i, c in enumerate(CLUES)}
            print(who, room, "tiles", int(n.sum()), "two-sided", int(two.sum()), "gukei", int(gukei.sum()))
    report["run"] = {"part_files": len(picks), "part_files_for_open_hands": len(fewer),
                     "seconds": round(time.time() - start)}
    C.write(args.out, "clue_ratios", report, full=C.full_run(args))


if __name__ == "__main__":
    main()
