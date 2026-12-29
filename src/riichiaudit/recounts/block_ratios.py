"""How much does an early discard multiply the chance that a player still holds a particular wait pattern?

    python -m riichiaudit.recounts.block_ratios --base DIR

Counted from the concealed hands at the moment a riichi is accepted.  A two-tile wait pattern (two-sided, edge or
closed) that contains a tile the player discarded early is compared with the same pattern when that did not happen;
likewise a two-sided pattern whose second tile outside (the 2 or the 7 for 45) was discarded early.  Only alike
cases are compared: the same pattern (mirrored), the same number of ways to hold its two tiles, the wait not
discarded by the player, and the number of discards so far.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pyarrow.parquet as pq

from riichiaudit.recounts import common as C
from riichiaudit.recounts.common import KIND

BLOCKS = ([("two_sided", a, a + 1) for a in range(2, 8)] + [("edge", 1, 2), ("edge", 8, 9)]
          + [("closed", a, a + 2) for a in range(1, 8)])


def part(base, piece):
    t = pq.read_table(C.part_file(base, "riichi_samples", piece),
                      columns=["source", "seat", "river_len", "river_tile", "river_flag", "public_seen_n34",
                               "hand13_n34", "melds_n"],
                      filters=[("split", "=", "test")]).to_pydict()
    room = t["source"][0]
    out = {}
    for seat, length, rivers, flags, seen, hand, melds in zip(t["seat"], t["river_len"], t["river_tile"],
                                                              t["river_flag"], t["public_seen_n34"],
                                                              t["hand13_n34"], t["melds_n"]):
        if melds[seat]:
            continue
        n = length[seat]
        k = [int(KIND[rivers[seat * 32 + c]]) for c in range(n)]
        f = [flags[seat * 32 + c] for c in range(n)]
        last = max((c for c in range(n) if not f[c] & 1), default=0)
        early = set(k[:last])
        own = set(k)
        size = min(n // 4, 4)
        for s in range(3):
            for name, a, b in BLOCKS:
                x, y = s * 9 + a - 1, s * 9 + b - 1
                left = (4 - seen[x]) * (4 - seen[y])
                if left <= 0:
                    continue
                waits = [w for w in ((a - 1, b + 1) if name != "closed" else (a + 1,)) if 1 <= w <= 9]
                if sum(s * 9 + w - 1 in own for w in waits):
                    continue                        # the player discarded a winning tile: furiten, counted elsewhere
                inside = x in early or y in early
                outside = name == "two_sided" and any(1 <= o <= 9 and s * 9 + o - 1 in early for o in (a - 2, b + 2))
                held = False
                if hand[x] and hand[y]:
                    rest = list(hand)
                    rest[x] -= 1
                    rest[y] -= 1
                    held = C.is_complete(rest)
                # nothing discarded from the pattern itself or two ranks on either side of it
                clean = not any(1 <= z <= 9 and s * 9 + z - 1 in own for z in range(a - 2, b + 3))
                key = (name, min(a, 10 - b), min(left, 16), size, inside, outside, clean)
                cell = out.setdefault(key, [0, 0])
                cell[0] += 1
                cell[1] += held
    return room, out


def ratio(table, name, clue, near=False):
    """clue "inside": the pattern contains the early discard; "outside": the second tile outside was discarded early.
    Both against patterns with neither (with near, only patterns with no discard around them).
    Returns [ratio, 99% low, high, events with the clue]."""
    cells = {}
    for (block, position, left, size, inside, outside, clean), (n, events) in table.items():
        if block != name:
            continue
        if (clue == "inside" and inside and not outside) or (clue == "outside" and outside and not inside):
            group = 1
        elif not inside and not outside and (clean or not near):
            group = 0
        else:
            continue
        c = cells.setdefault((position, left, size), [[0, 0], [0, 0]])
        c[group][0] += n
        c[group][1] += events
    r_sum = s_sum = variance = events = 0
    for (n0, b), (n1, a) in cells.values():
        if n0 and n1:
            total = n0 + n1
            r_sum += a * n0 / total
            s_sum += b * n1 / total
            variance += ((a + b) * n1 * n0 - a * b * total) / total ** 2
            events += a
    r = r_sum / s_sum
    q = (variance / (r_sum * s_sum)) ** .5
    return [round(r, 3), round(float(r * np.exp(-2.576 * q)), 3), round(float(r * np.exp(2.576 * q)), 3), events]


def ratios(table, near):
    return {"two_sided_containing_the_early_discard": ratio(table, "two_sided", "inside", near),
            "closed_containing_the_early_discard": ratio(table, "closed", "inside", near),
            "edge_containing_the_early_discard": ratio(table, "edge", "inside", near),
            "second_tile_outside_a_two_sided_discarded_early": ratio(table, "two_sided", "outside", near)}


def main(argv=None):
    args = C.arguments(__doc__, parts=60, argv=argv)
    start = time.time()
    picks = [p for half in C.halves(C.number_of_parts(args.base)) for p in C.spread(half, args.parts)]
    total = {}
    with ProcessPoolExecutor(args.procs) as pool:
        for room, out in pool.map(partial(part, args.base), picks):
            for k, v in out.items():
                c = total.setdefault(C.room_name(room), {}).setdefault(k, [0, 0])
                c[0] += v[0]
                c[1] += v[1]
    report = {room: ratios(x, False) for room, x in sorted(total.items())}
    for room, x in sorted(total.items()):
        report[room]["compared_with_patterns_without_any_neighbour_discarded"] = ratios(x, True)
    report["run"] = {"parts_per_half": args.parts, "seconds": round(time.time() - start)}
    C.write(args.out, "block_ratios", report, full=args.parts >= 60)


if __name__ == "__main__":
    main()
