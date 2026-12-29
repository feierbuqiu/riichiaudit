"""After another player's riichi, how often is a player who has just discarded a given tile tenpai?

    python -m riichiaudit.recounts.tenpai_after_riichi --base DIR

The numbers behind Section 5.6 and Table D7 of the tile-reading paper.  Players without riichi, by the class of the tile
they have just thrown (safe against every riichi player, honour, suji, without suji by number, dora), by whether it was
their own 1st-6th, 7th-9th, 10th-12th or a later discard, and by whether it came from the hand or was the drawn tile.
The 99% half-widths treat part files (which hold whole games) as units.  The same program counts, for players with three
or more sets of triplets or quads and no chi, how often a tenpai wait includes a two-sided or a sequence wait.

Reads ``seat_history`` and ``riichi_samples`` of the layout described in ``recounts/README.md``; only test games.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import pyarrow.parquet as pq

from riichiaudit.recounts import common as C
from riichiaudit.recounts.common import KIND

CLASSES = ("no_suji_456", "no_suji_37", "no_suji_1289", "suji", "honour", "dora", "genbutsu")
BANDS = ("discards 1-6", "discards 7-9", "discards 10-12", "discards 13 on")


def band(n: int) -> str:
    return BANDS[0] if n <= 6 else BANDS[1] if n <= 9 else BANDS[2] if n <= 12 else BANDS[3]


@lru_cache(maxsize=None)
def decompositions(counts: tuple, groups: int, pairs: int) -> tuple:
    """All ways to split the counts into ``groups`` groups and ``pairs`` pairs, each a tuple of (kind, first tile)."""
    i = next((j for j in range(34) if counts[j]), None)
    if i is None:
        return ((),) if groups == pairs == 0 else ()
    out = []

    def take(tiles, kind, groups_left, pairs_left):
        rest = list(counts)
        for t in tiles:
            rest[t] -= 1
        if min(rest) >= 0:
            out.extend((kind,) + r for r in decompositions(tuple(rest), groups_left, pairs_left))

    if pairs and counts[i] >= 2:
        take((i, i), ("pair", i), groups, pairs - 1)
    if groups and counts[i] >= 3:
        take((i, i, i), ("triplet", i), groups - 1, pairs)
    if groups and i < 27 and i % 9 <= 6 and counts[i + 1] and counts[i + 2]:
        take((i, i + 1, i + 2), ("sequence", i), groups - 1, pairs)
    return tuple(out)


@lru_cache(maxsize=None)
def wait_shape(hand: tuple):
    """For a concealed hand of 1, 4, 7 ... tiles: (waits on a two-sided shape, waits through a sequence), or None when
    not tenpai."""
    groups = (sum(hand) - 1) // 3
    two_sided = sequence = tenpai = False
    for t in range(34):
        if hand[t] >= 4:
            continue
        counts = list(hand)
        counts[t] += 1
        for way in decompositions(tuple(counts), groups, 1):
            tenpai = True
            for kind, i in way:
                if kind == "sequence" and i <= t <= i + 2:
                    sequence = True
                    # the 7 of 789 and the 3 of 123 are edge waits
                    if (t == i and i % 9 != 6) or (t == i + 2 and i % 9 != 0):
                        two_sided = True
    return (two_sided, sequence) if tenpai else None


def part(base, piece):
    cols = ["game_id", "source", "split", "kyoku_idx", "seat", "d_event_idx", "d_tile", "d_tsumogiri", "d_hand_n34",
            "d_tenpai", "d_n_open_melds", "m_event_idx", "m_kind", "riichi_accepted", "riichi_accept_event_idx"]
    rows = pq.read_table(C.part_file(base, "seat_history", piece), columns=cols,
                         filters=[("split", "=", "test")]).to_pylist()
    riichi = pq.read_table(C.part_file(base, "riichi_samples", piece),
                           columns=["game_id", "kyoku_idx", "dora_markers"], filters=[("split", "=", "test")]).to_pylist()
    dora = {(x["game_id"], x["kyoku_idx"]): C.dora_of(int(KIND[x["dora_markers"][0]])) for x in riichi}
    room = rows[0]["source"]
    games = {}
    for x in rows:
        games.setdefault((x["game_id"], x["kyoku_idx"]), {})[x["seat"]] = x
    after_riichi, melded = {}, [0, 0, 0]
    for key, g in games.items():
        if len(g) != 4:
            continue
        for s in range(4):  # triplets or quads only, three or more: every discard while tenpai
            x = g[s]
            melds = list(zip(x["m_event_idx"], x["m_kind"]))
            for event, hand, tenpai, n_melds in zip(x["d_event_idx"], x["d_hand_n34"], x["d_tenpai"],
                                                    x["d_n_open_melds"]):
                if n_melds is None or n_melds < 3 or not tenpai:
                    continue
                if "chi" in [k for f, k in melds if f <= event]:
                    continue
                w = wait_shape(tuple(int(v) for v in hand))
                if w:
                    melded[0] += 1
                    melded[1] += w[0]
                    melded[2] += w[1]
        if key not in dora:  # no riichi in this hand
            continue
        accepted = {s: (g[s]["riichi_accept_event_idx"] if g[s]["riichi_accepted"] else None) for s in range(4)}
        if all(v is None for v in accepted.values()):
            continue
        flow = sorted((event, s, i) for s in range(4) for i, event in enumerate(g[s]["d_event_idx"]))
        own = {s: set() for s in range(4)}
        passed = {s: set() for s in range(4)}
        for event, s, i in flow:
            x = g[s]
            k = int(KIND[x["d_tile"][i]])
            live = [q for q in range(4) if q != s and accepted[q] is not None and accepted[q] < event]
            if live and (accepted[s] is None or event < accepted[s]):
                safe = set.intersection(*[own[q] | passed[q] for q in live])
                c = C.safety(k, safe, own[live[0]], [0] * 34)
                c = "honour" if k >= 27 and c != "genbutsu" else c
                c = "dora" if k == dora[key] and c != "genbutsu" else c
                manner = "tsumogiri" if x["d_tsumogiri"][i] else "from_hand"
                z = after_riichi.setdefault((c, band(i + 1), manner), [0, 0])
                z[0] += 1
                z[1] += bool(x["d_tenpai"][i])
            own[s].add(k)
            for q in range(4):
                if q != s and accepted[q] is not None and accepted[q] < event:
                    passed[q].add(k)
    return room, after_riichi, melded


def pick(n_parts: int, per_room: int) -> list[int]:
    """``per_room`` part files of each half, evenly stepped."""
    numbers = list(range(n_parts))
    half = n_parts // 2
    first = numbers[:half][::max(1, half // per_room)][:per_room]
    second = numbers[half:][::max(1, (n_parts - half) // per_room)][:per_room]
    return first + second


def main(argv=None):
    args = C.arguments(__doc__, parts=100, procs=5, argv=argv)
    start = time.time()
    chosen = pick(C.number_of_parts(args.base), args.parts)
    total, melded, units = {}, {}, {}
    with ProcessPoolExecutor(args.procs) as pool:
        for room, after, meld in pool.map(partial(part, args.base), chosen):
            room = C.room_name(room)
            for key, v in after.items():
                z = total.setdefault(room, {}).setdefault(key, [0, 0])
                z[0] += v[0]
                z[1] += v[1]
                units.setdefault((room, key), []).append(v)
            z = melded.setdefault(room, [0, 0, 0, 0])
            z[3] += 1
            for i in range(3):
                z[i] += meld[i]

    def half_width(room, key):
        """99% half-width from the part files as units."""
        n, y = total[room][key]
        rate = y / n
        m = len(chosen) // 2
        v = units[room, key]
        return 100 * 2.5758 * (m / (m - 1) * sum((b - rate * a) ** 2 for a, b in v)) ** .5 / n

    report = {}
    for room in total:
        n, two, seq = melded[room][:3]
        d = report[room] = {"parts": melded[room][3],
                            "three_or_more_triplets_no_chi": {"tenpai_discards": n,
                                                              "with_two_sided_percent": round(100 * two / n, 1),
                                                              "with_sequence_wait_percent": round(100 * seq / n, 1)},
                            "tenpai_percent_after_riichi": {}}
        for c in CLASSES:
            table = d["tenpai_percent_after_riichi"][c] = {}
            for b in BANDS:
                table[b] = {}
                for manner in ("from_hand", "tsumogiri"):
                    key = (c, b, manner)
                    if key in total[room]:
                        count, ready = total[room][key]
                        table[b][manner] = [round(100 * ready / count, 1), count, round(half_width(room, key), 2)]
    report["run"] = {"parts_per_room": args.parts, "seconds": round(time.time() - start)}
    C.write(args.out, "tenpai_after_riichi", report, full=args.parts >= 100)


if __name__ == "__main__":
    main()
