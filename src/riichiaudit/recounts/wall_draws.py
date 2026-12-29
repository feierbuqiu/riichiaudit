"""Do claims change the luck of the later draws?  Recorded draws against equal chances for all tiles not yet turned up.

    python -m riichiaudit.recounts.wall_draws --base DIR

Before each draw, the tiles that nobody has seen yet follow from the four starting hands, the first dora indicator and
the draws so far. The program calculates which share of them would bring the drawing player closer to tenpai and
compares it with the draws that did so: before any claim in the hand; in a player's first draw after the latest claim,
separately for a claim of their own and one of another player; in the later draws; and by whether the first discard was
a terminal or honour.

Only draws by players at least one step from tenpai are counted; a win by self-draw is not followed by a discard and is
therefore missing from the table. The drawing player must have discarded before, because in games before 25 May 2023 the
dealer's first draw is not the tile that was drawn. Everything after the first quad is left out. The tile drawn
immediately before a concealed or extended quad is not in the table either and is inferred from the hands before and
after it.

Reads seat_history and kyoku_summary; unlike the other recounts it uses all rows, whatever their ``split``. Games listed
in the file given with --exclude are left out.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyarrow.parquet as pq

from riichiaudit.recounts import common as C

COLUMNS = ["game_id", "source", "kyoku_idx", "seat", "deal_hand_n34", "d_event_idx", "d_tile", "d_pre_kind",
           "d_in_tile", "d_in_event_idx", "d_hand_n34", "d_shanten", "m_event_idx", "m_kind", "m_tiles"]
GROUPS = ("before any claim", "first draw after an own claim", "first draw after a claim by another player",
          "later draws after a claim", "first discard a terminal or honour", "first discard a 2 to 8")
ORPHANS = (0, 8, 9, 17, 18, 26, *range(27, 34))
DRAWN, REPLACEMENT = 0, 1                          # d_pre_kind: an ordinary draw, the replacement tile after a quad


@lru_cache(maxsize=None)
def partial(counts: tuple) -> tuple:
    """For one suit (9 counts) or one honour (1 count): (groups, 1 if a pair is set aside) -> most incomplete groups."""
    best: dict[tuple, int] = {}
    run = len(counts) == 9

    def go(i, c, groups, shapes, pair):
        while i < len(c) and not c[i]:
            i += 1
        if i == len(c):
            best[groups, pair] = max(best.get((groups, pair), 0), shapes)
            return

        def take(*used):
            d = list(c)
            for k in used:
                d[k] -= 1
            return tuple(d)

        if c[i] >= 3:
            go(i, take(i, i, i), groups + 1, shapes, pair)
        if run and i <= 6 and c[i + 1] and c[i + 2]:
            go(i, take(i, i + 1, i + 2), groups + 1, shapes, pair)
        if c[i] >= 2:
            go(i, take(i, i), groups, shapes + 1, pair)
            if not pair:
                go(i, take(i, i), groups, shapes, 1)
        for gap in (1, 2):
            if run and i + gap <= 8 and c[i + gap]:
                go(i, take(i, i + gap), groups, shapes + 1, pair)
        go(i, take(i), groups, shapes, pair)

    go(0, counts, 0, 0, 0)
    return tuple(best.items())


@lru_cache(maxsize=None)
def join(a: tuple, b: tuple) -> tuple:
    out: dict[tuple, int] = {}
    for (g1, p1), s1 in a:
        for (g2, p2), s2 in b:
            if p1 + p2 <= 1:
                key = min(g1 + g2, 4), p1 + p2
                out[key] = max(out.get(key, 0), s1 + s2)
    return tuple(sorted(out.items()))


def regular(parts: tuple, needed: int) -> int:
    """Shanten number of the regular form with ``needed`` groups still to come from the concealed tiles."""
    return min(2 * (needed - min(g, needed)) - min(s, needed - min(g, needed)) - p for (g, p), s in parts)


def pieces(hand) -> list[tuple]:
    return [tuple(hand[0:9]), tuple(hand[9:18]), tuple(hand[18:27])] + [(n,) for n in hand[27:]]


def special(hand) -> int:
    """Shanten number for seven pairs and thirteen orphans."""
    pairs = 6 - sum(n >= 2 for n in hand) + max(0, 7 - sum(n > 0 for n in hand))
    return min(pairs, 13 - sum(hand[k] > 0 for k in ORPHANS) - any(hand[k] >= 2 for k in ORPHANS))


def improving(hand: tuple) -> tuple[int, list[int]]:
    """The shanten number of a hand of 3n + 1 concealed tiles and the kinds that lower it."""
    parts = [partial(p) for p in pieces(hand)]
    needed, closed = sum(hand) // 3, sum(hand) == 13
    nothing = (((0, 0), 0),)
    left, right = [nothing], [nothing]
    for p in parts:
        left.append(join(left[-1], p))
    for p in reversed(parts):
        right.append(join(right[-1], p))
    right.reverse()                                              # left[i]: the pieces before i, right[i]: from i on
    now = regular(left[-1], needed)
    if closed:
        now = min(now, special(hand))
    out = []
    for k in range(34):
        if hand[k] >= 4:
            continue
        i, j = (k // 9, k % 9) if k < 27 else (k - 24, 0)
        grown = list(pieces(hand)[i])
        grown[j] += 1
        value = regular(join(join(left[i], partial(tuple(grown))), right[i + 1]), needed)
        if closed and value >= now:
            value = min(value, special(hand[:k] + (hand[k] + 1,) + hand[k + 1:]))
        if value < now:
            out.append(k)
    return now, out


def before_quad(seat: dict, event: int, kind: str, tiles) -> tuple[int, int] | None:
    """The tile drawn immediately before a concealed or extended quad: (index of the next discard, kind)."""
    i = next((n for n, e in enumerate(seat["d_event_idx"]) if e > event), None)
    if not i or seat["d_pre_kind"][i] != REPLACEMENT:
        return None
    change = np.array(seat["d_hand_n34"][i], int) - np.array(seat["d_hand_n34"][i - 1], int)
    change[C.KIND[seat["d_tile"][i]]] += 1
    change[C.KIND[seat["d_in_tile"][i]]] -= 1
    change[C.KIND[max(tiles)]] += 4 if kind == "ankan" else 1
    return (i, int(change.argmax())) if change.sum() == 1 and change.min() == 0 else None


def one(job):
    """Counts of one part file: [room, group] -> draws, improving draws, expected number, its variance."""
    base, piece, exclude = job
    dora = C.opening_dora(base, piece)
    rooms: dict[str, np.ndarray] = {}
    hands: dict[tuple, list] = {}
    games, used = set(), 0
    for row in pq.read_table(C.part_file(base, "seat_history", piece), columns=COLUMNS).to_pylist():
        if row["game_id"] not in exclude:
            games.add(row["game_id"])
            hands.setdefault((row["game_id"], row["kyoku_idx"]), []).append(row)
    for key, seats in hands.items():
        if len(seats) != 4 or key not in dora:
            continue
        used += 1
        total = rooms.setdefault(seats[0]["source"], np.zeros((len(GROUPS), 4)))
        unseen = np.full(34, 4)
        unseen[dora[key]] -= 1
        for seat in seats:
            unseen -= np.array(seat["deal_hand_n34"], int)
        unseen = unseen.tolist()
        melds = [(e, seat, kind, tiles) for seat in seats
                 for e, kind, tiles in zip(seat["m_event_idx"], seat["m_kind"], seat["m_tiles"])]
        quad = min((e for e, _, kind, _ in melds if kind not in ("chi", "pon")), default=10 ** 9)
        claims = sorted((e, seat["seat"]) for e, seat, kind, _ in melds if kind in ("chi", "pon"))
        draws = [(e, seat["seat"], i, int(C.KIND[tile])) for seat in seats
                 for i, (e, how, tile) in enumerate(zip(seat["d_in_event_idx"], seat["d_pre_kind"], seat["d_in_tile"]))
                 if how == DRAWN and e < quad]
        for e, seat, kind, tiles in melds:
            if e == quad and kind in ("ankan", "kakan"):
                found = before_quad(seat, e, kind, tiles)
                if found:
                    draws.append((e, seat["seat"], *found))
        by_seat, last = {seat["seat"]: seat for seat in seats}, {}
        for e, who, i, tile in sorted(draws):
            seat = by_seat[who]
            if i >= 1 and seat["d_shanten"][i - 1] >= 1:
                _, kinds = improving(tuple(int(n) for n in seat["d_hand_n34"][i - 1]))
                p = sum(unseen[k] for k in kinds) / sum(unseen)
                earlier = [claim for claim in claims if claim[0] < e]
                if not earlier:
                    group = 0
                elif last.get(who, -1) > earlier[-1][0]:
                    group = 3
                else:
                    group = 1 if earlier[-1][1] == who else 2
                first = C.KIND[seat["d_tile"][0]]
                for g in (group, 4 if first in ORPHANS else 5):
                    total[g] += (1, tile in kinds, p, p * (1 - p))
            unseen[tile] -= 1
            last[who] = e
    return rooms, len(games), used


def main(argv=None):
    args = C.arguments(__doc__, parts=28, argv=argv, extra=[C.EXCLUDE], per="the whole collection")
    exclude = C.excluded(args)
    n = C.number_of_parts(args.base)
    if not n:
        raise SystemExit(f"no part files in {args.base / 'seat_history'}")
    chosen = range(n)
    if 0 < args.parts < n:
        chosen = sorted({int(i) for i in np.linspace(min(3, n - 1), max(n - 4, 0), args.parts)})
        if len(chosen) < args.parts:             # a small collection: the ends are needed as well
            chosen = [int(i) for i in np.linspace(0, n - 1, args.parts)]
    print(f"{len(chosen)} of {n} part files")
    rooms: dict[str, np.ndarray] = {}
    size = np.zeros(2, int)
    with C.workers(args.procs) as pool:
        for found, *counts in pool.map(one, [(args.base, piece, exclude) for piece in chosen]):
            size += counts
            for source, total in found.items():
                rooms[source] = rooms.get(source, 0) + total
    tables = {"Both rooms": sum(rooms.values())} if len(rooms) > 1 else {}
    tables.update({C.room_name(source): rooms[source] for source in sorted(rooms)})
    report = {name: {group: {"draws": int(t[0]), "improving": int(t[1]),
                             "observed_percent": round(100 * t[1] / t[0], 4),
                             "expected_percent": round(100 * t[2] / t[0], 4),
                             "random_error_99": round(257.6 * t[3] ** 0.5 / t[0], 4)}
                     for group, t in zip(GROUPS, table) if t[0]} for name, table in tables.items()}
    draws = sum(int(t[:4, 0].sum()) for t in rooms.values())
    report = {"Sample": {"games": int(size[0]), "hands": int(size[1]), "draws": draws}, **report}
    C.write(args.out, "wall_draws", report, full=C.full_run(args))


if __name__ == "__main__":
    main()
