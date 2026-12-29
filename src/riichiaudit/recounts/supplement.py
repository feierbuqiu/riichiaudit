"""Second count of three more things in the paper.

    python -m riichiaudit.recounts.supplement --base DIR

* opponents with open melds and their likely hands (all triplets, all simples, one suit, no value tile shown): how often
  a tile that is not already safe deals in (only waiting tiles on which the opponent can win by ron);
* after a riichi, how often the riichi can win on one of the remaining tiles once 1, 2, ... new kinds have passed
  (a hand in furiten, at the declaration or because a waiting tile has passed since, cannot win on any);
* without a riichi, how often a tile held is discarded within the next five discards.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from riichiaudit.recounts import common as C
from riichiaudit.recounts.common import KIND

TERMINAL_OR_HONOR = np.array([k < 27 and k % 9 in (0, 8) or k >= 27 for k in range(34)])
SIMPLE = ~TERMINAL_OR_HONOR


def grid(column, shape):
    return np.asarray(column.combine_chunks().flatten()).reshape(shape)


def open_part(base, piece, exclude=frozenset()):
    t = C.test_rows(base, "open_samples", piece,
                    ["source", "seat", "seat_wind", "round_wind", "river_len", "river_tile", "melds",
                     "public_seen_n34", "yaku_ron_mask", "furiten"], exclude)
    n = t.num_rows
    room = t["source"][0].as_py()
    a = np.arange(n)
    seat = t["seat"].to_numpy().astype(np.int64)
    cells = grid(t["melds"], (n, 4, 4, 8)).astype(np.int64)[a, seat]
    shown = (cells[:, :, 0] >= 1) & (cells[:, :, 0] <= 4)
    tiles = np.where(shown[:, :, None], cells[:, :, 1:5], -1)
    kind = np.where(tiles >= 0, KIND[np.clip(tiles, 0, 36)], -1)             # [n, 4 melds, 4 tiles]
    chi = shown & ((kind[:, :, 0] != kind[:, :, 1]) | (kind[:, :, 1] != kind[:, :, 2]))
    n_melds = shown.sum(1)
    rivers = grid(t["river_tile"], (n, 4, 32)).astype(np.int64)[a, seat]
    length = grid(t["river_len"], (n, 4)).astype(np.int64)[a, seat]
    cut = np.where(np.arange(32)[None] < length[:, None], KIND[np.clip(rivers, 0, 36)], -1)
    mine = np.zeros((n, 34), bool)
    for c in range(32):
        ok = cut[:, c] >= 0
        mine[a[ok], cut[ok, c]] = True
    seen = grid(t["public_seen_n34"], (n, 34)).astype(np.int64)
    candidates = ~mine & (seen < 4)
    wins = C.ron_kinds(t)
    out = {}

    def put(name, who, what):
        v = candidates & who[:, None] & what
        out[name] = [int(v.sum()), int((v & wins).sum())]

    flat = kind.reshape(n, 16)
    on = flat >= 0
    # three or more melds, none of them a chi: by the copies of the tile already visible
    triplets = (n_melds >= 3) & ~chi.any(1)
    for s in range(4):
        put(f"3+ groups all pon or kan, {s} seen", triplets, seen == s)
    # only simples shown, and three or more terminals or honours among their own discards
    simple_melds = (n_melds >= 1) & ~((on & TERMINAL_OR_HONOR[np.clip(flat, 0, 33)]).any(1))
    terminal_discards = ((cut >= 0) & TERMINAL_OR_HONOR[np.clip(cut, 0, 33)]).sum(1)
    put("melds all simples, 3+ terminals or honours discarded: simples", simple_melds & (terminal_discards >= 3),
        np.broadcast_to(SIMPLE, (n, 34)))
    put("melds all simples, 3+ terminals or honours discarded: terminals and honours",
        simple_melds & (terminal_discards >= 3), np.broadcast_to(TERMINAL_OR_HONOR, (n, 34)))
    # only one suit among the melded number tiles, at most one tile of it discarded and six or more of the others
    suit = np.where(on & (flat < 27), flat // 9, -1)
    has = np.stack([(suit == s).any(1) for s in range(3)], 1)
    one = has.sum(1) == 1
    which = has.argmax(1)
    cut_suit = np.where((cut >= 0) & (cut < 27), cut // 9, -1)
    per_suit = np.stack([(cut_suit == s).sum(1) for s in range(3)], 1)
    same = per_suit[a, which]
    other = per_suit.sum(1) - same
    flush_like = one & (same <= 1) & (other >= 6)
    ks = np.arange(34)[None]
    put("looks like a flush: that suit", flush_like, (ks < 27) & (ks // 9 == which[:, None]))
    put("looks like a flush: the other suits", flush_like, (ks < 27) & (ks // 9 != which[:, None]))
    # no value tile shown and a terminal in the melds: value tiles by the copies visible
    seat_wind = t["seat_wind"].to_numpy().astype(np.int64)
    round_wind = t["round_wind"].to_numpy().astype(np.int64)
    value = np.zeros((n, 34), bool)
    value[:, 31:34] = True
    value[a, 27 + seat_wind % 4] = True
    value[a, 27 + round_wind % 4] = True
    has_value = np.zeros(n, bool)
    for c in range(16):
        has_value |= on[:, c] & value[a, np.clip(flat[:, c], 0, 33)]
    terminal_meld = (on & (flat < 27) & TERMINAL_OR_HONOR[np.clip(flat, 0, 33)]).any(1)
    for s in range(3):
        put(f"no value tile shown, a terminal shown: value tile with {s} seen", ~has_value & terminal_meld,
            value & (seen == s))
    return room, out


def seat_part(base, piece, exclude=frozenset()):
    rows = C.test_rows(base, "seat_history", piece,
                       ["source", "kyoku_idx", "seat", "d_event_idx", "d_tile", "d_hand_n34", "riichi_accepted",
                        "riichi_accept_event_idx", "result_type", "dealt_in"], exclude).to_pylist()
    riichi = C.test_rows(base, "riichi_samples", piece,
                         ["kyoku_idx", "seat", "is_first_riichi", "accept_event_idx", "river_len", "river_tile",
                          "public_seen_n34", "wait_mask", "furiten"], exclude).to_pylist()
    marker = C.opening_dora(base, piece)
    room = rows[0]["source"]
    games = {}
    for x in rows:
        games.setdefault((x["game_id"], x["kyoku_idx"]), {})[x["seat"]] = x
    after_riichi, step = {}, {}
    # after the first riichi: each new kind discarded (by anyone) that was not won
    for x in riichi:
        g = games.get((x["game_id"], x["kyoku_idx"]))
        if not x["is_first_riichi"] or g is None or len(g) != 4:
            continue
        w = int(x["wait_mask"])
        wait = [(w >> k) & 1 for k in range(34)]
        safe = {int(KIND[x["river_tile"][x["seat"] * 32 + c]]) for c in range(x["river_len"][x["seat"]])}
        seen = list(x["public_seen_n34"])
        furiten = bool(x["furiten"])
        flow = sorted((e, s, i) for s in range(4) for i, e in enumerate(g[s]["d_event_idx"]) if e > x["accept_event_idx"])
        k = 0
        for q, (e, s, i) in enumerate(flow):
            b = int(KIND[g[s]["d_tile"][i]])
            if q == len(flow) - 1 and g[s]["dealt_in"]:
                break                                       # claimed for a win, so it did not pass
            seen[b] += 1
            furiten = furiten or bool(wait[b])              # a waiting tile that was not won on
            if b in safe:
                continue
            safe.add(b)
            k += 1
            if k > 8:
                break
            left = [z for z in range(34) if z not in safe and seen[z] < 4]
            a = after_riichi.setdefault(k, [0, 0])
            a[0] += len(left)
            a[1] += 0 if furiten else sum(wait[z] for z in left)
    # without a riichi: each kind left in the hand after a discard; is it discarded within the next five discards?
    # Hands that end first are handled by survival analysis.
    for key, g in games.items():
        if len(g) != 4:
            continue
        first = min([g[s]["riichi_accept_event_idx"] for s in range(4) if g[s]["riichi_accepted"]], default=10 ** 9)
        dora_kind = C.dora_of(marker[key])
        for s in range(4):
            x = g[s]
            discards = [int(KIND[b]) for b in x["d_tile"]]
            for i, e in enumerate(x["d_event_idx"]):
                if e >= first or i % 3 != 2:
                    continue                                # every third discard is enough
                hand = x["d_hand_n34"][i]
                future = discards[i + 1:i + 6]
                for c in range(34):
                    if not hand[c]:
                        continue
                    number = c % 9 + 1
                    if c >= 31:
                        name = "dragon"
                    elif c >= 27:
                        continue                            # whether a wind counts depends on the seat
                    else:
                        name = {1: "1 or 9", 9: "1 or 9", 2: "2 or 8", 8: "2 or 8", 3: "3 or 7",
                                7: "3 or 7"}.get(number, "4, 5 or 6")
                    name += ", dora" if c == dora_kind else ""
                    t1 = next((a + 1 for a, b in enumerate(future) if b == c), 0)
                    for z in range(1, min(5, len(future), t1 or 9) + 1):
                        a = step.setdefault((name, z), [0, 0])
                        a[0] += 1
                        a[1] += z == t1
    return room, after_riichi, step


def main(argv=None):
    args = C.arguments(__doc__, parts=40, argv=argv, extra=[C.EXCLUDE])
    exclude = C.excluded(args)
    start = time.time()
    picks = [p for half in C.halves(C.number_of_parts(args.base)) for p in C.spread(half, args.parts)]
    opened, riichi, steps = {}, {}, {}
    with ProcessPoolExecutor(args.procs) as pool:
        a = pool.map(partial(open_part, args.base, exclude=exclude), picks)
        b = pool.map(partial(seat_part, args.base, exclude=exclude), picks)
        for room, out in a:
            for k, v in out.items():
                q = opened.setdefault((C.room_name(room), k), [0, 0])
                q[0] += v[0]
                q[1] += v[1]
        for room, left, step in b:
            room = C.room_name(room)
            for k, v in left.items():
                q = riichi.setdefault((room, k), [0, 0])
                q[0] += v[0]
                q[1] += v[1]
            for k, v in step.items():
                q = steps.setdefault((room,) + k, [0, 0])
                q[0] += v[0]
                q[1] += v[1]
    report = {}
    for room in sorted({k[0] for k in opened}):
        x = report[room] = {}
        x["open_hands_deal_in_rate_of_unsafe_tiles [tiles, deal-in %]"] = {
            k: [v[0], round(100 * v[1] / max(1, v[0]), 3)] for (r, k), v in opened.items() if r == room}
        x["after_riichi_deal_in_rate_by_new_kinds_passed [tiles, deal-in %]"] = {
            str(k): [v[0], round(100 * v[1] / v[0], 3)] for (r, k), v in sorted(riichi.items()) if r == room}
        survival = {}
        for name in sorted({k[1] for k in steps if k[0] == room}):
            alive = 1.
            for z in range(1, 6):
                v = steps.get((room, name, z), [1, 0])
                alive *= 1 - v[1] / v[0]
            survival[name] = [steps[(room, name, 1)][0], round(100 * (1 - alive), 2)]
        x["no_riichi_discarded_within_five_turns [tiles, adjusted %]"] = survival
    report["run"] = {"parts_per_half": args.parts, "seconds": round(time.time() - start)}
    C.write(args.out, "supplement", report, full=args.parts >= 40)


if __name__ == "__main__":
    main()
