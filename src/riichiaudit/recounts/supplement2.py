"""Second count of two more numbers in the paper.

    python -m riichiaudit.recounts.supplement2 --base DIR

* at the moment of a riichi: how often two tiles are both in the wait, compared with counting each on its own (tiles of
  one suit three apart, and tiles of different suits);
* when the next player looks like they are collecting one suit: how often a tile of that suit can be claimed straight
  into tenpai, compared with any tile at other moments.
"""

from __future__ import annotations

import time
from functools import partial

import numpy as np
import pyarrow.parquet as pq

from riichiaudit.recounts import common as C
from riichiaudit.recounts.common import KIND


def pairs(base, piece):
    t = pq.read_table(C.part_file(base, "riichi_samples", piece),
                      columns=["source", "seat", "river_len", "river_tile", "public_seen_n34", "wait_mask",
                               "is_first_riichi"],
                      filters=[("split", "=", "test")])
    t = t.filter(t["is_first_riichi"])
    n = t.num_rows
    if not n:
        return None
    a = np.arange(n)
    seat = t["seat"].to_numpy().astype(int)
    rivers = np.asarray(t["river_tile"].combine_chunks().flatten()).reshape(n, 4, 32).astype(int)[a, seat]
    length = np.asarray(t["river_len"].combine_chunks().flatten()).reshape(n, 4).astype(int)[a, seat]
    seen = np.asarray(t["public_seen_n34"].combine_chunks().flatten()).reshape(n, 34)
    w = t["wait_mask"].to_numpy().astype(np.uint64)
    wait = ((w[:, None] >> np.arange(34, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    mine = np.zeros((n, 34), bool)
    for c in range(32):
        ok = c < length
        mine[a[ok], KIND[rivers[ok, c]]] = True
    candidates = ~mine & (seen < 4)
    out = {}
    for name in ("same suit, three apart", "different suits"):
        z = np.zeros(4)
        for i in range(27):
            for j in range(i + 1, 27):
                if (name == "same suit, three apart") != (i // 9 == j // 9 and j - i == 3):
                    continue
                if name == "different suits" and i // 9 == j // 9:
                    continue
                v = candidates[:, i] & candidates[:, j]
                x, y = wait[v, i], wait[v, j]
                z += (v.sum(), x.sum(), y.sum(), (x & y).sum())
        out[name] = z.tolist()
    return t["source"][0].as_py(), out


def feed(base, piece):
    cols = ["game_id", "source", "kyoku_idx", "seat", "d_event_idx", "d_tile", "d_hand_n34", "deal_hand_n34",
            "d_shanten", "deal_shanten", "m_event_idx", "m_kind", "m_tiles", "riichi_accepted",
            "riichi_accept_event_idx"]
    rows = pq.read_table(C.part_file(base, "seat_history", piece), columns=cols,
                         filters=[("split", "=", "test")]).to_pylist()
    if not rows:
        return None
    room = rows[0]["source"]
    games = {}
    out = {"looks like a flush": [0, 0], "other moments": [0, 0]}
    for x in rows:
        games.setdefault((x["game_id"], x["kyoku_idx"]), {})[x["seat"]] = x
    for q, g in enumerate(games.values()):
        if len(g) != 4:
            continue
        flow = sorted((e, s, i) for s in range(4) for i, e in enumerate(g[s]["d_event_idx"]))
        seen = [0] * 34
        own = {s: [] for s in range(4)}
        last = {s: -1 for s in range(4)}
        for z, (e, s, i) in enumerate(flow):
            j = (s + 1) % 4
            y = g[j]
            late = [m for m in range(len(y["m_event_idx"])) if y["m_event_idx"][m] < e and y["m_kind"][m] != "ankan"]
            if not (y["riichi_accepted"] and y["riichi_accept_event_idx"] < e):
                kinds = [int(KIND[b]) for m in late for b in y["m_tiles"][m] if 0 <= b < 37]
                suits = {k // 9 for k in kinds if k < 27}
                flush_suit = None
                if len(suits) == 1:
                    c = next(iter(suits))
                    same = sum(k // 9 == c for k in own[j] if k < 27)
                    other = sum(k < 27 for k in own[j]) - same
                    if same <= 1 and other >= 6:
                        flush_suit = c
                # other moments are many: every eleventh one is taken
                if flush_suit is not None or (z + q) % 11 == 0:
                    p = last[j]
                    hand = y["d_hand_n34"][p] if p >= 0 else y["deal_hand_n34"]
                    shanten = y["d_shanten"][p] if p >= 0 else y["deal_shanten"]
                    kinds_asked = range(9 * flush_suit, 9 * flush_suit + 9) if flush_suit is not None else range(34)
                    for k in kinds_asked:
                        if seen[k] + hand[k] >= 4:
                            continue
                        a = out["looks like a flush" if flush_suit is not None else "other moments"]
                        a[0] += 1
                        if shanten == 1 and C.claim_to_tenpai(hand, k, True)[2]:
                            a[1] += 1
            b = int(KIND[g[s]["d_tile"][i]])
            seen[b] += 1
            own[s].append(b)
            last[s] = i
    return room, out


def main(argv=None):
    args = C.arguments(__doc__, parts=40, argv=argv)
    start = time.time()
    picks = C.chosen_parts(args)
    both, calls = {}, {}
    with C.workers(args.procs) as pool:
        for room, out in C.not_empty(pool.map(partial(pairs, args.base), picks)):
            for k, v in out.items():
                both[C.room_name(room), k] = both.get((C.room_name(room), k), 0) + np.array(v)
        for room, out in C.not_empty(pool.map(partial(feed, args.base), picks)):
            for k, v in out.items():
                calls[C.room_name(room), k] = calls.get((C.room_name(room), k), 0) + np.array(v)
    report = {}
    for (room, k), v in sorted(both.items()):
        entry = report.setdefault(room, {}).setdefault("both_tiles_waited_times_independent [pairs, ratio]", {})
        entry[k] = [int(v[0]), round(float(v[3] / v[0] / (v[1] / v[0] * v[2] / v[0])), 3) if v[1] * v[2] else None]
    for (room, k), v in sorted(calls.items()):
        entry = report.setdefault(room, {}).setdefault("next_player_can_claim_into_tenpai [tiles, %]", {})
        entry[k] = [int(v[0]), round(100 * float(v[1] / v[0]), 2) if v[0] else None]
    report["run"] = {"part_files": len(picks), "seconds": round(time.time() - start)}
    C.write(args.out, "supplement2", report, full=C.full_run(args))


if __name__ == "__main__":
    main()
