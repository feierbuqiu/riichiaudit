"""Second count of the numbers of the eight dimensions of reading that enter the paper.

    python -m riichiaudit.recounts.eight_questions --base DIR

The letters q2 to q8 are the older numbers of the questions.  In the order of the paper (Table 5): q3 dimension 1,
tenpai status; q4 dimension 3, deal-in cost; q5 dimension 4, claim probability; q2 dimension 5, wall content; q6
dimension 6, release probability; q7 dimension 7, push/fold stance; q8 dimension 8, updating after a safe passage.
Dimension 2, the deal-in probability, is counted by ``block_share``.

q2  at a player's ninth discard: how often an unseen 3-7 is still in the wall, by how many of its four neighbouring
    kinds the other three players have discarded (only tiles whose suit all three have discarded)
q3  tenpai rate of an opponent with open melds, by number of melds and whether the last discard was right after a
    claim, from the hand, or the drawn tile
q4  average points an unsafe tile loses, by the number of dora shown in the opponent's melds (only waiting tiles on
    which the opponent can win by ron: with a yaku, and not in furiten)
q5  how often a 1-shanten player claims a discard that would make them tenpai
q6  how often a tile is discarded within five turns after someone's riichi (with and without survival adjustment)
q7  whether the player who discards a tile after someone's riichi is tenpai
q8  after one tile has passed a riichi: how dangerous another tile is (every riichi, also those in furiten)

The tile with which a riichi is declared is left out of q7: the declaration itself shows that the hand is tenpai.  With
several players in riichi, a tile is safe if all of them have passed it, and suji refers to the one with the lowest seat
number.  Dora are those of the first indicator.
"""

from __future__ import annotations

import time
from functools import partial

import numpy as np

from riichiaudit.recounts import common as C
from riichiaudit.recounts.common import KIND


def seats_part(base, piece, exclude=frozenset()):
    """Questions 2, 5, 6 and 7 from the discard sequences of every seat (test games)."""
    cols = ["game_id", "source", "split", "kyoku_idx", "seat", "deal_hand_n34", "deal_shanten", "d_event_idx",
            "d_tile", "d_tsumogiri", "d_riichi_decl", "d_hand_n34", "d_shanten", "d_tenpai", "d_n_open_melds",
            "m_event_idx", "m_kind", "m_tiles", "m_called_tile", "m_called_discard_idx", "riichi_accepted",
            "riichi_accept_event_idx", "dealt_in"]
    rows = C.test_rows(base, "seat_history", piece, cols, exclude).to_pylist()
    riichi = C.test_rows(base, "riichi_samples", piece, ["kyoku_idx", "dora_markers"], exclude).to_pylist()
    if not rows:
        return None
    dora = {(x["game_id"], x["kyoku_idx"]): C.dora_of(int(KIND[x["dora_markers"][0]])) for x in riichi}
    room = rows[0]["source"]
    marker = C.opening_dora(base, piece)
    games = {}
    for x in rows:
        games.setdefault((x["game_id"], x["kyoku_idx"]), {})[x["seat"]] = x
    call, after_riichi, risk, hit, raw, wall = {}, {}, {}, {}, {}, {}

    def add(d, key, value):
        a = d.setdefault(key, [0, 0])
        a[0] += 1
        a[1] += value

    for key, g in games.items():
        if len(g) != 4:
            continue
        accepted = {s: (g[s]["riichi_accept_event_idx"] if g[s]["riichi_accepted"] else None) for s in range(4)}
        dora_kind = dora.get(key, -1)          # only used in hands with a riichi
        called = {}                            # index of a claimed discard -> (seat, kind of claim)
        melds = []                             # (event index, kinds that become visible)
        for s in range(4):
            x = g[s]
            for e, kind, tiles, taken, discard_index in zip(x["m_event_idx"], x["m_kind"], x["m_tiles"],
                                                             x["m_called_tile"], x["m_called_discard_idx"]):
                kinds = [int(KIND[b]) for b in tiles if 0 <= b < 37]
                if kind in ("chi", "pon", "daiminkan"):
                    called[discard_index] = (s, kind)
                    kinds.remove(int(KIND[taken]))
                    melds.append((e, kinds))
                elif kind == "kakan":
                    melds.append((e, kinds[-1:]))
                else:
                    melds.append((e, kinds))
        melds.sort()
        flow = sorted((e, s, i) for s in range(4) for i, e in enumerate(g[s]["d_event_idx"]))
        seen = [0] * 34
        seen[marker[key]] += 1
        own = {s: set() for s in range(4)}          # kinds each player has discarded
        passed = {s: set() for s in range(4)}       # kinds that passed each player after their riichi
        last = {s: -1 for s in range(4)}            # index of each player's last discard
        first = set()
        mp = 0
        for q, (e, s, i) in enumerate(flow):
            while mp < len(melds) and melds[mp][0] < e:
                for b in melds[mp][1]:
                    seen[b] += 1
                mp += 1
            x = g[s]
            k = int(KIND[x["d_tile"][i]])
            live = [r for r in range(4) if r != s and accepted[r] is not None and accepted[r] < e]
            # q7 and q6: after somebody else's riichi, players whose own riichi has not been accepted before
            if live and (accepted[s] is None or e < accepted[s]):
                both = set.intersection(*[own[r] | passed[r] for r in live])
                c = C.safety(k, both, own[live[0]], seen)
                name = "dora" if (k == dora_kind and c != "genbutsu") else c
                if not x["d_riichi_decl"][i]:
                    add(after_riichi, (name, bool(x["d_tsumogiri"][i])), x["d_tenpai"][i])
                if s not in first:
                    first.add(s)
                    hand = list(x["d_hand_n34"][i])
                    hand[k] += 1
                    future = [int(KIND[b]) for b in x["d_tile"][i:i + 8]]
                    for c34 in range(34):
                        if not hand[c34]:
                            continue
                        cell = (C.safety(c34, both, own[live[0]], seen), c34 == dora_kind)
                        t1 = next((a + 1 for a, b in enumerate(future) if b == c34), 0)
                        add(raw, cell, 1 if 1 <= t1 <= 5 else 0)
                        for step in range(1, min(5, len(future), t1 or 9) + 1):
                            risk[cell + (step,)] = risk.get(cell + (step,), 0) + 1
                            if step == t1:
                                hit[cell + (step,)] = hit.get(cell + (step,), 0) + 1
            # q2: at the ninth discard
            if i == 8:
                hand = list(x["d_hand_n34"][i])
                hand[k] += 1
                three = [j for j in range(4) if j != s]
                theirs = [g[j]["d_hand_n34"][last[j]] if last[j] >= 0 else g[j]["deal_hand_n34"] for j in three]
                for c34 in range(27):
                    number = c34 % 9 + 1
                    left = 4 - seen[c34] - hand[c34]
                    if not 3 <= number <= 7 or left <= 0:
                        continue
                    if not all(any(z // 9 == c34 // 9 and z < 27 for z in own[j]) for j in three):
                        continue
                    near = sum(any(c34 + d in own[j] for j in three) for d in (-2, -1, 1, 2))
                    a = wall.setdefault(near, [0, 0])
                    a[0] += left
                    a[1] += left - sum(z[c34] for z in theirs)
            # q5: a 1-shanten player who would be tenpai by claiming this tile
            if not (q == len(flow) - 1 and x["dealt_in"]):
                who = called.get(e)
                for j in range(4):
                    if j == s or (accepted[j] is not None and e >= accepted[j]):
                        continue
                    y = g[j]
                    p = last[j]
                    shanten = y["d_shanten"][p] if p >= 0 else y["deal_shanten"]
                    if shanten != 1:
                        continue
                    hand = y["d_hand_n34"][p] if p >= 0 else y["deal_hand_n34"]
                    n_open = y["d_n_open_melds"][p] if p >= 0 else 0
                    pon, chi, ok = C.claim_to_tenpai(hand, k, j == (s + 1) % 4)
                    if not ok:
                        continue
                    # somebody else's pon or kan takes precedence over a chi
                    if who and who[0] != j and who[1] in ("pon", "daiminkan") and not pon:
                        continue
                    add(call, ("pon" if pon else "chi", min(n_open, 3)), 1 if who and who[0] == j else 0)
            seen[k] += 1
            own[s].add(k)
            for r in range(4):
                if accepted[r] is not None and accepted[r] < e:
                    passed[r].add(k)
            last[s] = i
    return room, call, after_riichi, risk, hit, raw, wall


def riichi_part(base, piece, exclude=frozenset()):
    """q8: after one tile has passed a riichi, how dangerous is another one."""
    t = C.test_rows(base, "riichi_samples", piece,
                    ["source", "seat", "river_len", "river_tile", "public_seen_n34", "wait_mask"], exclude)
    n = t.num_rows
    if not n:
        return None
    room = t["source"][0].as_py()
    rivers = np.array(t["river_tile"].to_pylist(), dtype=np.int64).reshape(n, 4, 32)
    lengths = np.array(t["river_len"].to_pylist(), dtype=np.int64)
    seat = t["seat"].to_numpy()
    seen = np.array(t["public_seen_n34"].to_pylist(), dtype=np.int64)
    w = t["wait_mask"].to_numpy().astype(np.uint64)
    wait = ((w[:, None] >> np.arange(34, dtype=np.uint64)) & np.uint64(1)).astype(bool)
    mine = np.zeros((n, 34), bool)
    a = np.arange(n)
    for c in range(32):
        ok = c < lengths[a, seat]
        mine[a[ok], KIND[rivers[a[ok], seat[ok], c]]] = True
    candidates = ~mine & (seen < 4)
    out = {}
    for name in ("suji3", "other_suit"):
        total = [0, 0, 0, 0]
        for i in range(27):
            for j in range(27):
                if i == j:
                    continue
                if name == "suji3" and not (i // 9 == j // 9 and abs(i - j) == 3):
                    continue
                if name == "other_suit" and i // 9 == j // 9:
                    continue
                v = candidates[:, i] & candidates[:, j]
                after_pass = v & ~wait[:, i]
                total[0] += int(v.sum())
                total[1] += int((v & wait[:, j]).sum())
                total[2] += int(after_pass.sum())
                total[3] += int((after_pass & wait[:, j]).sum())
        out[name] = total
    return room, out


def open_part(base, piece, exclude=frozenset()):
    """q3 and q4 from the moments after an opponent with open melds has discarded."""
    t = C.test_rows(base, "open_samples", piece,
                    ["source", "seat", "is_dealer", "after_call", "discard_tsumogiri", "n_open_melds", "is_tenpai",
                     "n_markers", "dora_markers", "river_len", "river_tile", "melds", "public_seen_n34",
                     "yaku_ron_mask", "furiten", "ron_pay"], exclude)
    n = t.num_rows
    if not n:
        return None
    room = t["source"][0].as_py()

    def column(name):
        return t[name].to_numpy(zero_copy_only=False)

    action = np.where(column("after_call"), 0, np.where(column("discard_tsumogiri"), 2, 1))
    n_open = np.clip(column("n_open_melds"), 1, 3)
    ready = column("is_tenpai")
    q3 = {(int(m), int(a)): [int(((n_open == m) & (action == a)).sum()),
                              int((ready & (n_open == m) & (action == a)).sum())]
          for m in (1, 2, 3) for a in (0, 1, 2)}
    seat = column("seat").astype(np.int64)
    meld_cells = np.array(t["melds"].to_pylist(), dtype=np.int64).reshape(n, 4, 4, 8)[np.arange(n), seat]
    # a meld cell has eight numbers: the kind of meld, then its four tiles; concealed quads do not count as shown
    shown = (meld_cells[:, :, 0] >= 1) & (meld_cells[:, :, 0] <= 4)
    mine = np.where(shown[:, :, None], meld_cells[:, :, 1:5], -1).reshape(n, 16)
    markers = np.array(t["dora_markers"].to_pylist(), dtype=np.int64)
    n_markers = column("n_markers")
    dora_table = np.array([C.dora_of(int(KIND[b])) if b >= 0 else -9 for b in range(37)] + [-9])
    red = np.isin(mine, (34, 35, 36)).sum(1)
    kinds = np.where(mine >= 0, KIND[np.clip(mine, 0, 36)], -1)
    shown_dora = red.copy()
    for c in range(markers.shape[1]):
        d = np.where((c < n_markers) & (markers[:, c] >= 0), dora_table[np.clip(markers[:, c], 0, 36)], -9)
        shown_dora += (kinds == d[:, None]).sum(1)
    shown_dora = np.clip(shown_dora, 0, 3)
    rivers = np.array(t["river_tile"].to_pylist(), dtype=np.int64).reshape(n, 4, 32)
    lengths = np.array(t["river_len"].to_pylist(), dtype=np.int64)
    own = np.zeros((n, 34), bool)
    a = np.arange(n)
    for c in range(32):
        ok = c < lengths[a, seat]
        own[a[ok], KIND[rivers[a[ok], seat[ok], c]]] = True
    seen = np.array(t["public_seen_n34"].to_pylist(), dtype=np.int64)
    candidates = ~own & (seen < 4)
    wins = C.ron_kinds(t)
    pay = np.array(t["ron_pay"].to_pylist(), dtype=np.float64)
    loss = np.where(candidates & wins, pay, 0).sum(1)
    dealer = column("is_dealer")
    q4 = {}
    for v in range(4):
        for d in (0, 1):
            m = (shown_dora == v) & (dealer == bool(d))
            q4[(v, d)] = [int(candidates[m].sum()), float(loss[m].sum()), int((candidates & wins)[m].sum())]
    return room, q3, q4


def work(base, exclude, job):
    kind, piece = job
    return kind, {"s": seats_part, "r": riichi_part, "o": open_part}[kind](base, piece, exclude)


def merge(into, more):
    for key, value in more.items():
        if isinstance(value, list):
            old = into.setdefault(key, [0] * len(value))
            for i, x in enumerate(value):
                old[i] += x
        else:
            into[key] = into.get(key, 0) + value


def rate(a):
    return C.percent(a[1], a[0])


def report_room(box):
    call, after_riichi, risk, hit, raw, wall = box["s"]
    adjusted = {}
    for (c, d) in raw:
        keep = 1.0
        for step in range(1, 6):
            r = risk.get((c, d, step), 0)
            keep *= 1 - (hit.get((c, d, step), 0) / r if r else 0)
        adjusted[f'{c}{"_dora" if d else ""}'] = [raw[(c, d)][0], round(100 * (1 - keep), 2), rate(raw[(c, d)])]
    q3, q4 = box["o"]
    how = ("right after a claim", "from hand", "drawn tile")
    return {
        "q2_unseen_3_to_7_in_wall_by_neighbours_discarded_by_others": {
            str(k): [v[0], rate(v)] for k, v in sorted(wall.items())},
        "q3_tenpai_rate_open_hands_by_melds_and_last_discard": {
            f"{m} melds, {how[a]}": [v[0], rate(v)] for (m, a), v in sorted(q3.items())},
        "q4_points_lost_per_unsafe_tile_by_dora_shown [tiles, points per tile, points per deal-in]": {
            f'{"dealer" if d else "non-dealer"}, {v} dora shown': [x[0], round(x[1] / x[0], 1),
                                                                   round(x[1] / max(x[2], 1))]
            for (v, d), x in sorted(q4.items(), key=lambda z: (z[0][1], z[0][0])) if x[0]},
        "q5_claim_rate_when_the_claim_gives_tenpai": {
            f"{k}, {m} melds": [v[0], rate(v)] for (k, m), v in sorted(call.items())},
        "q6_discarded_within_five_turns_after_riichi [tiles, adjusted %, raw %]": dict(sorted(adjusted.items())),
        "q7_tenpai_of_the_player_discarding_after_riichi": {
            f'{c}, {"drawn tile" if t else "from hand"}': [v[0], rate(v)]
            for (c, t), v in sorted(after_riichi.items())},
        "q8_after_one_tile_passes [pairs, deal-in %, deal-in % after the pass]": {
            k: [v[0], C.percent(v[1], v[0], 3), C.percent(v[3], v[2], 3)] for k, v in box["r"][0].items()},
    }


def away_from_the_ends(n: int, k: int) -> list[int]:
    """The choice behind the stored results: k part files of each half, a few files away from both ends."""
    return [int(x) for x in (*np.linspace(3, n // 2 - 5, k), *np.linspace(n // 2 + 5, n - 4, k))]


def main(argv=None):
    args = C.arguments(__doc__, parts=40, argv=argv, extra=[C.EXCLUDE])
    pick = C.chosen_parts(args, choose=away_from_the_ends)
    start = time.time()
    rooms = {}
    with C.workers(args.procs) as pool:
        for kind, result in pool.map(partial(work, args.base, C.excluded(args)), [(k, p) for p in pick for k in "sro"]):
            if result is None:
                continue
            room = rooms.setdefault(C.room_name(result[0]),
                                    {"s": [{}, {}, {}, {}, {}, {}], "r": [{}], "o": [{}, {}]})
            for d, e in zip(room[kind], result[1:]):
                merge(d, e)
    out = {room: report_room(box) for room, box in sorted(rooms.items())}
    out["run"] = {"part_files": len(pick), "seconds": round(time.time() - start)}
    C.write(args.out, "eight_questions", out, full=C.full_run(args))


if __name__ == "__main__":
    main()
