"""What a player can see at the moment of choosing a discard, encoded as the input of our reading model.

``look(events, me, room)`` takes the events of one hand (kyoku) from ``start_kyoku`` on, as mjai dictionaries, in which
the other players' starting hands and draws are written as ``"?"``.  The last event is the player's own draw or own
chi or pon.  ``pack`` stacks several such views into the arrays that ``riichiaudit.reader.live.Reader.ask`` takes.

Fields of a view:
    ntok, tok     the public events: (seat relative to the player + 4 * kind, tile, flags)
    hand          the player's concealed tiles, 34 counts
    misc          12 small numbers: tile just drawn (255 after a chi or pon), red fives held, round wind, hand number
                  of the wind, honba, riichi sticks, dealer, wall left, dora indicator, room, own melds, 0
    scores        the four scores in hundreds, the player's first
    vis           copies of each kind that the player can see
    gen           per kind, bit r set: the tile is already safe against opponent r (their own discards, what others
                  discarded after their riichi, or since their last discard)
    ost, ond      per opponent: riichi and number of open melds; number of discards
    j, how        the number of the coming discard (from 0) and how the tile came ("draw" or "claim")

Dora indicators turned after a kan are not counted: only the first indicator enters ``vis`` and ``misc``.
The room input is 1 for the Jade room and 0 for the Throne room of Mahjong Soul.
"""

from __future__ import annotations

import numpy as np

from riichiaudit.tiles.codes import BASE, TILE_ID

LMAX = 96
NO_DRAW = 255          # the discard after a chi or pon follows no draw; the training data hold the same number
ROOMS = {"jade": 1, "throne": 0}
WIND = {"E": 0, "S": 1, "W": 2, "N": 3}
FIELDS = (("ntok", np.uint8, ()), ("tok", np.uint8, (LMAX, 3)), ("hand", np.uint8, (34,)), ("misc", np.uint8, (12,)),
          ("scores", np.int16, (4,)), ("vis", np.uint8, (34,)), ("gen", np.uint8, (34,)), ("ost", np.uint8, (3,)),
          ("ond", np.uint8, (3,)))


class ViewError(ValueError):
    """The event stream shows a tile the player cannot see, or it is not this player's turn to discard."""


def need(ok, why: str) -> None:
    if not ok:
        raise ViewError(why)


def look(ev: list[dict], me: int, room: int = 0) -> dict:
    st = ev[0]
    need(st["type"] == "start_kyoku", "the events must start at start_kyoku")
    need(len(st["scores"]) == 4, "the model reads four-player games only")
    need(all(x == "?" for s, h in enumerate(st["tehais"]) if s != me for x in h),
         "another player's starting hand is visible")
    dl, rw = int(st["oya"]), WIND[st["bakaze"]]
    hand = [0] * 34
    red = 0
    # one row per discard, claim or quad: [event number, seat, kind (0 discard, 1 chi, 2 pon, 3 claimed quad,
    # 4 concealed quad, 5 extended quad), tile (37 kinds), flags, seat the tile came from,
    # the whole meld (34 kinds)]
    pub = []
    melds = [[] for _ in range(4)]
    river = [0] * 4
    last = [-1] * 4
    nd = [0] * 4
    opened = [0] * 4
    since = [None] * 4
    riichi = [False] * 4
    declaring = None
    draws = 0
    came = None
    how = None

    def put(p):
        nonlocal red
        t = TILE_ID[p]
        hand[BASE[t]] += 1
        if t >= 34:
            red |= 1 << (t - 34)

    def drop(p):
        nonlocal red
        t = TILE_ID[p]
        hand[BASE[t]] -= 1
        need(hand[BASE[t]] >= 0, "tile not in hand: " + p)
        if t >= 34:
            need(red >> (t - 34) & 1, "red five not in hand: " + p)
            red ^= 1 << (t - 34)

    for p in st["tehais"][me]:
        put(p)
    for n, e in enumerate(ev[1:], 1):
        ty, a = e["type"], e.get("actor")
        if ty == "dora":
            continue
        how = None
        if ty == "tsumo":
            draws += 1
            if a == me:
                put(e["pai"])
                came = TILE_ID[e["pai"]]
                how = "draw"
            else:
                need(e["pai"] == "?", "another player's draw is visible")
        elif ty == "dahai":
            t = TILE_ID[e["pai"]]
            said = declaring == a
            pub.append([n, a, 0, t, (1 if e.get("tsumogiri") else 0) | (2 if said else 0), None, None])
            river[a] |= 1 << BASE[t]
            last[a] = n
            nd[a] += 1
            opened[a] = sum(1 for m in melds[a] if m[0] != 4)
            if said:
                since[a] = n  # from the declaration tile on, what others discard is safe against this player
                declaring = None
            if a == me:
                drop(e["pai"])
        elif ty == "reach":
            declaring = a
        elif ty == "reach_accepted":
            riichi[a] = True
        elif ty in ("chi", "pon", "daiminkan"):
            need(pub and pub[-1][2] == 0 and pub[-1][1] == e["target"], "the claimed tile is not the last discard")
            pub[-1][4] |= 64
            t = TILE_ID[e["pai"]]
            own = [TILE_ID[x] for x in e["consumed"]]
            ts = [BASE[t]] + [BASE[x] for x in own]
            kd = {"chi": 1, "pon": 2, "daiminkan": 3}[ty]
            pub.append([n, a, kd, t, (BASE[t] - min(ts)) << 4 if kd == 1 else 0, e["target"], ts])
            melds[a].append((kd, ts, e["target"]))
            if a == me:
                for x in e["consumed"]:
                    drop(x)
                if kd != 3:
                    came = NO_DRAW
                    how = "claim"
        elif ty == "ankan":
            own = sorted((TILE_ID[x] for x in e["consumed"]), key=lambda x: x < 34)  # red five first
            ts = [BASE[x] for x in own]
            pub.append([n, a, 4, own[0], 0, a, ts])
            melds[a].append((4, ts, a))
            if a == me:
                for x in e["consumed"]:
                    drop(x)
        elif ty == "kakan":
            t = TILE_ID[e["pai"]]
            at = next((i for i, m in enumerate(melds[a]) if m[0] == 2 and m[1][0] == BASE[t]), None)
            need(at is not None, "extended quad without a pon")
            ts = [BASE[TILE_ID[x]] for x in e["consumed"]] + [BASE[t]]
            pub.append([n, a, 5, t, 0, melds[a][at][2], ts])
            melds[a][at] = (5, ts, melds[a][at][2])
            if a == me:
                drop(e["pai"])
        else:
            raise ViewError("unknown event, or the hand is already over: " + ty)
    need(how is not None, "the last event must be this player's draw, chi or pon")
    need(len(pub) <= LMAX, "more than %d public events" % LMAX)
    need(sum(hand) == 14 - 3 * len(melds[me]), "wrong number of tiles in hand")
    tok = [((s - me) % 4 + 4 * kd, t, fl | (0 if kd == 0 else ((frm - me) % 4) << 2)) for _, s, kd, t, fl, frm,
           _ in pub]
    vis = list(hand)
    dora = TILE_ID[st["dora_marker"]]
    vis[BASE[dora]] += 1
    for _, s, kd, t, fl, _, _ in pub:
        if kd == 0 and not fl & 64:
            vis[BASE[t]] += 1
    for s in range(4):
        for _, ts, _ in melds[s]:
            for x in ts:
                vis[x] += 1
    need(max(vis) <= 4, "a fifth copy of a tile is visible")
    gen = [0] * 34
    ost = [0] * 3
    ond = [0] * 3
    for r in range(3):
        s = (me + 1 + r) % 4
        lo = since[s] if riichi[s] else last[s]
        mask = river[s]
        for n, w, kd, t, *_ in pub:
            if n > lo and w != s and kd in (0, 5):
                mask |= 1 << BASE[t]
        for k in range(34):
            gen[k] |= (mask >> k & 1) << r
        ost[r] = int(riichi[s]) | min(opened[s], 4) << 1
        ond[r] = min(nd[s], 40)
    misc = (came, red, rw, int(st["kyoku"]) - 1, min(int(st["honba"]), 15), min(int(st["kyotaku"]), 15), (dl - me) % 4,
            max(70 - draws, 0), dora, room, len(melds[me]), 0)
    return dict(ntok=len(pub), tok=tok, hand=hand, misc=misc,
                scores=[int(st["scores"][(me + x) % 4]) // 100 for x in range(4)], vis=vis, gen=gen, ost=ost, ond=ond,
                j=nd[me], how=how)


def pack(views: list[dict]) -> dict[str, np.ndarray]:
    """A batch of views as the arrays the reading model takes."""
    out = {}
    for k, dt, shp in FIELDS:
        if k == "tok":
            t = np.full((len(views), LMAX, 3), 255, np.uint8)
            for i, v in enumerate(views):
                if v["tok"]:
                    t[i, : len(v["tok"])] = np.array(v["tok"], np.uint8)
            out[k] = t
        else:
            out[k] = np.array([v[k] for v in views], dt).reshape((len(views),) + shp)
    return out
