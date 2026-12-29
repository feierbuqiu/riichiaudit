"""Pack full game records into the arrays our reading model is trained on.

    python -m riichiaudit.reader.pack --logs DIR_OR_ZIP --out DIR [--room jade] [--per-part 256]

The logs are mjai events with every tile visible, one file per game (a folder or a zip).  Every discard, claim and
kan of every hand (kyoku) becomes one event row; with each discard the player's concealed tiles after it are kept,
and, when the player is then tenpai, the waiting tiles and those that have a yaku.  These are the answers the model
is trained on; what a player can see is computed during training (``riichiaudit.reader.feed``).  ``games.npz``
records each game's name and role (0 training, 1 selection, 2 test), drawn by a hash of the name (70, 5 and 25 per
cent).  Three-player games and logs that hide tiles or contradict themselves are left out and reported.  Needs
``mahjong``.

``--out`` must not hold packed games yet: part files of an earlier run would be read together with the new ones.

Arrays in ``part-NNNN.npz``:
  per hand (``K_``): gid game number, kidx hand number in the game, rw round wind, rn hand number of the wind, dealer,
    honba, kyotaku riichi sticks, dind dora indicator, room, scores in hundreds, decl event of an accepted riichi (255),
    ne number of events, d_hand starting hands, d_w, d_y their waits and waits with a yaku, d_sh their shanten;
  per event (``E_``): s seat, k kind (0 discard, 1 chi, 2 pon, 3 claimed quad, 4 concealed quad, 5 extended quad),
    t tile (37 kinds), f flags (1 tsumogiri, 2 riichi declaration, 64 claimed; chi position times 16), src seat of the
    tile claimed, pre how the turn began (0 draw, 1 kan replacement, 2 claim), inn tile drawn (255 none), wall tiles
    left, hand after a discard (four 32-bit words, three bits per kind), red red fives held, sh shanten after a discard
    (9 other), nm melds, no open melds;
  per tenpai discard (``W_``): w waiting tiles, y waiting tiles with a yaku (all of them once in riichi).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from riichiaudit.benchmark.build import split_hands
from riichiaudit.logs import files
from riichiaudit.logs.corpus import evcore
from riichiaudit.tiles.codes import BASE, TILE_ID

ROOMS = {"jade": 1, "throne": 0}
WIND = {"E": 0, "S": 1, "W": 2, "N": 3}
SHIFT = np.array([3 * (k % 9) if k < 27 else 3 * (k - 27) for k in range(34)], np.uint32)
WORD = np.array([k // 9 if k < 27 else 3 for k in range(34)])
CALL_KIND = {"chi": 1, "pon": 2, "daiminkan": 3, "ankan": 4, "kakan": 5}
K_TYPES = {"gid": np.int32, "kidx": np.int8, "rw": np.uint8, "rn": np.uint8, "dealer": np.uint8, "honba": np.uint8,
           "kyotaku": np.uint8, "dind": np.uint8, "room": np.uint8, "scores": np.int16, "decl": np.uint8,
           "ne": np.int64, "d_hand": np.uint32, "d_w": np.uint64, "d_y": np.uint64, "d_sh": np.int8}
E_TYPES = {"s": np.uint8, "k": np.uint8, "t": np.uint8, "f": np.uint8, "src": np.uint8, "pre": np.uint8,
           "inn": np.uint8, "wall": np.uint8, "hand": np.uint32, "red": np.uint8, "sh": np.int8, "nm": np.uint8,
           "no": np.uint8}
SHAPES = {"scores": (4,), "decl": (4,), "d_hand": (4, 4), "d_w": (4,), "d_y": (4,), "d_sh": (4,), "hand": (4,)}


def squeeze(counts) -> np.ndarray:
    """34 tile counts -> four 32-bit words, three bits per kind."""
    out = np.zeros(4, np.uint32)
    for k in range(34):
        out[WORD[k]] |= np.uint32(counts[k]) << SHIFT[k]
    return out


def bits(mask: int):
    return [k for k in range(34) if mask >> k & 1]


def yaku_waits(counts, melds, waits: int, seat_wind: int, round_wind: int) -> int:
    """The waits that can be claimed: those with a yaku (riichi not counted)."""
    groups = [(m[0], m[1]) for m in melds]
    return sum(1 << k for k in bits(waits) if evcore.has_yaku(list(counts), groups, k, seat_wind, round_wind, False))


def pack_hand(events: list[dict], room: int) -> tuple[dict, list[dict], list[tuple[int, int]]]:
    """One hand -> (per-hand values, event rows, waits of the tenpai discards)."""
    start = events[0]
    dealer = int(start["oya"])
    rw = WIND[start["bakaze"]]
    hands = [[TILE_ID[x] for x in h] for h in start["tehais"]]
    counts = [[0] * 34 for _ in range(4)]
    for s in range(4):
        for t in hands[s]:
            counts[s][BASE[t]] += 1
    melds = [[] for _ in range(4)]  # (kind code, sorted kinds, seat the claimed tile came from)
    accepted = [False] * 4
    declaring = [False] * 4
    after_kan = [False] * 4
    pre = [0] * 4
    drawn = [255] * 4
    rows, waits, decl_row = [], [], [255] * 4
    draws = 0
    k_values = {"rw": rw, "rn": int(start["kyoku"]) - 1, "dealer": dealer, "honba": min(int(start["honba"]), 15),
                "kyotaku": min(int(start["kyotaku"]), 15), "dind": TILE_ID[start["dora_marker"]], "room": room,
                "scores": [int(x) // 100 for x in start["scores"]]}
    d_hand, d_w, d_y, d_sh = [], [], [], []
    for s in range(4):
        sh, w = evcore.shape_and_waits(bytes(counts[s]), 0)
        d_hand.append(squeeze(counts[s]))
        d_sh.append(sh)
        d_w.append(w if sh == 0 else 0)
        d_y.append(yaku_waits(counts[s], [], w, (s - dealer) % 4, rw) if sh == 0 else 0)
    k_values.update(d_hand=d_hand, d_w=d_w, d_y=d_y, d_sh=d_sh)

    def row(s, kind, tile, flags, **more):
        values = {"s": s, "k": kind, "t": tile, "f": flags, "src": 0, "pre": 0, "inn": 255,
                  "wall": max(70 - draws, 0), "hand": np.zeros(4, np.uint32), "red": 0, "sh": 9, "nm": 0, "no": 0}
        values.update(more)
        rows.append(values)

    last_discard = None
    for e in events[1:]:
        t = e["type"]
        if t in ("hora", "ryukyoku", "end_kyoku"):
            break
        if t == "dora":
            continue
        a = int(e["actor"])
        if t == "tsumo":
            code = TILE_ID[e["pai"]]
            hands[a].append(code)
            counts[a][BASE[code]] += 1
            draws += 1
            pre[a], after_kan[a] = (1 if after_kan[a] else 0), False
            drawn[a] = code
        elif t == "reach":
            declaring[a] = True
        elif t == "reach_accepted":
            accepted[a] = True
        elif t == "dahai":
            code = TILE_ID[e["pai"]]
            hands[a].remove(code)
            counts[a][BASE[code]] -= 1
            flags = (1 if e.get("tsumogiri") else 0) | (2 if declaring[a] else 0)
            sh, w = evcore.shape_and_waits(bytes(counts[a]), len(melds[a]))
            red = sum(1 << (x - 34) for x in set(hands[a]) if x >= 34)
            row(a, 0, code, flags, pre=pre[a], inn=drawn[a] if pre[a] <= 1 else 255, hand=squeeze(counts[a]),
                red=red, sh=sh, nm=len(melds[a]), no=sum(m[0] != 4 for m in melds[a]))
            last_discard = len(rows) - 1
            if declaring[a]:
                decl_row[a] = len(rows) - 1
                declaring[a] = False
            if sh == 0:
                y = w if accepted[a] else yaku_waits(counts[a], melds[a], w, (a - dealer) % 4, rw)
                waits.append((w, y))
            drawn[a] = 255
        elif t in ("chi", "pon", "daiminkan"):
            rows[last_discard]["f"] |= 64
            code = TILE_ID[e["pai"]]
            own = [TILE_ID[x] for x in e["consumed"]]
            kinds = tuple(sorted([BASE[code]] + [BASE[x] for x in own]))
            position = (BASE[code] - kinds[0]) << 4 if t == "chi" else 0
            row(a, CALL_KIND[t], code, position, src=int(e["target"]))
            for x in own:
                hands[a].remove(x)
                counts[a][BASE[x]] -= 1
            melds[a].append((CALL_KIND[t], kinds, int(e["target"])))
            if t == "daiminkan":
                after_kan[a] = True
            else:
                pre[a] = 2
        elif t == "ankan":
            own = sorted((TILE_ID[x] for x in e["consumed"]), key=lambda x: x < 34)  # the red five first
            row(a, 4, own[0], 0, src=a)
            for x in own:
                hands[a].remove(x)
                counts[a][BASE[x]] -= 1
            melds[a].append((4, tuple(sorted(BASE[x] for x in own)), a))
            after_kan[a] = True
        elif t == "kakan":
            code = TILE_ID[e["pai"]]
            at = next(i for i, m in enumerate(melds[a]) if m[0] == 2 and m[1][0] == BASE[code])
            source = melds[a][at][2]  # an extended quad keeps the seat of its triplet's claimed tile
            row(a, 5, code, 0, src=source)
            hands[a].remove(code)
            counts[a][BASE[code]] -= 1
            melds[a][at] = (5, melds[a][at][1] + (BASE[code],), source)
            after_kan[a] = True
        else:
            raise ValueError("unknown event: " + t)
    k_values["decl"] = [decl_row[s] if accepted[s] else 255 for s in range(4)]
    k_values["ne"] = len(rows)
    if len(rows) >= 255:
        raise ValueError("more events than a packed hand can hold")
    return k_values, rows, waits


def role(name: str) -> int:
    v = int(hashlib.sha256(("reading-model|" + name).encode()).hexdigest()[:8], 16) % 100
    return 0 if v < 70 else 1 if v < 75 else 2


def pack_part(job) -> tuple[int, Counter]:
    """Packs the logs of one part file; returns the number of hands and the games left out, by reason."""
    path, logs, first, names, room = job
    K = {c: [] for c in K_TYPES}
    E = {c: [] for c in E_TYPES}
    W = {"w": [], "y": []}
    hands, left_out = 0, Counter()
    number = {game: first + i for i, (game, _) in enumerate(names)}
    for game, events in files.usable_games(logs, left_out, names):
        try:
            packed = [pack_hand(hand, room) for hand in split_hands(events)]
        except files.CONTRADICTIONS as problem:
            left_out[files.contradiction(problem)] += 1
            continue
        for n, (k, rows, waits) in enumerate(packed):
            k.update(gid=number[game], kidx=n)
            for c in K_TYPES:
                K[c].append(k[c])
            for r in rows:
                for c in E_TYPES:
                    E[c].append(r[c])
            W["w"] += [w for w, _ in waits]
            W["y"] += [y for _, y in waits]
            hands += 1
    # the shapes are written out for part files without any hand
    arrays = {f"K_{c}": np.array(v, K_TYPES[c]).reshape(len(v), *SHAPES.get(c, ())) for c, v in K.items()}
    arrays.update({f"E_{c}": np.array(v, E_TYPES[c]).reshape(len(v), *SHAPES.get(c, ())) for c, v in E.items()})
    arrays.update({"W_" + c: np.array(v, np.uint64) for c, v in W.items()})
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)
    return hands, left_out


def pack(logs: Path, out: Path, room: str = "jade", per_part: int = 256, procs: int = 1) -> tuple[int, Counter]:
    """Returns the number of hands and the games left out, by reason.  A game left out keeps its number in
    ``games.npz`` but has no hands."""
    if out.exists() and (any(out.glob("part-*.npz")) or (out / "games.npz").exists()):
        raise FileExistsError(f"{out} already holds packed games; choose an empty folder")
    names = files.log_names(logs)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(out / f"part-{i:04d}.npz", logs, i * per_part, part, ROOMS[room])
            for i, part in enumerate(itertools.batched(names, per_part))]
    if procs > 1 and len(jobs) > 1:
        with Pool(procs) as pool:
            done = pool.map(pack_part, jobs)
    else:
        done = [pack_part(j) for j in jobs]
    games = [game for game, _ in names]
    np.savez(out / "games.npz", names=np.array(games), role=np.array([role(g) for g in games], np.int8),
             room=np.full(len(games), ROOMS[room], np.int8))
    return sum(hands for hands, _ in done), sum((left_out for _, left_out in done), Counter())


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--logs", type=Path, required=True, help="folder or zip of mjai game logs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--room", choices=sorted(ROOMS), default="jade")
    parser.add_argument("--per-part", type=int, default=256, help="games per part file")
    parser.add_argument("--procs", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        hands, left_out = pack(args.logs, args.out, args.room, args.per_part, args.procs)
    except (OSError, ValueError) as problem:
        parser.exit(2, f"not packed: {problem}\n")
    for reason, count in left_out.items():
        print(f"{count} games left out: {reason}")
    print(f"packed {hands} hands into {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
