"""The wait-pattern counting model: for an opponent who is tenpai, which of the 113 possible wait patterns do they
hold?

A wait pattern is the part of a tenpai hand that waits for a tile: a two-sided wait (4-5, ryanmen), a closed wait (4-6,
kanchan), an edge wait (1-2, penchan), a triplet wait (5-5, shanpon) or a pair wait (a single tile, tanki).  There are
45 two-tile patterns in the three suits, 34 pairs and 34 single tiles: 113 in all.

The weight of a pattern is the number of ways it can still be held from the unseen tiles, times multipliers for what
the opponent discarded and claimed, what others discarded and the opponent did not claim, the pattern's class and the
turn, the dora and the value tiles.  A tile's share is the weight of the patterns that wait for it.  Patterns that
would win on a safe tile, or that cannot be made from the unseen tiles, get no weight.

The multipliers are fitted to the real waits of real players: 1725 parameters for each of the two types of opponent (in
riichi, or with claimed tiles), published in ``counting_model/parameters.json`` (``Book.published``).  Those for claimed
tiles were fitted on opponents with at least seven discards.  With every multiplier set to one, the share is simply the
number of combinations.

Positions are given in the format of ``riichiaudit.reader.view`` (``tok``, ``misc``, ``vis``, ``gen``, ``hand``),
one row per position; ``opponent`` 0, 1, 2 is the player to the right, across and to the left of the observer.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from riichiaudit.tiles.codes import BASE

BASE37 = np.asarray(BASE, np.int64)
KINDS_OF_EVIDENCE = 24  # see features()
EDGE_TILE = np.zeros(34, bool)
EDGE_TILE[[0, 8, 9, 17, 18, 26] + list(range(27, 34))] = True  # terminals and honours
PARAMETERS = Path(__file__).resolve().parents[3] / "counting_model" / "parameters.json"
# the arrays of one set of parameters: their names in parameters.json and here
NAMES = {"evidence": "lam", "class_by_turn": "a", "combination_power": "g", "value_tiles": "v", "copies_left": "m",
         "yaku_of_claims": "y", "style_of_claims": "z"}


def catalogue():
    """The 113 wait patterns: tiles held (-1 for none), waiting tiles, class (20 of them) and direction on the
    number line."""
    held, waits, classes, direction = [], [], [], []
    for suit in range(3):
        b = 9 * suit
        for a in range(6):  # two-sided 2-3 to 7-8
            held.append((b + a + 1, b + a + 2))
            waits.append((b + a, b + a + 3))
            classes.append(min(a, 5 - a))
            direction.append(1 if a <= 2 else -1)
        for a in range(7):  # closed waits
            m = a + 1
            held.append((b + a, b + a + 2))
            waits.append((b + m, b + m))
            classes.append(3 + min(m, 8 - m) - 1)
            direction.append(1 if m < 4 else -1 if m > 4 else 0)
        for h, w, d in (((0, 1), 2, 1), ((7, 8), 6, -1)):  # edges
            held.append((b + h[0], b + h[1]))
            waits.append((b + w, b + w))
            classes.append(7)
            direction.append(d)
    for single in (0, 1):  # triplet waits (pairs), then pair waits (single tiles)
        for i in range(34):
            m = i % 9
            held.append((i, -1) if single else (i, i))
            waits.append((i, i))
            number = min(m, 8 - m)
            classes.append((13 if single else 8) + number if i < 27 else 18 + single)
            direction.append((1 if m < 4 else -1 if m > 4 else 0) if i < 27 else 2)
    return tuple(map(np.array, (held, waits, classes, direction)))


HELD, WAITS, CLASS, DIRECTION = catalogue()
N_BLOCKS = len(HELD)
# the type of each of the 20 classes: 3 two-sided, 4 closed, 1 edge, 5 triplet, 5 pair waits, and the two honour classes
TYPE = np.array([0] * 3 + [1] * 4 + [2] + [3] * 5 + [4] * 5 + [3, 4])[CLASS]


def relation(mirrored: bool) -> np.ndarray:
    """For each pattern and tile, which multiplier of the evidence on that tile applies to the pattern.

    With ``mirrored`` each class of pattern has its own multipliers by the tile's place seen from the pattern's open
    side; otherwise each type has multipliers by the distance to the pattern.  Other suits: middle, terminal-side or
    honour.
    """
    out = np.zeros((N_BLOCKS, 34), np.int64)
    for w in range(N_BLOCKS):
        for t in range(34):
            if t < 27 and WAITS[w, 0] < 27 and WAITS[w, 0] // 9 == t // 9:
                m = t % 9
                if mirrored:
                    m = m if DIRECTION[w] == 1 else 8 - m if DIRECTION[w] == -1 else min(m, 8 - m)
                else:
                    held = [h % 9 for h in HELD[w] if h >= 0]
                    waits = [x % 9 for x in WAITS[w]]
                    m = 0 if m in held else 1 if m in waits else 1 + min(min(abs(m - x) for x in held + waits), 4)
            else:
                m = 9 + (2 if t >= 27 else 0 if 2 <= t % 9 <= 6 else 1)
            out[w, t] = (CLASS[w] if mirrored else TYPE[w]) * 12 + m
    return out


def dora_of(indicator: np.ndarray) -> np.ndarray:
    ind = BASE37[indicator]
    return np.where(ind < 27, ind // 9 * 9 + (ind % 9 + 1) % 9,
                    np.where(ind < 31, 27 + (ind - 26) % 4, 31 + (ind - 30) % 3))


def features(positions: dict, opponent: np.ndarray, kind: str):
    """What is publicly known about one opponent's wait patterns, for each row.

    Returns ``evidence`` [rows, 24, 34] (how many tiles of each kind fall under each kind of evidence: the opponent's
    discards by time and manner, tiles claimed, the dora, others' discards the opponent did not take, red fives
    discarded), the unseen copies, the safe tiles and a small table of the situation (number of discards and claims,
    dealer, wall, winds, what the claimed sets say).  ``kind`` is "riichi" or "open", one kind per invocation.
    """
    r = np.asarray(opponent, np.int64)
    tok = positions["tok"]
    length = max(int((tok[:, :, 0] != 255).sum(1).max()), 1)
    tok = tok[:, :length].astype(np.int64)
    n = len(tok)
    me = r + 1
    head = tok[:, :, 0]
    on = head != 255
    what = np.where(on, head >> 2, 9)  # 0 discard, 1 chi, 2 pon, 3 claimed quad, 4 concealed quad, 5 extended quad
    seat = np.where(on, head & 3, 9)
    raw = np.where(on, tok[:, :, 1], 0)
    tile = BASE37[raw]
    flags = np.where(on, tok[:, :, 2], 0)
    theirs = on & (seat == me[:, None])
    discard = on & (what == 0)
    own = theirs & discard
    none = np.zeros((n, 1), bool)

    def previous(mask):
        return np.concatenate([none, mask[:, :-1]], 1)

    def following(mask):
        return np.concatenate([mask[:, 1:], none], 1)

    declared = own & (flags & 2 > 0)  # the riichi declaration
    after_riichi = np.cumsum(declared, 1) - declared > 0
    if kind == "riichi":
        if not declared.any(1).all():
            raise ValueError("a riichi row without a declaration")
        own = own & ~after_riichi
    drawn = flags & 1 == 1  # tsumogiri
    call = theirs & (what >= 1) & (what <= 3)
    after_call = own & previous(theirs & ((what == 1) | (what == 2)))
    change = (own & ~drawn) | (theirs & (what >= 3) & (what <= 5) & ~after_riichi)  # the hand changed
    changes = np.cumsum(change, 1)
    later_changes = changes[:, -1:] - changes
    own_index = np.cumsum(own, 1)
    n_discards = own_index[:, -1]
    manner = np.where(after_call, 3, np.where(drawn, 2, 1))  # 1 from hand, 2 tsumogiri, 3 right after a claim
    taken = discard & ~theirs & following(call)  # another player's discard that they claimed
    others_call = discard & ~theirs & following(on & (what >= 1) & (what <= 3)) & ~taken
    n_calls = call.sum(1)
    dora = dora_of(positions["misc"][:, 8].astype(np.int64))
    misc = positions["misc"].astype(np.int64)
    wind = 27 + (me - misc[:, 6]) % 4
    round_wind = 27 + misc[:, 2]
    dealer = misc[:, 6] == me
    wall = misc[:, 7]

    evidence = np.zeros((n, KINDS_OF_EVIDENCE, 34), np.uint8)
    # 0-10: own discards.  From hand: the riichi tile or last one, then second, third and earlier hand changes;
    # tsumogiri: riichi tile, among the first six, later; right after a claim: with and without a later hand change.
    i, j = np.nonzero(own)
    c, later, index = manner[i, j], later_changes[i, j], own_index[i, j]
    said = declared[i, j] if kind == "riichi" else np.zeros(len(i), bool)
    from_hand = np.where(later == 0, np.where(said, 0, 1),
                         np.where(later == 1, 2, np.where(later == 2, 3, np.where(index > 3, 4, 5))))
    tsumogiri = np.where(said, 6, np.where(index <= 6, 7, 8))
    column = np.where(c == 1, from_hand, np.where(c == 2, tsumogiri, np.where(later == 0, 9, 10)))
    np.add.at(evidence, (i, column, tile[i, j]), 1)
    red = raw[i, j] >= 34
    evidence[i[red], 23, tile[i, j][red]] = 1  # 23: a red five discarded

    # 19 tiles of a claimed sequence, 20 of a claimed triplet or quad, 21 the dora
    i, j = np.nonzero(theirs & (what >= 1) & (what <= 4))
    kd = what[i, j]
    low = tile[i, j] - np.where(kd == 1, flags[i, j] >> 4 & 3, 0)
    shown = np.zeros((n, 34), bool)
    for d in range(3):
        run = kd == 1
        np.add.at(evidence, (i[run], 19, low[run] + d), 1)
        shown[i[run], low[run] + d] = True
    group = kd > 1
    np.add.at(evidence, (i[group], 20, low[group]), 1)
    shown[i[group], low[group]] = True
    valued = np.zeros(n, bool)  # a triplet of a value tile is shown
    value = group & ((low >= 31) | (low == round_wind[i]) | (low == wind[i]))
    valued[i[value]] = True
    # 0 a value triplet, 1 only 2 to 8 and no value tile, 2 terminals or honours and no value tile
    yaku = np.where(valued, 0, np.where((shown & EDGE_TILE).any(1), 2, 1))
    chi = np.bincount(i[kd == 1], minlength=n)
    pon = np.bincount(i[kd >= 2], minlength=n)
    style = np.where((chi == 0) & (pon >= 2), 1, np.where((pon == 0) & (chi >= 2), 2, 0))
    evidence[np.arange(n), 21, dora] = 1

    # 11-18: others' discards the opponent did not take, from the player on their left or from the others, by the number
    # of hand changes since (0, 1, 2, 3 or more); 22: a terminal or honour while their open melds hold simples only
    i, j = np.nonzero(discard & ~theirs & ~after_riichi & ~taken)
    left = (seat[i, j] == r[i]) & ~others_call[i, j]
    since = np.minimum(later_changes[i, j], 3)
    column = 11 + np.where(left, 0, 4) + since
    weak = (kind == "open") & (since == 0) & (yaku[i] == 1) & EDGE_TILE[tile[i, j]]
    column = np.where(weak, 22, column)
    np.add.at(evidence, (i, column, tile[i, j]), 1)
    if kind == "riichi":
        yaku = np.zeros(n, np.int64)
        style = np.zeros(n, np.int64)

    unseen = 4 - positions["vis"].astype(np.uint8)
    safe = ((positions["gen"].astype(np.int64) >> r[:, None]) & 1).astype(np.uint8)
    situation = np.column_stack([n_discards, n_calls, dealer, wall, round_wind, wind, yaku, style]).astype(np.int16)
    return evidence, unseen, safe, situation


class Book:
    """The fitted parameters of the wait-pattern counting model for one type of opponent, from an ``.npz`` file with the
    arrays ``lam`` (evidence), ``a`` (class by turn), ``g`` (power of the number of combinations, by type), ``v`` (value
    tiles), ``m`` (copies left), ``y`` and ``z`` (what the claimed sets say), or from the published
    ``parameters.json`` (``Book.published``)."""

    PARTS = ("lam", "a", "g", "v", "m", "y", "z")

    def __init__(self, path: str | Path | None = None, params: dict | None = None):
        if params is None:
            z = np.load(path)
            params = {n: z[n].astype(np.float64) for n in self.PARTS}
        self.p = params
        self.relation = relation(mirrored=self.p["lam"].shape[1] > 60)

    @classmethod
    def published(cls, kind: str, path: str | Path = PARAMETERS) -> "Book":
        """The published parameters for opponents of ``kind``, "riichi" or "open" (with claimed tiles)."""
        with open(path, encoding="utf-8") as handle:
            values = json.load(handle)[kind]
        return cls(params={short: np.array(values[name], np.float32).astype(np.float64)
                           for name, short in NAMES.items()})

    def size(self) -> int:
        return int(sum(v.size for v in self.p.values()))

    def combinations_only(self) -> "Book":
        p = {n: (np.ones_like(v) if n == "g" else np.zeros_like(v)) for n, v in self.p.items()}
        return Book(params=p)

    def evidence_switched_off(self) -> "Book":
        """This model with the multipliers of the evidence set to one and everything else unchanged.  It is not a model
        of how common the patterns are: the parameters that remain were fitted together with the evidence."""
        return Book(params=dict(self.p, lam=np.zeros_like(self.p["lam"])))

    def share(self, evidence, unseen, safe, situation) -> np.ndarray:
        """[rows, 34]: for each tile, the share of the weight of the patterns that wait for it (a two-sided pattern
        counts for both its tiles, so a row can sum to more than one)."""
        n = len(evidence)
        unseen = unseen.astype(np.int64)
        safe = safe > 0
        h1, h2, w1, w2 = HELD[:, 0], HELD[:, 1], WAITS[:, 0], WAITS[:, 1]
        pair, single = h1 == h2, h2 < 0
        combos = np.where(single, unseen[:, h1],
                          np.where(pair, unseen[:, h1] * (unseen[:, h1] - 1) // 2,
                                   unseen[:, h1] * unseen[:, np.maximum(h2, 0)]))
        left = unseen[:, w1] + np.where(w1 != w2, unseen[:, w2], 0)
        possible = (combos > 0) & ~safe[:, w1] & ~safe[:, w2]
        worth = np.zeros((n, 34), np.int64)
        worth[:, 31:] = 1  # dragons
        worth[np.arange(n), situation[:, 4]] += 1  # round wind
        worth[np.arange(n), situation[:, 5]] += 1  # seat wind
        value = np.where(w1 >= 27, np.minimum(worth, 2)[:, w1], 0)
        turn = np.digitize(situation[:, 0], [6, 9, 12, 15])
        x = np.zeros((n, N_BLOCKS))
        e = np.minimum(evidence, 2).astype(np.float64)
        for b in range(evidence.shape[1]):
            x += e[:, b] @ self.p["lam"][b][self.relation].T
        p = self.p
        x += (p["a"][CLASS][:, turn].T + p["g"][TYPE] * np.log(np.maximum(combos, 1)) + p["v"][TYPE[None], value]
              + p["m"][TYPE[None], left] + p["y"][CLASS][:, situation[:, 6]].T + p["z"][CLASS][:, situation[:, 7]].T)
        x = np.where(possible, x, -30.)
        x -= x.max(1, keepdims=True)
        w = np.exp(x)
        w /= w.sum(1, keepdims=True)
        out = np.zeros((n, 34))
        np.add.at(out, (slice(None), w1), w)
        np.add.at(out, (slice(None), w2), w * (w1 != w2))
        return out


def can_occur(kind: str) -> dict[str, np.ndarray]:
    """For one set of parameters ("riichi" or "open"), which entries correspond to situations that can occur.  The
    others are zero and have no effect: no row of evidence for claims by a player in riichi, no riichi declaration by a
    player with claimed tiles, places that no tile can have, value and copies-left values that a type of pattern cannot
    reach."""
    shapes = {"evidence": (KINDS_OF_EVIDENCE, 60), "class_by_turn": (20, 5), "combination_power": (5,),
              "value_tiles": (5, 3), "copies_left": (5, 9), "yaku_of_claims": (20, 3), "style_of_claims": (20, 3)}
    out = {name: np.ones(shape, bool) for name, shape in shapes.items()}
    # claims (rows 9, 10, 19, 22) never for riichi; the declaration (rows 0, 6) never for claimed tiles
    out["evidence"][[9, 10, 19, 22] if kind == "riichi" else [0, 6]] = False
    for kind_of_pattern in range(5):
        out["evidence"][:, [12 * kind_of_pattern + place for place in (6, 7, 8)]] = False
    out["evidence"][:, [12 * 3 + 1, 12 * 4 + 1]] = False  # triplet and pair waits hold the tile they wait for
    out["value_tiles"][:3, 1:] = False  # only waits on honours can be value tiles
    out["copies_left"][1:3, 5:] = False  # one waiting tile: at most four unseen
    out["copies_left"][3, [0, 1, 5, 6, 7, 8]] = False  # a pair held: two to four unseen
    out["copies_left"][4, [0, 5, 6, 7, 8]] = False  # a single tile held: one to four unseen
    if kind == "riichi":
        out["yaku_of_claims"][:, 1:] = False
        out["style_of_claims"][:, 1:] = False
    return out
