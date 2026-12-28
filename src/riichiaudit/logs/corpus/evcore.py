"""Shanten, waits and the yaku check, in pure Python.

1. ``shape_and_waits``: shanten and structural waits of a concealed hand of up to 13 tiles with some melds.  Per suit,
   it enumerates complete groups, incomplete groups and the head, then combines them by group capacity; concealed
   hands also consider seven pairs and thirteen orphans.  A kind the hand already holds four times is not listed as a
   wait.
2. ``has_yaku``: yaku check through the ``mahjong`` package (open tanyao allowed, red fives not counted, ron, the last
   tile counts as houtei).
"""
from functools import lru_cache

from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld

from riichiaudit.tiles import codes

# ------------------------------------------------------------------ tile codes
TILE_ID = {**codes.TILE_ID, '0m': 34, '0p': 35, '0s': 36}      # some sources write red fives as 0m, 0p, 0s
RED = {34: 4, 35: 13, 36: 22}


def k34(t):
    return RED.get(t, t)


def bits(mask):
    out = []
    m = int(mask)
    while m:
        low = m & -m
        out.append(low.bit_length() - 1)
        m ^= low
    return out


# ------------------------------------------------------------------ shanten and waits (pure Python)
_G_BITS = (1 << 40) - 1                       # entries with at most 3 complete groups
_NO_HEAD = 0x0001_5555_5555_5555              # entries without a head
_TAATSU = (1 << 50) - 1 - (3 << 8) - (3 << 18) - (3 << 28) - (3 << 38) - (3 << 48)   # at most 3 incomplete groups


@lru_cache(maxsize=400000)
def _suit_bits(state, seq):
    """All ways to take disjoint (complete groups, incomplete groups, head or not) from one suit (state: counts).
    Entry number = groups * 10 + incomplete groups * 2 + head (0 or 1); the result has one bit per entry."""
    if not any(state):
        return 1
    if sum(state) > 14:
        return 0
    n = len(state)
    first = next(i for i, c in enumerate(state) if c)
    rest = list(state)
    rest[first] -= 1
    bits_ = _suit_bits(tuple(rest), seq)                 # this tile is a floating tile
    c = state[first]
    if c >= 3:
        r = list(rest)
        r[first] -= 2
        bits_ |= (_suit_bits(tuple(r), seq) & _G_BITS) << 10
    if c >= 2:
        r = list(rest)
        r[first] -= 1
        pair = _suit_bits(tuple(r), seq)
        bits_ |= (pair & _TAATSU) << 2                   # pair as an incomplete group
        bits_ |= (pair & _NO_HEAD) << 1                  # pair as the head
    if seq:
        adj = first + 1 < n and state[first + 1] != 0
        gap = first + 2 < n and state[first + 2] != 0
        if adj:
            r = list(rest)
            r[first + 1] -= 1
            bits_ |= (_suit_bits(tuple(r), seq) & _TAATSU) << 2
        if gap:
            r = list(rest)
            r[first + 2] -= 1
            bits_ |= (_suit_bits(tuple(r), seq) & _TAATSU) << 2
        if adj and gap:
            r = list(rest)
            r[first + 1] -= 1
            r[first + 2] -= 1
            bits_ |= (_suit_bits(tuple(r), seq) & _G_BITS) << 10
    return bits_


@lru_cache(maxsize=200000)
def _suit_profile(key, seq):
    """key: counts of one suit (bytes).  Ten slots: slot = group capacity + 5 * head, value = best score."""
    possible = _suit_bits(tuple(key), seq)
    best = [0] * 10
    while possible:
        low = possible & -possible
        entry = low.bit_length() - 1
        possible ^= low
        complete = entry // 10
        incomplete = entry // 2 % 5
        head = entry % 2
        for cap in range(complete, 5):
            pts = 2 * complete + min(incomplete, cap - complete) + head
            slot = cap + 5 * head
            if pts > best[slot]:
                best[slot] = pts
    return tuple(best)


@lru_cache(maxsize=50000)
def _combine(a, b):
    out = [0] * 10
    for cap in range(5):
        no_head = 0
        one_head = 0
        for left in range(cap + 1):
            right = cap - left
            a0, b0, a1, b1 = a[left], b[right], a[left + 5], b[right + 5]
            if a0 + b0 > no_head:
                no_head = a0 + b0
            if a1 and a1 + b0 > one_head:
                one_head = a1 + b0
            if b1 and a0 + b1 > one_head:
                one_head = a0 + b1
        out[cap] = no_head
        out[cap + 5] = one_head
    return tuple(out)


_ORPHANS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


def _profiles(counts):
    return (_suit_profile(counts[0:9], True), _suit_profile(counts[9:18], True),
            _suit_profile(counts[18:27], True), _suit_profile(counts[27:34], False))


def _shanten_from(counts, melds, profs):
    cap = 4 - melds
    a = _combine(profs[0], profs[1])
    b = _combine(profs[2], profs[3])
    c = _combine(a, b)
    best = max(c[cap], c[cap + 5])
    standard = 2 * cap - best
    if cap != 4:
        return standard
    kinds = pairs = 0
    ok = oc = 0
    for i in range(34):
        n = counts[i]
        if n:
            kinds += 1
            if n > 1:
                pairs += 1
    for i in _ORPHANS:
        n = counts[i]
        if n:
            ok += 1
            if n > 1:
                oc = 1
    seven = 6 - pairs + max(7 - kinds, 0)
    orphans = 13 - ok - oc
    return min(standard, seven, orphans)


@lru_cache(maxsize=100000)
@lru_cache(maxsize=300000)
def shape_and_waits(counts, melds):
    """(shanten, wait mask).  Waits only when tenpai: adding the tile (held fewer than four times) gives -1."""
    profs = _profiles(counts)
    value = _shanten_from(counts, melds, profs)
    if value != 0:
        return value, 0
    waits = 0
    work = bytearray(counts)
    for t in range(34):
        if work[t] == 4:
            continue
        work[t] += 1
        if _shanten_from(bytes(work), melds, _profiles(bytes(work))) < 0:
            waits |= 1 << t
        work[t] -= 1
    return value, waits


# ------------------------------------------------------------------ yaku through the mahjong package
CALC = HandCalculator()
OPT = OptionalRules(has_open_tanyao=True, has_aka_dora=False)


_yaku_cache = {}
ANOM = {'yaku_error': 0}


def has_yaku(hand34, melds, win, seat_wind, round_wind, houtei):
    """melds: [(kind code, (kinds, ...)), ...]; does a ron on kind ``win`` without riichi have a yaku?"""
    key = (bytes(hand34), tuple(melds), win, seat_wind, round_wind, houtei)
    r = _yaku_cache.get(key)
    if r is not None:
        return r
    used = [0] * 34
    tiles = []
    mobjs = []
    for kind, ts in melds:
        ids = []
        for t in ts:
            ids.append(t * 4 + used[t])
            used[t] += 1
        tiles += ids
        if kind == 1:
            mobjs.append(Meld(Meld.CHI, sorted(ids), True))
        elif kind == 2:
            mobjs.append(Meld(Meld.PON, ids, True))
        elif kind == 3:
            mobjs.append(Meld(Meld.KAN, ids, True))
        elif kind == 4:
            mobjs.append(Meld(Meld.KAN, ids, False))
        else:
            mobjs.append(Meld(Meld.SHOUMINKAN, ids, True))
    for t in range(34):
        for _ in range(hand34[t]):
            tiles.append(t * 4 + used[t])
            used[t] += 1
    if used[win] >= 4:
        # the wait would need a fifth copy: the hand holds all four, so nobody can discard it
        ANOM['fifth_tile'] = ANOM.get('fifth_tile', 0) + 1
        _yaku_cache[key] = False
        return False
    w136 = win * 4 + used[win]
    tiles.append(w136)
    cfg = HandConfig(is_tsumo=False, is_riichi=False, player_wind=27 + seat_wind, round_wind=27 + round_wind,
                     is_houtei=houtei, options=OPT)
    res = CALC.estimate_hand_value(sorted(tiles), w136, melds=mobjs, config=cfg)
    if res.error is None:
        r = True
    else:
        if res.error != 'no_yaku':
            ANOM['yaku_error'] += 1
        r = False
    if len(_yaku_cache) > 200000:
        _yaku_cache.clear()
    _yaku_cache[key] = r
    return r
