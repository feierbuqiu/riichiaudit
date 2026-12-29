"""Readings of a riichi player's tenpai hand, the role of the winning tile in each reading, and each reading's han
and fu.

Everything here is a plain function of tile counts (34 kinds: man 0-8, pin 9-17, sou 18-26, east south west north
27-30, haku hatsu chun 31-33; red fives are folded into the ordinary fives).  The hand is concealed: the concealed
tiles (13 minus 3 per concealed quad) and the concealed quads.  The winning tile is won by ron, so a triplet completed
by it is open for fu and for the concealed-triplet yaku.

Reading = one way to read the 14 tiles (13 tiles + winning tile): a decomposition into four groups and a pair (or seven
pairs, or the thirteen orphans) together with the group that contains the winning tile.  Roles of the winning tile:

    ryanmen_low   low end of a sequence whose other two tiles were in the hand, unless the sequence is 1-2-3 completed
                  by the 3 or 7-8-9 completed by the 7  (two-sided wait, low end)
    ryanmen_high  high end, the other two tiles below it (two-sided wait, high end)
    kanchan       middle of a sequence
    penchan       3 completing 1-2-3 or 7 completing 7-8-9
    shanpon       completes a triplet
    tanki         completes the pair
    chiitoi_tanki completes the seventh pair
    kokushi       the thirteen orphans

Han and fu follow Tenhou's rules for a concealed ron: the four yakuman that other rules count double count once, and
a double-wind pair gives ``DOUBLE_WIND_PAIR_FU`` fu.  Han is returned without riichi, dora, red fives, ura dora,
ippatsu, houtei or chankan; the caller adds them.  "The engine" below is RiichiEnv, whose numbers for the yaku are used.
"""

from __future__ import annotations

from collections import Counter

N_KIND = 34
YAOCHUU = frozenset((0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33))
TERMINAL = frozenset((0, 8, 9, 17, 18, 26))
GREEN = frozenset((19, 20, 21, 23, 25, 32))
DRAGONS = (31, 32, 33)
WINDS = (27, 28, 29, 30)
DOUBLE_WIND_PAIR_FU = 4

# roles (bit positions of the role mask)
R_LOW, R_HIGH, R_KAN, R_PEN, R_SHAN, R_TANKI, R_CHII, R_KOKU = range(8)
ROLE_NAMES = (
    "ryanmen_low", "ryanmen_high", "kanchan", "penchan", "shanpon", "tanki", "chiitoi_tanki", "kokushi"
)
# wait shape codes: 1 ryanmen, 2 kanchan, 3 penchan, 4 shanpon, 5 tanki, 6 seven-pairs tanki, 7 kokushi
ROLE_SHAPE = (1, 1, 2, 3, 4, 5, 6, 7)
SHAPE_NAME = {
    1: "ryanmen", 2: "kanchan", 3: "penchan", 4: "shanpon", 5: "tanki", 6: "chiitoi_tanki", 7: "kokushi"
}
# order in which the main role is taken among readings of equal points: ryanmen, shanpon, kanchan, penchan, tanki,
# chiitoi tanki, kokushi
SHAPE_PRIORITY = {1: 0, 4: 1, 2: 2, 3: 3, 5: 4, 6: 5, 7: 6}
ROLE_PRIORITY = tuple(SHAPE_PRIORITY[s] for s in ROLE_SHAPE)

# engine yaku numbers, used as the bit positions of the yaku masks
Y_YAKUHAI_HAKU, Y_YAKUHAI_HATSU, Y_YAKUHAI_CHUN, Y_SEAT_WIND, Y_ROUND_WIND = 7, 8, 9, 10, 11
Y_TANYAO, Y_IIPEIKOU, Y_PINFU, Y_CHANTA, Y_ITTSU, Y_SANSHOKU = 12, 13, 14, 15, 16, 17
Y_SANSHOKU_DOUKOU, Y_SANKANTSU, Y_TOITOI, Y_SANANKOU, Y_SHOUSANGEN, Y_HONROUTOU = 19, 20, 21, 22, 23, 24
Y_CHIITOI, Y_JUNCHAN, Y_HONITSU, Y_RYANPEIKOU, Y_CHINITSU = 25, 26, 27, 28, 29
Y_DAISANGEN, Y_SUUANKOU, Y_TSUUIISOU, Y_RYUUIISOU, Y_CHINROUTOU, Y_KOKUSHI = 37, 38, 39, 40, 41, 42
Y_SHOUSUUSHII, Y_SUUKANTSU, Y_CHUUREN, Y_JUNSEI_CHUUREN, Y_SUUANKOU_TANKI, Y_KOKUSHI_13, Y_DAISUUSHII = (
    43, 44, 45, 47, 48, 49, 50
)
YAKUMAN_BITS = frozenset((37, 38, 39, 40, 41, 42, 43, 44, 45, 47, 48, 49, 50))
# the four that Tenhou counts as one yakuman although the engine can count them double; the plain variant is the
# same yakuman
YAKUMAN_FAMILY = {47: 45, 48: 38, 49: 42}


def ceil10(x: int) -> int:
    return -(-x // 10) * 10


# ---------------------------------------------------------------------------------------------------------------------
# Decompositions
# ---------------------------------------------------------------------------------------------------------------------
def decompose(counts, groups: int, with_pair: bool = True) -> list:
    """All ways to split the tile counts (34 ints) into `groups` groups (sequences or triplets) and exactly one pair
    (`with_pair`) or no pair, each way once.  Returns a list of (pair kind or -1, sorted tuple of the start kinds of
    the sequences, sorted tuple of the kinds of the triplets).  The counts are not changed.  Four of a kind may be
    used as a triplet plus a tile of a sequence or a pair plus two sequence tiles."""
    work = list(counts)
    out: list = []
    seqs: list = []
    trips: list = []

    def rec(i: int, left: int, pair: int) -> None:
        while i < 34 and not work[i]:
            i += 1
        if i == 34:
            if left == 0 and (pair >= 0) == with_pair:
                out.append((pair, tuple(seqs), tuple(trips)))
            return
        c = work[i]
        can_seq = i < 27 and i % 9 <= 6
        for t in (0, 1):
            if t and c < 3:
                continue
            for p in (0, 1):
                if p and (pair >= 0 or c - 3 * t < 2 or not with_pair):
                    continue
                s = c - 3 * t - 2 * p
                if t + s > left:
                    continue
                if s and not (can_seq and work[i + 1] >= s and work[i + 2] >= s):
                    continue
                work[i] = 0
                if s:
                    work[i + 1] -= s
                    work[i + 2] -= s
                    seqs.extend([i] * s)
                if t:
                    trips.append(i)
                rec(i + 1, left - t - s, i if p else pair)
                if t:
                    trips.pop()
                if s:
                    del seqs[-s:]
                    work[i + 1] += s
                    work[i + 2] += s
                work[i] = c

    rec(0, groups, -1)
    return out


def is_kokushi_hand(counts14) -> bool:
    """The 14 tiles are the thirteen orphans: every orphan kind at least once, nothing else, one kind twice."""
    return sum(counts14) == 14 and all(counts14[k] >= 1 for k in YAOCHUU) and all(
        counts14[k] == 0 for k in range(N_KIND) if k not in YAOCHUU
    )


def is_chiitoi_hand(counts14) -> bool:
    """The 14 tiles are seven different pairs."""
    return sum(counts14) == 14 and all(c in (0, 2) for c in counts14)


def _seq_role(lo: int, win: int) -> int:
    """Role of the winning tile `win` in the sequence lo, lo+1, lo+2."""
    if win == lo + 1:
        return R_KAN
    if win == lo:
        return R_PEN if lo % 9 == 6 else R_LOW
    return R_PEN if lo % 9 == 0 else R_HIGH


def std_roles(counts, groups: int, with_pair: bool, win: int) -> int:
    """Mask of the roles (bits R_LOW .. R_TANKI) that the tile `win` has when the tiles `counts` (34 ints, without
    the winning tile) are completed by it into `groups` groups and one pair (`with_pair`) or into groups only."""
    work = list(counts)
    work[win] += 1
    mask = 0
    for pair, seqs, trips in decompose(work, groups, with_pair):
        if pair == win:
            mask |= 1 << R_TANKI
        if win in trips:
            mask |= 1 << R_SHAN
        for lo in set(seqs):
            if lo <= win <= lo + 2:
                mask |= 1 << _seq_role(lo, win)
    return mask


def readings(counts13, kans: tuple, win: int) -> list:
    """All readings of the concealed hand `counts13` (the concealed tiles, 34 ints) with the concealed quads `kans`
    (kinds) and the winning tile `win` (kind).  A reading is a tuple (shape, pair, seqs, trips, role, open_trip):
    shape 0 standard, 1 seven pairs, 2 thirteen orphans; for the standard shape the pair kind, the sorted sequence
    start kinds and triplet kinds of the concealed groups, the role of the winning tile and the kind of the triplet
    completed by the winning tile (-1 unless the role is shanpon).  The same group is not listed twice.  Structural:
    whether a copy of the winning tile is still available is not asked."""
    counts = list(counts13)
    counts[win] += 1
    out: list = []
    if not kans:
        if is_chiitoi_hand(counts):
            out.append((1, -1, (), (), R_CHII, -1))
        if is_kokushi_hand(counts):
            out.append((2, -1, (), (), R_KOKU, -1))
    for pair, seqs, trips in decompose(counts, 4 - len(kans)):
        if pair == win:
            out.append((0, pair, seqs, trips, R_TANKI, -1))
        if win in trips:
            out.append((0, pair, seqs, trips, R_SHAN, win))
        for lo in sorted(set(seqs)):
            if lo <= win <= lo + 2:
                out.append((0, pair, seqs, trips, _seq_role(lo, win), -1))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Han and fu of one reading
# ---------------------------------------------------------------------------------------------------------------------
def _is_simple(kind: int) -> bool:
    return kind < 27 and 1 <= kind % 9 <= 7


def score_reading(reading: tuple, counts13, kans: tuple, win: int, round_kind: int, seat_kind: int) -> tuple:
    """(han, yakuman count, fu, yaku mask) of one reading: han of the yaku other than riichi, double riichi,
    ippatsu, houtei, chankan and the bonus tiles; yakuman count (0 when there is no yakuman; then han and fu are not
    used); fu rounded as the game does (25 for seven pairs, 0 when there is a yakuman); the yaku mask has the bit of
    the engine number of every yaku that holds."""
    shape, pair, seqs, trips, role, open_trip = reading
    counts14 = list(counts13)
    counts14[win] += 1
    if shape == 1:
        return _score_special(counts14, kans, shape, win)
    if shape == 2:
        n13 = all(counts13[k] == 1 for k in YAOCHUU)
        return 0, 1, 0, 1 << (Y_KOKUSHI_13 if n13 else Y_KOKUSHI)
    all_trips = trips + kans
    n_seq, n_trip, n_kan = len(seqs), len(trips), len(kans)
    kinds = [pair, *all_trips]
    suits = {pair // 9} if pair < 27 else set()
    for k in all_trips:
        if k < 27:
            suits.add(k // 9)
    for lo in seqs:
        suits.add(lo // 9)
    has_honor = pair >= 27 or any(k >= 27 for k in all_trips)
    concealed = n_trip - (1 if open_trip >= 0 else 0) + n_kan
    bits = 0
    # ---- yakuman -------------------------------------------------------------------------------------------------
    ykm = 0
    dragons = sum(1 for d in DRAGONS if d in all_trips)
    winds = sum(1 for w in WINDS if w in all_trips)
    if dragons == 3:
        bits |= 1 << Y_DAISANGEN
        ykm += 1
    if winds == 4:
        bits |= 1 << Y_DAISUUSHII
        ykm += 1
    elif winds == 3 and pair in WINDS:
        bits |= 1 << Y_SHOUSUUSHII
        ykm += 1
    if not suits:
        bits |= 1 << Y_TSUUIISOU
        ykm += 1
    if n_seq == 0 and all(k in TERMINAL for k in kinds):
        bits |= 1 << Y_CHINROUTOU
        ykm += 1
    if pair in GREEN and all(k in GREEN for k in all_trips) and all(lo == 19 for lo in seqs):
        bits |= 1 << Y_RYUUIISOU
        ykm += 1
    if concealed == 4:
        bits |= 1 << (Y_SUUANKOU_TANKI if role == R_TANKI else Y_SUUANKOU)
        ykm += 1
    if n_kan == 4:
        bits |= 1 << Y_SUUKANTSU
        ykm += 1
    if not kans and len(suits) == 1 and not has_honor:
        s = next(iter(suits))
        v = counts14[9 * s:9 * s + 9]
        if v[0] >= 3 and v[8] >= 3 and all(v[d] >= 1 for d in range(1, 8)):
            n13 = counts13[9 * s:9 * s + 9]
            junsei = n13[0] == 3 and n13[8] == 3 and all(n13[d] == 1 for d in range(1, 8))
            bits |= 1 << (Y_JUNSEI_CHUUREN if junsei else Y_CHUUREN)
            ykm += 1
    if ykm:
        return 0, ykm, 0, bits
    # ---- yaku ----------------------------------------------------------------------------------------------------
    han = 0
    yakuhai_pair = pair in DRAGONS or pair == round_kind or pair == seat_kind
    pinfu = n_trip + n_kan == 0 and not yakuhai_pair and role in (R_LOW, R_HIGH)
    if pinfu:
        han += 1
        bits |= 1 << Y_PINFU
    simple = _is_simple(pair) and all(
        _is_simple(k) for k in all_trips
    ) and all(1 <= lo % 9 <= 5 for lo in seqs)
    if simple:
        han += 1
        bits |= 1 << Y_TANYAO
    same = Counter(seqs)
    pairs_of_seq = sum(c // 2 for c in same.values())
    if pairs_of_seq >= 2:
        han += 3
        bits |= 1 << Y_RYANPEIKOU
    elif pairs_of_seq == 1:
        han += 1
        bits |= 1 << Y_IIPEIKOU
    for k in all_trips:
        if k == 31:
            han += 1
            bits |= 1 << Y_YAKUHAI_HAKU
        elif k == 32:
            han += 1
            bits |= 1 << Y_YAKUHAI_HATSU
        elif k == 33:
            han += 1
            bits |= 1 << Y_YAKUHAI_CHUN
        if k == seat_kind:
            han += 1
            bits |= 1 << Y_SEAT_WIND
        if k == round_kind:
            han += 1
            bits |= 1 << Y_ROUND_WIND
    if all((k in YAOCHUU) for k in kinds) and all((lo % 9 in (0, 6)) for lo in seqs):
        if n_seq == 0:
            han += 2
            bits |= 1 << Y_HONROUTOU
        elif has_honor:
            han += 2
            bits |= 1 << Y_CHANTA
        else:
            han += 3
            bits |= 1 << Y_JUNCHAN
    seq_set = set(seqs)
    if any(d in seq_set and 9 + d in seq_set and 18 + d in seq_set for d in range(7)):
        han += 2
        bits |= 1 << Y_SANSHOKU
    if any(9 * s in seq_set and 9 * s + 3 in seq_set and 9 * s + 6 in seq_set for s in range(3)):
        han += 2
        bits |= 1 << Y_ITTSU
    if n_seq == 0:
        han += 2
        bits |= 1 << Y_TOITOI
    if concealed == 3:
        han += 2
        bits |= 1 << Y_SANANKOU
    trip_set = set(all_trips)
    if any(d in trip_set and 9 + d in trip_set and 18 + d in trip_set for d in range(9)):
        han += 2
        bits |= 1 << Y_SANSHOKU_DOUKOU
    if n_kan == 3:
        han += 2
        bits |= 1 << Y_SANKANTSU
    if dragons == 2 and pair in DRAGONS:
        han += 2
        bits |= 1 << Y_SHOUSANGEN
    if len(suits) == 1:
        if has_honor:
            han += 3
            bits |= 1 << Y_HONITSU
        else:
            han += 6
            bits |= 1 << Y_CHINITSU
    # ---- fu ------------------------------------------------------------------------------------------------------
    if pinfu:
        fu = 30
    else:
        fu = 30
        for t in trips:
            fu += (2 if t == open_trip else 4) * (2 if t in YAOCHUU else 1)
        for k in kans:
            fu += 16 * (2 if k in YAOCHUU else 1)
        if pair in DRAGONS:
            fu += 2
        elif pair == round_kind and pair == seat_kind:
            fu += DOUBLE_WIND_PAIR_FU
        elif pair == round_kind or pair == seat_kind:
            fu += 2
        if role in (R_KAN, R_PEN, R_TANKI):
            fu += 2
        fu = ceil10(fu)
    return han, 0, fu, bits


def _score_special(counts14, kans, shape, win) -> tuple:
    """Seven pairs: han and yaku mask (without riichi and the bonus tiles), 25 fu."""
    bits = 1 << Y_CHIITOI
    han = 2
    kinds = [k for k in range(N_KIND) if counts14[k]]
    suits = {k // 9 for k in kinds if k < 27}
    has_honor = any(k >= 27 for k in kinds)
    if not suits:
        return 0, 1, 0, 1 << Y_TSUUIISOU
    if all(_is_simple(k) for k in kinds):
        han += 1
        bits |= 1 << Y_TANYAO
    if all(k in YAOCHUU for k in kinds):
        han += 2
        bits |= 1 << Y_HONROUTOU
    if len(suits) == 1:
        if has_honor:
            han += 3
            bits |= 1 << Y_HONITSU
        else:
            han += 6
            bits |= 1 << Y_CHINITSU
    return han, 0, 25, bits


def pay_of(han: int, fu: int, dealer: bool) -> int:
    """Ron payment without honba and riichi sticks: han counts 13 per yakuman and fu is 0 for a yakuman."""
    if han <= 0:
        return 0
    if fu == 0:
        base = 8000 * max(1, han // 13)
    elif han >= 13:
        base = 8000
    elif han >= 11:
        base = 6000
    elif han >= 8:
        base = 4000
    elif han >= 6:
        base = 3000
    elif han >= 5:
        base = 2000
    else:
        base = min(2000, fu * (1 << (han + 2)))
    return -(-base * (6 if dealer else 4) // 100) * 100


def tier_of(han: int, fu: int) -> int:
    """0 below mangan, 1 mangan, 2 haneman, 3 baiman, 4 sanbaiman or more (counted yakuman and yakuman)."""
    if han <= 0:
        return 0
    if fu == 0 or han >= 11:
        return 4
    if han >= 8:
        return 3
    if han >= 6:
        return 2
    if han >= 5 or fu * (1 << (han + 2)) >= 2000:
        return 1
    return 0


# ---------------------------------------------------------------------------------------------------------------------
# One tenpai hand x one winning tile
# ---------------------------------------------------------------------------------------------------------------------
def score_all(counts13, kans: tuple, win: int, round_kind: int, seat_kind: int) -> tuple:
    """(role mask, scored readings) of the winning tile `win` for the concealed hand (`counts13`, `kans`).  The role
    mask has a bit for every role the tile has in some reading (bits R_LOW .. R_KOKU).  `scored` is a list with one
    tuple per reading, in the order of the decomposition: (han of the yaku without riichi and bonus tiles, yakuman
    count, fu, yaku mask, role).  Empty when the tile completes no hand."""
    rs = readings(counts13, kans, win)
    mask = 0
    scored = []
    for rd in rs:
        mask |= 1 << rd[4]
        h, ykm, fu, bits = score_reading(rd, counts13, kans, win, round_kind, seat_kind)
        scored.append((h, ykm, fu, bits, rd[4]))
    return mask, scored


def choose_reading(scored: list, bonus_han: int, dealer: bool) -> dict:
    """The scoring reading and the main role among the scored readings of one tile.  `bonus_han` is the han that
    does not depend on the reading: riichi or double riichi, dora and red fives of the 14 tiles (and, for an actual
    payment, ura dora, ippatsu, houtei).

    The scoring reading (han, fu, yaku) is the one with the most points, then the higher han, then the higher fu
    (the order the engine and the `mahjong` library use), then the first role of the order ryanmen, shanpon,
    kanchan, penchan, tanki, seven-pairs tanki, orphans, then the first in the order of the decomposition.  The main
    role is the role of the reading with the most points that comes first in that role order.  Returns han_yaku,
    ykm, fu, yaku_bits, han (with bonus_han; 13 per yakuman), pay, role (of the scoring reading), main_shape (1..7;
    0 when there is no reading), reading_n."""
    if not scored:
        return {
            "han_yaku": 0, "ykm": 0, "fu": 0, "yaku_bits": 0, "han": 0, "pay": 0, "role": -1, "main_shape": 0,
            "reading_n": 0
        }
    best = None
    best_key = None
    top_pay = -1
    main_priority = 99
    main_role = -1
    for idx, (h, ykm, fu, bits, role) in enumerate(scored):
        total = 13 * ykm if ykm else h + bonus_han
        pay = pay_of(total, 0 if ykm else fu, dealer)
        key = (-pay, -total, -fu, ROLE_PRIORITY[role], idx)
        if best_key is None or key < best_key:
            best_key = key
            best = (h, ykm, fu, bits, total, pay, role)
        if pay > top_pay or (pay == top_pay and ROLE_PRIORITY[role] < main_priority):
            top_pay = pay
            main_priority = ROLE_PRIORITY[role]
            main_role = role
    return {
        "han_yaku": best[0], "ykm": best[1], "fu": best[2], "yaku_bits": best[3], "han": best[4],
        "pay": best[5], "role": best[6], "main_shape": ROLE_SHAPE[main_role], "reading_n": len(scored)
    }


def evaluate_tile(
    counts13, kans: tuple, win: int, round_kind: int, seat_kind: int, bonus_han: int, dealer: bool
) -> dict:
    """Roles and the scoring reading of one tile: `score_all` and `choose_reading` together; the dict of
    `choose_reading` plus role_mask (8 bits) and role_kinds (how many of the 7 shape classes occur among the
    roles)."""
    mask, scored = score_all(counts13, kans, win, round_kind, seat_kind)
    out = choose_reading(scored, bonus_han, dealer)
    out["role_mask"] = mask
    out["role_kinds"] = len({ROLE_SHAPE[r] for r in range(8) if mask >> r & 1})
    return out


def role_names(mask: int) -> list:
    return [ROLE_NAMES[r] for r in range(8) if mask >> r & 1]
