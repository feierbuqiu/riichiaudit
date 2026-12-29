"""Han, fu and ron points of a tenpai hand that may have melds, and the summary of its waits.

`wait_roles` scores a concealed hand (the concealed tiles and concealed quads).  This module adds open melds to the
same arithmetic, to say what an opponent with claims would get for a ron.  Everything is a plain function of tile
counts (34 kinds, red fives folded into the fives); the red fives and the dora are added by the caller as bonus han,
as in `wait_roles`.

Melds are given as (code, base kind) pairs: 1 chi (base kind = the lowest kind of the run), 2 pon, 3 daiminkan, 4
kakan, 5 ankan (base kind = the kind of the triplet or the kan).  These are the codes of the record tables
(`recounts/README.md`); the packed training data and the answer key of the benchmark have 4 for ankan and 5 for kakan.
The hand is `counts13` (the concealed tiles: 13 minus 3 per meld, a kan counting as one meld) and the melds.  The
winning tile is won by ron.

Rules (Tenhou): open tanyao is allowed; chanta, ittsu, sanshoku and honitsu lose one han and junchan and chinitsu
lose one han when the hand is open; pinfu, iipeikou, ryanpeikou, chiitoitsu, kokushi and the nine gates need a
concealed hand (concealed quads keep the hand concealed); the ten fu for a concealed ron are not added to an open
hand and an open hand whose fu add up to 20 counts 30; a triplet completed by the winning tile counts as open for fu
and for the concealed-triplet yaku; yakuman count once each (as in `wait_roles`).  Riichi, dora, red fives, ura
dora, ippatsu and the yaku that depend on the draw (menzen tsumo, haitei, houtei, rinshan, chankan) are not part of
the han of a reading; riichi and the bonus tiles come in through `bonus_dr` and `riichi_han` of `choose_valid`.
"""

from __future__ import annotations

from collections import Counter

from . import wait_forms as WF
from . import wait_roles as WR

N_KIND = 34
FIVES = (4, 13, 22)
CHI, PON, DAIMINKAN, KAKAN, ANKAN = 1, 2, 3, 4, 5
OPEN_CODES = (CHI, PON, DAIMINKAN, KAKAN)
YAOCHUU = WR.YAOCHUU
TERMINAL = WR.TERMINAL
GREEN = WR.GREEN
DRAGONS = WR.DRAGONS
WINDS = WR.WINDS


def is_closed(melds: tuple) -> bool:
    """True when no meld is open (concealed quads do not open the hand)."""
    return all(c == ANKAN for c, _b in melds)


# ---------------------------------------------------------------------------------------------------------------------
# One reading with melds
# ---------------------------------------------------------------------------------------------------------------------
def score_reading_melds(
    reading: tuple, counts13, melds: tuple, win: int, round_kind: int, seat_kind: int
) -> tuple:
    """(han, yakuman count, fu, yaku mask) of one reading of the concealed tiles plus the melds; the same meaning as
    `wait_roles.score_reading`.  With only concealed quads among the melds the result is the one of
    `wait_roles.score_reading`."""
    shape, pair, seqs, trips, role, open_trip = reading
    if shape != 0:
        return WR.score_reading(reading, counts13, (), win, round_kind, seat_kind)
    open_seqs = [b for c, b in melds if c == CHI]
    open_pons = [b for c, b in melds if c == PON]
    open_kans = [b for c, b in melds if c in (DAIMINKAN, KAKAN)]
    closed_kans = [b for c, b in melds if c == ANKAN]
    menzen = not (open_seqs or open_pons or open_kans)
    seqs_all = list(seqs) + open_seqs
    all_trips = list(trips) + open_pons + open_kans + closed_kans
    n_seq = len(seqs_all)
    n_kan = len(open_kans) + len(closed_kans)
    concealed = len(trips) - (1 if open_trip >= 0 else 0) + len(closed_kans)
    kinds = [pair, *all_trips]
    suits = {pair // 9} if pair < 27 else set()
    for k in all_trips:
        if k < 27:
            suits.add(k // 9)
    for lo in seqs_all:
        suits.add(lo // 9)
    has_honor = pair >= 27 or any(k >= 27 for k in all_trips)
    counts14 = list(counts13)
    counts14[win] += 1
    bits = 0
    # ---- yakuman -------------------------------------------------------------------------------------------------
    ykm = 0
    dragons = sum(1 for d in DRAGONS if d in all_trips)
    winds = sum(1 for w in WINDS if w in all_trips)
    if dragons == 3:
        bits |= 1 << WR.Y_DAISANGEN
        ykm += 1
    if winds == 4:
        bits |= 1 << WR.Y_DAISUUSHII
        ykm += 1
    elif winds == 3 and pair in WINDS:
        bits |= 1 << WR.Y_SHOUSUUSHII
        ykm += 1
    if not suits:
        bits |= 1 << WR.Y_TSUUIISOU
        ykm += 1
    if n_seq == 0 and all(k in TERMINAL for k in kinds):
        bits |= 1 << WR.Y_CHINROUTOU
        ykm += 1
    if pair in GREEN and all(k in GREEN for k in all_trips) and all(lo == 19 for lo in seqs_all):
        bits |= 1 << WR.Y_RYUUIISOU
        ykm += 1
    if concealed == 4:
        bits |= 1 << (WR.Y_SUUANKOU_TANKI if role == WR.R_TANKI else WR.Y_SUUANKOU)
        ykm += 1
    if n_kan == 4:
        bits |= 1 << WR.Y_SUUKANTSU
        ykm += 1
    if not melds and len(suits) == 1 and not has_honor:
        s = next(iter(suits))
        v = counts14[9 * s:9 * s + 9]
        if v[0] >= 3 and v[8] >= 3 and all(v[d] >= 1 for d in range(1, 8)):
            n13 = counts13[9 * s:9 * s + 9]
            junsei = n13[0] == 3 and n13[8] == 3 and all(n13[d] == 1 for d in range(1, 8))
            bits |= 1 << (WR.Y_JUNSEI_CHUUREN if junsei else WR.Y_CHUUREN)
            ykm += 1
    if ykm:
        return 0, ykm, 0, bits
    # ---- yaku ----------------------------------------------------------------------------------------------------
    han = 0
    yakuhai_pair = pair in DRAGONS or pair == round_kind or pair == seat_kind
    pinfu = menzen and not all_trips and not yakuhai_pair and role in (WR.R_LOW, WR.R_HIGH)
    if pinfu:
        han += 1
        bits |= 1 << WR.Y_PINFU
    simple = WR._is_simple(pair) and all(WR._is_simple(k) for k in all_trips) and all(
        1 <= lo % 9 <= 5 for lo in seqs_all
    )
    if simple:
        han += 1
        bits |= 1 << WR.Y_TANYAO
    if menzen:
        same = Counter(seqs)
        pairs_of_seq = sum(c // 2 for c in same.values())
        if pairs_of_seq >= 2:
            han += 3
            bits |= 1 << WR.Y_RYANPEIKOU
        elif pairs_of_seq == 1:
            han += 1
            bits |= 1 << WR.Y_IIPEIKOU
    for k in all_trips:
        if k == 31:
            han += 1
            bits |= 1 << WR.Y_YAKUHAI_HAKU
        elif k == 32:
            han += 1
            bits |= 1 << WR.Y_YAKUHAI_HATSU
        elif k == 33:
            han += 1
            bits |= 1 << WR.Y_YAKUHAI_CHUN
        if k == seat_kind:
            han += 1
            bits |= 1 << WR.Y_SEAT_WIND
        if k == round_kind:
            han += 1
            bits |= 1 << WR.Y_ROUND_WIND
    if all((k in YAOCHUU) for k in kinds) and all((lo % 9 in (0, 6)) for lo in seqs_all):
        if n_seq == 0:
            han += 2
            bits |= 1 << WR.Y_HONROUTOU
        elif has_honor:
            han += 2 if menzen else 1
            bits |= 1 << WR.Y_CHANTA
        else:
            han += 3 if menzen else 2
            bits |= 1 << WR.Y_JUNCHAN
    seq_set = set(seqs_all)
    if any(d in seq_set and 9 + d in seq_set and 18 + d in seq_set for d in range(7)):
        han += 2 if menzen else 1
        bits |= 1 << WR.Y_SANSHOKU
    if any(9 * s in seq_set and 9 * s + 3 in seq_set and 9 * s + 6 in seq_set for s in range(3)):
        han += 2 if menzen else 1
        bits |= 1 << WR.Y_ITTSU
    if n_seq == 0:
        han += 2
        bits |= 1 << WR.Y_TOITOI
    if concealed == 3:
        han += 2
        bits |= 1 << WR.Y_SANANKOU
    trip_set = set(all_trips)
    if any(d in trip_set and 9 + d in trip_set and 18 + d in trip_set for d in range(9)):
        han += 2
        bits |= 1 << WR.Y_SANSHOKU_DOUKOU
    if n_kan == 3:
        han += 2
        bits |= 1 << WR.Y_SANKANTSU
    if dragons == 2 and pair in DRAGONS:
        han += 2
        bits |= 1 << WR.Y_SHOUSANGEN
    if len(suits) == 1:
        if has_honor:
            han += 3 if menzen else 2
            bits |= 1 << WR.Y_HONITSU
        else:
            han += 6 if menzen else 5
            bits |= 1 << WR.Y_CHINITSU
    # ---- fu ------------------------------------------------------------------------------------------------------
    if pinfu:
        fu = 30
    else:
        fu = 30 if menzen else 20
        for t in trips:
            fu += (2 if t == open_trip else 4) * (2 if t in YAOCHUU else 1)
        for k in open_pons:
            fu += 2 * (2 if k in YAOCHUU else 1)
        for k in open_kans:
            fu += 8 * (2 if k in YAOCHUU else 1)
        for k in closed_kans:
            fu += 16 * (2 if k in YAOCHUU else 1)
        if pair in DRAGONS:
            fu += 2
        elif pair == round_kind and pair == seat_kind:
            fu += WR.DOUBLE_WIND_PAIR_FU
        elif pair == round_kind or pair == seat_kind:
            fu += 2
        if role in (WR.R_KAN, WR.R_PEN, WR.R_TANKI):
            fu += 2
        fu = WR.ceil10(fu)
        if fu == 20:
            fu = 30
    return han, 0, fu, bits


def score_all_melds(counts13, melds: tuple, win: int, round_kind: int, seat_kind: int) -> tuple:
    """(role mask, scored readings) of the winning tile `win` for the concealed tiles `counts13` and the melds; the
    same shape of result as `wait_roles.score_all`: scored is a list of (han of the yaku, yakuman count, fu, yaku
    mask, role), one per reading."""
    if is_closed(melds):
        return WR.score_all(counts13, tuple(sorted(b for _c, b in melds)), win, round_kind, seat_kind)
    rs = WR.readings(counts13, tuple(range(len(melds))), win)
    mask = 0
    scored = []
    for rd in rs:
        mask |= 1 << rd[4]
        h, ykm, fu, bits = score_reading_melds(rd, counts13, melds, win, round_kind, seat_kind)
        scored.append((h, ykm, fu, bits, rd[4]))
    return mask, scored


def has_yaku(scored: list) -> bool:
    """Some reading has a yaku of its own (riichi and the bonus tiles are not yaku here) or is a yakuman."""
    return any(ykm or h > 0 for h, ykm, _fu, _bits, _role in scored)


def choose_valid(scored: list, bonus_dr: int, riichi_han: int, dealer: bool):
    """The scoring reading among `scored` when the player has a yaku (riichi counts as one when `riichi_han` > 0)
    and None when he has none.  `bonus_dr` is the han of the dora and the red fives of the 14 tiles.  The order is
    that of `wait_roles.choose_reading`: the most points, then the higher han, then the higher fu, then the role
    order of the main role, then the order of the decomposition.  Returns (han with the bonus; 13 per yakuman, fu (0
    for a yakuman), pay, yakuman count, role) or None."""
    best = None
    best_key = None
    for idx, (h, ykm, fu, _bits, role) in enumerate(scored):
        if ykm:
            total, fu_eff = 13 * ykm, 0
        else:
            if h + riichi_han <= 0:
                continue
            total, fu_eff = h + riichi_han + bonus_dr, fu
        pay = WR.pay_of(total, fu_eff, dealer)
        key = (-pay, -total, -fu_eff, WR.ROLE_PRIORITY[role], idx)
        if best_key is None or key < best_key:
            best_key = key
            best = (total, fu_eff, pay, ykm, role)
    return best


# ---------------------------------------------------------------------------------------------------------------------
# The text of the fine irreducible form
# ---------------------------------------------------------------------------------------------------------------------
def fine_form_text(counts13, n_melds: int) -> str:
    """The mirror-normalised text of the fine irreducible form of a tenpai hand: `wait_forms.analyse_hand(counts13,
    kans)['fine']['c']` for any `kans` of length `n_melds` (the form depends on the number of melds only); '' when
    the hand has no wait of the standard kind and is not seven pairs or the thirteen orphans."""
    counts = list(counts13)
    std = WF.waits_std(counts, 4 - n_melds, 1)
    single = WF.is_chiitoi_tenpai(counts) if n_melds == 0 else -1
    kok = WF.kokushi_waits(counts) if n_melds == 0 else 0
    if kok and not std:
        return WF.special_texts(-1, WF.SPECIAL_KOKUSHI)[2]
    if not std and single >= 0:
        return WF.special_texts(single, WF.SPECIAL_CHIITOI)[2]
    if not std:
        return ""
    c2, g2, p2 = WF.reduce_form(counts, 4 - n_melds, keep="roles")
    return WF._texts_of(c2, g2, p2, single)["c"]


# ---------------------------------------------------------------------------------------------------------------------
# One tenpai hand: the cache of its analysis, and the summary of its waits at one moment
# ---------------------------------------------------------------------------------------------------------------------
class HandCache:
    """Per-process cache of the analysis of tenpai hands.  A hand is the concealed counts (bytes of 34), the melds
    as sorted (code, base kind) pairs, the round wind kind and the seat wind kind.  The entry is (fine form text,
    {wait kind: scored readings})."""

    def __init__(self, limit: int = 400000):
        self.data: dict = {}
        self.forms: dict = {}
        self.limit = limit
        self.hits = 0
        self.misses = 0

    def form(self, counts_key: bytes, n_melds: int) -> str:
        key = (counts_key, n_melds)
        value = self.forms.get(key)
        if value is None:
            value = fine_form_text(list(counts_key), n_melds)
            if len(self.forms) >= self.limit:
                self.forms.clear()
            self.forms[key] = value
        return value

    def scored(self, counts_key: bytes, melds_key: tuple, w: int, round_kind: int, seat_kind: int) -> list:
        key = (counts_key, melds_key, w, round_kind, seat_kind)
        value = self.data.get(key)
        if value is None:
            self.misses += 1
            value = score_all_melds(list(counts_key), melds_key, w, round_kind, seat_kind)[1]
            if len(self.data) >= self.limit:
                self.data.clear()
            self.data[key] = value
        else:
            self.hits += 1
        return value


def wait_summary(
    cache: HandCache, counts_key: bytes, melds_key: tuple, wait_mask: int, round_kind: int, seat_kind: int,
    dealer: bool, riichi_han: int, meld_counts, meld_reds, red_hand_mask: int, dora_mult, seen
) -> tuple:
    """The summary of the waits of one tenpai hand at one moment.

    counts_key       concealed counts, bytes of 34;  melds_key  sorted tuple of (code, base kind)
    wait_mask        structural wait set (bit i = kind i)
    meld_counts      34 counts of the tiles in the melds (a kan counts four);  meld_reds  red fives in the melds by
    suit (3 counts)
    red_hand_mask    red fives in the concealed tiles (bit 0 man, 1 pin, 2 sou)
    dora_mult        34 numbers of indicators pointing at each kind;  seen  34 public seen counts (rivers, melds,
    indicators; no hand)
    riichi_han       0 when the player has not declared riichi, 1 or 2 (double riichi) when he has
    Returns (kinds_n, left_n, live_n, yaku_n, ronnable_n, pay_sum, pay_min, pay_max, han_min, han_max, tier_min,
    tier_max, w_pay_sum, w_left): the structural wait kinds; the copies a wait kind still has for him (4 minus the
    public seen count minus his own concealed count, each at least 0) added up; the kinds with at least one such
    copy; the kinds he can win on that have a yaku of their own (riichi not counted); the kinds he can win on at all
    (some copy is not in his own tiles) with a yaku or riichi; for these ronnable kinds the sum, the least and the
    greatest ron pay (no ura dora, no ippatsu), the least and the greatest han and the tiers (0 below mangan, 1
    mangan, 2 haneman, 3 baiman, 4 sanbaiman or yakuman) of the least-paying and the greatest-paying kind, the sum
    of pay times the copies left and the sum of the copies left over the ronnable kinds.  The ronnable fields are
    None when no kind is ronnable."""
    counts = list(counts_key)
    reds_melds = sum(meld_reds)
    reds_hand = bin(red_hand_mask).count("1")
    base_dora = 0
    for k in range(N_KIND):
        if dora_mult[k]:
            base_dora += dora_mult[k] * (counts[k] + meld_counts[k])
    kinds_n = left_n = live_n = yaku_n = ronnable_n = 0
    pay_sum = w_pay = w_left = 0
    pay_min = han_min = tier_min = None
    pay_max = han_max = tier_max = None
    for w in range(N_KIND):
        if not (wait_mask >> w) & 1:
            continue
        kinds_n += 1
        left = 4 - seen[w] - counts[w]
        if left < 0:
            left = 0
        left_n += left
        if left > 0:
            live_n += 1
        own_total = counts[w] + meld_counts[w]
        if own_total >= 4:
            continue
        scored = cache.scored(counts_key, melds_key, w, round_kind, seat_kind)
        yaku = has_yaku(scored)
        if yaku:
            yaku_n += 1
        if not yaku and riichi_han <= 0:
            continue
        forced = 0
        if w in FIVES:
            suit = w // 9
            own_red = ((red_hand_mask >> suit) & 1) + meld_reds[suit]
            if own_total - own_red == 3 and own_red == 0:
                forced = 1
        bonus = base_dora + dora_mult[w] + reds_hand + reds_melds + forced
        chosen = choose_valid(scored, bonus, riichi_han, dealer)
        if chosen is None:
            continue
        total, fu_eff, pay, _ykm, _role = chosen
        tier = WR.tier_of(total, fu_eff)
        ronnable_n += 1
        pay_sum += pay
        w_pay += pay * left
        w_left += left
        if pay_min is None or pay < pay_min:
            pay_min, tier_min = pay, tier
        if pay_max is None or pay > pay_max:
            pay_max, tier_max = pay, tier
        if han_min is None or total < han_min:
            han_min = total
        if han_max is None or total > han_max:
            han_max = total
    return (
        kinds_n, left_n, live_n, yaku_n, ronnable_n, pay_sum, pay_min, pay_max, han_min, han_max, tier_min,
        tier_max, w_pay, w_left
    )
