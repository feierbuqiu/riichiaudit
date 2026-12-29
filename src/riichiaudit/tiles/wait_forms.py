"""The wait set of a tenpai hand and its irreducible wait form.

Wait set: the structural wait set of the concealed tiles (13 minus 3 per concealed quad), every kind that completes the
hand into four groups (sequences, triplets, concealed quads) and a pair, into seven pairs, or into the thirteen orphans.
Whether a copy of the kind is still outside the hand is not asked.

Irreducible wait form: a tenpai hand needs ``g`` groups and one pair (``p`` = 1).  A reduction step takes a complete
group or the pair out of the tiles when the wait set of the remaining tiles, which then need one group less (or no
pair), is unchanged.  Steps repeat until none is possible; what is left is the form, the tiles that decide the wait.
The order is fixed so that one hand always gives one form:

    1. look for a group to take out, by the kind of its first tile from 1m to chun, a sequence before a triplet; take
       the first whose removal keeps the wait set and start again at 1;
    2. when no group can be taken out and the pair is still there, look at the clusters of the remaining tiles: a
       cluster of two equal tiles is the pair standing by itself; if taking it out keeps the wait set, take it out and
       go back to 1;
    3. when neither is possible, stop.

``has_pair`` says whether the pair is still among the form's tiles (the form has 3g + 2p - 1 tiles): a pair next to the
wait (3455) or one that is the wait (11 and 99) stays; one that stands by itself and does not change the wait set is
taken out.  Seven pairs and thirteen orphans are not built from groups: a hand that is only seven pairs has the form
"seven pairs" with its single tile; thirteen orphans have their own form; a hand that is seven pairs and also has a
standard wait gets the standard form with the seven-pairs tag.

Writing a form: its tiles are cut into clusters (tiles of one suit with gaps of at most two between neighbours; each
honour kind alone).
    a  with suit and digits: '3444m', clusters in the order of their first tile, joined by ','  ('11m,99p')
    b  digits only: '3444', honours as 'Z'; clusters sorted as text and joined by ','   ('11,99')
    c  b after left-right mirroring (digit d becomes 10 - d) when the mirrored text is smaller; the flag says whether
       it was taken.  Seven pairs: 'chiitoi:4' (the single tile's digit, mirrored to the smaller of d and 10 - d; 'Z'
       for an honour).
"""

from __future__ import annotations

from functools import lru_cache

from . import wait_roles as WR

N_KIND = 34
YAOCHUU = frozenset((0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33))
SUIT_LETTER = "mpsz"
SPECIAL_NONE, SPECIAL_CHIITOI, SPECIAL_KOKUSHI = 0, 1, 2
CHIITOI_TEXT = "chiitoi"
KOKUSHI_TEXT = "kokushi"


def tile_text(kind: int) -> str:
    """'1m'..'9m', '1p'..'9p', '1s'..'9s', '1z'..'7z'."""
    if kind >= 27:
        return f"{kind - 26}z"
    return f"{kind % 9 + 1}{SUIT_LETTER[kind // 9]}"


def waits_text(mask: int) -> str:
    """The wait set in the order of the kind, e.g. '2m3m5m'."""
    return "".join(tile_text(k) for k in range(N_KIND) if mask >> k & 1)


# ---------------------------------------------------------------------------------------------------------------------
# Wait sets of the standard shape
# ---------------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _suit_complete(vec: tuple, honor: bool) -> frozenset:
    """The set of (groups, pairs) with which the tiles `vec` of one suit (counts of 9 digits, or of the 7 honours)
    can be split completely into sequences and triplets (groups) and at most one pair; empty when they cannot."""
    work = list(vec)
    n = len(work)
    out: set = set()

    def rec(i: int, g: int, p: int) -> None:
        while i < n and not work[i]:
            i += 1
        if i == n:
            out.add((g, p))
            return
        c = work[i]
        for t in (0, 1):
            if t and c < 3:
                continue
            for q in (0, 1):
                if q and (p or c - 3 * t < 2):
                    continue
                s = c - 3 * t - 2 * q
                if s and (honor or i > n - 3 or work[i + 1] < s or work[i + 2] < s):
                    continue
                work[i] = 0
                if s:
                    work[i + 1] -= s
                    work[i + 2] -= s
                rec(i + 1, g + t + s, p + q)
                if s:
                    work[i + 1] += s
                    work[i + 2] += s
                work[i] = c

    rec(0, 0, 0)
    return frozenset(out)


def waits_std(counts, g: int, p: int, cap: bool = True) -> int:
    """Mask of the kinds that complete the tiles ``counts`` (34 ints) into ``g`` groups and ``p`` pairs (0 or 1).
    With ``cap`` a kind already four times among the tiles is not a wait."""
    suits = (tuple(counts[0:9]), tuple(counts[9:18]), tuple(counts[18:27]), tuple(counts[27:34]))
    comp = [_suit_complete(v, i == 3) for i, v in enumerate(suits)]
    mask = 0
    for s in range(4):
        others = {(0, 0)}
        for s2 in range(4):
            if s2 != s:
                opts = comp[s2]
                if not opts:
                    others = set()
                    break
                others = {(a + c, b + d) for (a, b) in others for (c, d) in opts if b + d <= 1}
        if not others:
            continue
        v = suits[s]
        n = len(v)
        for d in range(n):
            if s == 3:
                near = v[d] > 0  # an honour kind can only join a pair or a triplet of its own kind
            else:
                near = any(v[e] for e in range(max(0, d - 2), min(n, d + 3)))
            if not near or (cap and v[d] >= 4):
                continue
            v2 = v[:d] + (v[d] + 1,) + v[d + 1:]
            for (a, b) in _suit_complete(v2, s == 3):
                if (g - a, p - b) in others:
                    mask |= 1 << (9 * s + d)
                    break
    return mask


def is_chiitoi_tenpai(counts13) -> int:
    """The single kind of a seven-pairs tenpai hand (six different pairs and one single tile), -1 when the hand is
    not one."""
    single = -1
    pairs = 0
    for k in range(N_KIND):
        c = counts13[k]
        if c == 2:
            pairs += 1
        elif c == 1:
            if single >= 0:
                return -1
            single = k
        elif c:
            return -1
    return single if pairs == 6 and single >= 0 else -1


def kokushi_waits(counts13) -> int:
    """The wait mask of a thirteen-orphans tenpai hand (all thirteen orphans: every orphan kind is a wait; twelve
    orphan kinds and one of them twice: the missing kind), 0 when the hand is not one."""
    if sum(counts13) != 13 or any(counts13[k] for k in range(N_KIND) if k not in YAOCHUU):
        return 0
    have = [k for k in YAOCHUU if counts13[k]]
    if len(have) == 13:
        return sum(1 << k for k in YAOCHUU)
    if len(have) == 12 and any(counts13[k] == 2 for k in have):
        missing = next(k for k in YAOCHUU if not counts13[k])
        return 1 << missing
    return 0


def waits_full(counts13, n_kans: int = 0) -> int:
    """The structural wait set of the concealed tiles: standard, seven pairs, thirteen orphans."""
    mask = waits_std(counts13, 4 - n_kans, 1)
    if n_kans == 0:
        single = is_chiitoi_tenpai(counts13)
        if single >= 0:
            mask |= 1 << single
        mask |= kokushi_waits(counts13)
    return mask


# ---------------------------------------------------------------------------------------------------------------------
# The irreducible form
# ---------------------------------------------------------------------------------------------------------------------
def role_table(counts, g: int, p: int) -> tuple:
    """For the tiles `counts` that need `g` groups and `p` pairs: ((wait kind, role mask), ...) in the order of the
    kind; the role mask has the bits of `wait_roles` for the standard roles (ryanmen low end, ryanmen high end,
    kanchan, penchan, shanpon, tanki)."""
    mask = waits_std(counts, g, p)
    return tuple((k, WR.std_roles(counts, g, bool(p), k)) for k in range(N_KIND) if mask >> k & 1)


def reduce_form(
    counts13, n_groups: int, first: str = "sequence", direction: int = 1, pair_rule: str = "cluster",
    keep: str = "waits"
) -> tuple | None:
    """Reduce the tenpai tiles `counts13` (34 ints; `n_groups` groups and one pair still needed).  Returns (counts
    of the form, groups left, pairs left) or None when the standard wait set is empty.  The pair is taken out only
    when its two tiles are a cluster of their own (no other tile of the form within two digits in the same suit) and
    the wait set stays the same; `pair_rule` 'any' (test only) takes out a pair whenever the wait set stays the
    same.  `first` and `direction` change the fixed order of the groups (test only): `first` is the group tried
    first at one kind ('sequence' or 'triplet'), `direction` 1 from the lowest kind, -1 from the highest.  `keep` is
    what a step must leave unchanged: 'waits' the wait set, 'roles' the wait set and the roles of every wait kind
    (the finer form; the pair may then be taken out wherever it is, not only when it stands by itself)."""
    c = list(counts13)
    g, p = n_groups, 1
    target = waits_std(c, g, p)
    if not target:
        return None
    fine = keep == "roles"
    target_roles = role_table(c, g, p) if fine else None

    def same(g2: int, p2: int) -> bool:
        if waits_std(c, g2, p2) != target:
            return False
        return not fine or role_table(c, g2, p2) == target_roles

    kinds = range(N_KIND) if direction == 1 else range(N_KIND - 1, -1, -1)
    while True:
        moved = False
        if g > 0:
            for k in kinds:
                if not c[k]:
                    continue
                for what in ((0, 1) if first == "sequence" else (1, 0)):
                    if what == 0:
                        if not (k < 27 and k % 9 <= 6 and c[k + 1] and c[k + 2]):
                            continue
                        c[k] -= 1
                        c[k + 1] -= 1
                        c[k + 2] -= 1
                        if same(g - 1, p):
                            moved = True
                            break
                        c[k] += 1
                        c[k + 1] += 1
                        c[k + 2] += 1
                    else:
                        if c[k] < 3:
                            continue
                        c[k] -= 3
                        if same(g - 1, p):
                            moved = True
                            break
                        c[k] += 3
                if moved:
                    g -= 1
                    break
        if moved:
            continue
        if p == 1:
            if pair_rule == "any" or fine:
                candidates = [k for k in kinds if c[k] >= 2]
            else:
                candidates = [cl[0] for cl in clusters_of(c) if len(cl) == 2 and cl[0] == cl[1]]
            for k in candidates:
                c[k] -= 2
                if same(g, 0):
                    p = 0
                    moved = True
                    break
                c[k] += 2
            if moved:
                continue
        break
    return c, g, p


def clusters_of(counts) -> list:
    """The clusters of a form: lists of the kinds (repeated by their counts) in the order of the first tile.  Number
    tiles of one suit with no gap of more than two digits between neighbours are one cluster; each honour kind is
    its own cluster."""
    out: list = []
    prev = -10
    for k in range(N_KIND):
        n = counts[k]
        if not n:
            continue
        if k >= 27 or not out or k // 9 != prev // 9 or k - prev > 2 or prev >= 27:
            out.append([])
        out[-1].extend([k] * n)
        prev = k
    return out


def form_texts(counts) -> tuple:
    """(a, b, c, mirrored) of a form given by its tile counts: with suit and digits, digits only, mirror-normalised
    digits, mirror flag."""
    cl = clusters_of(counts)
    a = ",".join(
        "".join(str(k % 9 + 1) if k < 27 else str(k - 26) for k in c) + SUIT_LETTER[min(c[0] // 9, 3)]
            for c in cl
    )
    texts = ["".join(str(k % 9 + 1) if k < 27 else "Z" for k in c) for c in cl]
    b = ",".join(sorted(texts))
    mirrored_texts = ["".join(sorted((str(10 - (k % 9 + 1)) if k < 27 else "Z") for k in c)) for c in cl]
    m = ",".join(sorted(mirrored_texts))
    if m < b:
        return a, b, m, True
    return a, b, b, False


def special_texts(kind: int, special: int) -> tuple:
    """(a, b, c, mirrored) of a hand that is only seven pairs (`kind` is its single tile) or only the thirteen
    orphans."""
    if special == SPECIAL_KOKUSHI:
        return KOKUSHI_TEXT, KOKUSHI_TEXT, KOKUSHI_TEXT, False
    a = f"{CHIITOI_TEXT}:{tile_text(kind)}"
    if kind >= 27:
        return a, f"{CHIITOI_TEXT}:Z", f"{CHIITOI_TEXT}:Z", False
    d = kind % 9 + 1
    b = f"{CHIITOI_TEXT}:{d}"
    return (a, b, f"{CHIITOI_TEXT}:{min(d, 10 - d)}", d > 5)


def _texts_of(counts, g, p, single) -> dict:
    a, b, c, m = form_texts(counts)
    if single >= 0:
        a, b, c = a + "+" + CHIITOI_TEXT, b + "+" + CHIITOI_TEXT, c + "+" + CHIITOI_TEXT
    return {
        "a": a, "b": b, "c": c, "mirrored": m, "has_pair": bool(p), "tiles": sum(counts), "counts": counts,
        "groups": g
    }


def analyse_hand(counts13, kans: tuple = (), fine: bool = True) -> dict:
    """Wait set and irreducible forms of a tenpai hand.  Returns a dict:
        waits (mask), n_waits, special (0 none, 1 seven pairs, 2 only the thirteen orphans; 1 also for the standard
        form of a hand that has the seven-pairs wait too), form: a step keeps the wait set; fine: the finer form, a
        step keeps the wait set and the roles; each is a dict with a, b, c (the three writings), mirrored, has_pair
        (True or False), tiles (number of tiles), counts (34 ints), groups (groups left).  For a hand without a
        standard form (only seven pairs or only the thirteen orphans) both are the special text with has_pair None,
        tiles 0 and counts None."""
    n_kans = len(kans)
    waits = waits_full(counts13, n_kans)
    std = waits_std(counts13, 4 - n_kans, 1)
    single = is_chiitoi_tenpai(counts13) if n_kans == 0 else -1
    kok = kokushi_waits(counts13) if n_kans == 0 else 0
    out = {"waits": waits, "n_waits": bin(waits).count("1"), "special": SPECIAL_NONE}
    special = None
    if kok and not std:
        special = (SPECIAL_KOKUSHI, special_texts(-1, SPECIAL_KOKUSHI))
    elif not std and single >= 0:
        special = (SPECIAL_CHIITOI, special_texts(single, SPECIAL_CHIITOI))
    if special is not None:
        a, b, c, m = special[1]
        form = {
            "a": a, "b": b, "c": c, "mirrored": m, "has_pair": None, "tiles": 0, "counts": None, "groups": 0
        }
        out.update(special=special[0], form=form, fine=dict(form))
        return out
    if not std:
        form = {
            "a": "", "b": "", "c": "", "mirrored": False, "has_pair": None, "tiles": 0, "counts": None,
            "groups": 0
        }
        out.update(form=form, fine=dict(form))
        return out
    counts, g, p = reduce_form(counts13, 4 - n_kans)
    out["form"] = _texts_of(counts, g, p, single)
    if fine:
        counts2, g2, p2 = reduce_form(counts13, 4 - n_kans, keep="roles")
        out["fine"] = _texts_of(counts2, g2, p2, single)
    if single >= 0:
        out["special"] = SPECIAL_CHIITOI
    return out
