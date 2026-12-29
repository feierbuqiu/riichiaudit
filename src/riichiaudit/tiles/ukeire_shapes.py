"""Shape rows inside the (2, 2, 1, 1) decompositions of concealed 13-tile 1-shanten hands.

``ukeire_bounds`` sorts the regular-form one-shanten hands by their saturated decompositions.  One of them uses two
groups, two incomplete groups, a head and one surplus tile.  Here the hands that have it are split into rows by the
shape of the two incomplete groups and of the surplus tile (*extra tile* below).  A *ryanmen* is two adjacent tiles of
one suit that both lie in ranks 2 to 8 (12 and 89 are penchan and do not count); a *kanchan* is two tiles of one suit
that differ by two ranks (13 and 79 included).  Every row asks that a decomposition of the stated kind exists:

====  =====================================================================================
row   decomposition: two groups, a head, two incomplete groups and one extra tile, where
====  =====================================================================================
R1    both incomplete groups are ryanmen and the extra tile is of the same kind as one of
      their four tiles (often called the *perfect 1-shanten*)
R2    both incomplete groups are ryanmen and the extra tile differs from all four tiles
R3    one ryanmen and one kanchan (X, X+2); the extra tile is X+4 or X-2 of the same suit
R4    two kanchan; the extra tile is X+4 or X-2 of the same suit for one of them
R5    the hand has a (2, 2, 1, 1) decomposition but none of the four above
====  =====================================================================================

Calibers: *overlap* counts a hand in every row whose decomposition it has; *exclusive* gives each hand the first row
in the order R1 to R5.  Draw counts keep the convention of ``ukeire_bounds`` (structural, only the player's own copies
deducted).

The census follows ``ukeire_bounds``: parts (three suits, honors) are sorted into classes, and a class is split
further by the *refined options* of its vectors.  A refined option is (groups, ryanmen, kanchan, head, extra tile,
extra-equals-a-ryanmen-kind, extra-makes-X-X+2-X+4) of a decomposition of the part that uses every tile and no other
incomplete group.  Options of the four parts add up; the rows are read off the sums that reach two groups, two
incomplete groups, one head and one extra tile.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from riichiaudit.tiles import ukeire_bounds as ub
from riichiaudit.tiles.ukeire_bounds import (
    ATOM_BIT, HONOR_WIDTH, POW5, PRIMARY_LABELS, SUIT_WIDTH, _ATOM_ADD, _arrangements, _array,
    _convolve, _digits, _label, _pattern, class_order, format_hand, frontier_of, membership,
    parse_hand, part_masks, saturated_masks,
)

ROWS = ("R1", "R2", "R3", "R4", "R5")
ROW_BIT = {"R1": 1, "R2": 2, "R3": 4, "R4": 8}
ROW_TEXT = {
    "R1": "two ryanmen; the extra tile has the kind of one of their four tiles (complete one-shanten)",
    "R2": "two ryanmen; the extra tile has none of their kinds",
    "R3": "a ryanmen and a kanchan; the extra tile makes the kanchan a double closed wait",
    "R4": "two kanchan; the extra tile makes one of them a double closed wait",
    "R5": "has a two-group, two-incomplete-group, head and extra-tile decomposition, but none of R1 to R4",
}
# Descriptions of the three-group decompositions of ``ukeire_bounds``.
THREE_GROUP_TEXT = {
    "H": "three groups, a head, two surplus tiles",
    "N": "three groups, an incomplete group, two surplus tiles",
    "T": "three groups, two incomplete groups, no head",
}
COMPLETE_ATOM = ATOM_BIT["C"]
EMPTY = ()


# ---------------------------------------------------------------------------------------------
# Typed covers of one part: every tile in a group, a head or a ryanmen / kanchan
# ---------------------------------------------------------------------------------------------
# An option is (m, r, k, p, rm, km): groups, ryanmen, kanchan, head (0 or 1), the ranks that the ryanmen
# tiles occupy (bit mask over ranks) and the lower ranks of the kanchan (bit mask).  At most two groups
# and two incomplete groups occur in a thirteen-tile hand that has the (2, 2, 1, 1) decomposition.
def _enc(m, r, k, p, rm, km):
    return m | r << 2 | k << 4 | p << 6 | rm << 7 | km << 16


def _dec(v):
    return v & 3, v >> 2 & 3, v >> 4 & 3, v >> 6 & 1, v >> 7 & 511, v >> 16 & 127


def typed_cover(width, sequences):
    """cover[code] = the options of every decomposition of the count vector that leaves no surplus tile.

    A pair is used only as the head; a penchan or a pair as an incomplete group is not allowed (those
    decompositions never belong to rows R1 to R4).  Vectors of more than 12 tiles have no option."""
    size = POW5[width]
    cover = [EMPTY] * size
    cover[0] = (_enc(0, 0, 0, 0, 0, 0),)
    for state in range(1, size):
        counts = _digits(state, width)
        if sum(counts) > 12:
            continue
        a = next(i for i, c in enumerate(counts) if c)
        found = set()
        if counts[a] >= 3:
            for v in cover[state - 3 * POW5[a]]:
                m, r, k, p, rm, km = _dec(v)
                if m < 2:
                    found.add(_enc(m + 1, r, k, p, rm, km))
        if counts[a] >= 2:
            for v in cover[state - 2 * POW5[a]]:
                m, r, k, p, rm, km = _dec(v)
                if not p:
                    found.add(_enc(m, r, k, 1, rm, km))
        if sequences:
            if 1 <= a <= 6 and counts[a + 1]:
                for v in cover[state - POW5[a] - POW5[a + 1]]:
                    m, r, k, p, rm, km = _dec(v)
                    if r + k < 2:
                        found.add(_enc(m, r + 1, k, p, rm | 3 << a, km))
            if a + 2 < width and counts[a + 2]:
                for v in cover[state - POW5[a] - POW5[a + 2]]:
                    m, r, k, p, rm, km = _dec(v)
                    if r + k < 2:
                        found.add(_enc(m, r, k + 1, p, rm, km | 1 << a))
            if a + 2 < width and counts[a + 1] and counts[a + 2]:
                for v in cover[state - POW5[a] - POW5[a + 1] - POW5[a + 2]]:
                    m, r, k, p, rm, km = _dec(v)
                    if m < 2:
                        found.add(_enc(m + 1, r, k, p, rm, km))
        if found:
            cover[state] = tuple(sorted(found))
    return cover


# A refined option is (m, r, k, p, f, d, l): f = 1 when this part holds the extra tile, d = 1 when the
# extra tile has the kind of a ryanmen tile, l = 1 when it makes X, X+2, X+4 with a kanchan.
def _opt_index(m, r, k, p, f, d, l):
    return ((((m * 3 + r) * 3 + k) * 2 + p) * 2 + f) * 4 + d * 2 + l


def _opt_decode(index):
    index, l = divmod(index, 2)
    index, d = divmod(index, 2)
    index, f = divmod(index, 2)
    index, p = divmod(index, 2)
    index, k = divmod(index, 3)
    m, r = divmod(index, 3)
    return m, r, k, p, f, d, l


def refined_mask(state, width, cover):
    """Bit set (over _opt_index) of the refined options of one count vector."""
    counts = _digits(state, width)
    mask = 0
    for v in cover[state]:
        m, r, k, p, _, _ = _dec(v)
        mask |= 1 << _opt_index(m, r, k, p, 0, 0, 0)
    for q in range(width):
        if not counts[q]:
            continue
        for v in cover[state - POW5[q]]:
            m, r, k, p, rm, km = _dec(v)
            d = rm >> q & 1
            l = int((q >= 4 and km >> (q - 4) & 1) or (q + 2 <= 6 and km >> (q + 2) & 1))
            mask |= 1 << _opt_index(m, r, k, p, 1, d, l)
    return mask


class Refined:
    """Interned bit sets of refined options with their sums and the rows they reach."""

    def __init__(self):
        self.masks = [0]
        self.index = {0: 0}
        self._lists = {}
        self._sum = {}
        self._bits = {}

    def ident(self, mask):
        i = self.index.get(mask)
        if i is None:
            i = self.index[mask] = len(self.masks)
            self.masks.append(mask)
        return i

    def options(self, i):
        got = self._lists.get(i)
        if got is None:
            mask, got, index = self.masks[i], [], 0
            while mask:
                if mask & 1:
                    got.append(_opt_decode(index))
                mask >>= 1
                index += 1
            self._lists[i] = got
        return got

    def add(self, i, j):
        """Sum of two option sets; sums beyond two groups, two incomplete groups, a head or an extra
        tile are dropped because they cannot reach the target."""
        key = (i, j) if i <= j else (j, i)
        got = self._sum.get(key)
        if got is None:
            mask = 0
            if key[0] and key[1]:
                for m1, r1, k1, p1, f1, d1, l1 in self.options(key[0]):
                    for m2, r2, k2, p2, f2, d2, l2 in self.options(key[1]):
                        m, r, k, p, f = m1 + m2, r1 + r2, k1 + k2, p1 + p2, f1 + f2
                        if m <= 2 and r + k <= 2 and p <= 1 and f <= 1:
                            mask |= 1 << _opt_index(m, r, k, p, f, d1 | d2, l1 | l2)
            got = self._sum[key] = self.ident(mask)
        return got

    def bits(self, i):
        """Row bits of a set whose options may be sums of all four parts."""
        got = self._bits.get(i)
        if got is None:
            got = 0
            for m, r, k, p, f, d, l in self.options(i):
                if m == 2 and r + k == 2 and p == 1 and f == 1:
                    if r == 2:
                        got |= 1 if d else 2
                    elif r == 1 and l:
                        got |= 4
                    elif r == 0 and l:
                        got |= 8
            self._bits[i] = got
        return got


# ---------------------------------------------------------------------------------------------
# Classes of parts, split by refined options
# ---------------------------------------------------------------------------------------------
class ShapePartClasses:
    """The classes of ``ukeire_bounds.PartClasses`` with every class split by refined options."""

    def __init__(self, width, sequences, fronts, refined, cover, state_filter=None, extra=None):
        self.width, self.sequences, self.fronts, self.refined = width, sequences, fronts, refined
        masks, totals = part_masks(width, sequences)
        sat = saturated_masks(masks, totals, width, sequences, state_filter)
        front_cache = {}

        def front_id(mask, n):
            key = (mask, n)
            r = front_cache.get(key)
            if r is None:
                r = front_cache[key] = fronts.ident(frontier_of(mask, n))
            return r

        self.classes = {}
        for state in sorted(sat):
            n = totals[state]
            counts = _digits(state, width)
            key = (n, front_id(masks[state], n), sat[state], extra(counts) if extra else ())
            response = {}
            for r in range(width):
                if counts[r] <= 3:
                    after = front_id(masks[state + POW5[r]], n + 1)
                    if after != fronts.empty:
                        k, c = response.get(after, (0, 0))
                        response[after] = (k + 1, c + 4 - counts[r])
            rkey = (refined.ident(refined_mask(state, width, cover)),
                    tuple(sorted((a, k, c) for a, (k, c) in response.items())))
            cls = self.classes.setdefault(key, {})
            cell = cls.get(rkey)
            if cell is None:
                cls[rkey] = [1, state]
            else:
                cell[0] += 1
        self.by_n = {}
        for key in sorted(self.classes, key=class_order):
            self.by_n.setdefault(key[0], []).append(key)
        self._hist = {}

    def histogram(self, key, context):
        """{refined id: {(kinds, copies): [vectors, a representative vector code]}}."""
        ident = (key, context)
        out = self._hist.get(ident)
        if out is None:
            out = {}
            effective = self.fronts.effective
            for (rid, response), (count, state) in self.classes[key].items():
                kinds = copies = 0
                for after, k, c in response:
                    if effective(after, context):
                        kinds += k
                        copies += c
                cells = out.setdefault(rid, {})
                cell = cells.get((kinds, copies))
                if cell is None:
                    cells[kinds, copies] = [count, state]
                else:
                    cell[0] += count
            self._hist[ident] = out
        return out


def _pad_add(a, b):
    if a is None:
        return b
    out = np.zeros((max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])), dtype=np.int64)
    out[:a.shape[0], :a.shape[1]] += a
    out[:b.shape[0], :b.shape[1]] += b
    return out


def _pad_sub(a, b):
    out = np.zeros((max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])), dtype=np.int64)
    out[:a.shape[0], :a.shape[1]] += a
    out[:b.shape[0], :b.shape[1]] -= b
    return out


def _sub_arrays(per_refined):
    return [(rid, _array(cells)) for rid, cells in per_refined.items()]


def _aggregate(left, right, refined):
    """Sum of the products of every pair of sub-classes, grouped by the sum of their refined options."""
    out = {}
    for ra, ha in left:
        for rb, hb in right:
            s = refined.add(ra, rb)
            out[s] = _pad_add(out.get(s), _convolve(ha, hb))
    return out


def shape_census(max_suits=3, honors=True, max_copies=4):
    """Exact census of the concealed 13-tile hands at structural regular shanten one, with the row bits.

    ``cells`` maps (label, atom set, row bits, kinds, copies) to a hand count; the row bits are 1, 2, 4, 8 for
    R1 to R4 (R5 is the (2, 2, 1, 1) atom with no bit).  ``extremes`` maps (label, atom set, row bits, tag)
    to the class tuple that attains the extreme.  The arguments restrict the tiles as in ``ukeire_bounds.census``.
    """
    fronts = ub.Frontiers()
    refined = Refined()
    suit_filter = honor_filter = None
    if max_copies < 4:
        suit_filter = lambda state: max(_digits(state, SUIT_WIDTH)) <= max_copies
        honor_filter = lambda state: max(_digits(state, HONOR_WIDTH)) <= max_copies
    suits = ShapePartClasses(SUIT_WIDTH, True, fronts, refined, typed_cover(SUIT_WIDTH, True),
                             suit_filter, _pattern)
    hon = ShapePartClasses(HONOR_WIDTH, False, fronts, refined, typed_cover(HONOR_WIDTH, False),
                           honor_filter, _pattern)
    suit_keys = sorted(suits.classes, key=class_order)
    cells, extremes = {}, {}
    used = 0

    def note(label, atoms, bits, array, descriptor):
        nz = np.argwhere(array)
        if not len(nz):
            return
        spans = (("kmin", int(nz[:, 0].min())), ("kmax", -int(nz[:, 0].max())),
                 ("lmin", int(nz[:, 1].min())), ("lmax", -int(nz[:, 1].max())))
        for tag, value in spans:
            slot = (label, atoms, bits, tag)
            if slot not in extremes or value < extremes[slot][0]:
                extremes[slot] = (value, descriptor)

    for ia, ka in enumerate(suit_keys):
        na = ka[0]
        if na > 13:
            continue
        for ib in range(ia, len(suit_keys)):
            kb = suit_keys[ib]
            nab = na + kb[0]
            if nab > 13:
                break
            fab = fronts.add(ka[1], kb[1])
            for ic in range(ib, len(suit_keys)):
                kc = suit_keys[ic]
                nabc = nab + kc[0]
                if nabc > 13:
                    break
                if (na > 0) + (kb[0] > 0) + (kc[0] > 0) > max_suits:
                    continue
                fabc = fronts.add(fab, kc[1])
                need = 13 - nabc
                if need and not honors:
                    continue
                for kz in hon.by_n.get(need, ()):
                    total = fronts.add(fabc, kz[1])
                    if fronts.value(total) != 7:
                        continue
                    label = _label((ka[3], kb[3], kc[3], kz[3]))
                    if label is None:
                        continue
                    used += 1
                    ctx = (fronts.add(fronts.add(kb[1], kc[1]), kz[1]),
                           fronts.add(fronts.add(ka[1], kc[1]), kz[1]),
                           fronts.add(fronts.add(ka[1], kb[1]), kz[1]),
                           fabc)
                    parts = ((suits, ka), (suits, kb), (suits, kc), (hon, kz))
                    subs = [_sub_arrays(p.histogram(k, ctx[x])) for x, (p, k) in enumerate(parts)]
                    left = _aggregate(subs[0], subs[1], refined)
                    right = _aggregate(subs[2], subs[3], refined)
                    sum_left = sum_right = None
                    for array in left.values():
                        sum_left = _pad_add(sum_left, array)
                    for array in right.values():
                        sum_right = _pad_add(sum_right, array)
                    everything = _convolve(sum_left, sum_right)
                    by_bits = {}
                    covered = None
                    for s12, a12 in left.items():
                        if not s12:
                            continue
                        for s3z, a3z in right.items():
                            if not s3z:
                                continue
                            product = _convolve(a12, a3z)
                            bits = refined.bits(refined.add(s12, s3z))
                            by_bits[bits] = _pad_add(by_bits.get(bits), product)
                            covered = _pad_add(covered, product)
                    rest = everything if covered is None else _pad_sub(everything, covered)
                    by_bits[0] = _pad_add(by_bits.get(0), rest)
                    atoms = membership(_ATOM_ADD(_ATOM_ADD(ka[2], kb[2]), _ATOM_ADD(kc[2], kz[2])))
                    factor = _arrangements(ia, ib, ic)
                    descriptor = (ka, kb, kc, kz, ctx)
                    for bits, array in by_bits.items():
                        note(label, atoms, bits, array, descriptor)
                        for k, l in np.argwhere(array):
                            key = (label, atoms, bits, int(k), int(l))
                            cells[key] = cells.get(key, 0) + factor * int(array[k, l])
    return {"cells": cells, "extremes": extremes, "tuples": used, "suits": suits, "honors": hon,
            "fronts": fronts, "refined": refined}


def shape_witness(result, label, atoms, bits, tag):
    """A concrete hand that attains one recorded extreme: (counts, kinds, copies)."""
    value, descriptor = result["extremes"][label, atoms, bits, tag]
    ka, kb, kc, kz, ctx = descriptor
    suits, hon, refined = result["suits"], result["honors"], result["refined"]
    parts = ((suits, ka), (suits, kb), (suits, kc), (hon, kz))
    hists = [p.histogram(k, ctx[x]) for x, (p, k) in enumerate(parts)]
    axis = 0 if tag.startswith("k") else 1
    sign = 1 if tag.endswith("min") else -1
    best = None
    for ids in _product([sorted(h) for h in hists]):
        if refined.bits(refined.add(refined.add(ids[0], ids[1]), refined.add(ids[2], ids[3]))) != bits:
            continue
        sums = {(0, 0): ()}
        for h, rid in zip(hists, ids):
            grown = {}
            for (k0, l0), path in sums.items():
                for (k1, l1) in h[rid]:
                    grown.setdefault((k0 + k1, l0 + l1), path + ((rid, (k1, l1)),))
            sums = grown
        for (k, l), path in sorted(sums.items()):
            pick = (k, l)[axis]
            if best is None or sign * pick < sign * best[0][axis]:
                best = ((k, l), path)
    (k, l), path = best
    counts = [0] * 34
    for index, ((p, _), (rid, cell)) in enumerate(zip(parts, path)):
        state = hists[index][rid][cell][1]
        base = 27 if p is hon else 9 * index
        for r, c in enumerate(_digits(state, p.width)):
            counts[base + r] = c
    return counts, k, l


def _product(lists):
    if not lists:
        yield ()
        return
    for head in lists[0]:
        for rest in _product(lists[1:]):
            yield (head, *rest)


# ---------------------------------------------------------------------------------------------
# Rows, tables and the certificate
# ---------------------------------------------------------------------------------------------
def row_member(row, atoms, bits, caliber):
    """Does a hand with this atom set and row bits belong to the row under the caliber?"""
    if caliber not in ("overlap", "exclusive"):
        raise ValueError(caliber)
    if row == "R5":
        return bool(atoms & COMPLETE_ATOM) and bits == 0
    member = bool(bits & ROW_BIT[row])
    if caliber == "overlap" or not member:
        return member
    for first in ("R1", "R2", "R3", "R4"):
        if bits & ROW_BIT[first]:
            return first == row
    return False


def _median(distribution):
    """The value at position ceil(N / 2) of the sorted hands (the lower median)."""
    total = sum(distribution.values())
    seen = 0
    for value in sorted(distribution):
        seen += distribution[value]
        if 2 * seen >= total:
            return value


def summarise_row(cells, labels, row, caliber):
    hands = 0
    kinds, copies = Counter(), Counter()
    for (label, atoms, bits, k, l), count in cells.items():
        if label in labels and row_member(row, atoms, bits, caliber):
            hands += count
            kinds[k] += count
            copies[l] += count
    if not hands:
        return {"hands": 0}
    return {"hands": hands, "kinds": [min(kinds), max(kinds)], "copies": [min(copies), max(copies)],
            "kinds_median": _median(kinds), "copies_median": _median(copies),
            "kinds_distribution": {str(k): kinds[k] for k in sorted(kinds)},
            "copies_distribution": {str(l): copies[l] for l in sorted(copies)}}


def cross_table(cells, labels, row, caliber):
    """Hands of a row by the three-group decompositions they also have (H, N, T of ``ukeire_bounds``)."""
    out = Counter()
    for (label, atoms, bits, k, l), count in cells.items():
        if label in labels and row_member(row, atoms, bits, caliber):
            out["hands"] += count
            for name, atom in (("H", "H"), ("N", "N"), ("T", "T")):
                if atoms & ATOM_BIT[atom]:
                    out[name] += count
            if not atoms & (ATOM_BIT["H"] | ATOM_BIT["N"] | ATOM_BIT["T"]):
                out["none"] += count
            combo = "+".join(n for n in "HNT" if atoms & ATOM_BIT[n]) or "none"
            out["combo:" + combo] += count
    return dict(sorted(out.items()))


def row_extreme(result, labels, row, caliber, tag):
    best = None
    for (label, atoms, bits, t), (value, _) in result["extremes"].items():
        if t == tag and label in labels and row_member(row, atoms, bits, caliber):
            if best is None or value < best[0]:
                best = (value, label, atoms, bits)
    return best


def row_witness(result, labels, row, caliber, tag):
    found = row_extreme(result, labels, row, caliber, tag)
    if found is None:
        return None
    _, label, atoms, bits = found
    counts, k, l = shape_witness(result, label, atoms, bits, tag)
    return {"hand": format_hand(counts), "kinds": k, "copies": l}


def shape_tables(result):
    cells = result["cells"]
    out = {"hands": {}, "populations": {}}
    combinations = Counter()
    for (label, atoms, bits, k, l), count in cells.items():
        out["hands"][label] = out["hands"].get(label, 0) + count
        if label in PRIMARY_LABELS and atoms & COMPLETE_ATOM:
            names = [row for row in ("R1", "R2", "R3", "R4") if bits & ROW_BIT[row]] or ["R5"]
            combinations["+".join(names)] += count
    out["row_combinations"] = dict(sorted(combinations.items()))
    populations = {"primary": PRIMARY_LABELS, "plain": ("plain",), "chiitoi0": ("chiitoi0",)}
    for population, labels in populations.items():
        out["populations"][population] = {}
        for caliber in ("overlap", "exclusive"):
            table = {}
            for row in ROWS:
                entry = summarise_row(cells, labels, row, caliber)
                if entry["hands"]:
                    entry["witness"] = {tag: row_witness(result, labels, row, caliber, tag)
                                        for tag in ("lmin", "lmax", "kmin", "kmax")}
                    entry["cross"] = cross_table(cells, labels, row, caliber)
                table[row] = entry
            out["populations"][population][caliber] = table
    return out


def build_shape_certificate(copies_limits=(4, 3, 2)):
    cert = {
        "version": 1,
        "conventions": {
            "hand": "concealed 13 tiles, 34 kinds, at most four copies of a kind, red fives folded",
            "ryanmen": "two adjacent tiles of one suit, both in ranks 2 to 8",
            "kanchan": "two tiles of one suit that differ by two ranks",
            "rows": {row: ROW_TEXT[row] for row in ROWS},
            "row_bits": ROW_BIT,
            "calibers": "overlap: the row's decomposition exists; exclusive: first of R1 to R5",
            "draws": "structural, only the player's own copies deducted (as ukeire_bounds)",
            "three_group_decompositions": THREE_GROUP_TEXT,
            "labels": "plain: seven-pairs shanten >= 2; chiitoi1: = 1; chiitoi0: = 0 (listed apart)",
            "primary": "labels plain and chiitoi1",
            "median": "value at position ceil(N / 2) of the hands sorted by the count",
        },
        "by_max_copies": {}}
    for limit in copies_limits:
        result = shape_census(max_copies=limit)
        entry = shape_tables(result)
        entry["class_tuples"] = result["tuples"]
        if limit == 4:
            cert["cells"] = sorted([label, atoms, bits, k, l, count]
                                   for (label, atoms, bits, k, l), count in result["cells"].items())
        cert["by_max_copies"][str(limit)] = entry
    return cert


# ---------------------------------------------------------------------------------------------
# Per-hand reference, written by depth-first search over the 34 kinds (no tables)
# ---------------------------------------------------------------------------------------------
def hand_shapes(counts):
    """Row bits (1, 2, 4, 8 for R1 to R4) of a concealed 13-tile hand, by searching every decomposition into
    two groups, a head, two incomplete groups and one extra tile."""
    work = list(counts)
    state = {"found": 0}
    taatsu = []
    extra = []

    def leaf(m, p):
        if m != 2 or p != 1 or len(taatsu) != 2 or len(extra) != 1:
            return
        if any(kind == "other" for kind, _, _ in taatsu):
            return
        e = extra[0]
        ryanmen = [(a, b) for kind, a, b in taatsu if kind == "ryanmen"]
        kanchan = [(a, b) for kind, a, b in taatsu if kind == "kanchan"]
        linked = any(e // 9 == a // 9 and e < 27 and (e % 9 == a % 9 + 4 or e % 9 + 2 == a % 9)
                     for a, _ in kanchan)
        if len(ryanmen) == 2:
            state["found"] |= 1 if any(e in pair for pair in ryanmen) else 2
        elif len(ryanmen) == 1 and linked:
            state["found"] |= 4
        elif not ryanmen and linked:
            state["found"] |= 8

    def go(i, m, p):
        while i < 34 and work[i] == 0:
            i += 1
        if i == 34:
            leaf(m, p)
            return
        c = work[i]
        if not extra:
            work[i] -= 1
            extra.append(i)
            go(i, m, p)
            extra.pop()
            work[i] += 1
        if c >= 3 and m < 2:
            work[i] -= 3
            go(i, m + 1, p)
            work[i] += 3
        if c >= 2:
            work[i] -= 2
            if len(taatsu) < 2:
                taatsu.append(("other", i, i))
                go(i, m, p)
                taatsu.pop()
            if not p:
                go(i, m, 1)
            work[i] += 2
        if i < 27:
            rank = i % 9
            if rank <= 7 and work[i + 1] and len(taatsu) < 2:
                work[i] -= 1
                work[i + 1] -= 1
                taatsu.append(("ryanmen" if 1 <= rank <= 6 else "other", i, i + 1))
                go(i, m, p)
                taatsu.pop()
                work[i] += 1
                work[i + 1] += 1
            if rank <= 6 and work[i + 2] and len(taatsu) < 2:
                work[i] -= 1
                work[i + 2] -= 1
                taatsu.append(("kanchan", i, i + 2))
                go(i, m, p)
                taatsu.pop()
                work[i] += 1
                work[i + 2] += 1
            if rank <= 6 and work[i + 1] and work[i + 2] and m < 2:
                work[i] -= 1
                work[i + 1] -= 1
                work[i + 2] -= 1
                go(i, m + 1, p)
                work[i] += 1
                work[i + 1] += 1
                work[i + 2] += 1

    go(0, 0, 0)
    return state["found"]


def hand_row(counts):
    """The exclusive row (R1 ... R5) of a one-shanten hand, or None when it has no (2, 2, 1, 1) decomposition."""
    bits = hand_shapes(counts)
    for row in ("R1", "R2", "R3", "R4"):
        if bits & ROW_BIT[row]:
            return row
    return "R5" if ub.hand_atoms(counts) & COMPLETE_ATOM else None


def check_row_witness(text, row, caliber, labels, kinds, copies, max_copies=4):
    """Check a census claim about one hand against the per-hand reference functions."""
    counts = parse_hand(text)
    chi = ub.seven_pairs_shanten(counts)
    label = "chiitoi0" if chi <= 0 else "chiitoi1" if chi == 1 else "plain"
    atoms = ub.hand_atoms(counts)
    return (sum(counts) == 13 and max(counts) <= max_copies and label in labels
            and ub.structural_value(counts) == 7 and ub.ukeire(counts) == (kinds, copies)
            and row_member(row, atoms, hand_shapes(counts), caliber))
