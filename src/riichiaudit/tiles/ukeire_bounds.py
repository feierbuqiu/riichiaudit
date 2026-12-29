"""Exact census of concealed 13-tile 1-shanten hands in the regular form.

Conventions.  A hand is 34 counts: kinds 0-8 man, 9-17 pin, 18-26 sou, 27-33 honors; red fives
are folded into the ordinary fives; every kind holds at most four copies.

Regular form means four groups and a pair.  A *decomposition* picks disjoint blocks inside the
hand: complete groups (``m``: a run or a triplet), incomplete groups (``t``: two tiles one tile
short of a group; a pair counts, two tiles of one suit differing by one or two ranks count), at
most one head (``p``: a pair) and the surplus tiles (``f``).  The structural shanten is
``8 - max(2*m + min(t, 4 - m) + p)`` over all decompositions.  It does not look at other
players' tiles and, as the project's shape kernel does, does not ask whether a winning tile is
still outside the hand (the ``mahjong`` package adds one when all four copies of an isolated
tile are held; the two agree on every hand without four copies of one kind).  A draw is
*effective* when it leaves the 14-tile hand at shanten 0, that is, when some discard gives a
tenpai hand.  Copies are counted against the player's own hand only.  The *live* variant
(``live=True``) also demands a winning tile of which a copy is outside the hand.

For a thirteen-tile hand at shanten one, ``2*m + min(t, 4 - m) + p = 7`` leaves exactly four
*saturated* decompositions (surplus tiles that cannot form a block among themselves: two
tiles are connected when equal, or in one suit one or two ranks apart):

====  =====================  ======================================================
code  (m, t, p, f)            meaning
====  =====================  ======================================================
C     (2, 2, 1, 1)            two groups, two incomplete groups, a head, one surplus
H     (3, 0, 1, 2)            three groups, a head, two surplus tiles
N     (3, 1, 0, 2)            three groups, an incomplete group, no head, two surplus
T     (3, 2, 0, 0)            three groups, two incomplete groups, no head, no surplus
====  =====================  ======================================================

The census sorts every concealed 13-tile hand by suit parts (three suits and honors).  A part is
described by the sets of its decompositions; only a few hundred distinct classes exist.  Counts
of hands, effective kinds and effective copies are then combined exactly over class tuples.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

SUIT_WIDTH, HONOR_WIDTH = 9, 7
MAX_TILES = 14
POW5 = tuple(5 ** i for i in range(10))
ATOMS = {"C": (2, 2, 1, 1), "H": (3, 0, 1, 2), "N": (3, 1, 0, 2), "T": (3, 2, 0, 0)}
ATOM_BIT = {"C": 1, "H": 2, "N": 4, "T": 8}
ORPHAN_KINDS = (0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33)


# ---------------------------------------------------------------------------------------------
# Hand notation
# ---------------------------------------------------------------------------------------------
def parse_hand(text):
    """``'123m456p78s99z'`` (digits then a suit letter; 1z-7z are the honors) -> 34 counts."""
    counts = [0] * 34
    digits = ""
    for char in text:
        if char.isdigit():
            digits += char
        elif char in "mpsz":
            base = {"m": 0, "p": 9, "s": 18, "z": 27}[char]
            for digit in digits:
                rank = int(digit) - 1
                if not 0 <= rank < (7 if char == "z" else 9):
                    raise ValueError(f"bad tile {digit}{char}")
                counts[base + rank] += 1
            digits = ""
        elif not char.isspace():
            raise ValueError(f"bad character {char!r}")
    if digits or any(c > 4 for c in counts):
        raise ValueError("incomplete or overfull hand text")
    return counts


def format_hand(counts):
    """34 counts -> ``'123m456p78s99z'`` (empty suits omitted)."""
    out = []
    for suit, letter in enumerate("mpsz"):
        width = 7 if suit == 3 else 9
        digits = "".join(str(r + 1) * counts[9 * suit + r] for r in range(width))
        if digits:
            out.append(digits + letter)
    return "".join(out)


# ---------------------------------------------------------------------------------------------
# One part (a suit or the honors): bit sets of block summaries
# ---------------------------------------------------------------------------------------------
# A block summary (m, t, p) is bit (m * 8 + t) * 2 + p of a Python integer.  Fourteen tiles give
# at most m = 4 and t = 7, so the layout never aliases.
def _bit(m, t, p):
    return 1 << ((m * 8 + t) * 2 + p)


_NO_HEAD = sum(_bit(m, t, 0) for m in range(5) for t in range(8))


def _shift(mask, dm, dt, dp):
    return mask << ((dm * 8 + dt) * 2 + dp)


def _decode(mask):
    out, index = [], 0
    while mask:
        if mask & 1:
            out.append((index // 16, index // 2 % 8, index % 2))
        mask >>= 1
        index += 1
    return out


def _digits(state, width):
    out = []
    for _ in range(width):
        out.append(state % 5)
        state //= 5
    return out


def part_masks(width, sequences):
    """Bit set of all (m, t, p) decompositions of every count vector of ``width`` kinds.

    Index of a vector is its base-5 code (lowest kind is the lowest digit).  Vectors of more
    than 14 tiles are left empty.  Returns (masks, totals).
    """
    size = POW5[width]
    masks = [0] * size
    totals = [0] * size
    masks[0] = 1
    for state in range(1, size):
        counts = _digits(state, width)
        n = sum(counts)
        totals[state] = n
        if n > MAX_TILES:
            continue
        first = next(i for i, c in enumerate(counts) if c)
        unit = POW5[first]
        rest = state - unit
        bits = masks[rest]  # the lowest tile is a surplus tile
        c = counts[first]
        if c >= 3:
            bits |= _shift(masks[rest - 2 * unit], 1, 0, 0)
        if c >= 2:
            sub = masks[rest - unit]
            bits |= _shift(sub, 0, 1, 0)
            bits |= _shift(sub & _NO_HEAD, 0, 0, 1)
        if sequences:
            adjacent = first + 1 < width and counts[first + 1] > 0
            gap = first + 2 < width and counts[first + 2] > 0
            if adjacent:
                bits |= _shift(masks[rest - POW5[first + 1]], 0, 1, 0)
            if gap:
                bits |= _shift(masks[rest - POW5[first + 2]], 0, 1, 0)
            if adjacent and gap:
                bits |= _shift(masks[rest - POW5[first + 1] - POW5[first + 2]], 1, 0, 0)
        masks[state] = bits
    return masks, totals


# ---------------------------------------------------------------------------------------------
# Frontiers: what a part can contribute to the value 2m + min(t, 4 - m) + p
# ---------------------------------------------------------------------------------------------
def frontier_of(mask, n, surplus_max=2):
    """Non-dominated (m, m+t) options, separately for hands without / with the head.

    Only decompositions with at most ``surplus_max`` surplus tiles can take part in a hand at
    shanten one or in the 14-tile hand after an effective draw.  An option dominates another of
    the same head status when it has at least as many groups and at least as many blocks.
    """
    by_head = ([], [])
    for m, t, p in _decode(mask):
        if 0 <= n - 3 * m - 2 * t - 2 * p <= surplus_max:
            by_head[p].append((m, m + t))
    out = []
    for options in by_head:
        unique = set(options)
        keep = [a for a in unique if not any(b != a and b[0] >= a[0] and b[1] >= a[1] for b in unique)]
        out.append(tuple(sorted(keep)))
    return tuple(out)


def _combine(a, b):
    merged = ([], [])
    for pa in (0, 1):
        for pb in (0, 1):
            if pa + pb <= 1:
                for ma, ta in a[pa]:
                    for mb, tb in b[pb]:
                        merged[pa + pb].append((ma + mb, ta + tb))
    out = []
    for options in merged:
        unique = set(options)
        keep = [x for x in unique if not any(y != x and y[0] >= x[0] and y[1] >= x[1] for y in unique)]
        out.append(tuple(sorted(keep)))
    return tuple(out)


def _value(front):
    best = -1
    for p in (0, 1):
        for m, mt in front[p]:
            if m <= 4:
                best = max(best, 2 * m + min(mt - m, 4 - m) + p)
    return best


class Frontiers:
    """Interned frontiers with memoised sums, values and effective-draw tests."""

    def __init__(self):
        self.items = []
        self.index = {}
        self._sum = {}
        self._value = {}
        self._effective = {}
        self.empty = self.ident(((), ()))
        self.zero = self.ident((((0, 0),), ()))

    def ident(self, front):
        i = self.index.get(front)
        if i is None:
            i = self.index[front] = len(self.items)
            self.items.append(front)
        return i

    def add(self, i, j):
        key = (i, j) if i <= j else (j, i)
        r = self._sum.get(key)
        if r is None:
            r = self._sum[key] = self.ident(_combine(self.items[key[0]], self.items[key[1]]))
        return r

    def value(self, i):
        r = self._value.get(i)
        if r is None:
            r = self._value[i] = _value(self.items[i])
        return r

    def effective(self, after, context):
        """True when the part after a draw, together with the rest of the hand, is at value 8."""
        key = (after, context)
        r = self._effective.get(key)
        if r is None:
            r = self._effective[key] = self.value(self.add(after, context)) == 8
        return r


# ---------------------------------------------------------------------------------------------
# Saturated decompositions of one part, as a bit set over (m, t, p, f)
# ---------------------------------------------------------------------------------------------
def atom_bit_index(m, t, p, f):
    return ((m * 3 + t) * 2 + p) * 3 + f


def saturated_masks(masks, totals, width, sequences, state_filter=None):
    """For every vector, the set of (m, t, p, f) with f <= 2 whose surplus tiles are unconnected.

    Two surplus tiles are connected when they are equal, or in one suit one or two ranks apart.
    The box m <= 3, t <= 2 keeps what can occur in a thirteen-tile hand at shanten one.
    """
    cache = {}

    def convert(mask, f, n):
        key = (mask, f, n)
        r = cache.get(key)
        if r is None:
            r = 0
            for m, t, p in _decode(mask):
                if 3 * m + 2 * t + 2 * p == n - f and m <= 3 and t <= 2:
                    r |= 1 << atom_bit_index(m, t, p, f)
            cache[key] = r
        return r

    out = {}
    for state in range(len(masks)):
        n = totals[state]
        if n > 13 or (state_filter is not None and not state_filter(state)):
            continue
        counts = _digits(state, width)
        ranks = [i for i in range(width) if counts[i]]
        result = convert(masks[state], 0, n)
        for a in ranks:
            result |= convert(masks[state - POW5[a]], 1, n)
        for ia, a in enumerate(ranks):
            for b in ranks[ia + 1:]:
                if sequences and b - a < 3:
                    continue
                result |= convert(masks[state - POW5[a] - POW5[b]], 2, n)
        if result:
            out[state] = result
    return out


def _atom_sets():
    """Sums of two saturated sets, memoised by the pair of bit sets."""
    cache = {}

    def decode_atoms(mask):
        out, index = [], 0
        while mask:
            if mask & 1:
                f = index % 3
                p = index // 3 % 2
                t = index // 6 % 3
                m = index // 18
                out.append((m, t, p, f))
            mask >>= 1
            index += 1
        return out

    def add(a, b):
        key = (a, b) if a <= b else (b, a)
        r = cache.get(key)
        if r is None:
            r = 0
            for m1, t1, p1, f1 in decode_atoms(key[0]):
                for m2, t2, p2, f2 in decode_atoms(key[1]):
                    m, t, p, f = m1 + m2, t1 + t2, p1 + p2, f1 + f2
                    if m <= 3 and t <= 2 and p <= 1 and f <= 2:
                        r |= 1 << atom_bit_index(m, t, p, f)
            cache[key] = r
        return r

    return add, decode_atoms


_ATOM_ADD, _DECODE_ATOMS = _atom_sets()


def membership(atom_mask):
    """Bit set of ATOMS (by ATOM_BIT) reached by a sum of part masks."""
    out = 0
    for name, sig in ATOMS.items():
        if atom_mask >> atom_bit_index(*sig) & 1:
            out |= ATOM_BIT[name]
    return out


# ---------------------------------------------------------------------------------------------
# Classes of parts
# ---------------------------------------------------------------------------------------------
def class_order(key):
    return key[0], key[1], key[2], str(key[3])


class PartClasses:
    """Distinct classes of one kind of part, and their draw responses.

    A class is (tiles, frontier, saturated set, extra).  Inside a class the vectors differ only
    in how a draw changes the frontier: the *response* lists, for every frontier a draw can
    produce, the number of kinds and of copies that produce it.
    """

    def __init__(self, width, sequences, fronts, state_filter=None, extra=None):
        self.width, self.sequences, self.fronts = width, sequences, fronts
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
            rkey = tuple(sorted((a, k, c) for a, (k, c) in response.items()))
            cls = self.classes.get(key)
            if cls is None:
                cls = self.classes[key] = {}
            cell = cls.get(rkey)
            if cell is None:
                cls[rkey] = [1, state]
            else:
                cell[0] += 1
        self.by_n = {}
        for key in sorted(self.classes, key=class_order):
            self.by_n.setdefault(key[0], []).append(key)
        self._hist = {}

    def size(self, key):
        return sum(cell[0] for cell in self.classes[key].values())

    def histogram(self, key, context):
        """{(kinds, copies): [vectors, a representative vector code]} for one rest-of-hand."""
        ident = (key, context)
        out = self._hist.get(ident)
        if out is None:
            out = {}
            effective = self.fronts.effective
            for rkey, (count, state) in self.classes[key].items():
                kinds = copies = 0
                for after, k, c in rkey:
                    if effective(after, context):
                        kinds += k
                        copies += c
                cell = out.get((kinds, copies))
                if cell is None:
                    out[kinds, copies] = [count, state]
                else:
                    cell[0] += count
            self._hist[ident] = out
        return out


def _array(hist):
    kmax = max(k for k, _ in hist)
    lmax = max(l for _, l in hist)
    arr = np.zeros((kmax + 1, lmax + 1), dtype=np.int64)
    for (k, l), cell in hist.items():
        arr[k, l] = cell[0]
    return arr


def _convolve(a, b):
    if np.count_nonzero(a) > np.count_nonzero(b):
        a, b = b, a
    out = np.zeros((a.shape[0] + b.shape[0] - 1, a.shape[1] + b.shape[1] - 1), dtype=np.int64)
    for i, j in np.argwhere(a):
        out[i:i + b.shape[0], j:j + b.shape[1]] += a[i, j] * b
    return out


def _arrangements(i, j, k):
    return 1 if i == j == k else 3 if i == j or j == k else 6


def _pattern_table():
    """Count patterns (single, double, triple, quadruple kinds) of 13 tiles by seven-pairs shanten."""
    out = {}
    for quads in range(4):
        for triples in range(5):
            for pairs in range(7):
                singles = 13 - 4 * quads - 3 * triples - 2 * pairs
                if singles < 0:
                    continue
                kinds = singles + pairs + triples + quads
                if kinds > 34:
                    continue
                shanten = 6 - (pairs + triples + quads) + max(0, 7 - kinds)
                out[singles, pairs, triples, quads] = shanten
    return out


PATTERN_SHANTEN = _pattern_table()
# Labels of the census: seven-pairs shanten of the same hand.
LABELS = {0: "chiitoi0", 1: "chiitoi1"}


def _pattern(counts):
    p = tuple(sum(1 for c in counts if c == v) for v in (1, 2, 3, 4))
    # Parts that already exceed what a seven-pairs shanten of at most one allows need no pattern.
    return p if p[0] <= 3 and p[1] <= 6 and p[2] <= 1 and p[3] == 0 else None


def _label(extras):
    if any(e is None for e in extras):
        return "plain"
    total = tuple(map(sum, zip(*extras)))
    return LABELS.get(PATTERN_SHANTEN.get(total, 9), "plain")


def census(max_suits=3, honors=True, max_copies=4):
    """Exact census of the concealed 13-tile hands at structural regular shanten one.

    Labels: ``chiitoi0`` (the same hand is also at seven-pairs shanten 0, so it is not a one-shanten
    hand overall), ``chiitoi1`` (seven pairs also at shanten 1), ``plain`` (seven pairs at 2 or
    more).  ``max_suits``, ``honors`` and ``max_copies`` restrict the tiles to a sub-family (at
    most that many suits hold tiles; honors allowed or not; no kind held more than that often).

    Returns a dict: ``cells`` maps (label, atom set, kinds, copies) to a hand count;
    ``extremes`` maps (label, atom set, tag) to the class tuple attaining the extreme of kinds
    or copies; ``tuples`` counts the class tuples used.  The atom set is a sum of ATOM_BIT
    values (which saturated decompositions the hand has).
    """
    fronts = Frontiers()
    extra, label_of = _pattern, _label
    suit_filter = honor_filter = None
    if max_copies < 4:
        suit_filter = lambda state: max(_digits(state, SUIT_WIDTH)) <= max_copies
        honor_filter = lambda state: max(_digits(state, HONOR_WIDTH)) <= max_copies
    suits = PartClasses(SUIT_WIDTH, True, fronts, suit_filter, extra)
    hon = PartClasses(HONOR_WIDTH, False, fronts, honor_filter, extra)
    suit_keys = sorted(suits.classes, key=class_order)
    cells = {}
    extremes = {}
    used = 0

    def note(label, atoms, kinds_range, copies_range, descriptor):
        for tag, value in (("kmin", kinds_range[0]), ("kmax", -kinds_range[1]),
                           ("lmin", copies_range[0]), ("lmax", -copies_range[1])):
            slot = (label, atoms, tag)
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
                    label = label_of((ka[3], kb[3], kc[3], kz[3]))
                    if label is None:
                        continue
                    used += 1
                    ctx = (fronts.add(fronts.add(kb[1], kc[1]), kz[1]),
                           fronts.add(fronts.add(ka[1], kc[1]), kz[1]),
                           fronts.add(fronts.add(ka[1], kb[1]), kz[1]),
                           fabc)
                    parts = ((suits, ka), (suits, kb), (suits, kc), (hon, kz))
                    arrays = [_array(p.histogram(k, ctx[x])) for x, (p, k) in enumerate(parts)]
                    total_array = _convolve(_convolve(arrays[0], arrays[1]), _convolve(arrays[2], arrays[3]))
                    atoms = membership(_ATOM_ADD(_ATOM_ADD(ka[2], kb[2]), _ATOM_ADD(kc[2], kz[2])))
                    factor = _arrangements(ia, ib, ic)
                    nz = np.argwhere(total_array)
                    descriptor = (ka, kb, kc, kz, ctx)
                    note(label, atoms, (int(nz[:, 0].min()), int(nz[:, 0].max())),
                         (int(nz[:, 1].min()), int(nz[:, 1].max())), descriptor)
                    for k, l in nz:
                        key = (label, atoms, int(k), int(l))
                        cells[key] = cells.get(key, 0) + factor * int(total_array[k, l])
    return {"cells": cells, "extremes": extremes, "tuples": used,
            "suits": suits, "honors": hon, "fronts": fronts}


# ---------------------------------------------------------------------------------------------
# Witness hands from a census
# ---------------------------------------------------------------------------------------------
def witness_hand(result, label, atoms, tag):
    """A concrete hand that attains one recorded extreme.

    ``tag`` is one of kmin, kmax, lmin, lmax (extremes of kinds / copies).  The representative
    vectors are the lowest base-5 codes of the response classes, so the choice is deterministic.
    Returns (counts, kinds, copies) of the chosen hand.
    """
    value, descriptor = result["extremes"][label, atoms, tag]
    ka, kb, kc, kz, ctx = descriptor
    suits, hon = result["suits"], result["honors"]
    parts = ((suits, ka), (suits, kb), (suits, kc), (hon, kz))
    hists = [p.histogram(k, ctx[x]) for x, (p, k) in enumerate(parts)]
    axis = 0 if tag.startswith("k") else 1
    sign = 1 if tag.endswith("min") else -1
    best = None
    sums = {(0, 0): ()}
    for hist in hists:
        grown = {}
        for (k0, l0), path in sums.items():
            for (k1, l1) in hist:
                grown.setdefault((k0 + k1, l0 + l1), path + ((k1, l1),))
        sums = grown
    for (k, l), path in sorted(sums.items()):
        pick = (k, l)[axis]
        if best is None or sign * pick < sign * best[0][axis]:
            best = ((k, l), path)
    (k, l), path = best
    counts = [0] * 34
    for index, ((p, key), cell) in enumerate(zip(parts, path)):
        state = hists[index][cell][1]
        digits = _digits(state, p.width)
        base = 27 if p is hon else 9 * index
        for r, c in enumerate(digits):
            counts[base + r] = c
    return counts, k, l


# ---------------------------------------------------------------------------------------------
# Per-hand reference functions, written independently of the tables above
# ---------------------------------------------------------------------------------------------
def regular_shanten(counts):
    """Regular-form shanten from the ``mahjong`` package (13 or 14 tiles).

    The package adds one to the shanten of a hand without a pair when it holds all four copies of
    an isolated tile.  The structural value used in this module does not, so the two agree on
    every hand that holds no four copies of one kind.
    """
    from mahjong.shanten import Shanten

    return Shanten().calculate_shanten_for_regular_hand(list(counts))


def decompositions(counts, surplus_max=2):
    """All block decompositions with at most ``surplus_max`` surplus tiles, as a set of
    (m, t, p, surplus kinds).  Written by depth-first search over the 34 kinds."""
    work = list(counts)
    out = set()
    surplus = []

    def go(i, m, t, p):
        while i < 34 and work[i] == 0:
            i += 1
        if i == 34:
            out.add((m, t, p, tuple(surplus)))
            return
        c = work[i]
        if len(surplus) < surplus_max:
            work[i] -= 1
            surplus.append(i)
            go(i, m, t, p)
            surplus.pop()
            work[i] += 1
        if c >= 3:
            work[i] -= 3
            go(i, m + 1, t, p)
            work[i] += 3
        if c >= 2:
            work[i] -= 2
            go(i, m, t + 1, p)
            if not p:
                go(i, m, t, 1)
            work[i] += 2
        if i < 27:
            r = i % 9
            if r <= 7 and work[i + 1]:
                work[i] -= 1
                work[i + 1] -= 1
                go(i, m, t + 1, p)
                work[i] += 1
                work[i + 1] += 1
            if r <= 6 and work[i + 2]:
                work[i] -= 1
                work[i + 2] -= 1
                go(i, m, t + 1, p)
                work[i] += 1
                work[i + 2] += 1
            if r <= 6 and work[i + 1] and work[i + 2]:
                work[i] -= 1
                work[i + 1] -= 1
                work[i + 2] -= 1
                go(i, m + 1, t, p)
                work[i] += 1
                work[i + 1] += 1
                work[i + 2] += 1

    go(0, 0, 0, 0)
    return out


def structural_value(counts, surplus_max=2):
    """Largest ``2m + min(t, 4 - m) + p`` over decompositions with at most ``surplus_max``
    surplus tiles (-1 when there is none).  A 13-tile hand is at shanten 8 - value."""
    best = -1
    for m, t, p, _ in decompositions(counts, surplus_max):
        if m <= 4:
            best = max(best, 2 * m + min(t, 4 - m) + p)
    return best


def _connected(a, b):
    return a == b or (a < 27 and b < 27 and a // 9 == b // 9 and abs(a - b) <= 2)


def hand_atoms(counts):
    """ATOM_BIT set of the saturated decompositions at value 7 that a 13-tile hand has."""
    out = 0
    for m, t, p, floats in decompositions(counts):
        f = len(floats)
        if 2 * m + min(t, 4 - m) + p != 7:
            continue
        if any(_connected(a, b) for ia, a in enumerate(floats) for b in floats[ia + 1:]):
            continue
        for name, sig in ATOMS.items():
            if (m, t, p, f) == sig:
                out |= ATOM_BIT[name]
    return out


def is_complete(counts14):
    """Four groups and a pair (counts already at most four per kind)."""
    return structural_value(counts14, 0) == 9


def structural_tenpai(counts13):
    return structural_value(counts13, 1) == 8


def winning_tiles(counts13):
    """Kinds that complete a structurally tenpai 13-tile hand and have a copy outside the hand."""
    work = list(counts13)
    out = []
    for kind in range(34):
        if work[kind] <= 3:
            work[kind] += 1
            if is_complete(work):
                out.append(kind)
            work[kind] -= 1
    return out


def effective_draws(counts, live=False, via_discards=False):
    """{kind: copies not in the player's hand} of the draws that make a 13-tile hand tenpai in the
    regular form.

    A draw is effective when the 14-tile hand has structural value 8; this equals the existence of
    a discard that leaves a structurally tenpai hand (``via_discards=True`` tries every discard).
    With ``live=True`` that tenpai hand must also have a winning tile of which a copy is not in the
    hand (a wait that is not entirely held); this always tries the discards.
    """
    out = {}
    work = list(counts)
    for kind in range(34):
        if work[kind] >= 4:
            continue
        work[kind] += 1
        if not (live or via_discards):
            ok = structural_value(work, 2) == 8
        else:
            ok = False
            for discard in range(34):
                if work[discard]:
                    work[discard] -= 1
                    ok = structural_tenpai(work) and (not live or bool(winning_tiles(work)))
                    work[discard] += 1
                    if ok:
                        break
        work[kind] -= 1
        if ok:
            out[kind] = 4 - counts[kind]
    return out


def ukeire(counts, live=False):
    """(effective kinds, effective copies) of a concealed 13-tile hand, regular form."""
    draws = effective_draws(counts, live)
    return len(draws), sum(draws.values())


def seven_pairs_shanten(counts):
    kinds = sum(1 for c in counts if c)
    pairs = sum(1 for c in counts if c >= 2)
    return 6 - pairs + max(0, 7 - kinds)


def thirteen_orphans_shanten(counts):
    kinds = sum(1 for k in ORPHAN_KINDS if counts[k])
    return 13 - kinds - (1 if any(counts[k] >= 2 for k in ORPHAN_KINDS) else 0)


# ---------------------------------------------------------------------------------------------
# Named classes, tables and the certificate
# ---------------------------------------------------------------------------------------------
# Class names.  A hand is *complete* when it has the (2, 2, 1, 1) decomposition, *surplus* when it has the (3, 1, 0, 2)
# decomposition and *taatsu-over* when it has the (3, 2, 0, 0) decomposition.  The (3, 0, 1, 2) decomposition (three
# groups, a head, two surplus tiles) is the special case of (3, 1, 0, 2) in which the incomplete
# group is a pair that can be taken as the head, so the surplus class has two branches: ``SH``
# (has the head decomposition) and ``SN`` (only the decomposition without a head).
CLASS_BITS = {"C": ATOM_BIT["C"], "S": ATOM_BIT["N"], "T": ATOM_BIT["T"], "SH": ATOM_BIT["H"]}
CLASS_NAMES = ("C", "S", "SH", "SN", "T")
CLASS_TEXT = {"C": "complete one-shanten", "S": "surplus", "SH": "surplus, with the head decomposition",
              "SN": "surplus, only the decomposition without a head", "T": "one incomplete group too many"}
PRIORITY = ("C", "T", "S")
PRIMARY_LABELS = ("plain", "chiitoi1")
ATOM_SET_NAMES = {bits: "+".join(n for n, b in ATOM_BIT.items() if bits & b) for bits in range(1, 16)}


def class_member(name, atoms, caliber):
    """Does a hand with this atom set belong to the class under the caliber?

    ``overlap``: it has a decomposition of the class's kind.  ``exclusive``: the first class of
    PRIORITY (complete, then taatsu-over, then surplus) that it has.  The surplus branches follow
    the same rules inside the surplus class: ``SH`` has the head decomposition, ``SN`` has the
    surplus decomposition but not the head one.
    """
    if caliber not in ("overlap", "exclusive"):
        raise ValueError(caliber)
    if name == "SN":
        member = bool(atoms & ATOM_BIT["N"]) and not atoms & ATOM_BIT["H"]
        surplus = True
    elif name == "SH":
        member = bool(atoms & ATOM_BIT["H"])
        surplus = True
    else:
        member = bool(atoms & CLASS_BITS[name])
        surplus = name == "S"
    if caliber == "overlap" or not member:
        return member
    for first in PRIORITY:
        if atoms & CLASS_BITS[first]:
            return (first == "S") if surplus else first == name
    return False


def summarise(cells, labels, name, caliber):
    """Hands, extreme kinds / copies and the distributions of a class in a set of labels."""
    hands = 0
    kinds, copies = Counter(), Counter()
    for (label, atoms, k, l), count in cells.items():
        if label in labels and class_member(name, atoms, caliber):
            hands += count
            kinds[k] += count
            copies[l] += count
    if not hands:
        return {"hands": 0}
    return {"hands": hands, "kinds": [min(kinds), max(kinds)], "copies": [min(copies), max(copies)],
            "kinds_distribution": {str(k): kinds[k] for k in sorted(kinds)},
            "copies_distribution": {str(l): copies[l] for l in sorted(copies)}}


def class_extreme(result, labels, name, caliber, tag):
    """(value, label, atom set) attaining kmin/kmax/lmin/lmax of a class over the labels."""
    best = None
    for (label, atoms, t), (value, _) in result["extremes"].items():
        if t == tag and label in labels and class_member(name, atoms, caliber):
            if best is None or value < best[0]:
                best = (value, label, atoms)
    return best


def class_witness(result, labels, name, caliber, tag):
    """A concrete hand attaining the extreme, as notation, with its (kinds, copies)."""
    found = class_extreme(result, labels, name, caliber, tag)
    if found is None:
        return None
    _, label, atoms = found
    counts, k, l = witness_hand(result, label, atoms, tag)
    return {"hand": format_hand(counts), "kinds": k, "copies": l}


def check_witness(text, name, caliber, labels, kinds, copies, max_copies=4):
    """Check a census claim about one hand against the per-hand reference functions."""
    counts = parse_hand(text)
    chi = seven_pairs_shanten(counts)
    label = "chiitoi0" if chi <= 0 else "chiitoi1" if chi == 1 else "plain"
    return (sum(counts) == 13 and max(counts) <= max_copies and label in labels
            and structural_value(counts) == 7 and ukeire(counts) == (kinds, copies)
            and class_member(name, hand_atoms(counts), caliber))


def tables_of(result, with_witness=True):
    """The tables of one census run (one value of ``max_copies``)."""
    cells = result["cells"]
    out = {"hands": {}, "atom_sets": {}, "populations": {}}
    for (label, atoms, k, l), count in cells.items():
        out["hands"][label] = out["hands"].get(label, 0) + count
        key = f"{label}:{ATOM_SET_NAMES[atoms]}"
        out["atom_sets"][key] = out["atom_sets"].get(key, 0) + count
    populations = {"primary": PRIMARY_LABELS, "plain": ("plain",), "chiitoi0": ("chiitoi0",)}
    for pop, labels in populations.items():
        out["populations"][pop] = {}
        for caliber in ("overlap", "exclusive"):
            table = {}
            for name in CLASS_NAMES:
                entry = summarise(cells, labels, name, caliber)
                if with_witness and entry["hands"]:
                    entry["witness"] = {tag: class_witness(result, labels, name, caliber, tag)
                                        for tag in ("lmin", "lmax", "kmin", "kmax")}
                table[name] = entry
            out["populations"][pop][caliber] = table
    out["atom_sets"] = dict(sorted(out["atom_sets"].items()))
    rows = {}
    for (label, atoms, k, l), count in cells.items():
        if label in PRIMARY_LABELS:
            row = rows.setdefault(ATOM_SET_NAMES[atoms], {"hands": 0, "kinds": [k, k], "copies": [l, l]})
            row["hands"] += count
            row["kinds"] = [min(row["kinds"][0], k), max(row["kinds"][1], k)]
            row["copies"] = [min(row["copies"][0], l), max(row["copies"][1], l)]
    out["atom_set_rows"] = dict(sorted(rows.items()))
    combos = Counter()
    for (label, atoms, k, l), count in cells.items():
        if label in PRIMARY_LABELS:
            combos["+".join(n for n in ("C", "S", "T") if atoms & CLASS_BITS[n])] += count
    out["class_combinations"] = dict(sorted(combos.items()))
    return out


def build_certificate(copies_limits=(4, 3, 2)):
    """All the tables of the census as plain JSON data (deterministic)."""
    cert = {
        "version": 1,
        "conventions": {
            "hand": "concealed 13 tiles, 34 kinds, at most four copies of a kind, red fives folded",
            "shanten": "structural regular form: 8 - max over decompositions of 2m + min(t, 4 - m) + p",
            "effective_draw": "a kind held at most three times whose draw leaves 14 tiles at structural value 8; "
                              "kinds counts such kinds, copies counts 4 minus the copies in hand",
            "atoms": "saturated decompositions (m, t, p, f) at value 7; C, H, N, T",
            "classes": "C complete (C); S surplus (N, with branch SH = H and SN = N without H); T taatsu-over (T)",
            "calibers": "overlap: has a decomposition of the kind; exclusive: first of C, T, S",
            "labels": "plain: seven-pairs shanten >= 2; chiitoi1: = 1; chiitoi0: = 0 (not a one-shanten hand overall)",
            "primary": "labels plain and chiitoi1",
            "by_max_copies": "hands in which no kind is held more often than the key",
        },
        "atoms": {n: list(s) for n, s in ATOMS.items()}, "class_bits": CLASS_BITS, "priority": list(PRIORITY),
        "by_max_copies": {}
    }
    for limit in copies_limits:
        result = census(max_copies=limit)
        entry = tables_of(result)
        entry["class_tuples"] = result["tuples"]
        if limit == 4:
            cert["cells"] = sorted([label, atoms, k, l, count]
                                   for (label, atoms, k, l), count in result["cells"].items())
        cert["by_max_copies"][str(limit)] = entry
    return cert
