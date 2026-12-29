"""Independent recount of the one-shanten census; it shares no code with ``riichiaudit.tiles``.

1. Combines the suits class by class and recomputes the distribution of regular-form shanten of all 13-tile hands.
2. Recomputes, hand by hand, the effective kinds and copies of the hands reported as attaining the bounds.

    python -m riichiaudit.tiles.checks.independent_bounds [hist]
"""
import sys
import time
from functools import lru_cache
from collections import defaultdict

NEG = -1


@lru_cache(maxsize=None)
def suit_options(counts):
    """All reachable (groups, incomplete groups, heads) of one suit; counts of the nine ranks."""
    i = 0
    n = len(counts)
    while i < n and counts[i] == 0:
        i += 1
    if i == n:
        return frozenset({(0, 0, 0)})
    out = set()
    c = list(counts)

    def sub(delta):
        d = c[:]
        for k, v in delta:
            d[k] -= v
        return suit_options(tuple(d))

    # the lowest tile as a surplus tile
    out |= sub([(i, 1)])
    if c[i] >= 3:
        for m, t, h in sub([(i, 3)]):
            out.add((m + 1, t, h))
    if c[i] >= 2:
        for m, t, h in sub([(i, 2)]):
            out.add((m, t + 1, h))
            if h == 0:
                out.add((m, t, 1))
    if i + 2 < n and c[i + 1] and c[i + 2]:
        for m, t, h in sub([(i, 1), (i + 1, 1), (i + 2, 1)]):
            out.add((m + 1, t, h))
    if i + 1 < n and c[i + 1]:
        for m, t, h in sub([(i, 1), (i + 1, 1)]):
            out.add((m, t + 1, h))
    if i + 2 < n and c[i + 2]:
        for m, t, h in sub([(i, 1), (i + 2, 1)]):
            out.add((m, t + 1, h))
    return frozenset(out)


def honor_options(counts):
    opts = {(0, 0, 0)}
    for v in counts:
        new = set()
        for m, t, h in opts:
            new.add((m, t, h))
            if v >= 3:
                new.add((m + 1, t, h))
            if v >= 2:
                new.add((m, t + 1, h))
                if h == 0:
                    new.add((m, t, 1))
        opts = new
    return opts


def profile(opts):
    best = [NEG] * 10
    for m, t, h in opts:
        if m > 4:
            continue
        k = h * 5 + m
        t = min(t, 4)
        if t > best[k]:
            best[k] = t
    return tuple(best)


def combine(a, b):
    best = [NEG] * 10
    for ha in (0, 1):
        for ma in range(5):
            ta = a[ha * 5 + ma]
            if ta < 0:
                continue
            for hb in (0, 1):
                if ha + hb > 1:
                    continue
                for mb in range(5 - ma):
                    tb = b[hb * 5 + mb]
                    if tb < 0:
                        continue
                    k = (ha + hb) * 5 + ma + mb
                    t = min(ta + tb, 4)
                    if t > best[k]:
                        best[k] = t
    return tuple(best)


def value(p):
    v = 0
    for h in (0, 1):
        for m in range(5):
            t = p[h * 5 + m]
            if t < 0:
                continue
            v = max(v, 2 * m + min(t, 4 - m) + h)
    return v


def vectors(kinds, limit):
    def rec(i, left, cur):
        if i == kinds:
            yield tuple(cur)
            return
        for v in range(0, min(4, left) + 1):
            cur.append(v)
            yield from rec(i + 1, left - v, cur)
            cur.pop()
    yield from rec(0, limit, [])


def classes(kinds, opt_fn):
    table = defaultdict(int)  # (n, profile) -> number of hands
    for vec in vectors(kinds, 13):
        table[(sum(vec), profile(opt_fn(vec)))] += 1
    return table


def merge(x, y):
    out = defaultdict(int)
    for (na, pa), ca in x.items():
        for (nb, pb), cb in y.items():
            if na + nb > 13:
                continue
            out[(na + nb, combine(pa, pb))] += ca * cb
    return out


def histogram():
    t0 = time.time()
    suit = classes(9, suit_options)
    hon = classes(7, honor_options)
    print("suit classes", len(suit), "honor classes", len(hon), "seconds", round(time.time() - t0, 1), flush=True)
    two = merge(suit, suit)
    print("two suits", len(two), round(time.time() - t0, 1), flush=True)
    three = merge(two, suit)
    print("three suits", len(three), round(time.time() - t0, 1), flush=True)
    full = merge(three, hon)
    hist = defaultdict(int)
    total = 0
    for (n, p), c in full.items():
        if n != 13:
            continue
        hist[8 - value(p)] += c
        total += c
    print("total", total, round(time.time() - t0, 1))
    for k in sorted(hist):
        print(k, hist[k])
    return hist


# ---------- effective draws hand by hand ----------


def parse(text):
    counts = [0] * 34
    digits = []
    for ch in text:
        if ch.isdigit():
            digits.append(int(ch))
        else:
            base = {"m": 0, "p": 9, "s": 18, "z": 27}[ch]
            for d in digits:
                counts[base + d - 1] += 1
            digits = []
    return counts


def shanten(counts):
    opts = {(0, 0, 0)}
    parts = [suit_options(tuple(counts[0:9])), suit_options(tuple(counts[9:18])),
             suit_options(tuple(counts[18:27])), honor_options(counts[27:34])]
    p = profile(parts[0])
    for q in parts[1:]:
        p = combine(p, profile(q))
    return 8 - value(p)


def ukeire(counts):
    assert sum(counts) == 13
    base = shanten(counts)
    kinds = 0
    copies = 0
    for k in range(34):
        if counts[k] >= 4:
            continue
        counts[k] += 1
        s = shanten(counts)
        counts[k] -= 1
        if s < base:
            kinds += 1
            copies += 4 - counts[k]
    return base, kinds, copies


WITNESSES = [
    ("12223s11112222z", 1, 1),
    ("3456m3456p11123s", 18, 61),
    ("11222233s11123z", 2, 6),
    ("3m3p11222333456s", 13, 47),
    ("11222233344s12z", 3, 7),
    ("134567p1234567s", 9, 29),
    ("12p12445566678s", 6, 20),
    ("23456p12345678s", 16, 51),
    ("11223s11112222z", 1, 3),
    ("23456p23445678s", 16, 51),
    ("1111224444555s", 4, 11),
    ("1224s111222334z", None, 4),
    ("12223s11122234z", None, 7),
]


def witnesses():
    ok = True
    for text, kinds, copies in WITNESSES:
        s, k, c = ukeire(parse(text))
        good = s == 1 and c == copies and (kinds is None or k == kinds)
        ok &= good
        print(text, "shanten", s, "kinds", k, "copies", c, "matches" if good else "DIFFERS")
    print("all bound-attaining hands match" if ok else "some hands differ")


if __name__ == "__main__":
    witnesses()
    if len(sys.argv) > 1 and sys.argv[1] == "hist":
        histogram()
