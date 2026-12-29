"""Independent recount of the *complete one-shanten* row, straight from its definition.

Generates every decomposition "two groups, a head, two ryanmen incomplete groups and one more tile of the kind of one of
their four tiles", builds the hands, drops hands with more than four copies and duplicates, keeps those at shanten one
(with the shanten code of ``independent_bounds``), and tries all 34 draws for each.  Hands that also split into three
groups are counted separately.

    python -m riichiaudit.tiles.checks.recount_complete_rows
"""
import time

import numpy as np

from riichiaudit.tiles.checks import independent_bounds as base

U = np.uint64
T0 = time.time()


def log(*a):
    print(*a, "|", round(time.time() - T0, 1), "s", flush=True)


def pack(counts):
    """34 counts -> three integers (man, pin, sou and honors), four bits per kind."""
    a = b = c = 0
    for k, v in enumerate(counts):
        if not v:
            continue
        if k < 9:
            a += v << (4 * k)
        elif k < 18:
            b += v << (4 * (k - 9))
        else:
            c += v << (4 * (k - 18))
    return a, b, c


def vec(tiles):
    counts = [0] * 34
    for t in tiles:
        counts[t] += 1
    return counts


def components():
    mentsu = []
    for s in range(3):
        for x in range(7):
            mentsu.append(vec([s * 9 + x, s * 9 + x + 1, s * 9 + x + 2]))
    for k in range(34):
        mentsu.append(vec([k, k, k]))
    pairs = []
    for i in range(len(mentsu)):
        for j in range(i, len(mentsu)):
            pairs.append([x + y for x, y in zip(mentsu[i], mentsu[j])])
    heads = [vec([k, k]) for k in range(34)]
    # ryanmen: two adjacent tiles of one suit, both ranks between 2 and 8 (indices 1 to 7)
    ryanmen = [(s * 9 + x, s * 9 + x + 1) for s in range(3) for x in range(1, 7)]
    blocks = set()
    for i in range(len(ryanmen)):
        for j in range(i, len(ryanmen)):
            four = list(ryanmen[i]) + list(ryanmen[j])
            for extra in set(four):
                blocks.add(tuple(vec(four + [extra])))
    return pairs, heads, [list(b) for b in blocks]


def to_array(vectors):
    return np.array([pack(v) for v in vectors], dtype=U)


def valid(x):
    """No four-bit count exceeds 4."""
    return ((x + U(0x3333333333333333)) & U(0x8888888888888888)) == U(0)


def unique_rows(a):
    order = np.lexsort((a[:, 2], a[:, 1], a[:, 0]))
    a = a[order]
    keep = np.ones(len(a), dtype=bool)
    keep[1:] = np.any(a[1:] != a[:-1], axis=1)
    return a[keep]


def generate():
    pairs, heads, blocks = components()
    log("group pairs", len(pairs), "heads", len(heads), "ryanmen blocks", len(blocks))
    P, H, B = to_array(pairs), to_array(heads), to_array(blocks)
    hb = (H[:, None, :] + B[None, :, :]).reshape(-1, 3)
    out = []
    pending = []
    for start in range(0, len(P), 40):
        chunk = (P[start:start + 40, None, :] + hb[None, :, :]).reshape(-1, 3)
        ok = valid(chunk[:, 0]) & valid(chunk[:, 1]) & valid(chunk[:, 2])
        pending.append(unique_rows(chunk[ok]))
        if len(pending) == 8:
            out.append(unique_rows(np.concatenate(pending)))
            pending = []
    if pending:
        out.append(unique_rows(np.concatenate(pending)))
    hands = unique_rows(np.concatenate(out))
    log("distinct hands with such a decomposition", len(hands))
    return hands


class Profiles:
    """For each part, (groups, head) -> most incomplete groups, and how parts combine."""

    def __init__(self):
        self.ids = {}
        self.items = []

    def get(self, p):
        i = self.ids.get(p)
        if i is None:
            i = len(self.items)
            self.ids[p] = i
            self.items.append(p)
        return i

    def combine(self, a, b):
        """Combine two arrays of ids element by element and return the new ids."""
        code = a.astype(np.int64) * 1000003 + b.astype(np.int64)
        uniq, inv = np.unique(code, return_inverse=True)
        table = np.empty(len(uniq), dtype=np.int32)
        for n, c in enumerate(uniq):
            x, y = divmod(int(c), 1000003)
            table[n] = self.get(base.combine(self.items[x], self.items[y]))
        return table[inv]

    def value(self, ids):
        vals = np.array([base.value(p) for p in self.items], dtype=np.int8)
        return vals[ids]


def part_table(kinds, opt_fn, reg):
    keys, pid = [], []
    for v in base.vectors(kinds, 14):
        key = 0
        for k, n in enumerate(v):
            key += n << (4 * k)
        keys.append(key)
        pid.append(reg.get(base.profile(opt_fn(v))))
    keys = np.array(keys, dtype=U)
    pid = np.array(pid, dtype=np.int32)
    order = np.argsort(keys)
    return keys[order], pid[order]


def lookup(table, key):
    keys, pid = table
    pos = np.searchsorted(keys, key)
    assert np.all(keys[pos] == key)
    return pid[pos]


def main():
    hands = generate()
    reg = Profiles()
    suit = part_table(9, base.suit_options, reg)
    honor = part_table(7, lambda v: base.honor_options(list(v)), reg)
    log("part tables built: suit", len(suit[0]), "honors", len(honor[0]))

    mask36 = U((1 << 36) - 1)
    key = [hands[:, 0], hands[:, 1], hands[:, 2] & mask36, hands[:, 2] >> U(36)]
    tables = [suit, suit, suit, honor]
    pid = [lookup(tables[i], key[i]) for i in range(4)]
    allpid = reg.combine(reg.combine(pid[0], pid[1]), reg.combine(pid[2], pid[3]))
    allv = reg.value(allpid)
    shanten = 8 - allv.astype(np.int16)
    # still one-shanten as three groups: three groups and at least one incomplete group, or three groups and a head
    three_tab = np.array([p[3] >= 1 or p[8] >= 0 for p in reg.items], dtype=bool)
    three = three_tab[allpid]
    log("shanten distribution", {int(s): int((shanten == s).sum()) for s in np.unique(shanten)})

    keep = shanten == 1
    three = three[keep]
    key = [k[keep] for k in key]
    pid = [p[keep] for p in pid]
    n = int(keep.sum())

    # hands already tenpai for seven pairs (six pairs and one tile) are counted separately
    pairs = np.zeros(n, dtype=np.int8)
    kinds_held = np.zeros(n, dtype=np.int8)
    for part in range(4):
        for pos in range(9 if part < 3 else 7):
            c = ((key[part] >> U(4 * pos)) & U(15)).astype(np.int8)
            pairs += c >= 2
            kinds_held += c >= 1
    chiitoi0 = (pairs == 6) & (kinds_held >= 7)
    log("hands at shanten one", n, "of which tenpai for seven pairs", int(chiitoi0.sum()))

    copies = np.zeros(n, dtype=np.int16)
    kinds = np.zeros(n, dtype=np.int16)
    for part in range(4):
        others = [i for i in range(4) if i != part]
        rest = reg.combine(reg.combine(pid[others[0]], pid[others[1]]), pid[others[2]])
        for pos in range(9 if part < 3 else 7):
            held = ((key[part] >> U(4 * pos)) & U(15)).astype(np.int16)
            can = held < 4
            newpid = lookup(tables[part], key[part][can] + (U(1) << U(4 * pos)))
            val = reg.value(reg.combine(rest[can], newpid))
            good = val >= 8
            idx = np.nonzero(can)[0][good]
            copies[idx] += 4 - held[idx]
            kinds[idx] += 1
        log("draws tried for part", part + 1)

    def summary(sel, name):
        c = np.sort(copies[sel])
        k = np.sort(kinds[sel])
        m = len(c)
        mid = (m + 1) // 2 - 1
        print(name, "hands", m, "copies", int(c[0]), "to", int(c[-1]), "median", int(c[mid]),
              "kinds", int(k[0]), "to", int(k[-1]), "median", int(k[mid]), flush=True)
        vals, cnt = np.unique(copies[sel], return_counts=True)
        top = vals[np.argmax(cnt)]
        print("  most common number of copies", int(top), "with", int(cnt.max()), "hands", flush=True)

    summary(~chiitoi0, "complete one-shanten (excluding seven-pairs tenpai)")
    held4 = np.zeros(n, dtype=bool)
    for part in range(4):
        for pos in range(9 if part < 3 else 7):
            held4 |= ((key[part] >> U(4 * pos)) & U(15)) == U(4)
    summary(~chiitoi0 & ~held4, "without four copies of one kind")
    summary(~chiitoi0 & ~three, "not splittable into three groups")
    summary(~chiitoi0 & three, "also splittable into three groups")
    sel = ~chiitoi0 & ~three
    vals, cnt = np.unique(copies[sel], return_counts=True)
    print("  not splittable into three groups, hands per copies", {int(v): int(c) for v, c in zip(vals, cnt)},
          flush=True)
    vals, cnt = np.unique(kinds[sel], return_counts=True)
    print("  not splittable into three groups, hands per kinds", {int(v): int(c) for v, c in zip(vals, cnt)},
          flush=True)


if __name__ == "__main__":
    main()
