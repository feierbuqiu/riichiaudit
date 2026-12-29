"""Proof by local reduction. No logs, AI, trained weights or external packages.
Check all local decompositions by addition, then separately by smallest-tile recursion.
"""
from itertools import combinations_with_replacement, product
from collections import Counter
from functools import lru_cache
from riichiaudit.tiles.claim_inversion.rule import calls, classify, show

# Generate all standard hand parts from lists of melds plus an optional pair.
RUNS = tuple((i, i+1, i+2) for i in range(7))
TRIPS = tuple((i,)*3 for i in range(9))


@lru_cache(None)
def complete(j, p):
    result = set()
    for melds in combinations_with_replacement(TRIPS+RUNS, j):
        tiles = sum(melds, ())
        for pair in ([(i, i) for i in range(9)] if p else [()]):
            t = tuple(sorted(tiles+pair))
            if all(t.count(x) <= 4 for x in set(t)):
                result.add(t)
    return result


def remove(t, x):
    p = t.index(x)
    return t[:p]+t[p+1:]


@lru_cache(None)
def by_smallest(t, p):
    if len(t)%3 != 2*p:
        return False
    if not t:
        return not p
    if p and len(t) >= 2 and t[0] == t[1] and by_smallest(t[2:], 0):
        return True
    if len(t) >= 3 and t[0] == t[2] and by_smallest(t[3:], p):
        return True
    return (t[0]+1 in t and t[0]+2 in t and
            by_smallest(remove(remove(t[1:], t[0]+1), t[0]+2), p))


@lru_cache(None)
def local_add(t, p):
    # Return every admissible local one-tile completion. A fifth copy never qualifies.
    j = (len(t)+1-2*p)//3
    answers = []
    for a in range(9):
        u = tuple(sorted(t+(a,)))
        if t.count(a) >= 4:
            continue
        ok = u in complete(j, p)
        assert ok == by_smallest(u, p)
        if ok:
            answers.append(a)
    return tuple(answers)


def counts(n=9, total=11, prefix=()):
    if not n:
        yield prefix
        return
    for i in range(min(4, total)+1):
        yield from counts(n-1, total-i, prefix+(9-n,)*i)


def check_generator():
    # Unlike complete(), this loop does not start with any candidate decomposition.
    seen = Counter()
    for h in counts():
        p = len(h)%3
        if p == 1:
            continue
        j = len(h)//3
        p = int(p == 2)
        assert (h in complete(j, p)) == by_smallest(h, p)
        if h in complete(j, p):
            seen[j, p] += 1
    assert [seen[j, p] for j in range(4) for p in (0, 1)] == [1, 9, 16, 135, 127, 996, 627, 4475]
    return sum(seen.values())


def prove_local():
    # A=used+discard. Only same-suit A,x can need a positive proof for claims 1..3.
    # Two remaining suits follow by relabeling. All other non-exclusions get direct witnesses.
    cases = []
    for a, b, c, d in calls():
        if max(a, b, c, d) >= 9:
            continue
        for x in range(9):
            if x == d:
                continue
            r = classify(1, a, b, c, d, x)
            if r.reason in ('terminal', 'exchange', 'four_copy_exception'):
                cases.append((a, b, c, d, x))
    assert len(cases) == 128
    counts = Counter()
    records = {}
    for a, b, c, d, x in cases:
        A = (a, b, d)
        r = classify(1, a, b, c, d, x)
        rec = Counter()
        counter = []
        for j, p in product(range(4), range(2)):
            for full in complete(j, p):
                if x not in full:
                    continue
                h = remove(full, x)
                # Includes the claimed tile, the discarded tile and an actual incoming copy of x.
                if any(full.count(t)+A.count(t)+int(c == t) > 4 for t in set(A+(c,))):
                    continue
                # A local completion on d would make the post-claim ron impossible by furiten.
                if d in local_add(h, p):
                    continue
                before = tuple(sorted(h+A))
                rec['local_inputs'] += 1
                y = local_add(before, p)
                expected = {z for z in r.nominal if before.count(z) < 4}
                assert expected.issubset(y)
                if r.called_win:
                    assert c in y
                if y:
                    rec['local_completion'] += 1
                    continue
                # When p=0 the old local part can supply the pair instead.
                # At least two local melds in the post-win hand leave at
                # most one outer meld next to the external pair, so adding
                # its third copy cannot require a fifth concealed tile.
                if not p and j >= 2 and before in complete(j, 1):
                    assert by_smallest(before, 1)
                    rec['external_completion'] += 1
                    continue
                counter.append((j, p, h))
                for k in range(max(j, 1), 4):
                    rule = classify(4-k, a, b, c, d, x)
                    assert rule.reason == 'four_copy_exception', (k, A, x, h, r)
                    assert all(before.count(t) == 4 for t in rule.saturated)
                rec['unresolved_by_positive_argument'] += 1
        assert rec['local_inputs'] and sum(rec.values()) == 2*rec['local_inputs']
        for number in (1, 2, 3):
            # Non-implications also have actual full counterexamples in verify.py.
            assert (any(j <= 4-number for j, p, h in counter) ==
                    (classify(number, a, b, c, d, x).reason == 'four_copy_exception'))
        counts.update(rec)
        records[show((a, b, c, d, x))] = dict(rec)
    return dict(generated=check_generator(), actions_with_candidate_in_one_suit=len(cases),
                partitions=dict(counts), per_case=records)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    out = prove_local()
    print({k: v for k, v in out.items() if k != 'per_case'})
