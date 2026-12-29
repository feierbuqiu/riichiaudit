"""An independent full seven-tile enumeration for the second-chi result."""
from functools import lru_cache
from itertools import combinations_with_replacement, product
from collections import defaultdict, Counter
from riichiaudit.tiles.claim_inversion.rule import T, MELDS, calls, tile, show
from riichiaudit.tiles.claim_inversion.crossing import component, solve
from riichiaudit.tiles.claim_inversion import construct
from riichiaudit.tiles.claim_inversion import verify


def generate():
    rows = defaultdict(set)
    for m, n in combinations_with_replacement(MELDS, 2):
        for j in T:
            u = list(sorted(m+n+(j, j)))
            if max(Counter(u).values()) > 4:
                continue
            for x in set(u):
                h = u.copy()
                h.remove(x)
                rows[tuple(h)].add(x)
    assert len(rows) == 148809
    return rows


# Bitsets over the complete post-claim domain, including all honors as one part.
# A position either needs nothing, one tile, a pair, or a pair and one tile from this part.
@lru_cache(None)
def info(i, h, extra):
    hand = tuple(sorted(h+extra))
    if len(hand)%3 == 0:
        return 0 if construct.local(hand) else -1
    if len(hand)%3 == 2 and construct.local(hand):
        return 1
    return -1


@lru_cache(None)
def partflags(i, h, extra, held):
    full = h+extra
    if any(full.count(v)+held.count(v) > 4 for v in set(extra+held)):
        return ()
    out = []
    no = info(i, h, extra)
    if no >= 0:
        out.append(no)
    for v in range(9*i, min(9*(i+1), 34)):
        if full.count(v) >= 4:
            continue
        r = info(i, h, extra+(v,))
        if r >= 0:
            out.append(2+r)
            break
    return tuple(out)


def universal(rows):
    keys = list(rows)
    bypart = [defaultdict(list) for _ in range(4)]
    for j, h in enumerate(keys):
        for i in range(4):
            bypart[i][tuple(v for v in h if v//9 == i)].append(j)
    @lru_cache(None)
    def masks(i, extra, held):
        bits = [bytearray((len(keys)+7)//8) for _ in range(4)]
        for tiles, ix in bypart[i].items():
            for q in partflags(i, tiles, extra, held):
                for j in ix:
                    bits[q][j>>3] |= 1<<(j&7)
        return tuple(int.from_bytes(a, 'little') for a in bits)
    def bitset(condition):
        b = bytearray((len(keys)+7)//8)
        for j, h in enumerate(keys):
            if condition(rows[h]):
                b[j>>3] |= 1<<(j&7)
        return int.from_bytes(b, 'little')
    actions = 0
    nprior = 0
    for d in [*range(9, 18), 27]:
        # One representative of each possible third suit. Any other honor is covered.
        candidates = tuple(range(18, 27))+tuple(z for z in range(27, 34) if z != d)
        outside = set(candidates)
        eligible = bitset(lambda w: d not in w and not outside.isdisjoint(w))
        for a, b, c, _ in ((i, j, k, t) for i, j, k, t in calls() if i != j and k < 9 and t == d):
            actions += 1
            parts = [masks(i, tuple(v for v in (a, b, d) if v//9 == i), (c,) if i == 0 else ()) for i in range(4)]
            accepted = 0
            # Independently place the unique pair and the one incoming tile.
            for pair, win in product(range(4), repeat=2):
                ok = eligible
                for idx in range(4):
                    ok &= parts[idx][(pair == idx)+2*(win == idx)]
                accepted |= ok
            exact = set()
            while accepted:
                v = accepted&-accepted
                h = keys[v.bit_length()-1]
                pre = tuple(sorted(h+(a, b, d)))
                assert verify.waits(pre) == rows[h] and verify.waits(h) == rows[h]
                assert all(x//9 == 2 for x in rows[h])
                for x in rows[h]:
                    exact.add((x, show(h)))
                nprior += 1
                accepted ^= v
            pred = {(x, r['after']) for x in candidates for r in solve(a, b, c, d, x, (x,))}
            assert exact == pred, (show((a, b, c, d)), exact-pred, pred-exact)
    assert actions == 210
    return dict(representative_calls=actions, prior_post_pairs=nprior)


def run():
    rows = generate()
    report = universal(rows)
    physical = defaultdict(set)
    totals = Counter()
    for a, b, c, d in calls():
        if a == b or component(a) == component(d):
            continue
        for x in T:
            if component(x) in (component(a), component(d)):
                continue
            answers = solve(a, b, c, d, x, (x,))
            assert bool(answers) == (x < 27)
            totals['honor_questions' if x >= 27 else 'suited_questions'] += 1
            for h in answers:
                physical[a, b, c, d].add(h['after'])
                assert h['wait_before_and_after'] == show(
                    sorted(rows[tuple(tile(v) for v in h['after'].split())])
                )
    totals['actions'] = len(physical)
    totals['hand_action_pairs'] = sum(map(len, physical.values()))
    assert totals == dict(honor_questions=10584, suited_questions=18144, actions=1575, hand_action_pairs=47520)
    # Regression checks for the missing alternative triplet, fifth copies,
    # broken tenpai and a claimed tile with prior furiten.
    count = lambda a, b, c, d, x, seen = (), river = (): len(solve(a, b, c, d, x, seen+(x,), river))
    assert count(3, 5, 4, 16, 24) == 3
    assert count(3, 5, 4, 16, 24, (4,)) == 0
    assert count(3, 5, 4, 16, 24, (16, 16)) == 0
    assert count(3, 5, 4, 16, 24, (), (21,)) == 2
    assert count(1, 2, 0, 16, 24) == 6
    assert count(1, 2, 0, 16, 24, (0,)) == 3
    assert count(1, 2, 0, 16, 24, (0, 3, 3)) == 0
    assert count(3, 5, 4, 16, 27) == 0
    for trip, old in [(4, True), (0, False)]:
        h = (trip, trip, trip, 16, 16, 22, 23)
        assert verify.waits(h) == {21, 24}
        before = verify.waits(tuple(sorted(h+(3, 5, 16))))
        assert before == ({21, 24} if old else set())
    # Drop the non-furiten requirement and even an honor is possible.
    h = (0, 0, 0, 16, 16, 30, 30)
    assert verify.waits(h) == {16, 30}
    assert verify.waits(tuple(sorted(h+(3, 5, 16)))) == {4}
    # A first chi can keep a third-suit wait without hiding three copies of c.
    h = (3, 3, 4, 4, 5, 5, 16, 16, 22, 23)
    assert verify.waits(h) == verify.waits(tuple(sorted(h+(3, 5, 16)))) == {21, 24}
    # A third pon is different from a third chi.
    assert verify.waits((16, 16, 22, 23)) == verify.waits((4, 4, 16, 16, 16, 22, 23)) == {21, 24}
    # First pon can transform a concealed seven-pairs wait into an honor wait.
    h = tuple(sorted((30, 30, 10, 11, 12, 10, 11, 12, 27, 27)))
    assert verify.waits(h) == {27, 30}
    assert verify.waits(tuple(sorted(h+(31, 31, 1)))) == {1}
    return dict(seven_tile_remainders=len(rows), **report, **totals)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    result = run()
    print(result)
