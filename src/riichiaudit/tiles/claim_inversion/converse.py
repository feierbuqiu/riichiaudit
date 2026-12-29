"""Independent support calculation in both directions, including seven pairs before the first claim.
Use suits and seven separate honors as ten independent components. No probability weights.
"""
from __future__ import annotations
from functools import lru_cache
from collections import Counter
import argparse, json
from pathlib import Path
from riichiaudit.tiles.claim_inversion import rule
from riichiaudit.tiles.claim_inversion.finite import complete, remove


def component(t):
    return t//9 if t < 27 else t-24


def localrank(t):
    return t%9 if t < 27 else 0


def part(t):
    return tuple(sorted(t))


def request(a, b, c, d, x):
    units = []
    for i, start in enumerate((0, 9, 18, 27, 28, 29, 30, 31, 32, 33)):
        ids = tuple(localrank(t) if component(t) == i else -1 for t in (a, b, c, d, x))
        units.append(((i >= 3,)+ids, start))
    return tuple(sorted(units, key=lambda q: (all(i < 0 for i in q[0][1:]), q[0])))


@lru_cache(None)
def pieces(honor):
    forsize = {}
    for j in range(4):
        for p in (0, 1):
            for g in sorted(complete(j, p)):
                if not honor or not g or g[-1] == 0:
                    forsize[g] = (j, p)
    return forsize


@lru_cache(None)
def local_wait(hon, h):
    """-1 for impossible, 0 for only melds, 1 for melds and a pair."""
    if len(h)%3 == 0:
        return -1
    val = 2-len(h)%3
    # len%3==1 requires one pair, len%3==2 requires zero.
    k = (len(h)+1)//3
    good = complete(k, val)
    for x in range(1 if hon else 9):
        if h.count(x) < 4 and part(h+(x,)) in good:
            return val
    return -1


@lru_cache(None)
def ready_part(hon, h):
    v = len(h)%3
    if v == 1 or h not in complete(len(h)//3, v//2):
        return -1
    return v//2


@lru_cache(None)
def seven(h):
    singular = 0
    for v in set(h):
        if h.count(v) > 2:
            return 2
        singular += h.count(v) == 1
    return min(2, singular)


@lru_cache(None)
def component_options(signature):
    hon, a, b, c, d, x = signature
    A = part(v for v in (a, b, d) if v >= 0)
    fixed = A+((c,) if c >= 0 else ())
    dpart = (d,) if d >= 0 else ()
    xpart = (x,) if x >= 0 else ()
    checks = [(t, 4-fixed.count(t)) for t in set(fixed)]
    result = {}
    for g, (j, p) in pieces(hon).items():
        if x >= 0 and x not in g:
            continue
        if any(g.count(t) > m for t, m in checks):
            continue
        h = remove(g, x) if x >= 0 else g
        pre = part(h+A)
        # On a preceding ordinary win, x is actually available to the observer.
        post_d = ready_part(hon, part(h+dpart))
        A0 = ready_part(hon, pre)
        A1 = local_wait(hon, pre)
        Ax = ready_part(hon, part(pre+xpart))
        nc = seven(pre)
        nx = seven(part(pre+xpart))
        key = j, p, post_d, A0, A1, Ax, nc, nx
        result.setdefault(key, h)
    return tuple(result.items())


def plus(a, b):
    return a+b if a >= 0 and b >= 0 and a+b <= 1 else -1


START = (0, 0, 0, 0, -1, 0, 0, 0)


@lru_cache(140000)
def join(a, b):
    if a[0]+b[0] > 3 or a[1]+b[1] > 1:
        return None
    w1 = plus(a[4], b[3])
    w2 = plus(a[3], b[4])
    # Once one tile is added the component total fixes the pair count modulo three.
    if w1 >= 0 and w2 >= 0:
        assert w1 == w2
    return (a[0]+b[0], a[1]+b[1], plus(a[2], b[2]), plus(a[3], b[3]), max(w1, w2),
            plus(a[5], b[5]), min(2, a[6]+b[6]), min(2, a[7]+b[7]))


@lru_cache(40000)
def solve(signatures):
    # Retain a local witness for every possible combination of the sufficient flags.
    dp = {START: ()}
    for sig in signatures:
        current = {}
        choices = component_options(sig)
        for state, partial in dp.items():
            for item, h in choices:
                key = join(state, item)
                if key is not None and key not in current:
                    current[key] = partial+(h,)
        dp = current
        if not dp:
            break
    out = {}
    for (j, p, d, _, ok, old_x, c7, x7), h in dp.items():
        if p != 1 or d == 1:
            continue
        # Earlier concealed hand length 3j+4. Only the first claim can leave
        # seven pairs as a pre-claim possibility. Thirteen orphans cannot
        # have three standard melds left after removal of 3 and addition of 1.
        was_ready = (ok == 1 or (j == 3 and c7 == 1))
        on_x = (old_x == 1 or (j == 3 and x7 == 0))
        assert not on_x or was_ready
        out.setdefault((4-j, was_ready, on_x, ok == 1), h)
    return out


def examples(number, a, b, c, d, x):
    req = request(a, b, c, d, x)
    local = solve(tuple(k for k, _ in req))
    return {(was, on, normal): part(t+start for (_, start), g in zip(req, h) for t in g)
            for (n, was, on, normal), h in local.items() if n == number}


def all_cases():
    from riichiaudit.tiles.claim_inversion.verify import waits
    by_n = {i+1: Counter() for i in range(4)}
    examples_by_kind = {}
    structural = Counter()
    only = Counter()
    other = set()
    checks = set()
    for a, b, c, d in rule.calls():
        for x in rule.T:
            if x == d:
                continue
            req = request(a, b, c, d, x)
            key = tuple(k for k, _ in req)
            result = solve(key)
            cross = len({component(a), component(d), component(x)}) == 3
            for n in range(1, 5):
                ans = rule.classify(n, a, b, c, d, x)
                flags = [(u, v, w) for (i, u, v, w) in result if i == n]
                old = any(u for u, v, w in flags)
                new = any(not u for u, v, w in flags)
                assert (new, old) != (False, False) or ans.status == 'excluded'
                assert ans.status == (
                    'first' if new else 'prior' if old else 'excluded'
                ), (n, rule.show((a, b, c, d, x)), ans, flags)
                kind = 'both' if old and new else 'only_old' if old else 'only_new' if new else 'neither'
                by_n[n][kind] += 1
                if old and not any(w for u, v, w in flags):
                    by_n[n]['old_only_via_seven_pairs'] += 1
                if kind == 'only_new':
                    m_d_x = (component(a) == component(d), component(a) == component(x), component(d) == component(x))
                    only[(n, 'chi' if a != b else 'pon', m_d_x, d >= 27, x >= 27)] += 1
                    if n <= 2 and not cross:
                        other.add((n, tuple(s for s, _ in req if any(t >= 0 for t in s[1:]))))
                if cross:
                    structural[
                        (
                            n, 'chi' if a != b else 'pon', x >= 27, kind, any(u and not v for u, v, w in flags),
                            any(w for u, v, w in flags)
                        )
                    ] += 1
            if key in checks:
                continue
            checks.add(key)
            for (n, u, v, w), shape in result.items():
                h = part(t+start for (_, start), g in zip(req, shape) for t in g)
                after = waits(h)
                before = waits(part(h+(a, b, d)))
                assert x in after and d not in after and len(h) == 13-3*n
                assert max(Counter(h+(a, b, c, d, x)).values()) <= 4
                assert bool(before) == u and (x in before) == v, (rule.show(h), n, u, v, w, rule.show(before))
                k = (n, 'chi' if a != b else 'pon', cross, x >= 27, u, v, w)
                examples_by_kind.setdefault(k, [rule.show((a, b, c, d, x)), rule.show(h)])
    assert len(other) == 50
    assert all(v['only_old'] == j for v, j in zip(by_n.values(), (282, 282, 354, 6525)))
    assert all(v['only_new'] == j for v, j in zip(by_n.values(), (10584, 16884, 45798, 96798)))
    assert by_n[1]['old_only_via_seven_pairs'] == 5880
    for (n, kind, honor, which, can_change, normal), count in structural.items():
        if kind == 'chi':
            assert not can_change
            assert which == ('only_new' if honor or n >= 3 else 'both')
    print('Extra non-cross patterns for claims one and two', len(other))
    return dict(total={str(k): dict(v) for k, v in by_n.items()}, distinct_signatures=len(checks),
            only_new={str(k): v for k, v in sorted(only.items())},
            additional_patterns=[str(k) for k in sorted(other)],
            cross={str(k): v for k, v in sorted(structural.items())},
            examples={str(k): v for k, v in sorted(examples_by_kind.items())})


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run with assertions')
    p = argparse.ArgumentParser()
    p.add_argument('--write', action='store_true')
    opt = p.parse_args()
    answer = all_cases()
    print(answer['total'], answer['distinct_signatures'])
    for k, v in answer['cross'].items():
        print(k, v)
    f = Path(__file__).with_name('classification.json')
    extra = {key: answer.pop(key) for key in ('only_new', 'additional_patterns')}
    old = f.with_name('converse.json')
    if not old.exists() and opt.write:
        with old.open('x', encoding='utf8', newline='\n')as h:
            json.dump(answer, h, sort_keys=True, indent=2)
            h.write('\n')
    assert answer == json.loads(old.read_bytes())
    answer = extra
    if opt.write:
        with f.open('x', encoding='utf8', newline='\n')as h:
            json.dump(answer, h, sort_keys=True, indent=2)
            h.write('\n')
    else:
        assert answer == json.loads(f.read_bytes())
        print('All converse counts and witnesses reproduced.')
