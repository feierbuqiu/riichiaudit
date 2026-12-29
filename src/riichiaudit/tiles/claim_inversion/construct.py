"""Explicit counterexamples to a supposed prior wait. No policy likelihoods are used."""
from functools import lru_cache
from collections import Counter
from riichiaudit.tiles.claim_inversion.rule import T, MELDS, show, sorted_tuple, classify

HONORS = (31, 32, 33, 27, 28, 29, 30)  # East round, South claims. First five are value honors.


@lru_cache(90000)
def local(values):
    if len(values)%3 == 1:
        return False
    if not values:
        return True
    if len(values)%3 == 2:
        return any(values[i] == values[i+1] and local(values[:i]+values[i+2:])
                   for i in range(len(values)-1))
    if values[0] == values[2] and local(values[3:]):
        return True
    if values[0] >= 27:
        return False
    left = list(values[1:])
    for a in (values[0]+1, values[0]+2):
        if a not in left:
            return False
        left.remove(a)
    return local(tuple(left))


def wins(h):
    # h may be a reduced hand. For the previous 13-tile concealed case,
    # seven pairs and thirteen orphans are additional completions.
    if len(h) == 14:
        c = Counter(h)
        if len(c) == 7 and all(n == 2 for n in c.values()):
            return True
        if set(c) == {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}:
            return True
    suits = [[], [], [], []]
    for a in h:
        suits[a//9].append(a)
    return sum(len(v)%3 == 2 for v in suits) == 1 and all(local(sorted_tuple(v)) for v in suits)


@lru_cache(85000)
def waits(h):
    return tuple(t for t in T if h.count(t) < 4 and wins(h+(t,)))


def cores(k, a, b, c, d, x):
    # One singleton, or a meld missing x plus an unrelated honor pair.
    yield (x,)
    if not k:
        return
    p = next(t for t in reversed(HONORS) if t not in (a, b, c, d, x))
    for m in MELDS:
        if x in m:
            tail = list(m)
            tail.remove(x)
            yield sorted_tuple(tuple(tail)+(p, p))
    if a != b and d in (a, b) and x in (a, b) and x != d:
        step = 1 if x > d else -1
        room = 8-x%9 if step == 1 else x%9
        if abs(x-d) == 2 and room >= 2:
            yield sorted_tuple((d, d, x+step, x+2*step))
        if k >= 2 and room >= 3-abs(x-d):
            yield sorted_tuple((d, d, d+step*(3-abs(x-d)))+(d+3*step,)*4)


def labels(h, a, b, c, d, x):
    before = sorted_tuple(h+(a, b, d))
    return waits(before), waits(h)


def allowed(h, a, b, c, d, x):
    all_tiles = h+(a, b, c, d, x)
    return (all(all_tiles.count(v) <= 4 for v in set(all_tiles))
            and wins(h+(x,)) and not wins(h+(d,)))


def make(number, a, b, c, d, x):
    r = classify(number, a, b, c, d, x)
    if r.status == 'excluded':
        raise ValueError('No local ron witness')
    k = 4-number
    for core in cores(k, a, b, c, d, x):
        if not allowed(core, a, b, c, d, x):
            continue
        pre = waits(sorted_tuple(core+(a, b, d)))
        if bool(pre) != (r.status == 'prior') or (c in pre) != r.called_win:
            continue
        padding = [v for v in HONORS if v not in (*core, a, b, c, d, x)]
        prior = tuple(padding[:number-1])
        groups = k-(len(core)-1)//3
        added = tuple(padding[number-1:number-1+groups])
        assert len(prior) == number-1 and len(added) == groups
        assert set(prior+added)&set(HONORS[:5])
        h = sorted_tuple(core+added*3)
        return h, prior
    raise AssertionError((number, show((a, b, c, d, x)), r))


def prefix(number, a, b, c, d, x, h, prior):
    """Construct the relevant physical slots of an actual first-tenpai ron.
    All unused slots can be filled arbitrarily from the inventory.
    """
    before = sorted_tuple(h+(a, b, d))
    stock = [4-(before+(c, x)+prior*3).count(v) for v in T]
    assert min(stock) >= 0
    b0 = number-1
    fillers = []
    intervening = []
    if b0:
        # One isolated interior tile is the last filler discarded by South.
        # Until then South cannot complete a hand, even on an offered honor.
        support = set((*before, c, x))
        r = next(v for v in (1, 7, 10, 16, 19, 25) if not any(
            t//9 == v//9 and abs(t-v) <= 2 for t in support))
        def far(t):
            return t//9 != r//9 or abs(t-r) > 2
        available = [v for v in T if far(v) for _ in range(stock[v])]
        safe = [v for v in set(available) if not wins(h+(v,)) and v not in prior]
        fillers = sorted(safe)[:b0-1]+[r]
        assert len(fillers) == b0 and not set(fillers).intersection(prior)
        for v in fillers[:-1]:
            available.remove(v)
        intervening = available[:2*b0]
    south = before+prior*2+tuple(fillers)
    assert len(south) == 13
    wall = []
    for j, w in enumerate(prior):
        wall.extend([w, *intervening[2*j:2*j+2]])
    wall.extend([c, x])
    assert max(Counter(south+tuple(wall)).values()) <= 4
    return south, tuple(wall), tuple(fillers)


def describe(number, a, b, c, d, x):
    h, prior = make(number, a, b, c, d, x)
    pre, post = labels(h, a, b, c, d, x)
    result = dict(previous_pons=show(prior), before=show(sorted_tuple(h+(a, b, d))),
                previous_wait=show(pre), after=show(h), current_wait=show(post))
    if not pre:
        s, w, f = prefix(number, a, b, c, d, x, h, prior)
        result.update(initial_south=show(s), draws_from_east=show(w), south_earlier_discards=show(f))
    return result
