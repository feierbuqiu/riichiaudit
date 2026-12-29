"""Audit the finite proof, full action counts, converse witnesses and actual game prefixes."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, hashlib, json
from riichiaudit.tiles.claim_inversion import construct
from riichiaudit.tiles.claim_inversion import finite
from riichiaudit.tiles.claim_inversion import rule


@lru_cache(120000)
def options(section, h):
    # Independent completion table via membership in sums of runs/triplets.
    def accepts(u):
        j, r = divmod(len(u), 3)
        if r == 1:
            return False
        if section == 3:
            return all(u.count(a) in (2, 3) for a in set(u)) and sum(u.count(a) == 2 for a in set(u)) <= 1
        return u in finite.complete(j, int(r == 2))
    return (accepts(h), tuple(i+section*9 for i in range(7 if section == 3 else 9)
                             if h.count(i) < 4 and accepts(tuple(sorted(h+(i,))))))


@lru_cache(130000)
def waits(h):
    suits = [[], [], [], []]
    for v in h:
        suits[v//9].append(v%9)
    res = set()
    possibilities = [options(i, tuple(s)) for i, s in enumerate(suits)]
    for i, (_, ans) in enumerate(possibilities):
        if ans and all(exists for j, (exists, _) in enumerate(possibilities) if i != j):
            pair_count = sum(len(s)%3 == 2 for j, s in enumerate(suits) if i != j)
            pair_count += int((len(suits[i])+1)%3 == 2)
            if pair_count == 1:
                res.update(ans)
    if len(h) == 13:
        keys = set(h)
        if len(keys) == 7 and sum(h.count(i) == 2 for i in keys) == 6:
            res.update(i for i in keys if h.count(i) == 1)
        terminals = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33}
        if keys <= terminals and len(keys) >= 12:
            res.update(terminals-keys if len(keys) == 12 else terminals)
    return frozenset(res)


def replay(number, a, b, c, d, x, h, prior):
    # Order: East draws/discards, South pons/discards, West and North
    # each draw/discard. End with the tested claim/off-discard and West's x.
    initial, draws, fills = construct.prefix(number, a, b, c, d, x, h, prior)
    free = [4-initial.count(t)-draws.count(t) for t in rule.T]
    assert min(free) >= 0 and sum(free) == 136-13-len(draws)
    # The unspecified 39 initial tiles, unused live slots and the dead wall
    # are unconstrained. No player except South has to act on a winning option.
    hand = list(initial)
    river = set()
    i = 0
    for honor, discard in zip(prior, fills, strict=True):
        assert draws[i] == honor and honor >= 27 and honor != discard
        assert honor not in waits(tuple(sorted(hand)))
        hand.remove(honor)
        hand.remove(honor)
        hand.remove(discard)
        river.add(discard)
        w = waits(tuple(sorted(hand)))
        assert w.isdisjoint(draws[i+1:i+3])
        i += 3
    assert not waits(tuple(sorted(hand)))
    assert draws[i:] == (c, x)
    assert (a, b, c) in ACTIONS and (a, b, d) not in ACTIONS
    hand.remove(a)
    hand.remove(b)
    hand.remove(d)
    assert tuple(sorted(hand)) == h
    river.add(d)
    w = waits(h)
    assert x in w and w.isdisjoint(river)
    # A value-honor triplet either was open already or is kept in h.
    assert any(t in prior or h.count(t) == 3 for t in (27, 28, 31, 32, 33))


def run(number):
    result = {}
    hasher = hashlib.sha256()
    seen = Counter()
    for a, b, c, d in sorted(CALLS):
        t = 'chi' if a != b else 'pon'
        row = result.setdefault(t, Counter())
        n = 0
        for x in rule.T:
            r = rule.classify(number, a, b, c, d, x)
            if d == x:
                assert r.status == 'excluded' and r.reason == 'discard_furiten'
                continue
            key = (number, a, b, c, d, x)
            hasher.update(bytes(key)+r.reason.encode())
            row['tested'] += 1
            row[r.status] += 1
            row['offered'] += int(r.called_win)
            if r.status == 'excluded':
                assert a == b == c == x
                assert number == 4 or x >= 27 or (x%9 == 0 and d == x+3) or (x%9 == 8 and d == x-3)
                continue
            if r.status == 'prior':
                n += 1
                if number != 4:
                    row[r.reason] += 1
                    assert (a//9 == b//9 == c//9 == d//9 == x//9 < 3)
                    assert r.reason in ('terminal', 'exchange')
                    if r.called_win:
                        assert a != b and x in (a, b) and abs(x-d) == 3
                        other = b if a == x else a
                        assert (min(c, other), max(c, other), d) in ACTIONS
            elif r.reason == 'four_copy_exception':
                row['exception'] += 1
            if number != 4:
                flip = (a != b and x in (a, b) and abs(x-d) == 3 and
                      (min(c, b if x == a else a), max(c, b if x == a else a), d) in ACTIONS)
                assert r.called_win == flip
            h, prior = construct.make(*key)
            before = tuple(sorted(h+(a, b, d)))
            assert len(h) == 3*(4-number)+1
            assert max(Counter(before+(c, x)+prior*3).values()) <= 4
            w = waits(before)
            v = waits(h)
            assert x in v and d not in v
            assert bool(w) == (r.status == 'prior'), (key, h, w, r)
            assert (c in w) == r.called_win, (key, h, w, r)
            assert set(r.saturated) <= {i for i in before if before.count(i) == 4}
            if number == 4:
                assert h == (x,)
            else:
                assert h.count(x)+int(x in prior)*3 <= 3
            if r.status == 'first':
                replay(*key, h, prior)
            hasher.update(bytes(h+prior))
        seen[t, n] += 1
    return {k: dict(v) for k, v in result.items()}, dict(
        sorted((f'{t}-{n}', v) for (t, n), v in seen.items())
    ), hasher.hexdigest()


def action_inputs():
    # Generate (two consumed tiles, supplied tile) without using rule.calls.
    return {(a, b, c) for a in rule.T for b in range(a, 34) for c in rule.T
        if a == b == c or (a//9 == b//9 == c//9 < 3 and len({a, b, c}) == 3 and max(a, b, c)-min(a, b, c) == 2)}


ACTIONS = action_inputs()
CALLS = {(a, b, c, d) for a, b, c in ACTIONS for d in rule.T if (a, b, d) not in ACTIONS}


def verify(jobs):
    assert len(ACTIONS) == 97 and len(CALLS) == 3165
    assert list(sorted(rule.calls())) == list(sorted(CALLS))
    assert all(rule.completions(a, b) == tuple(c for c in rule.T if (a, b, c) in ACTIONS)
               for a in rule.T for b in range(a, 34))
    local = finite.prove_local()
    print('Complete single-suit inputs', local['generated'], local['partitions'], flush=True)
    output = {'local': local, 'by_number': {}}
    if jobs > 1:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            answers = list(pool.map(run, (1, 2, 3, 4)))
    else:
        answers = [run(n) for n in (1, 2, 3, 4)]
    for n, (counts, actions, checksum) in enumerate(answers, 1):
        total = Counter(counts['chi'])+Counter(counts['pon'])
        assert total['tested'] == 104445
        assert total['first']+total['prior']+total['excluded'] == 104445
        assert total['prior'] == [282, 282, 354, 6525][n-1]
        assert total['excluded'] == [237, 237, 237, 1122][n-1]
        assert total['exception'] == [102, 102, 30, 0][n-1]
        assert total['offered'] == [72, 72, 72, 270][n-1]
        print('Meld', n, dict(total), flush=True)
        output['by_number'][str(n)] = dict(counts=counts, actions=actions, hash=checksum)
    return output


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O')
    args = argparse.ArgumentParser()
    args.add_argument('--jobs', type=int, choices=range(1, 5), default=1)
    args.add_argument('--write', action='store_true')
    cfg = args.parse_args()
    ans = verify(cfg.jobs)
    file = Path(__file__).with_name('proof.json')
    if cfg.write:
        with file.open('x', encoding='utf8', newline='\n')as out:
            json.dump(ans, out, sort_keys=True, indent=2)
            out.write('\n')
    else:
        assert ans == json.loads(file.read_bytes())
        print('Matches the stored certificate.')
