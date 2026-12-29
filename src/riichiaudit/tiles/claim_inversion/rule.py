"""Local inverse rule for chi and pon (standard library only).

An opponent has just made their 1st to 4th open meld by chi or pon (no kans): two tiles of their hand, ``used``, and
the claimed tile, then they discard a tile.  For a candidate winning tile the rule says:

* ``excluded``: a ron on it is impossible whatever the rest of the hand is (copies or furiten);
* ``prior``: possible only if the opponent was already tenpai before the claim;
* ``first``: possible with a hand that only became tenpai with this discard (sometimes also with one that was).

``python -m riichiaudit.tiles.claim_inversion.rule --number 2 --used 4m 6m --claimed 5m --discard 8p`` prints the
report; ``--query 7s`` adds constructed example hands for one tile."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from itertools import combinations
import json

TILES = tuple(str(i)+s for s in 'mps' for i in range(1, 10)) + tuple('ESWNPFC')
T = tuple(range(34))
MELDS = tuple((i, i, i) for i in T)+tuple((i, i+1, i+2) for i in range(27) if i%9 < 7)


def tile(word):
    if word in ('0m', '0p', '0s'):
        word = '5'+word[1]
    return TILES.index(word)


def show(tiles):
    return ' '.join(TILES[v] for v in tiles)


def sorted_tuple(h):
    return tuple(sorted(h))


def is_meld(a, b, c):
    i, j, k = sorted((a, b, c))
    return i == k or (k < 27 and i//9 == k//9 and i+1 == j and j+1 == k)


def completions(a, b):
    if a == b:
        return (a,)
    lo, hi = sorted((a, b))
    if hi >= 27 or lo//9 != hi//9:
        return ()
    if hi-lo == 2:
        return (lo+1,)
    if hi-lo == 1:
        return tuple(t for t in (lo-1, hi+1) if t//9 == lo//9)
    return ()


def calls():
    for m in MELDS:
        for c in sorted(set(m)):
            hand = list(m)
            hand.remove(c)
            for d in T:
                if not is_meld(*hand, d):
                    yield (*hand, c, d)


@dataclass(frozen=True)
class Result:
    # status codes distinguish unconditional local exclusions and hypothetical first tenpai.
    status: str
    reason: str
    called_win: bool = False
    nominal: tuple = ()
    saturated: tuple = ()

    def as_dict(self):
        return dict(status=self.status, reason=self.reason,
                    called_tile_completes_before=self.called_win,
                    formal_exchange=[TILES[v] for v in self.nominal],
                    first_requires_four=[TILES[v] for v in self.saturated])


def fourth(a, b, c, d, x):
    # H=x, so the previous four tiles are known individually.
    h = (a, b, d, x)
    waits = set()
    for i, j in combinations(range(4), 2):
        u, v = (t for k, t in enumerate(h) if k not in (i, j))
        if h[i] == h[j]:
            waits.update(completions(u, v))
    # Check all possible complete triplets/runs leaving a singleton.
    for i, t in enumerate(h):
        if is_meld(*(h[:i]+h[i+1:])):
            waits.add(t)
    return Result('prior' if waits else 'first', 'one_tile_left', c in waits)


def classify(number, a, b, c, d, x):
    """Apply the closed-form rule. a,b are consumed. c was offered. d was discarded. x is tested."""
    if number not in (1, 2, 3, 4) or not all(t in T for t in (a, b, c, d, x)):
        raise ValueError("The meld number must be 1..4 and every tile a base type")
    if not is_meld(a, b, c) or is_meld(a, b, d):
        raise ValueError("Invalid meld or immediate exchange (kuikae)")
    if d == x:
        return Result('excluded', 'discard_furiten')
    k = 4-number
    if a == b == x:
        if not k or x >= 27:
            return Result('excluded', 'no_room_for_last_copy')
        if (x%9 == 0 and d == x+3) or (x%9 == 8 and d == x-3):
            return Result('excluded', 'other_end_in_river')
    if not k:
        return fourth(a, b, c, d, x)
    if x in (a, b):
        v = b if a == x else a
        waits = completions(v, d)
        if waits:
            # The only failures of the formal exchange must use a repeated rank in a chi.
            if d == v and a != b:
                step = 1 if x > d else -1
                gap = abs(x-d)
                room = (8-x%9) if step == 1 else x%9
                short = (gap == 2 and room >= 2)
                long = (k >= 2 and room >= 3-gap)
                if short or long:
                    forced = (d,) if short else (d, d+3*step)
                    return Result('first', 'four_copy_exception', False, waits, forced)
            return Result('prior', 'exchange', c in waits, waits)
    if x < 27 and x%9 in (0, 8):
        s = 1 if x%9 == 0 else -1
        if {a, b, d} == {x+s, x+2*s}:
            return Result('prior', 'terminal')
    return Result('first', 'ordinary')


def analyze(number, used, called, discard, query=None):
    a, b = sorted(tile(w) for w in used)
    c, d = tile(called), tile(discard)
    entries = {TILES[x]: classify(number, a, b, c, d, x).as_dict() for x in T}
    report = {'excluded_even_without_first_tenpai': [], 'requires_prior_tenpai': [],
            'requires_completion_on_called_tile': [], 'possible_first_despite_exchange': []}
    for t, r in entries.items():
        if r['status'] == 'excluded':
            report['excluded_even_without_first_tenpai'].append(t)
        if r['status'] == 'prior':
            report['requires_prior_tenpai'].append(t)
        if r['called_tile_completes_before']:
            report['requires_completion_on_called_tile'].append(t)
        if r['reason'] == 'four_copy_exception':
            report['possible_first_despite_exchange'].append(t)
    if query is not None:
        x = tile(query)
        detail = entries[TILES[x]]
        # The DP also asks the converse question. Its witness is local,
        # without a yaku claim, present-day opponent hands or an external river.
        from riichiaudit.tiles.claim_inversion.converse import examples
        options = examples(number, a, b, c, d, x)
        old = [h for (was, _, _), h in options.items() if was]
        new = [h for (was, _, _), h in options.items() if not was]
        assert bool(new) == (detail['status'] == 'first') and bool(options) == (detail['status'] != 'excluded')
        branch = 'either' if old and new else 'only_prior' if old else 'only_new' if new else 'excluded'
        detail['local_history'] = branch
        if old:
            from riichiaudit.tiles.claim_inversion.construct import waits
            h = min(old)
            before = sorted_tuple(h+(a, b, d))
            detail['prior_tenpai_example'] = dict(before=show(before), after=show(h),
                    previous_wait=show(waits(before)), current_wait=show(waits(h)))
        if detail['status'] == 'first':
            from riichiaudit.tiles.claim_inversion.construct import describe
            detail['first_tenpai_example'] = describe(number, a, b, c, d, x)
        report[TILES[x]] = detail
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--number', required=True, type=int)
    p.add_argument('--used', required=True, nargs=2)
    p.add_argument('--claimed', dest='called', required=True)
    p.add_argument('--discard', required=True)
    p.add_argument('--query')
    args = p.parse_args()
    try:
        result = analyze(**vars(args))
    except ValueError as e:
        p.error(str(e))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
