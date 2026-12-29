"""Second meld is a chi in a different suit from the discard.

The queried tile is a tile the defender actually holds.  Count every earlier visible tile (melds, indicators, the
defender's hand) exactly once in --seen, except the target's earlier discards, given separately with --river."""
import argparse
import json
from collections import Counter
from riichiaudit.tiles.claim_inversion.rule import tile, show, completions, is_meld


def component(t):
    return t//9 if t < 27 else t-24


def solve(a, b, c, d, x, seen=(), river=()):
    A, B, X = component(a), component(d), component(x)
    if a == b or not is_meld(a, b, c) or len({A, B, X}) != 3:
        raise ValueError('Use a chi, a different discard component, and a third component for the test tile.')
    if x not in seen:
        raise ValueError('Count the defender’s test tile once in --seen.')
    public = Counter((*seen, *river, a, b, c, d))
    if max(public.values()) > 4:
        raise ValueError('More than four copies. Do not repeat the current claim and discard.')
    roots = [r for r in completions(a, b) if public[r] <= 1]
    blocks = []
    if x < 27:
        first = 9*(x//9)
        for i in range(first, first+7):
            run = (i, i+1, i+2)
            if x not in run:
                continue
            u, v = (t for t in run if t != x)
            w = completions(u, v)
            if public[u] < 4 and public[v] < 4 and not set(w).intersection(river):
                blocks.append((u, v, w))
    ans = []
    if public[d] <= 2:
        for r in roots:
            for u, v, w in blocks:
                h = tuple(sorted((r, r, r, d, d, u, v)))
                ans.append(dict(before=show(sorted((*h, a, b, d))), after=show(h),
                                wait_before_and_after=show(w)))
    return ans


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--used', nargs=2, required=True)
    for name in ('claimed', 'discard', 'query'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--seen', nargs='*', default=[])
    p.add_argument('--river', nargs='*', default=[])
    a = p.parse_args()
    seen = tuple(map(tile, a.seen))
    x = tile(a.query)
    if x not in seen:
        seen += (x,)
    try:
        candidates = solve(*map(tile, a.used), tile(a.claimed), tile(a.discard), x, seen, tuple(map(tile, a.river)))
    except ValueError as e:
        p.error(str(e))
    print(json.dumps(dict(assuming_already_tenpai=True, second_chi_is_meld_number=2,
             known_including_query=show(seen), count=len(candidates), candidates=candidates,
             warning='Only the prior-tenpai branch is tested. The new-tenpai branch is not excluded.'),
             indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
