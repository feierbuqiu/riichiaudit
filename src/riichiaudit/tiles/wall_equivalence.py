"""A wall arranged in advance and a random choice at each draw give every course of a hand the same probability.

Appendix A.3 of the tile-reading paper proves this for the real game. This program verifies it exactly on a small game
in which a claim skips a draw. The wall has eight tiles (three a, three b, two c). Two players receive two tiles each,
then draw and discard in turn; three tiles of one kind win. A player who holds the kind that is discarded may claim it
once: the pair is set aside, the player discards at once, and the next draw goes to the opponent. Three ways of playing,
one of them with random choices, are combined in pairs.

* Wall: all 560 different arrangements are played out, each with probability 1/560.
* Urn: whenever a tile is needed, every tile not yet turned up is equally likely; all branches are followed.

Probabilities are fractions, so that the comparison is exact.

    python -m riichiaudit.tiles.wall_equivalence
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from fractions import Fraction
from itertools import permutations, product
from typing import NamedTuple

WALL = tuple("aaabbbcc")
Course = tuple                                                   # (event, player, tile) in order, then the result
Source = Callable[[int, tuple], list[tuple[Fraction, str]]]      # tiles turned up -> [(probability, next tile)]


class Player(NamedTuple):
    """Both decisions depend on the player's own tiles and on what everyone saw."""

    discard: Callable[[tuple, tuple], list[tuple[Fraction, str]]]
    claim: Fraction                                              # probability of claiming when it is possible


def lowest(hand: tuple, public: tuple) -> list:
    return [(Fraction(1), min(hand))]


def highest(hand: tuple, public: tuple) -> list:
    return [(Fraction(1), max(hand))]


def follow_or_random(hand: tuple, public: tuple) -> list:
    """Discards a kind that has been discarded before, otherwise one of its kinds at random."""
    known = [tile for tile in hand if any(event[2] == tile for event in public)]
    kinds = known[:1] or sorted(set(hand))
    return [(Fraction(1, len(kinds)), tile) for tile in kinds]


PLAYERS = {"lowest, claims": Player(lowest, Fraction(1)), "highest, never claims": Player(highest, Fraction(0)),
           "follow or random": Player(follow_or_random, Fraction(1, 2))}


def put(pair: tuple, who: int, value) -> tuple:
    return tuple(value if i == who else old for i, old in enumerate(pair))


def courses(source: Source, players: tuple[Player, Player]) -> dict[Course, Fraction]:
    """Every possible course of the hand with its probability."""
    out: dict[Course, Fraction] = defaultdict(Fraction)
    todo = [((), (), ((), ()), (None, None), 0, "deal", Fraction(1))]
    while todo:
        course, turned, hands, claimed, who, step, p = todo.pop()
        if step == "deal":
            who = len(turned) % 2
            after = "draw" if len(turned) == 3 else "deal"
            for q, tile in source(len(turned), turned):
                todo.append((course + (("deal", who, tile),), turned + (tile,),
                             put(hands, who, tuple(sorted(hands[who] + (tile,)))), claimed, 0, after, p * q))
        elif step == "draw":
            if len(turned) == len(WALL):
                out[course + ("no win",)] += p
                continue
            for q, tile in source(len(turned), turned):
                hand = tuple(sorted(hands[who] + (tile,)))
                now = course + (("draw", who, tile),)
                if hand.count(tile) == 3 or claimed[who] == tile:
                    out[now + (f"player {who} wins",)] += p * q
                else:
                    todo.append((now, turned + (tile,), put(hands, who, hand), claimed, who, "discard", p * q))
        else:
            public = tuple(event for event in course if event[0] in ("discard", "claim"))
            other = 1 - who
            for q, tile in players[who].discard(hands[who], public):
                rest = list(hands[who])
                rest.remove(tile)
                left = put(hands, who, tuple(rest))
                now = course + (("discard", who, tile),)
                claim = players[other].claim if tile in left[other] and not claimed[other] else Fraction(0)
                if claim < 1:
                    todo.append((now, turned, left, claimed, other, "draw", p * q * (1 - claim)))
                if claim:
                    kept = list(left[other])
                    kept.remove(tile)
                    todo.append((now + (("claim", other, tile),), turned, put(left, other, tuple(kept)),
                                 put(claimed, other, tile), other, "discard", p * q * claim))
    return dict(out)


def from_wall(players: tuple[Player, Player]) -> dict[Course, Fraction]:
    total: dict[Course, Fraction] = defaultdict(Fraction)
    walls = sorted(set(permutations(WALL)))
    for wall in walls:
        for course, p in courses(lambda n, turned, wall=wall: [(Fraction(1), wall[n])], players).items():
            total[course] += p / len(walls)
    return dict(total)


def from_urn(players: tuple[Player, Player]) -> dict[Course, Fraction]:
    def next_tile(n, turned):
        return [(Fraction(left, len(WALL) - n), tile) for tile in sorted(set(WALL))
                if (left := WALL.count(tile) - turned.count(tile))]
    return courses(next_tile, players)


def skipped(course: Course) -> bool:
    """A claim made one player draw twice in a row."""
    order = [event[1] for event in course if event[0] == "draw"]
    return any(a == b for a, b in zip(order, order[1:]))


def compare(first: str, second: str) -> dict:
    players = PLAYERS[first], PLAYERS[second]
    wall, urn = from_wall(players), from_urn(players)
    return {"players": (first, second), "courses": len(wall), "equal": wall == urn,
            "skipped": float(sum(p for course, p in wall.items() if skipped(course)))}


def main() -> None:
    results = [compare(first, second) for first, second in product(PLAYERS, repeat=2)]
    print(f"{'players':<48}{'courses':>8}{'a draw is skipped':>19}{'same probabilities':>20}")
    for r in results:
        equal = "yes" if r["equal"] else "NO"
        print(f"{' / '.join(r['players']):<48}{r['courses']:>8}{r['skipped']:>19.3f}{equal:>20}")
    if not all(r["equal"] for r in results):
        raise SystemExit("the two ways of dealing differ")


if __name__ == "__main__":
    main()
