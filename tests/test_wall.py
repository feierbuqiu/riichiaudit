"""A fixed wall and random draws are equivalent, and the shanten calculation used to check this on records is right."""

from itertools import product
from random import Random

import pytest

from riichiaudit.tiles import wall_equivalence as W


@pytest.mark.parametrize("first, second", list(product(W.PLAYERS, repeat=2)))
def test_every_course_has_the_same_probability(first, second):
    players = W.PLAYERS[first], W.PLAYERS[second]
    wall, urn = W.from_wall(players), W.from_urn(players)
    assert wall == urn and sum(wall.values()) == 1
    claims = first != "highest, never claims" or second != "highest, never claims"
    assert any(W.skipped(course) for course in wall) == claims   # a claim makes one player draw twice in a row


def hand(text: str) -> tuple:
    counts, digits = [0] * 34, ""
    for c in text:
        if c.isdigit():
            digits += c
        else:
            for d in digits:
                counts[int(d) - 1 + {"m": 0, "p": 9, "s": 18, "z": 27}[c]] += 1
            digits = ""
    return tuple(counts)


@pytest.mark.parametrize("text, kinds", [
    ("123m456p789s1155z", [27, 31]),                             # two pairs: a third tile of either completes the hand
    ("1234567m123p789s", [0, 3, 6]),                             # 1, 4 and 7, each of them as the pair
    ("1122m3344p5566s7z", [33]),                                 # seven pairs
    ("19m19p19s1234567z", [0, 8, 9, 17, 18, 26, *range(27, 34)]),
])
def test_waits_of_known_hands(text, kinds):
    pytest.importorskip("pyarrow")
    from riichiaudit.recounts.wall_draws import improving
    assert improving(hand(text)) == (0, kinds)


@pytest.mark.parametrize("melds", [0, 1, 2, 3])
def test_improving_tiles_against_brute_force(melds):
    pytest.importorskip("pyarrow")
    from riichiaudit.logs.corpus.evcore import shape_and_waits
    from riichiaudit.recounts.wall_draws import improving
    random = Random(melds)
    for _ in range(60):
        counts = [0] * 34
        for tile in random.sample([k for k in range(18) for _ in range(4)] + [27, 27, 27, 31, 31], 13 - 3 * melds):
            counts[tile] += 1
        now, kinds = improving(tuple(counts))
        assert now == shape_and_waits(bytes(counts), melds)[0]
        for k in range(34):
            if counts[k] == 4:
                assert k not in kinds
                continue
            grown = list(counts)
            grown[k] += 1
            best = min(shape_and_waits(bytes(grown[:d] + [grown[d] - 1] + grown[d + 1:]), melds)[0]
                       for d in range(34) if grown[d])
            assert (k in kinds) == (best < now if now else k in waits_of(counts, melds, shape_and_waits))


def waits_of(counts, melds, shape_and_waits) -> set:
    mask = shape_and_waits(bytes(counts), melds)[1]
    return {k for k in range(34) if mask >> k & 1}
