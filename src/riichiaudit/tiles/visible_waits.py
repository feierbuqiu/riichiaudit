"""Finite structural certificates for suji, kabe and seven-pairs advancement."""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement
from math import comb

from riichiaudit.tiles.wait_roles import (
    R_HIGH, R_KAN, R_LOW, R_PEN, R_SHAN, R_TANKI,
)


def sequence_role(start, winning_rank):
    if winning_rank == start + 1:
        return R_KAN
    if winning_rank == start:
        return R_PEN if start == 6 else R_LOW
    return R_PEN if start == 0 else R_HIGH


def one_suit_waits():
    """Map (concealed counts in one suit, winning rank) to every ordinary role.

    Build physically valid complete suit portions, then remove the winning tile
    from the group in which it participated. The rest of the hand can be
    completed in the other suits and honors, including the pair if needed.
    Ranks use 0..8. Fixed/visible copies can be imposed on the returned counts.
    """
    blocks = [((i, i+1, i+2), True) for i in range(7)]
    blocks.extend(((i, i, i), False) for i in range(9))
    table = defaultdict(int)
    for n_melds in range(5):
        for melds in combinations_with_replacement(blocks, n_melds):
            for pair in range(-1, 9):
                counts = [0] * 9
                for tiles, _ in melds:
                    for tile in tiles:
                        counts[tile] += 1
                if pair >= 0:
                    counts[pair] += 2
                if max(counts) > 4:
                    continue
                contributions = {pair: 1 << R_TANKI} if pair >= 0 else {}
                for tiles, sequence in melds:
                    for tile in set(tiles):
                        role = sequence_role(tiles[0], tile) if sequence else R_SHAN
                        contributions[tile] = contributions.get(tile, 0) | (1 << role)
                for tile, mask in contributions.items():
                    counts[tile] -= 1
                    table[tuple(counts), tile] |= mask
                    counts[tile] += 1
    return dict(table)


def suji_mates(rank):
    return tuple(other for other in (rank - 3, rank + 3) if 0 <= other < 9)


def river_compatible(counts, own_discards, table):
    """Only apply full-hand furiten from the same-suit discards supplied here."""
    return all(counts[other] < 4 and (counts, other) not in table for other in own_discards)


def chiitoi_shanten(counts):
    distinct = sum(n > 0 for n in counts)
    pairs = sum(n >= 2 for n in counts)
    return 6 - pairs + max(0, 7 - distinct)


def chiitoi_ukeire(counts, visible=()):
    """Effective kinds and remaining copies, for a concealed thirteen-tile 1-shanten."""
    if len(counts) != 34 or sum(counts) != 13 or any(not 0 <= n <= 4 for n in counts):
        raise ValueError("A valid concealed 13-tile hand is required")
    if chiitoi_shanten(counts) != 1:
        raise ValueError("The hand is not one-shanten for seven pairs")
    seen = tuple(visible) if visible else (0,) * 34
    if len(seen) != 34 or any(v < 0 or v+c > 4 for c, v in zip(counts, seen, strict=True)):
        raise ValueError("Invalid inventory outside the hand")
    needs_new_kind = sum(n > 0 for n in counts) == 6
    kinds = {k: 4 - count - seen[k] for k, count in enumerate(counts)
             if count == (0 if needs_new_kind else 1)}
    return kinds, sum(kinds.values())


def fixed_wall_hit(population, live_copies, draws):
    """Exact success under uniformly assigned slots and fixed draw opportunities."""
    if not 0 <= live_copies <= population or not 0 <= draws <= population:
        raise ValueError("Impossible wall inventory or draw count")
    misses = comb(population - live_copies, draws) if draws <= population - live_copies else 0
    return 1 - Fraction(misses, comb(population, draws))


def safer_in_points(first, second):
    """Which exact (ron probability, mean conditional payment) has lower loss."""
    def loss(risk, payment):
        if not 0 <= risk <= 1 or risk and (payment is None or payment < 0):
            raise ValueError("Need a probability and a nonnegative conditional payment")
        return risk * payment if risk else 0

    a = loss(*first)
    b = loss(*second)
    return -1 if a < b else 1 if a > b else 0
