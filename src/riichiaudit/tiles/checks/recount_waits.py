"""Recount complete suit portions by a reverse decomposition and check the results by integer arithmetic.

Two exhaustions of one-suit waits and their roles must agree; the module then collects suji and wall groups, seven-pairs
one-shanten hands and small exact certificates.

    python -m riichiaudit.tiles.checks.recount_waits --out wait_certificates.json
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import random

from riichiaudit.tiles.checks import canonical, publish
from riichiaudit.tiles.visible_waits import (
    chiitoi_shanten, chiitoi_ukeire, fixed_wall_hit, one_suit_waits,
    river_compatible, safer_in_points, suji_mates,
)
from riichiaudit.tiles.wait_roles import (
    ROLE_NAMES, R_HIGH, R_KAN, R_LOW, R_PEN, R_SHAN, R_TANKI, decompose,
)


def by_tile_counts():
    table = defaultdict(int)
    for complete in product(range(5), repeat=9):
        size = sum(complete)
        n_melds, remainder = divmod(size, 3)
        if size < 2 or n_melds > 4 or remainder == 1:
            continue
        for pair, sequences, triplets in decompose((*complete, *([0] * 25)), n_melds, remainder == 2):
            roles = {pair: 1 << R_TANKI} if pair >= 0 else {}
            for rank in triplets:
                roles[rank] = roles.get(rank, 0) | (1 << R_SHAN)
            for start in sequences:
                for move, tile in enumerate(range(start, start+3)):
                    gap_mask = (1 << R_KAN if move == 1 else
                                1 << R_PEN if (tile, move) in ((2, 2), (6, 0)) else
                                1 << (R_LOW if move == 0 else R_HIGH))
                    roles[tile] = roles.get(tile, 0) | gap_mask
            for tile, mask in roles.items():
                before = (*complete[:tile], complete[tile]-1, *complete[tile+1:])
                table[before, tile] |= mask
    return dict(table)


def visible_groups(table):
    river = defaultdict(Counter)
    walls = defaultdict(Counter)
    maximum = []
    counts_waiting = defaultdict(set)
    for (hand, wait), mask in table.items():
        counts_waiting[hand].add(wait)
        mates = suji_mates(wait)
        for n in range(len(mates)+1):
            for subset in combinations(mates, n):
                if river_compatible(hand, subset, table):
                    if (wait+3 in subset and mask & (1 << R_LOW) or
                            wait-3 in subset and mask & (1 << R_HIGH)):
                        raise ValueError("Two-sided reading with its other end in the player's river")
                    river[(wait+1, *(rank+1 for rank in subset))][mask] += 1
        for wall, copies in enumerate(hand):
            if wall != wait:
                for visible in (3, 4):
                    if copies <= 4-visible:
                        walls[(wait+1, wall+1, visible)][mask] += 1
    for tiles in range(1, 14):
        options = [(hand, waits) for hand, waits in counts_waiting.items() if sum(hand) == tiles]
        if options:
            best = max(len(waits) for _, waits in options)
            maximum.append(dict(suit_tiles=tiles, maximum=best,
                                witnesses=sum(len(waits) == best for _, waits in options),
                                example=min(hand for hand, waits in options if len(waits) == best)))

    def records(groups, fields):
        output = []
        for key, counts in sorted(groups.items()):
            output.append(
                dict(
                    zip(fields, key), total=counts.total(),
                    roles=[
                        dict(
                            kinds=[name for i, name in enumerate(ROLE_NAMES) if mask & (1 << i)], hands=n
                        ) for mask,
                        n in sorted(counts.items())
                    ]
                )
            )
        return output
    return {"suji": records(river, ("candidate", "discarded_first", "discarded_second")),
            "wall": records(walls, ("candidate", "wall", "seen")),
            "maximum_by_suit_tiles": maximum}


def seven_pairs_cases():
    cases = []
    for single, pair, triple, quad in product(range(14), range(7), range(5), range(4)):
        if single + 2*pair + 3*triple + 4*quad != 13:
            continue
        hand = [1]*single + [2]*pair + [3]*triple + [4]*quad
        hand += [0]*(34-len(hand))
        # Independent minimum distance: choose the seven kinds that already
        # contribute the most physical tiles to a seven-pair complete hand.
        def distance(counts):
            return 13 - sum(sorted((min(n, 2) for n in counts), reverse=True)[:7])
        if distance(hand) != chiitoi_shanten(hand):
            raise ValueError("Seven-pair shanten differs from distance to a complete hand")
        if distance(hand) != 1:
            continue
        effective = set()
        for kind, count in enumerate(hand):
            if count < 4:
                advanced = hand.copy()
                advanced[kind] += 1
                if distance(advanced) == 0:
                    effective.add(kind)
        kinds, copies = chiitoi_ukeire(hand)
        if effective != kinds.keys():
            raise ValueError("Seven-pair improvement kinds differ")
        cases.append(dict(multiplicities=[single, pair, triple, quad],
                          kinds=len(kinds), physical_copies_before_public_information=copies))
    return cases


def compare_regular():
    from mahjong.shanten import Shanten
    generator = random.Random(115)
    calculator = Shanten()
    witnesses = {}
    for _ in range(50000):
        pair_kinds = generator.sample(range(34), 5)
        hand = [0] * 34
        for kind in pair_kinds:
            hand[kind] = 2
        for kind in generator.sample(range(34), 3):
            hand[kind] += 1
        if chiitoi_shanten(hand) != 1 or calculator.calculate_shanten_for_regular_hand(hand) != 1:
            continue
        kinds, copies = chiitoi_ukeire(hand)
        regular = {}
        for kind, count in enumerate(hand):
            if count == 4:
                continue
            advanced = hand.copy()
            advanced[kind] += 1
            if calculator.calculate_shanten_for_regular_hand(advanced) == 0:
                regular[kind] = 4 - count
        other_copies = sum(regular.values())
        sign = (copies > other_copies) - (copies < other_copies)
        witnesses.setdefault(sign, dict(hand=hand, chiitoi=list(kinds), chiitoi_copies=copies,
                                        regular=list(regular), regular_copies=other_copies))
        if len(witnesses) == 3:
            break
    if len(witnesses) != 3:
        raise ValueError("Did not produce the three direction examples")
    return witnesses


def small_certificates():
    samples = 0
    for n in range(1, 11):
        for draws in range(n+1):
            samples += n+1
            ways = list(combinations(range(n), draws))
            for h in range(n+1):
                observed = Fraction(sum(any(i < h for i in way) for way in ways), len(ways))
                if fixed_wall_hit(n, h, draws) != observed:
                    raise ValueError("Fixed-wall probability disagrees with direct subsets")
    for a_count, b_count, a_pay, b_pay in product(range(4), range(4), range(1, 6), range(1, 6)):
        first = [a_pay]*a_count + [0]*(3-a_count)
        second = [b_pay]*b_count + [0]*(3-b_count)
        sign = (sum(first) > sum(second)) - (sum(first) < sum(second))
        if safer_in_points((Fraction(a_count, 3), a_pay), (Fraction(b_count, 3), b_pay)) != sign:
            raise ValueError("Conditional payments do not reproduce unconditional loss")
    return dict(fixed_wall_comparisons=samples, expected_loss_comparisons=400)


def main(output):
    forward = one_suit_waits()
    reverse = by_tile_counts()
    if forward != reverse:
        raise ValueError("The two exhaustions disagree on specific suit counts and roles")
    result = dict(
        suit_waits=len(forward), role_memberships=sum(mask.bit_count() for mask in forward.values()),
        **visible_groups(forward), seven_pairs=seven_pairs_cases(),
        common_one_shanten_examples=compare_regular(), **small_certificates()
    )
    publish(output, canonical(result)+b"\n")
    print(json.dumps({k: v for k, v in result.items() if k not in {"suji", "wall"}}, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, default=Path("wait_certificates.json"))
    main(cli.parse_args().out)
