"""Does discarding a lone terminal first change what is drawn later?  Checked on fixed walls.

The dealer discards either an isolated terminal (1 or 9) or a middle tile (2 to 8) first and then plays the same fixed
rule; both arms draw from the same wall positions.  The module proves on a small case that the future draws do not
depend on the discard, checks this on random walls, compares how fast both arms reach tenpai, and lists three hands in
which the two first discards differ in ukeire in either direction.  The proof holds for honours as well; the random
walls compare terminals with middle tiles only.

    python -m riichiaudit.tiles.draw_mechanism --samples 100000
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from fractions import Fraction
from hashlib import sha256
from itertools import permutations
from math import perm
from random import Random
import json

SEED = 20261128
SAMPLES = 100_000
BOOTSTRAP_SAMPLES = 1000
WALL_IDS = frozenset(range(136))
TERMINALS = (0, 8, 9, 17, 18, 26)
INDICATOR_SLOT = 126
FIRST_SLOT = 52
CHECKPOINTS = (6, 12)
FUTURE_SLOTS = tuple(FIRST_SLOT + 4 * turn for turn in range(1, CHECKPOINTS[-1]))
Shanten = Callable[[list[int]], int]


def fixed_slots_sequence_probability(counts: Sequence[int], sequence: Iterable[int]) -> Fraction:
    """Conditional probability of the type sequence at any distinct unobserved slots."""
    remaining = list(counts)
    if any(type(count) is not int or count < 0 for count in remaining):
        raise ValueError("counts must be nonnegative integers")
    total = sum(remaining)
    numerator = 1
    draws = tuple(sequence)
    for tile in draws:
        if type(tile) is not int or not 0 <= tile < len(remaining):
            raise ValueError("tile type out of range")
        if remaining[tile] <= 0:
            return Fraction(0)
        numerator *= remaining[tile]
        remaining[tile] -= 1
    return Fraction(numerator, perm(total, len(draws)))


def exact_conditional_mi_certificate() -> Fraction:
    """Exhaust the small proof regression: deal twice, then randomize a legal discard."""
    tile_types = (0, 0, 0, 1, 1, 2)
    joint = Counter()
    for wall in permutations(range(len(tile_types))):
        hand = tuple(sorted(tile_types[tile] for tile in wall[:2]))
        draws = (tile_types[wall[2]], tile_types[wall[4]])
        for action in range(2):
            joint[hand, action, draws] += 1
    by_hand, by_action, by_draw = Counter(), Counter(), Counter()
    for (hand, action, draws), frequency in joint.items():
        by_hand[hand] += frequency
        by_action[hand, action] += frequency
        by_draw[hand, draws] += frequency
    for (hand, action, draws), frequency in joint.items():
        if frequency * by_hand[hand] != by_action[hand, action] * by_draw[hand, draws]:
            raise ArithmeticError("conditional independence factorization failed")
        counts = [tile_types.count(tile) - hand.count(tile) for tile in range(3)]
        if Fraction(frequency, by_action[hand, action]) != fixed_slots_sequence_probability(counts, draws):
            raise ArithmeticError("conditional closed form differs from enumeration")
    return Fraction(0)


def _counts(tiles: Iterable[int]) -> list[int]:
    counts = [0] * 34
    for tile in tiles:
        counts[tile // 4] += 1
    return counts


def _isolated_terminal(tile_type: int, counts: Sequence[int]) -> bool:
    if tile_type not in TERMINALS or counts[tile_type] != 1:
        return False
    side = 1 if tile_type % 9 == 0 else -1
    return not counts[tile_type + side] and not counts[tile_type + 2 * side]


def _connectivity(tile: int, counts: Sequence[int]) -> tuple[int, int, int]:
    """Tie-break for equal shanten: discard scarce local links first, then type/ID."""
    tile_type = tile // 4
    rank = tile_type % 9
    links = 4 * (counts[tile_type] - 1)
    if tile_type < 27:
        for offset, weight in ((-2, 1), (-1, 2), (1, 2), (2, 1)):
            if 0 <= rank + offset < 9:
                links += weight * counts[tile_type + offset]
    return links, tile_type, tile


def _candidate_ids(hand: list[int], counts: Sequence[int]) -> list[int]:
    # The highest ID preserves the red copy on a same-type discard.
    by_type = {}
    for tile in hand:
        tile_type = tile // 4
        by_type[tile_type] = max(tile, by_type.get(tile_type, -1))
    return sorted(by_type.values(), key=lambda tile: _connectivity(tile, counts))


def _without(hand: list[int], discarded: int) -> list[int]:
    result = hand.copy()
    result.remove(discarded)
    return result


def _first_discards(hand: list[int], shanten: Shanten) -> tuple[tuple[int, int], tuple[int, int]] | None:
    counts = _counts(hand)
    if not any(_isolated_terminal(tile, counts) for tile in TERMINALS):
        return None
    best = shanten(hand)
    # Exclude hands already at a complete winning shape before either discard.
    if best < 0:
        return None
    terminal = None
    middle = None
    for tile in _candidate_ids(hand, counts):
        tile_type = tile // 4
        if terminal is None and _isolated_terminal(tile_type, counts):
            after = shanten(_without(hand, tile))
            if after == best:
                terminal = (tile, after)
        if tile_type < 27 and 1 <= tile_type % 9 <= 7:
            if middle is None or middle[1] > best:
                after = shanten(_without(hand, tile))
                if middle is None or after < middle[1]:
                    middle = (tile, after)
        if terminal is not None and middle is not None and middle[1] == best:
            break
    if terminal is None or middle is None:
        return None
    return terminal, middle


def _arm(wall: list[int], hand: list[int], first_cut: tuple[int, int], shanten: Shanten) -> tuple[int, bytes]:
    discarded, current = first_cut
    hand = _without(hand, discarded)
    first_tenpai = 1 if current == 0 else CHECKPOINTS[-1] + 1
    draws = bytearray()
    for turn, slot in enumerate(FUTURE_SLOTS, 2):
        tile = wall[slot]
        draws.append(tile)
        if first_tenpai < turn:
            continue
        hand.append(tile)
        after = shanten(hand)
        if after < current:
            counts = _counts(hand)
            for candidate in _candidate_ids(hand, counts):
                kept = _without(hand, candidate)
                if shanten(kept) == after:
                    current = after
                    hand = kept
                    break
            else:
                raise ArithmeticError("draw improvement has no legal discard")
        else:
            hand.pop()  # Keep the previous hand if the draw cannot lower shanten.
        if current == 0:
            first_tenpai = turn
    return first_tenpai, bytes(draws)


def _paired_summary(cells: list[int], seed: int) -> dict:
    import numpy as np
    from scipy.stats import binomtest

    n = sum(cells)
    neither, middle_only, terminal_only, both = cells
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.multinomial(n, np.asarray(cells) / n, size=BOOTSTRAP_SAMPLES)
    differences = (draws[:, 2] - draws[:, 1]) / n
    discordant = terminal_only + middle_only
    p_value = (
        binomtest(min(terminal_only, middle_only), discordant, 0.5).pvalue
        if discordant else None
    )
    return {
        "neither": neither, "middle_only": middle_only, "terminal_only": terminal_only, "both": both,
        "terminal_rate": (terminal_only + both) / n, "middle_rate": (middle_only + both) / n,
        "paired_difference": (terminal_only - middle_only) / n,
        "bootstrap_pairs": BOOTSTRAP_SAMPLES, "bootstrap_seed": seed,
        "ci95": np.quantile(differences, [0.025, 0.975]).tolist(),
        "ci90": np.quantile(differences, [0.05, 0.95]).tolist(),
        "mcnemar_two_sided_exact_p": p_value if p_value else None,
        "mcnemar_tail_status": "below_float_resolution" if p_value == 0 else (
            "no_discordant_pairs" if p_value is None else "finite"
        ),
    }


def _conditional_chi_square(known_counts: list[list[int]], observed: list[int]) -> dict:
    import numpy as np
    from scipy.stats import chi2

    remaining = 136 - 14 - 1
    slot_count = len(FUTURE_SLOTS)
    probabilities = (4 - np.asarray(known_counts)) / remaining
    column_sums = probabilities.sum(axis=0)
    expected = slot_count * column_sums
    finite_population = slot_count * (remaining - slot_count) / (remaining - 1)
    covariance = finite_population * (np.diag(column_sums) - probabilities.T @ probabilities)
    residual = np.asarray(observed) - expected
    # Eliminate the last category because total count is fixed and residuals sum to zero.
    reduced = covariance[:-1, :-1]
    rank = int(np.linalg.matrix_rank(reduced, hermitian=True))
    if rank < 33 or min(expected) < 5:
        return {"status": "insufficient_for_asymptotic_test", "expected_counts": expected.tolist()}
    quadratic = float(residual[:-1] @ np.linalg.solve(reduced, residual[:-1]))
    return {
        "status": "asymptotic_goodness_of_fit", "statistic": quadratic, "df": rank,
        "p_value": float(chi2.sf(quadratic, rank)), "expected_counts": expected.tolist(),
        "smallest_expected_count": float(min(expected)),
    }


def _regular_ukeire(tiles136: Sequence[int], visible: Sequence[int]) -> tuple[int, int]:
    """(shanten, number of copies that lower it) of a 13-tile hand in the regular form (mahjong package);
    copies in ``visible`` are not counted."""
    from mahjong.shanten import Shanten

    counts, seen = _counts(tiles136), _counts(visible)
    calculator = Shanten()
    current = calculator.calculate_shanten_for_regular_hand(list(counts))
    total = 0
    for kind in range(34):
        if counts[kind] >= 4:
            continue
        counts[kind] += 1
        if calculator.calculate_shanten_for_regular_hand(list(counts)) < current:
            total += 4 - (counts[kind] - 1) - seen[kind]
        counts[kind] -= 1
    return current, total


def ukeire_witnesses() -> list[dict]:
    """Hands where the isolated terminal and the ordinary first discard differ in regular-form ukeire both ways."""
    examples = (
        ((55, 44, 16, 31, 4, 73, 62, 93, 17, 112, 81, 105, 40, 6), 95, 105, 31, 0),
        ((122, 67, 100, 36, 86, 66, 58, 28, 13, 99, 65, 131, 132, 119), 21, 36, 13, 4),
        ((132, 12, 24, 59, 56, 50, 26, 25, 22, 38, 95, 2, 40, 77), 78, 2, 77, -1),
    )
    results = []
    for hand, indicator, terminal, middle, expected_difference in examples:
        if len(set((*hand, indicator))) != 15 or not set(hand) | {indicator} <= WALL_IDS:
            raise ArithmeticError("ukeire example violates physical tile conservation")
        if not _isolated_terminal(terminal // 4, _counts(hand)):
            raise ArithmeticError("terminal cut is not isolated")
        (terminal_shanten, terminal_count), (middle_shanten, middle_count) = (
            _regular_ukeire([tile for tile in hand if tile != cut], (indicator, cut)) for cut in (terminal, middle))
        difference = terminal_count - middle_count
        if terminal_shanten != middle_shanten or difference != expected_difference:
            raise ArithmeticError("ukeire example did not reproduce")
        results.append({
            "hand_136": hand, "indicator_136": indicator, "terminal_136": terminal, "middle_136": middle,
            "shanten": terminal_shanten, "terminal_ukeire": terminal_count,
            "middle_ukeire": middle_count, "difference": difference,
        })
    return results


def simulate(samples: int = SAMPLES, seed: int = SEED) -> dict:
    """Sample accepted 136-tile walls and evaluate both policies on every accepted wall."""
    from riichienv import calculate_shanten

    if samples < 1:
        raise ValueError("samples must be positive")
    rng = Random(seed)
    wall = list(range(136))
    cells = {turn: [0] * 4 for turn in CHECKPOINTS}
    accepted_hash = sha256()
    known_counts = []
    future_counts = [[0] * 34 for _ in range(2)]
    wall_mismatches = 0
    position_mismatches = 0
    attempts = 0
    initial_shanten = Counter()
    first_pair = None
    checkpoints = CHECKPOINTS
    while len(known_counts) < samples:
        attempts += 1
        rng.shuffle(wall)
        hand = wall[:13] + [wall[FIRST_SLOT]]
        cuts = _first_discards(hand, calculate_shanten)
        if cuts is None:
            continue
        if len(wall) != 136 or set(wall) != WALL_IDS:
            raise ArithmeticError("physical tile conservation failed")
        accepted_hash.update(bytes(wall))
        known_counts.append(_counts([*hand, wall[INDICATOR_SLOT]]))
        initial_shanten[cuts[1][1] - cuts[0][1]] += 1
        terminal_turn, terminal_draws = _arm(wall, hand, cuts[0], calculate_shanten)
        middle_turn, middle_draws = _arm(wall, hand, cuts[1], calculate_shanten)
        if first_pair is None:
            first_pair = {
                "wall_sha256": sha256(bytes(wall)).hexdigest(), "hand_136": hand,
                "indicator_136": wall[INDICATOR_SLOT],
                "terminal_cut_136": cuts[0][0], "middle_cut_136": cuts[1][0],
                "terminal_future_136": list(terminal_draws), "middle_future_136": list(middle_draws),
            }
        wall_mismatches += terminal_draws != middle_draws
        position_mismatches += sum(a != b for a, b in zip(terminal_draws, middle_draws, strict=True))
        for turn in checkpoints:
            cells[turn][2 * (terminal_turn <= turn) + (middle_turn <= turn)] += 1
        for counts, draws in zip(future_counts, (terminal_draws, middle_draws), strict=True):
            for tile in draws:
                counts[tile // 4] += 1
    return {
        "model": "136 physical tiles / four fixed positions / no claims or quads / dealer first discard",
        "utility": "fixed-draw mechanism and cumulative shape-tenpai diagnostics (no point utility)",
        "seed": seed,
        "accepted_pairs": samples, "candidate_walls": attempts,
        "accepted_walls_sha256": accepted_hash.hexdigest(),
        "dealer_draw_slots_0_based": [FIRST_SLOT, *FUTURE_SLOTS], "indicator_slot_0_based": INDICATOR_SLOT,
        "initial_shanten_gap_middle_minus_terminal": dict(initial_shanten),
        "future_type_counts_terminal": future_counts[0], "future_type_counts_middle": future_counts[1],
        "future_sequence_mismatches": wall_mismatches, "future_position_mismatches": position_mismatches,
        "paired_draws_chi_square": {
            "statistic": None, "df": 0, "p_value": None,
            "status": "degenerate_same_wall_slot_by_slot" if wall_mismatches == 0 else "pairing_failure",
        },
        "conditional_draw_goodness_of_fit": _conditional_chi_square(known_counts, future_counts[0]),
        "exact_conditional_mi_bits": int(exact_conditional_mi_certificate()),
        "first_pair_certificate": first_pair,
        "ordinary_form_ukeire_countercases": ukeire_witnesses(),
        "tenpai_by_turn": {turn: _paired_summary(cells[turn], seed + turn) for turn in checkpoints},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=SAMPLES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    print(json.dumps(simulate(args.samples, args.seed), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
