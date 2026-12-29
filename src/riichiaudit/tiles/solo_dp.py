"""Exact fixed-tenpai and finite-horizon one-player draw calculations.

The unknown pool includes every unrevealed physical tile. A schedule selects
one fixed position per cycle. Unobserved intervening positions are integrated
out by exchangeability. Draw outcomes for the DP are defined by the caller's
shape graph, with no opponents, claims, dealt-in losses or draw payments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache
from math import comb


def own_draw_count(live_tiles: int, d: int = 1, first_slot: int = 1) -> int:
    """Count own draws at first_slot, first_slot+d, ... in the live schedule."""
    if type(live_tiles) is not int or live_tiles < 0:
        raise ValueError("live_tiles must be a nonnegative integer")
    if type(d) is not int or d not in (1, 4):
        raise ValueError("d must be 1 (solo) or 4 (fixed four-player slots)")
    if type(first_slot) is not int or not 1 <= first_slot <= d:
        raise ValueError("first_slot must be within the first cycle")
    return 0 if live_tiles < first_slot else 1 + (live_tiles - first_slot) // d


def _validate_horizon(t: int, n: int, d: int, live_tiles: int | None, first_slot: int) -> None:
    live = n if live_tiles is None else live_tiles
    available = own_draw_count(live, d, first_slot)
    if live > n:
        raise ValueError("scheduled live slots cannot exceed the unknown pool")
    if type(t) is not int or not 0 <= t <= available:
        raise ValueError(f"t must be in 0..{available} for this schedule")


def fixed_win_probability(
    k: int, t: int, n: int = 122, *, d: int = 1, live_tiles: int | None = None, first_slot: int = 1,
) -> Fraction:
    """Chance to hit at least one of k unknown winning tiles in t own draws."""
    if type(n) is not int or type(k) is not int or not 0 <= k <= n:
        raise ValueError("require integer tile counts 0 <= k <= n")
    _validate_horizon(t, n, d, live_tiles, first_slot)
    if not t or not k:
        return Fraction(0)
    if t > n - k:
        return Fraction(1)
    return 1 - Fraction(comb(n - k, t), comb(n, t))


def fixed_expected_value(k: int, t: int, n: int, win_points: int | Fraction, **schedule: int) -> Fraction:
    """Win probability times the mean points of a uniformly chosen winning tile."""
    if not isinstance(win_points, (int, Fraction)) or win_points < 0:
        raise ValueError("win_points must be a nonnegative integer or Fraction")
    return fixed_win_probability(k, t, n, **schedule) * win_points


@dataclass(frozen=True)
class DrawOutcome:
    """A terminal win, or legal post-draw shapes to choose by discarding."""

    win_points: int | None = None
    next_shapes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.win_points is None:
            if not self.next_shapes:
                raise ValueError("a nonwinning draw must specify at least one legal continuation")
        elif type(self.win_points) is not int or self.win_points < 0 or self.next_shapes:
            raise ValueError("a win has integral nonnegative points and no continuation")


@dataclass(frozen=True)
class Action:
    """A strategy choice made before drawing, with one outcome per draw class."""

    name: str
    outcomes: tuple[DrawOutcome, ...]


@dataclass(frozen=True)
class ActionValue:
    name: str
    expected_points: Fraction
    win_probability: Fraction
    post_draw_shapes: tuple[str | None, ...]


@dataclass(frozen=True)
class Decision:
    best: ActionValue
    actions: tuple[ActionValue, ...]


class SoloDP:
    """Solve a supplied legal shape graph using exact rational Bellman values.

    Each draw class groups interchangeable unknown physical tiles for every
    reachable shape. Shape names encode any other state needed by the caller.
    Equal-EV decisions keep the first action or continuation in input order.
    """

    def __init__(self, classes: Sequence[str], shapes: Mapping[str, Sequence[Action]]) -> None:
        self.classes = tuple(classes)
        self.shapes = {name: tuple(actions) for name, actions in shapes.items()}
        if not self.classes or len(set(self.classes)) != len(self.classes) or not self.shapes:
            raise ValueError("provide distinct draw classes and at least one shape")
        for actions in self.shapes.values():
            if not actions or len({action.name for action in actions}) != len(actions):
                raise ValueError("each shape needs distinct named actions")
            for action in actions:
                if len(action.outcomes) != len(self.classes):
                    raise ValueError("each action needs an outcome for every draw class")
                if any(
                    next_shape not in self.shapes for outcome in action.outcomes
                        for next_shape in outcome.next_shapes
                ):
                    raise ValueError("outcome references an undefined shape")
        self._solve_cached = cache(self._solve)

    def solve(
        self, shape: str, t: int, counts: Sequence[int], *, d: int = 1,
        live_tiles: int | None = None, first_slot: int = 1,
    ) -> Decision:
        """Return every current action value and the optimal policy at this state."""
        remaining = tuple(counts)
        if len(remaining) != len(self.classes) or any(type(k) is not int or k < 0 for k in remaining):
            raise ValueError("provide a nonnegative count for each draw class")
        if shape not in self.shapes:
            raise ValueError(f"unknown shape: {shape}")
        _validate_horizon(t, sum(remaining), d, live_tiles, first_slot)
        return self._solve_cached(shape, t, remaining)

    def cache_info(self):
        """Return the per-instance Bellman cache diagnostics."""
        return self._solve_cached.cache_info()

    def _solve(self, shape: str, t: int, counts: tuple[int, ...]) -> Decision:
        actions = self.shapes[shape]
        if not t:
            values = tuple(
                ActionValue(
                    action.name, Fraction(0), Fraction(0), (None,) * len(counts)
                ) for action in actions
            )
            return Decision(values[0], values)
        if len(actions) == 1:
            action = actions[0]
            if all(not k or outcome.win_points is not None or outcome.next_shapes == (shape,)
                   for k, outcome in zip(counts, action.outcomes, strict=True)):
                value = self._fixed_value(action, t, counts, shape)
                return Decision(value, (value,))
        values = tuple(self._action_value(action, t, counts) for action in actions)
        return Decision(max(values, key=lambda value: value.expected_points), values)

    def _fixed_value(self, action: Action, t: int, counts: tuple[int, ...], shape: str) -> ActionValue:
        winning = [(k, outcome.win_points) for k, outcome in zip(counts, action.outcomes, strict=True)
                   if k and outcome.win_points is not None]
        k_total = sum(k for k, _ in winning)
        probability = fixed_win_probability(k_total, t, sum(counts))
        mean = Fraction(sum(k * points for k, points in winning), k_total) if k_total else Fraction(0)
        next_shapes = tuple(shape if k and outcome.win_points is None else None
                            for k, outcome in zip(counts, action.outcomes, strict=True))
        return ActionValue(action.name, probability * mean, probability, next_shapes)

    def _action_value(self, action: Action, t: int, counts: tuple[int, ...]) -> ActionValue:
        total = sum(counts)
        value = Fraction(0)
        win_probability = Fraction(0)
        next_shapes = [None] * len(counts)
        for index, (k, outcome) in enumerate(zip(counts, action.outcomes, strict=True)):
            if not k:
                continue
            if outcome.win_points is not None:
                value += k * outcome.win_points
                win_probability += k
            else:
                depleted = counts[:index] + (k - 1,) + counts[index + 1:]
                choices = (self._solve_cached(shape, t - 1, depleted).best for shape in outcome.next_shapes)
                best_shape, best = max(zip(outcome.next_shapes, choices, strict=True),
                                       key=lambda choice: choice[1].expected_points)
                next_shapes[index] = best_shape
                value += k * best.expected_points
                win_probability += k * best.win_probability
        return ActionValue(action.name, value / total, win_probability / total, tuple(next_shapes))
