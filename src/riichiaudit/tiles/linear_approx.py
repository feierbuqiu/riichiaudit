"""How wrong is "win rate = winning tiles x single-tile rate"?

The linear shortcut overstates the chance to draw one of k winning tiles in t draws, because it ignores that draws are
without replacement.  This module computes the exact error on a grid of k and t, the range of point ratios for which the
shortcut ranks two discards the wrong way round, three hands on which it does (scored with ``mahjong`` and checked in
``riichienv``), a small draw-graph example solved exactly, and draws two figures.  In the output, ``numeric_example``
compares two waits of other values than the paper; the comparison of the paper (Table 2) is
``numeric_example.example_of_the_paper``.

    python -m riichiaudit.tiles.linear_approx --assets-dir figures
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from random import Random
import json

from riichiaudit.logs.corpus.evcore import shape_and_waits
from riichiaudit.tiles.solo_dp import Action, DrawOutcome, SoloDP, fixed_expected_value, fixed_win_probability

SEED = 20261128
TURNS = (1, 3, 6, 9, 12, 15, 18)
WAITS = tuple(range(1, 17))
THRESHOLDS = (Fraction(1, 10), Fraction(1, 4), Fraction(1, 2))
RATIO_DOMAIN = (Fraction(1), Fraction(4))
# published values for 4 and 8 winning tiles used as a reference point
REFERENCE_URL = "https://mahjong.ara.black/column/kitaichi.htm"


def relative_error(k: int, t: int, n: int = 122) -> Fraction:
    probability = fixed_win_probability(k, t, n)
    if not probability:
        raise ValueError("relative error requires k > 0 and t > 0")
    return k * fixed_win_probability(1, t, n) / probability - 1


def _exact(value: Fraction | int) -> dict:
    return {"fraction": str(value), "decimal": float(value)}


@dataclass(frozen=True)
class RatioInterval:
    lower: Fraction
    upper: Fraction
    lower_inclusive: bool
    upper_inclusive: bool

    def contains(self, ratio: Fraction) -> bool:
        lower_ok = ratio > self.lower or (ratio == self.lower and self.lower_inclusive)
        upper_ok = ratio < self.upper or (ratio == self.upper and self.upper_inclusive)
        return lower_ok and upper_ok

    def to_json(self) -> dict:
        return {**asdict(self), "lower": str(self.lower), "upper": str(self.upper)}


def reversal_interval(k_narrow: int, k_wide: int, t: int, n: int = 122) -> RatioInterval | None:
    """All S_narrow/S_wide in [1, 4] with a strict opposite action ranking."""
    if not 0 < k_narrow < k_wide <= n or t < 1:
        raise ValueError("reversal requires two distinct positive wait counts and at least one own draw")
    exact_tie = fixed_win_probability(k_wide, t, n) / fixed_win_probability(k_narrow, t, n)
    linear_tie = Fraction(k_wide, k_narrow)
    lower = max(exact_tie, RATIO_DOMAIN[0])
    upper = min(linear_tie, RATIO_DOMAIN[1])
    if lower >= upper:
        return None
    return RatioInterval(lower, upper, lower > exact_tie, upper < linear_tie)


def scan_grid(n: int, *, full: bool = False) -> dict:
    """Enumerate the continuous ratio intervals and exact threshold/tie sets."""
    errors = {}
    reversals = {}
    interval_rows = []
    for t in TURNS:
        error_by_k = {k: relative_error(k, t, n) for k in WAITS}
        errors[str(t)] = {
            str(threshold): {
                "strictly_over_k": [k for k, error in error_by_k.items() if error > threshold],
                "equal_k": [k for k, error in error_by_k.items() if error == threshold],
            }
            for threshold in THRESHOLDS
        }
        stats = {"distinct_wait_pairs": 0, "strict_intervals": 0, "exact_ties_in_domain": 0,
                 "linear_ties_in_domain": 0, "both_ties_in_domain": 0}
        for narrow, wide in combinations(WAITS, 2):
            stats["distinct_wait_pairs"] += 1
            interval = reversal_interval(narrow, wide, t, n)
            exact_tie = fixed_win_probability(wide, t, n) / fixed_win_probability(narrow, t, n)
            linear_tie = Fraction(wide, narrow)
            stats["strict_intervals"] += interval is not None
            stats["exact_ties_in_domain"] += RATIO_DOMAIN[0] <= exact_tie <= RATIO_DOMAIN[1]
            stats["linear_ties_in_domain"] += RATIO_DOMAIN[0] <= linear_tie <= RATIO_DOMAIN[1]
            stats[
                "both_ties_in_domain"
            ] += exact_tie == linear_tie and RATIO_DOMAIN[0] <= exact_tie <= RATIO_DOMAIN[1]
            if full:
                interval_rows.append({
                    "t": t, "k_narrow": narrow, "k_wide": wide,
                    "exact_tie_ratio": str(exact_tie), "linear_tie_ratio": str(linear_tie),
                    "strict_reversal": interval.to_json() if interval else None,
                })
        reversals[str(t)] = stats
    result = {"unknown_pool_n": n, "relative_error_k": errors, "reversal_summary": reversals}
    if full:
        result["intervals_and_ties"] = interval_rows
    return result


@dataclass(frozen=True)
class Case:
    label: str
    hand: tuple[int, ...]
    indicator: int
    narrow_cut: int
    wide_cut: int
    t: int = 17


# Every physical ID, including each red five, has a unique position.
CASES = (
    Case("A", (48, 49, 53, 54, 55, 80, 84, 92, 96, 100, 104, 128, 129, 130), 88, 80, 92),
    Case("B", (8, 12, 20, 53, 54, 60, 61, 64, 65, 68, 69, 120, 121, 122), 13, 8, 20),
    Case("C", (8, 12, 17, 40, 44, 48, 53, 54, 56, 124, 125, 132, 133, 134), 49, 40, 53),
)


def _counts(tiles) -> list[int]:
    counts = [0] * 34
    for tile in tiles:
        counts[tile // 4] += 1
    return counts


def _compact(tiles) -> str:
    from riichienv.convert import tid_to_mpsz

    groups = {suit: [] for suit in "mpsz"}
    for tile in sorted(tiles):
        label = tid_to_mpsz(tile)
        groups[label[-1]].append(label[0])
    return "".join("".join(digits) + suit for suit, digits in groups.items() if digits)


def _layout(case: Case, seed: int) -> list[int]:
    known = set(case.hand) | {case.indicator}
    if len(case.hand) != 14 or len(known) != 15 or not known <= set(range(136)):
        raise ValueError("case must provide fourteen unique physical tiles and a distinct indicator")
    remaining = sorted(set(range(136)) - known)
    Random(seed).shuffle(remaining)
    wall = remaining.copy()
    wall[:0] = case.hand[:13]
    wall.insert(52, case.hand[-1])
    wall.insert(126, case.indicator)
    if sorted(wall) != list(range(136)):
        raise ArithmeticError("wall failed the 136-tile conservation check")
    return wall


def _check_legal_opening(wall: list[int], cuts: tuple[int, int], seed: int) -> None:
    from riichienv import ActionType, RiichiEnv
    from riichienv.convert import tid_to_mjai

    env = RiichiEnv(seed=seed)
    dealt = [[tid_to_mjai(tile) for tile in wall[offset:offset + 13]] for offset in (0, 13, 26, 39)]
    env.apply_event({"type": "start_game", "names": ["East", "South", "West", "North"]})
    env.apply_event({
        "type": "start_kyoku", "tehais": dealt, "oya": 0, "bakaze": "E", "kyoku": 1,
        "honba": 0, "kyotaku": 0, "scores": [25_000] * 4, "dora_marker": tid_to_mjai(wall[126]),
    })
    env.apply_event({"type": "tsumo", "actor": 0, "pai": tid_to_mjai(wall[52])})
    expected = Counter(dealt[0] + [tid_to_mjai(wall[52])])
    if Counter(tid_to_mjai(tile) for tile in env.hands[0]) != expected:
        raise ArithmeticError("RiichiEnv opening hand differs from the witness")
    discard_labels = {tid_to_mjai(action.tile) for action in env.get_observations([0])[0].legal_actions()
                      if action.action_type == ActionType.DISCARD}
    if not {tid_to_mjai(tile) for tile in cuts} <= discard_labels:
        raise ArithmeticError("RiichiEnv does not allow the witness discards")


def _count_and_score(case: Case, cut: int) -> dict:
    from mahjong.constants import EAST
    from mahjong.hand_calculating.hand import HandCalculator
    from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
    from riichienv import calculate_shanten
    from riichienv.convert import tid_to_mpsz

    kept = [tile for tile in case.hand if tile != cut]
    if len(kept) != 13 or calculate_shanten(kept) != 0:
        raise ArithmeticError("RiichiEnv did not confirm a thirteen-tile tenpai")
    known = set(case.hand) | {case.indicator}
    unknown = sorted(set(range(136)) - known)
    # waits and remaining copies again, with the pure-Python shanten of this package
    value, mask = shape_and_waits(bytes(_counts(kept)), 0)
    hand, visible = _counts(kept), _counts((cut, case.indicator))
    waits = {t: 4 - hand[t] - visible[t] for t in range(34) if mask >> t & 1}
    scores = []
    cfg = HandConfig(
        is_tsumo=True, player_wind=EAST, round_wind=EAST, options=OptionalRules(has_aka_dora=True)
    )
    for tile in unknown:
        complete = kept + [tile]
        if calculate_shanten(complete) != -1:
            continue
        result = HandCalculator.estimate_hand_value(
            complete, tile, dora_indicators=[case.indicator], config=cfg
        )
        if result.error:
            raise ArithmeticError(f"waiting draw failed to score: {result.error}")
        scores.append({
            "id_136": tile, "tile": tid_to_mpsz(tile), "points": result.cost["total"], "han": result.han,
            "fu": result.fu, "yaku": [str(yaku) for yaku in result.yaku],
        })
    if value != 0 or waits != dict(Counter(score["id_136"] // 4 for score in scores)):
        raise ArithmeticError("the two shanten calculators disagree on the winning tiles")
    k = len(scores)
    score_mean = Fraction(sum(score["points"] for score in scores), k)
    probability = fixed_win_probability(k, case.t, len(unknown), d=4, live_tiles=69, first_slot=4)
    return {
        "cut": tid_to_mpsz(cut), "cut_136": cut, "kept_hand": _compact(kept), "k": k,
        "points_by_winning_tile": scores, "mean_points": _exact(score_mean),
        "linear_k_times_score": _exact(k * score_mean), "probability": _exact(probability),
        "exact_ev": _exact(probability * score_mean),
        "relative_error": _exact(relative_error(k, case.t, len(unknown))),
    }


def verify_cases() -> list[dict]:
    """Confirm both discards, all legal scores, and exact reversal on each shared study hand."""
    from riichienv.convert import tid_to_mpsz

    cases = []
    for index, case in enumerate(CASES):
        seed = SEED + index
        wall = _layout(case, seed)
        _check_legal_opening(wall, (case.narrow_cut, case.wide_cut), seed)
        narrow = _count_and_score(case, case.narrow_cut)
        wide = _count_and_score(case, case.wide_cut)
        ratio = Fraction(narrow["mean_points"]["fraction"]) / Fraction(wide["mean_points"]["fraction"])
        interval = reversal_interval(narrow["k"], wide["k"], case.t, 121)
        linear_gap = Fraction(
            narrow["linear_k_times_score"]["fraction"]
        ) - Fraction(wide["linear_k_times_score"]["fraction"])
        exact_gap = Fraction(narrow["exact_ev"]["fraction"]) - Fraction(wide["exact_ev"]["fraction"])
        error = max(Fraction(arm["relative_error"]["fraction"]) for arm in (narrow, wide))
        if interval is None or not interval.contains(
            ratio
        ) or not linear_gap < 0 < exact_gap or error <= THRESHOLDS[0]:
            raise ArithmeticError(f"case {case.label} does not certify both strict conditions")
        first_flip = next(t for t in range(1, case.t + 1) if fixed_expected_value(
            narrow["k"], t, 121, Fraction(narrow["mean_points"]["fraction"])
        ) > fixed_expected_value(wide["k"], t, 121, Fraction(wide["mean_points"]["fraction"])))
        cases.append(
            {
                "label": case.label, "hand": _compact(case.hand), "hand_136": case.hand,
                "initial_draw_136": case.hand[-1], "indicator": tid_to_mpsz(case.indicator),
                "indicator_136": case.indicator, "layout_seed": seed,
                "wall_sha256": sha256(bytes(wall)).hexdigest(), "conservation_and_legal_opening_passed": True,
                "t": case.t, "n": 121, "d": 4, "live_tiles_after_first_draw": 69, "first_own_live_slot": 4,
                "narrow": narrow, "wide": wide, "narrow_over_wide_points": _exact(ratio),
                "strict_reversal_interval": interval.to_json(), "first_reversal_t": first_flip,
                "linear_narrow_minus_wide": _exact(linear_gap), "exact_narrow_minus_wide": _exact(exact_gap),
                "error_over_10_percent_margin": _exact(error - THRESHOLDS[0]),
            }
        )
    return cases


def benchmark() -> dict:
    reference = {4: 0.476, 8: 0.732}
    return {
        str(k): {
            "source": published, "exact": _exact(p := fixed_win_probability(k, 18, 122, d=1, live_tiles=70)),
            "absolute_error": abs(float(p) - published),
            "d4_same_fixed_own_slots": fixed_win_probability(k, 18, 122, d=4, live_tiles=70) == p
        } for k,
        published in reference.items()
    }


def _numeric_example() -> dict:
    gaps = {
        t: fixed_expected_value(4, t, 122, 3900) - fixed_expected_value(8, t, 122, 2000) for t in range(1, 19)
    }
    return {
        "hypothetical_waits_and_points": [[4, 3900], [8, 2000]], "n": 122,
        "linear_narrow_minus_wide": 4 * 3900 - 8 * 2000,
        "exact_narrow_minus_wide": {str(t): _exact(gaps[t]) for t in TURNS},
        "exact_tie_t": [t for t, gap in gaps.items() if gap == 0],
        "first_reversal_t": next(t for t, gap in gaps.items() if gap > 0),
        "example_of_the_paper": {
            "waits_and_points": [[4, 5200], [8, 2700]], "draws": 18,
            "linear_narrow_minus_wide": 4 * 5200 - 8 * 2700,
            "exact_narrow_minus_wide": _exact(
                fixed_expected_value(4, 18, 122, 5200) - fixed_expected_value(8, 18, 122, 2700)),
        },
    }


def dp_example() -> dict:
    """Demonstrate locked, flexible and one-shanten shape graphs on one toy pool."""
    classes = ("narrow_only", "shared_wait", "wide_only", "improver", "other")
    counts = (1, 3, 5, 8, 105)

    def stable(shape: str, name: str, points: int, wins: set[int]) -> Action:
        return Action(
            name,
            tuple(
                DrawOutcome(win_points=points) if index in wins else DrawOutcome(next_shapes=(shape,))
                    for index in range(len(classes))
            )
        )

    narrow = stable("narrow", "lock_narrow", 3900, {0, 1})
    wide = stable("wide", "lock_wide", 2000, {1, 2})
    improved = stable("improved", "keep_improved", 3200, {1, 2, 3})
    flexible = Action("allow_improvement", (
        DrawOutcome(win_points=2600), DrawOutcome(win_points=2600), DrawOutcome(next_shapes=("choice",)),
        DrawOutcome(next_shapes=("choice", "improved")), DrawOutcome(next_shapes=("choice",)),
    ))
    one_shanten = Action(
        "draw_for_tenpai",
        tuple(
            DrawOutcome(next_shapes=("narrow", "wide")) if index == 3
                else DrawOutcome(next_shapes=("one_shanten",)) for index in range(len(classes))
        )
    )
    calculator = SoloDP(classes, {"narrow": (narrow,), "wide": (wide,), "improved": (improved,),
                                  "choice": (narrow, wide, flexible), "one_shanten": (one_shanten,)})
    items = {}
    for shape in ("choice", "one_shanten"):
        items[shape] = {}
        for t in TURNS:
            value = calculator.solve(shape, t, counts)
            items[shape][str(t)] = {
                "best": value.best.name,
                "actions": [
                    {
                        "action": row.name, "points": _exact(row.expected_points),
                        "win_probability": _exact(row.win_probability),
                        "post_draw_shapes": row.post_draw_shapes
                    } for row in value.actions
                ],
            }
    return {"model": "declared shape graph and hypothetical points", "classes": classes, "counts": counts,
            "solutions": items, "cache": calculator.cache_info()._asdict()}


def _svg(width: int, height: int, title: str, description: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" '
        'role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{description}</desc>',
        '<style>text{font-family:"Times New Roman",Times,serif;fill:#182944}.muted{fill:#50627a}'
        '.small{font-size:12px}.fine{font-size:13px}</style>',
        f'<rect width="{width}" height="{height}" fill="#f7f9fc"/>'
    ]


def _label(x: float, y: float, value: str, style: str = "") -> str:
    return f'<text x="{x:.2f}" y="{y:.2f}" {style}>{value}</text>'


def write_svg(assets: Path) -> None:
    if not assets.is_dir():
        raise ValueError(f"output directory does not exist: {assets}")
    model = ("One player drawing from the four-player wall (three red fives), win value only; "
             "N = 122 unseen, t own draws")
    chart = _svg(930, 570, "Chance to tsumo within a finite number of draws",
                 "Solid: exact chance. Dashed: winning tiles times the single-tile chance. Fixed draw positions, "
                 "without replacement.")
    chart.extend((_label(62, 48, "Chance to tsumo within a finite number of draws", 'font-size="30" font-weight="650"'),
                  _label(62, 75, model, 'class="fine muted"')))
    x0, y0, w, h = 86, 122, 800, 340
    chart.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="white" stroke="#d6e0eb"/>')
    for mark in range(0, 251, 50):
        yy = y0 + h - h * mark / 250
        color = "#9bb4cb" if mark == 100 else "#e4ebf3"
        chart.append(f'<path d="M{x0} {yy}h{w}" stroke="{color}"/>')
        chart.append(_label(x0 - 12, yy + 4, f"{mark}%", 'class="small muted" text-anchor="end"'))
    for k in range(17):
        xx = x0 + w * k / 16
        chart.append(_label(xx, y0 + h + 22, str(k), 'class="small muted" text-anchor="middle"'))
    chart.append(_label(x0 + w / 2, 511, "Winning tiles still unseen, k", 'class="fine" text-anchor="middle"'))
    colors = ((3, "#087b74"), (9, "#3f57a5"), (18, "#b64d2b"))
    for index, (t, color) in enumerate(colors):
        legend_x = 465 + 110 * index
        chart.append(f'<path d="M{legend_x} 99h25" fill="none" stroke="{color}" stroke-width="3"/>')
        chart.append(_label(legend_x + 33, 103, f"{t} draws", 'class="fine"'))
        for exact in (False, True):
            points = []
            for k in range(17):
                probability = fixed_win_probability(k, t) if exact else k * fixed_win_probability(1, t)
                points.append(f"{x0 + w*k/16:.2f},{y0 + h - h*float(probability)/2.5:.2f}")
            dash = '' if exact else 'stroke-dasharray="7 5" opacity="0.72"'
            chart.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="3" {dash}/>'
            )
    for k in (4, 8):
        p = float(fixed_win_probability(k, 18))
        xx, yy = x0 + w*k/16, y0 + h - h*p/2.5
        chart.append(f'<circle cx="{xx}" cy="{yy}" r="5" fill="white" stroke="#b64d2b" stroke-width="3"/>')
        chart.append(_label(xx + 10, yy - 9, f"{p:.1%}", 'class="fine" font-weight="650"'))
    chart.append(_label(62, 548,
                        "Solid lines are exact; dashed lines are the linear shortcut, which can exceed 100%. "
                        "Other players' draws do not change a given t.", 'class="fine muted"'))
    (assets / "win_probability_curve.svg").write_text("\n".join((*chart, "</svg>")) + "\n", encoding="utf-8")

    heat = _svg(1070, 541, "Relative error of the linear win-rate shortcut",
                "Each cell shows the exact relative error rounded to a percentage; the red outline encloses errors "
                "above 10%.")
    heat.extend((_label(60, 48, "Relative error of the linear win-rate shortcut", 'font-size="30" font-weight="650"'),
                 _label(60, 75, model, 'class="fine muted"'),
                 _label(60, 96, "Columns: winning tiles still unseen, k. Rows: own draws left, t.",
                        'class="small muted"')))
    x0, y0, dx, dy = 128, 130, 54, 46
    palette = ("#e9f1fa", "#fce4db", "#f6b7a7", "#a83e2d")
    cells = {(row, col): relative_error(k, t) for row, t in enumerate(TURNS) for col, k in enumerate(WAITS)}
    for col, k in enumerate(WAITS):
        heat.append(_label(x0 + dx * (col + .5), 113, str(k), 'class="fine" text-anchor="middle"'))
    for row, t in enumerate(TURNS):
        heat.append(_label(x0 - 12, y0 + dy * (row + .59), f"{t} draws", 'class="fine" text-anchor="end"'))
    for (row, col), value in cells.items():
        category = sum(value > threshold for threshold in THRESHOLDS)
        xx, yy = x0 + col*dx, y0 + row*dy
        heat.append(
            f'<rect x="{xx}" y="{yy}" width="{dx}" height="{dy}" fill="{palette[category]}" stroke="#fff"/>'
        )
        font = 'style="fill:#fff"' if category == 3 else ''
        heat.append(
            _label(
                xx + dx/2, yy + dy*.59, f"{float(value):.1%}", f'class="small" text-anchor="middle" {font}'
            )
        )
    for (row, col), value in cells.items():
        if value <= THRESHOLDS[0]:
            continue
        xx, yy = x0 + col*dx, y0 + row*dy
        for adjacent, path in (((row-1, col), f"M{xx} {yy}h{dx}"), ((row+1, col), f"M{xx} {yy+dy}h{dx}"),
                               ((row, col-1), f"M{xx} {yy}v{dy}"), ((row, col+1), f"M{xx+dx} {yy}v{dy}")):
            if cells.get(adjacent, Fraction(0)) <= THRESHOLDS[0]:
                heat.append(f'<path d="{path}" fill="none" stroke="#8d2118" stroke-width="2.5"/>')
    labels = ("≤10%", "10%–25%", "25%–50%", ">50%")
    for index, color in enumerate(palette):
        xx = x0 + index * 130
        heat.append(f'<rect x="{xx}" y="477" width="20" height="15" rx="2" fill="{color}"/>')
        heat.append(_label(xx+28, 489, labels[index], 'class="fine"'))
    heat.append(_label(x0, 521,
                       "The red outline encloses cells whose exact error is above 10%. Percentages are shown to one "
                       "decimal.", 'class="fine muted"'))
    (assets / "linear_error_heatmap.svg").write_text(
        "\n".join((*heat, "</svg>")) + "\n", encoding="utf-8"
    )


def audit(*, full: bool = False) -> dict:
    cases = verify_cases()
    strongest = max(cases, key=lambda case: Fraction(case["error_over_10_percent_margin"]["fraction"]))
    inputs = {"seed": SEED, "t": TURNS, "k": WAITS, "r": ["1", "4"], "n": [122, 121],
              "case_input": [asdict(case) for case in CASES]}
    return {
        "model": "four-player wall with three red fives, one player, win value of a fixed tenpai; fixed draw positions",
        "source": REFERENCE_URL, "benchmark": benchmark(), "numeric_example": _numeric_example(),
        "input_specification": inputs,
        "input_sha256": sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
        "grids": [scan_grid(n, full=full) for n in (122, 121)], "cases": cases, "dp_example": dp_example(),
        "strongest_case": strongest["label"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--assets-dir", type=Path, default=Path("linear_approx"))
    parser.add_argument("--full-grid", action="store_true",
                        help="include every exact continuous-ratio interval and tie")
    args = parser.parse_args()
    args.assets_dir.mkdir(parents=True, exist_ok=True)
    results = audit(full=args.full_grid)
    write_svg(args.assets_dir)
    print(json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
