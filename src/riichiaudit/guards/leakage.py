"""Refuse covariates that would leak hidden or future information into a model: columns whose names say they hold the
truth (``gt_``), other players' hands (``opp_hand_``) or tiles still to come (``wall_future_``).

    from riichiaudit.guards.leakage import assert_no_gt_leakage
    assert_no_gt_leakage(["turn", "seen_suji"])       # passes
    assert_no_gt_leakage(["turn", "gt_tenpai"])       # ValueError
"""

FORBIDDEN_PREFIXES = ("gt_", "opp_hand_", "wall_future_")


def assert_no_gt_leakage(columns) -> None:
    for name in columns:
        if not isinstance(name, str):
            raise ValueError("Covariate column names must be strings")
        if name.strip().casefold().startswith(FORBIDDEN_PREFIXES):
            raise ValueError(f"Hidden or future covariate rejected: {name}")
