"""How many seeds does a confirmation run need?

    python -m riichiaudit.guards.blind_budget --primary-sd90 40 --gap-sd90 30 --seconds 20 --threshold 10

The plan is made from the spread of a pilot run alone, so that whoever plans does not learn which side is ahead:
``estimate`` subtracts the averages before anything else and reports only the spreads (upper 90% bounds), the seeds
needed and the hours they take.  A row of pilot data is the average of one seed over the four seat rotations.
``--threshold`` is the smallest effect worth finding, in the unit of the data.

With one effect to show (``--mode primary``) the power is 0.80.  With two (``joint``) each is given 0.90, so that both
together have at least 0.80.  The tests are two-sided at 1%, divided between the two effects in ``joint``.  Exit status
2 when the budget (``--cap`` seeds, ``--hours``) is too small.
"""

from __future__ import annotations

import argparse
import json
import math
from statistics import NormalDist

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def limits(n, mode):
    require(mode in ("primary", "joint"), "mode")
    z = NormalDist().inv_cdf
    return math.sqrt(n) / ((z(.995) + z(.80)) if mode == "primary" else (z(.9975) + z(.90)))


def estimate(seed_diffs, seconds, mode="joint", size=10, cap=1200, hours=8) -> dict:
    """``seed_diffs``: [seeds, 2] pilot values of the two effects; ``seconds``: time per seed; ``size``: the smallest
    effect worth finding; ``cap`` and ``hours``: the budget."""
    x = np.asarray(seed_diffs, dtype=float)
    require(x.ndim == 2 and x.shape[1] == 2 and len(x) >= 64 and np.isfinite(x).all(),
            "need 64 or more independent seed rows with two finite effects")
    require(all(math.isfinite(a) and a > 0 for a in (size, cap, hours, seconds)) and int(cap) == cap, "positive budget")
    require(mode in ("primary", "joint"), "invalid mode")
    x = x - x.mean(0)
    require(np.all(x.std(0) > 0), "zero variance needs review")
    rng = np.random.default_rng(20261223)
    boot = np.vstack([np.std(x[rng.integers(0, len(x), (100, len(x)))], 1, ddof=1) for _ in range(40)])
    upper = np.quantile(boot, .90, axis=0)
    bound = max(upper) if mode == "joint" else upper[0]
    need = math.ceil((bound / size / limits(1, mode)) ** 2)
    maximum = min(int(cap), math.floor(hours * 3600 / seconds))
    return {"pilot_seeds": len(x), "scale90": [float(v) for v in upper], "threshold": size, "mode": mode,
            "confirm_seeds_needed": need, "confirm_ceiling": maximum, "hours_for_confirm": need * seconds / 3600,
            "suggested_action": "CONSIDER_ONLY" if maximum >= need else "HOLD"}


def main(argv=None):
    p = argparse.ArgumentParser(description="Does not run any tables.  Supply blinded summary values, no game files.")
    p.add_argument("--primary-sd90", type=float, required=True)
    p.add_argument("--gap-sd90", type=float, required=True)
    p.add_argument("--seconds", type=float, required=True, help="time per seed")
    p.add_argument("--threshold", type=float, default=10.)
    p.add_argument("--cap", type=int, default=1200)
    p.add_argument("--hours", type=float, default=8.)
    p.add_argument("--mode", choices=["joint", "primary"], default="joint")
    a = p.parse_args(argv)
    require(all(math.isfinite(x) and x > 0 for x in (a.primary_sd90, a.gap_sd90, a.seconds, a.threshold, a.cap,
                                                     a.hours)), "positive inputs")
    bound = a.primary_sd90 if a.mode == "primary" else max(a.primary_sd90, a.gap_sd90)
    n = math.ceil((bound / a.threshold / limits(1, a.mode)) ** 2)
    print(json.dumps({"seeds_required": n, "projected_wall_hours": n * a.seconds / 3600, "cap": a.cap,
                      "hours": a.hours, "mode": a.mode, "scope": "planning only"}, indent=2))
    if n > a.cap or n * a.seconds / 3600 > a.hours:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
