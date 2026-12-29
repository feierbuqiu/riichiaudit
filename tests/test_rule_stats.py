"""No conclusion from too few events: one exposed unit with no hit used to come out "significant" (p = 0.003)."""

import numpy as np

from riichiaudit.rules import stats

GAMES = 200


def compare(exposed_games, exposed_hits, exposed_units, base_rate=0.05, seed=1):
    """Exposed units in some games against a control pool of 20 units in each of 200 games, one cell."""
    rng = np.random.default_rng(seed)
    exposed = stats.Tab(np.array(exposed_games), np.zeros(len(exposed_games), int), np.array(exposed_units, float),
                        np.array(exposed_hits, float))
    control = stats.Tab(np.arange(GAMES), np.zeros(GAMES, int), np.full(GAMES, 20.0),
                        rng.binomial(20, base_rate, GAMES).astype(float))
    weights = stats.multiplicities("too-few", GAMES, 1000)
    n_exposed, s_exposed = stats.totals(exposed, 1, GAMES, weights)
    n_control, s_control = stats.totals(control, 1, GAMES, weights)
    result = stats.standardised(n_exposed, s_exposed, n_control, s_control)
    units = float(n_exposed[0, 0])
    return result["delta"][0], result["delta"][1:], dict(units=units, rate=float(result["pE"][0]),
                                                         null_rate=float(result["pC"][0]))


def test_one_unit_without_a_hit_is_not_a_finding():
    obs, star, counts = compare([0], [0], [1])
    out = stats.summarise(obs, star, **counts)
    assert out["p"] is None and out["ci95"] == [None, None] and not out["enough_events"]


def test_a_real_difference_is_still_found():
    games = list(range(100))
    obs, star, counts = compare(games, [1] * 100, [10] * 100)      # 10% against about 5%
    out = stats.summarise(obs, star, **counts)
    assert out["enough_events"] and out["p"] < 0.01 and out["ci95"][0] > 0


def test_no_hits_at_all_can_be_a_finding_with_many_units():
    games = list(range(100))
    obs, star, counts = compare(games, [0] * 100, [10] * 100)      # 0 of 1000 against about 5%
    out = stats.summarise(obs, star, **counts)
    assert out["enough_events"] and out["p"] < 0.01 and out["ci95"][1] < 0


def test_replicates_that_do_not_vary_give_no_p_value():
    assert stats.boot_p(np.full(1000, -0.05)) is None
