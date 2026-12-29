"""The calibration of the scoring programs converges for answers of every shape."""

import numpy as np
import pytest

from riichiaudit.benchmark import DATA_DIR
from riichiaudit.benchmark.score import load_answers, load_key
from riichiaudit.calibration import fit_calibration, log_odds, sigmoid


def loss(b, p, y):
    z = b[0] + b[1] * log_odds(p)
    return np.sum(np.logaddexp(0, z) - y * z)


def answers():
    rng = np.random.default_rng(5)
    truth = np.clip(rng.beta(1, 12, 20000), 1e-4, 0.9)
    y = (rng.random(20000) < truth).astype(float)
    zero = rng.random(20000) < 0.3
    return y, {"honest": truth, "overconfident": sigmoid(3 * log_odds(truth)), "many zeros": np.where(zero, 0, truth),
               "yes or no": (truth > 0.1).astype(float), "percentages": 100 * truth, "noise": rng.random(20000)}


@pytest.mark.parametrize("shape", ["honest", "overconfident", "many zeros", "yes or no", "percentages", "noise"])
def test_no_nearby_curve_fits_better(shape):
    y, p = answers()
    b, p = fit_calibration(p[shape], y), p[shape]
    best = loss(b, p, y)
    assert abs(np.sum(sigmoid(b[0] + b[1] * log_odds(p)) - y)) < 1e-3  # the curve keeps the observed rate
    for step in ((0.01, 0), (-0.01, 0), (0, 0.01), (0, -0.01)):
        assert loss(b + step, p, y) >= best


def test_an_overconfident_scale_is_undone():
    y, p = answers()
    stated = np.clip(p["honest"], 0.02, 0.9)  # three times these log-odds stay inside the limits of log_odds()
    plain, strong = fit_calibration(stated, y), fit_calibration(sigmoid(3 * log_odds(stated)), y)
    assert np.allclose(plain, strong * [1, 3], atol=1e-6)


def test_a_constant_answer_gives_the_observed_rate():
    y = np.array([1.0, 0, 0, 0])
    b0, b1 = fit_calibration(np.full(4, 0.5), y)
    assert b1 == 0 and sigmoid(b0) == pytest.approx(0.25)


def test_answers_that_are_not_probabilities_are_refused(tmp_path):
    key = load_key(DATA_DIR)
    first = load_answers(DATA_DIR / "answers" / "rule_table.npz", key)
    for bad in (np.nan, -0.1, 1.5):
        p = first[2].copy()
        p[7, 1] = bad
        np.savez(tmp_path / "mine.npz", q=first[0], kind=first[1], p=p)
        with pytest.raises(ValueError, match="1 values are not probabilities"):
            load_answers(tmp_path / "mine.npz", key, first[:2])
    np.savez(tmp_path / "mine.npz", q=first[0], kind=first[1], p=first[2] + 0.4j)
    with pytest.raises(ValueError, match="not real numbers"):
        load_answers(tmp_path / "mine.npz", key, first[:2])
