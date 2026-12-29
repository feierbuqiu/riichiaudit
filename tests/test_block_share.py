"""The share of our reading model's information: scale, weighting of the rooms and the interval over games."""

import numpy as np
import pytest

from riichiaudit.recounts import block_share as S


def room(rng, n=4000, games=200, noise=1.0):
    truth = rng.normal(-3, 1.2, n)
    wait = (rng.random(n) < S.sigmoid(truth)).astype(float)
    rows = {"wait": wait, "score_half": np.ones(n, bool), "base": np.full(n, np.log(wait.mean() / (1 - wait.mean()))),
            "top": truth, "game": np.arange(n) % games}
    return rows, {"noisy": truth + rng.normal(0, noise, n), "nothing": rows["base"].copy()}


def test_scale():
    rng = np.random.default_rng(1)
    out = S.shares({"Jade": room(rng), "Throne": room(rng)})
    assert out["our reading model"] == [100.0, 100.0, 100.0]
    assert out["nothing"] == [0.0, 0.0, 0.0]
    share, low, high = out["noisy"]
    assert low < share < high < 100 and share > 0


def test_rooms_have_equal_weight():
    rng = np.random.default_rng(2)
    large, small = room(rng, n=8000), room(rng, n=800)
    expected = 100 * sum((S.bits(r["base"], r["wait"]) - S.bits(z["noisy"], r["wait"])).mean() for r,
                         z in (large, small)) / sum(
        (S.bits(r["base"], r["wait"]) - S.bits(r["top"], r["wait"])).mean() for r, _ in (large, small))
    assert S.shares({"Jade": large, "Throne": small})["noisy"][0] == pytest.approx(expected, abs=0.06)


def test_no_interval_without_games():
    rng = np.random.default_rng(3)
    rows, z = room(rng)
    del rows["game"]
    assert len(S.shares({"Jade": (rows, z)})["noisy"]) == 1


def test_probabilities_are_bounded():
    assert S.bits(np.array([-50.0]), np.array([1.0]))[0] == pytest.approx(-np.log2(1e-4))
    assert S.bits(np.array([50.0]), np.array([0.0]))[0] == pytest.approx(-np.log2(0.05))
