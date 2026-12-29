import math
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from scipy.special import expit

pytest.importorskip("lightgbm")

from riichiaudit.rules.aipw import (
    BOOTSTRAP_REPLICATES,
    COMMON_SUPPORT_BOUNDS,
    N_SPLITS,
    SEED,
    CrossFitResult,
    _PARALLEL_BOOTSTRAP_MIN_GROUPS,
    _cluster_bootstrap,
    cluster_mean_interval,
    continuous_e_value,
    cuda_available,
    fit_crossfit,
    negative_control,
    overlap_diagnostics,
    pseudo_outcomes,
    summarize,
)


TRUE_ATE = 1.65
FEATURES = ("x_skill", "x_state", "wait_shape", "dealer")


def confounded_games():
    rng = np.random.default_rng(SEED)
    n_games = 500
    ids = np.repeat(np.arange(n_games), rng.integers(20, 37, n_games))
    n_rows = ids.size
    x_skill, x_state, noise = rng.normal(size=(3, n_rows))
    shape_code = rng.integers(0, 3, n_rows)
    dealer = rng.random(n_rows) < 0.25
    probability = expit(0.95 * x_skill - 0.7 * x_state + 0.3 * shape_code + 0.35 * dealer)
    treatment = rng.random(n_rows) < probability
    game_intercept, game_effect = rng.normal(size=(2, n_games))
    untreated = (
        2.6 * x_skill - 1.8 * x_state + 0.4 * shape_code + 0.5 * dealer
        + 1.5 * game_intercept[ids] + 0.75 * noise
    )
    y = untreated + treatment * (TRUE_ATE + 2.7 * game_effect[ids])
    shapes = np.array(["two_sided", "gukei", "single"], dtype=object)[shape_code]
    shapes[ids == 0] = "observed_in_one_game"
    shapes[10::71] = None
    public_dealer = pd.array(dealer, dtype="boolean")
    public_dealer[47::301] = pd.NA
    return pd.DataFrame({
        "game_id": [f"game-{index}" for index in ids],
        "x_skill": x_skill, "x_state": x_state, "wait_shape": pd.Categorical(shapes),
        "dealer": public_dealer, "T": treatment, "Y": y,
    })


def fit(table, learner="lightgbm_cpu"):
    return fit_crossfit(table, FEATURES, treatment_col="T", outcome_col="Y", learner=learner, n_jobs=2)


def fixed_predictions(e, *, groups=None, y=None):
    e = np.asarray(e, dtype=float)
    n_rows = e.size
    return CrossFitResult(
        e=e,
        mu0=np.zeros(n_rows),
        mu1=np.zeros(n_rows),
        T=np.arange(n_rows) % 2 == 0,
        Y=np.ones(n_rows) if y is None else np.asarray(y, dtype=float),
        groups=np.arange(n_rows) if groups is None else np.asarray(groups),
        folds=np.zeros(n_rows, dtype=np.int8),
        metadata={},
    )


class CrossFittingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = confounded_games()
        cls.cpu = fit(cls.data)
        cls.result = summarize(cls.cpu, equivalence_margin=0.3)

    def assert_recovers_ate(self, result):
        lower, upper = result["ci95"]
        self.assertLess(lower, TRUE_ATE)
        self.assertGreater(upper, TRUE_ATE)
        self.assertGreater(abs(result["naive_difference"] - TRUE_ATE), 1.0)
        self.assertLess(abs(result["estimate"] - TRUE_ATE), 0.35)
        self.assertLess(abs(result["estimate"] - TRUE_ATE), abs(result["naive_difference"] - TRUE_ATE) / 4)

    def test_groups_and_crossfit_recover_known_ate(self):
        self.assert_recovers_ate(self.result)
        folds_by_game = pd.DataFrame({"game": self.cpu.groups, "fold": self.cpu.folds})
        self.assertTrue((folds_by_game.groupby("game")["fold"].nunique() == 1).all())
        np.testing.assert_array_equal(np.unique(self.cpu.folds), np.arange(N_SPLITS))
        self.assertEqual(self.cpu.metadata["categorical_features"], ["wait_shape"])
        self.assertEqual(self.cpu.metadata["n_splits"], N_SPLITS)
        self.assertEqual(len(self.cpu.metadata["model_timings"]), N_SPLITS * 3)
        for fold in self.cpu.metadata["fold_counts"]:
            self.assertGreater(fold["train_treated"], 0)
            self.assertLess(fold["train_treated"], fold["train_rows"])
            self.assertEqual(fold["train_rows"] + fold["held_out_rows"], self.cpu.Y.size)
        self.assertEqual(self.result["bootstrap_replicates"], BOOTSTRAP_REPLICATES)
        self.assertEqual(self.result["bootstrap_unit"], "game_id")

    def test_cluster_se_exceeds_iid_se_with_within_game_dependence(self):
        scores = pseudo_outcomes(self.cpu)
        iid_se = scores.std(ddof=1) / math.sqrt(scores.size)
        self.assertGreater(self.result["se"], 1.35 * iid_se)

    def test_held_out_labels_cannot_change_their_fold_predictions(self):
        held_out = self.cpu.folds == 2
        changed = self.data.copy()
        changed.loc[held_out, "T"] = ~changed.loc[held_out, "T"]
        changed.loc[held_out, "Y"] += 100
        modified = fit(changed)
        np.testing.assert_array_equal(modified.folds, self.cpu.folds)
        for name in ("e", "mu0", "mu1"):
            np.testing.assert_array_equal(getattr(modified, name)[held_out], getattr(self.cpu, name)[held_out])
            self.assertFalse(np.array_equal(getattr(modified, name)[~held_out], getattr(self.cpu, name)[~held_out]))

    def test_real_learners_expose_actual_device_and_recover_ate(self):
        available = cuda_available()
        if available:
            accelerated = fit(pa.Table.from_pandas(self.data), "xgboost_cuda")
            xgb_cpu = fit(self.data, "xgboost_cpu")
            for fitted in (accelerated, xgb_cpu):
                np.testing.assert_array_equal(fitted.folds, self.cpu.folds)
                result = summarize(fitted)
                self.assert_recovers_ate(result)
                self.assertLess(abs(result["estimate"] - self.result["estimate"]), 0.20)
            self.assertEqual(xgb_cpu.metadata["learner"], "xgboost_cpu")
            self.assertEqual(xgb_cpu.metadata["device"], "cpu")
            self.assertEqual(accelerated.metadata["learner"], "xgboost_cuda")
            automatic = fit(self.data, "auto")
            self.assertEqual(automatic.metadata["learner"], "xgboost_cuda")
            for key in ("folds", "e", "mu0", "mu1"):
                np.testing.assert_array_equal(getattr(automatic, key), getattr(accelerated, key))
            for model in accelerated.metadata["model_timings"]:
                self.assertTrue(model["effective_device"].startswith("cuda"))
                self.assertIn("gpu", model["updater"])
        else:
            fallback = fit(self.data, "auto")
            self.assertEqual(fallback.metadata["requested_learner"], "auto")
            self.assertEqual(fallback.metadata["learner"], "lightgbm_cpu")
            self.assertEqual(fallback.metadata["effective_device"], "cpu")
            self.assert_recovers_ate(summarize(fallback))
            with self.assertRaisesRegex(RuntimeError, "CUDA-enabled XGBoost"):
                fit(self.data, "xgboost_cuda")

    def test_fixed_seed_repeats_on_arrow_and_pandas(self):
        arrow = pa.Table.from_pandas(self.data, preserve_index=False).replace_schema_metadata(None)
        repeated = fit(arrow)
        for key in ("folds", "e", "mu0", "mu1", "T", "Y", "groups"):
            np.testing.assert_array_equal(getattr(repeated, key), getattr(self.cpu, key))
        summary = summarize(repeated, equivalence_margin=0.3)
        for key in ("estimate", "ci95", "ci90", "se", "p_value", "tost_p_lower", "tost_p_upper", "e_value"):
            self.assertEqual(summary[key], self.result[key])

    def test_extreme_propensity_flag_on_separated_treatments(self):
        data = self.data.assign(T=self.data["x_skill"] > 0)
        fitted = fit(data)
        result = summarize(fitted)
        self.assertGreater(result["extreme_ps_ratio"], 0.20)
        self.assertTrue(result["overlap_failed"])
        self.assertEqual(result["n_used"], len(data))
        self.assertEqual(result["extreme_ps_ratio"], np.mean((fitted.e < 0.05) | (fitted.e > 0.95)))

    def test_placebo_refits_and_covers_zero_with_game_assignment(self):
        result = negative_control(
            self.data, FEATURES, treatment_col="T", outcome_col="Y", learner="lightgbm_cpu",
            n_jobs=2, ps_trim=COMMON_SUPPORT_BOUNDS,
        )
        self.assertTrue(result["covers_zero"])
        self.assertLess(result["ci95"][0], 0)
        self.assertGreater(result["ci95"][1], 0)
        self.assertEqual(result["placebo_treated_games"], 250)
        self.assertEqual(result["placebo_control_games"], 250)
        self.assertNotEqual(result["n_treated"], self.result["n_treated"])


class InputAndInferenceTests(unittest.TestCase):
    def test_hidden_future_action_and_label_features_fail_at_the_entry(self):
        for name in ("gt_wait", " OPP_HAND_0", "wall_future_ura", "Action_tile", "T", "Y", "game_id"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                fit_crossfit(None, [name], treatment_col="T", outcome_col="Y")

    def test_non_identified_fit_and_slices_fail_explicitly(self):
        data = pd.DataFrame({"game_id": [1, 1, 2, 3], "x": [1, 2, 3, 4], "T": [0, 1, 0, 1], "Y": [1, 2, 3, 4]})
        with self.assertRaisesRegex(ValueError, "at least 5"):
            fit_crossfit(data, ["x"], treatment_col="T", outcome_col="Y")
        one_arm_fold = pd.concat([data.assign(game_id=1), data.assign(game_id=2, T=0),
                                  data.assign(game_id=3, T=0), data.assign(game_id=4, T=0),
                                  data.assign(game_id=5, T=0)], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "requires both treatment arms"):
            fit_crossfit(one_arm_fold, ["x"], treatment_col="T", outcome_col="Y")
        fitted = fixed_predictions([0.5] * 4, groups=[0, 0, 1, 1])
        with self.assertRaisesRegex(ValueError, "both treatment arms"):
            summarize(fitted, mask=[True, False, True, False])
        with self.assertRaisesRegex(ValueError, "at least two retained games"):
            summarize(fitted, mask=[True, True, False, False])
        with self.assertRaisesRegex(ValueError, "boolean array"):
            summarize(fitted, mask=[1, 0, 1, 0])
        with self.assertRaisesRegex(ValueError, "clip"):
            summarize(fitted, ps_clip=(0.0, 0.9))

    def test_trim_and_clip_preserve_raw_masked_overlap_denominator(self):
        fitted = fixed_predictions([0.0, 0.06, 0.10, 0.90, 0.95, 1.0, 0.50, 0.01])
        domain = np.array([True, True, True, True, True, True, False, False])
        stats = summarize(fitted, mask=domain, ps_trim=(0.10, 0.90), ps_clip=(0.2, 0.8))
        self.assertEqual(stats["n_input"], 6)
        self.assertEqual(stats["n_used"], 2)
        self.assertAlmostEqual(stats["extreme_ps_ratio"], 2 / 6)
        self.assertAlmostEqual(stats["common_support_ratio"], 2 / 6)
        self.assertTrue(stats["overlap_failed"])
        self.assertEqual(stats["ps_trim"], (0.1, 0.9))
        self.assertEqual(stats["ps_clip"], (0.2, 0.8))
        np.testing.assert_allclose(
            pseudo_outcomes(fitted, mask=domain, ps_trim=(0.10, 0.90), ps_clip=(0.2, 0.8)),
            [np.nan, np.nan, 5.0, -5.0, np.nan, np.nan, np.nan, np.nan],
        )
        with self.assertRaisesRegex(ValueError, "undefined"):
            pseudo_outcomes(fitted, ps_clip=None)
        exactly_twenty_percent = overlap_diagnostics(fixed_predictions([0.0, 0.05, 0.10, 0.90, 0.95]))
        self.assertEqual(exactly_twenty_percent["extreme_ps_ratio"], 0.20)
        self.assertFalse(exactly_twenty_percent["overlap_failed"])

    def test_bootstrap_weights_complete_games_by_retained_row_count(self):
        groups = np.array([0, 0, 0, 1, 1, 2])
        fitted = fixed_predictions([0.5] * groups.size, groups=groups, y=[1, -2, 1, 2, 1, -4])
        scores = pseudo_outcomes(fitted)
        rng = np.random.Generator(np.random.SFC64(SEED))
        cluster_draws = rng.integers(3, size=(BOOTSTRAP_REPLICATES, 3), dtype=np.int32)
        bootstrap = np.array([
            np.concatenate([scores[groups == group] for group in draw]).mean() for draw in cluster_draws
        ])
        result = summarize(fitted, equivalence_margin=3.0)
        self.assertAlmostEqual(result["estimate"], scores.mean())
        self.assertAlmostEqual(result["se"], bootstrap.std(ddof=1))
        np.testing.assert_allclose(result["ci95"], np.quantile(bootstrap, [0.025, 0.975]))
        np.testing.assert_allclose(result["ci90"], np.quantile(bootstrap, [0.05, 0.95]))
        self.assertAlmostEqual(result["tost_p_lower"], (1 + (bootstrap <= -3).sum()) / 1001)
        self.assertAlmostEqual(result["tost_p_upper"], (1 + (bootstrap >= 3).sum()) / 1001)
        self.assertAlmostEqual(result["p_value"], 2 * (1 + (bootstrap <= 0).sum()) / 1001)
        self.assertFalse(result["equivalent"])
        self.assertTrue(summarize(fitted, equivalence_margin=10.0)["equivalent"])
        paired = cluster_mean_interval(scores, groups)
        for key in ("estimate", "ci95", "ci90", "se", "n_groups"):
            self.assertEqual(paired[key], result[key])
        with self.assertRaisesRegex(ValueError, "Game IDs"):
            cluster_mean_interval(scores, [0, 0, 0, 1, None, 2])

    def test_parallel_bootstrap_preserves_the_serial_sequence_with_unequal_games(self):
        # An odd cluster count also exercises the generator's cached 32-bit draw.
        games = _PARALLEL_BOOTSTRAP_MIN_GROUPS + 1
        counts = 1 + np.arange(games, dtype=np.int64) % 7
        counts[0] = 256
        sums = np.random.default_rng(SEED).normal(size=games) * counts
        rng = np.random.Generator(np.random.SFC64(SEED))
        previous_batch_size = max(1, 500_000 // games)
        previous = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
        for start in range(0, previous.size, previous_batch_size):
            expected = previous[start:start + previous_batch_size]
            indices = rng.integers(games, size=(expected.size, games), dtype=np.int32)
            expected[:] = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
        for _ in range(2):
            np.testing.assert_array_equal(_cluster_bootstrap(sums, counts, SEED), previous)

    def test_continuous_e_value_matches_risk_ratio_and_ci_bound(self):
        rr = math.exp(0.91 * 0.5)
        point = rr + math.sqrt(rr * (rr - 1))
        positive = continuous_e_value(2.0, (1.0, 3.0), 4.0)
        negative = continuous_e_value(-2.0, (-3.0, -1.0), 4.0)
        self.assertAlmostEqual(positive["estimate"], point)
        self.assertAlmostEqual(positive["estimate"], negative["estimate"])
        self.assertAlmostEqual(positive["ci95"], negative["ci95"])
        self.assertEqual(continuous_e_value(2.0, (-1.0, 3.0), 4.0)["ci95"], 1.0)
        self.assertIsNone(continuous_e_value(0.0, (0.0, 0.0), 0.0)["estimate"])


if __name__ == "__main__":
    unittest.main()
