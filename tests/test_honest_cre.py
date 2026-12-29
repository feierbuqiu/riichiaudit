"""Tests of the two-stage honest-split rule ensemble (``riichiaudit.rules.honest_cre``).

The statistical tests against statsmodels need it; the tree tests need xgboost.  The two synthetic validations (a
planted two-layer boundary is recovered, data without heterogeneity give few false positives) run with fewer
repetitions unless CRE_FULL=1 is set.
"""

from __future__ import annotations

import hashlib
import json
import os
import unittest

import numpy as np
import pandas as pd

from riichiaudit.rules import honest_cre as H

try:
    import xgboost  # noqa: F401

    HAVE_XGB = True
except Exception:  # pragma: no cover
    HAVE_XGB = False
FULL = os.environ.get("CRE_FULL") == "1"
KINDS = {"x1": "num", "x2": "bool", "x3": "num", "x4": "cat", "x5": "num", "x6": "bool", "x7": "num"}
N_NULL_REPS = 200 if FULL else 20
N_RECOVERY_REPS = 40 if FULL else 6


def make_data(n_clusters=1200, per_cluster=8, seed=0, mode="two_layer", effect=3.0, noise_sd=10.0, cluster_sd=3.0):
    """Individual effect pseudo outcomes with a known boundary.

    two_layer:  tau = +effect where x1 <= 3 (S+), -effect where x1 >= 4 and x2 (S-), 0 elsewhere.
    null_zero:  tau = 0 everywhere.   null_const: tau = +2 everywhere (no heterogeneity).
    """
    rng = np.random.default_rng(seed)
    cl = np.repeat(np.arange(n_clusters), per_cluster)
    n = cl.size
    df = pd.DataFrame({
        "x1": rng.integers(0, 10, n), "x2": rng.integers(0, 2, n).astype(bool), "x3": rng.integers(0, 10, n),
        "x4": rng.choice(["a", "b", "c"], n), "x5": rng.normal(size=n), "x6": rng.integers(0, 2, n).astype(bool),
        "x7": rng.integers(0, 20, n).astype(float),
    })
    tau = np.zeros(n)
    if mode == "two_layer":
        tau[(df.x1 <= 3).to_numpy()] = effect
        tau[((df.x1 >= 4) & df.x2).to_numpy()] = -effect
    elif mode == "null_const":
        tau[:] = 2.0
    y = tau + rng.normal(0, cluster_sd, n_clusters)[cl] + rng.normal(0, noise_sd, n)
    ids = np.array([f"g{c:06d}" for c in cl], dtype=object)
    return df, y, ids


def small_cfg(**kw):
    base = dict(size_class="test", min_support_frac=0.05, min_support_abs=30, n_trees=30, n_subsamples=50, n_blocks=40)
    base.update(kw)
    return H.CREConfig(**base)


class SplitTests(unittest.TestCase):
    def test_split_is_deterministic_disjoint_and_balanced(self):
        ids = [f"game{i:07d}" for i in range(20000)]
        a = H.assign_split(ids)
        b = H.assign_split(ids)
        self.assertTrue(np.array_equal(a, b))
        arr = np.array(ids, dtype=object)
        dig = H.split_digest(arr[~a], arr[a])
        self.assertTrue(dig["disjoint"])
        self.assertEqual(dig["n_discovery_clusters"] + dig["n_inference_clusters"], len(ids))
        self.assertLess(abs(a.mean() - 0.5), 0.02)

    def test_overlap_is_refused(self):
        with self.assertRaises(AssertionError):
            H.split_digest(["a", "b"], ["b", "c"])

    def test_rows_of_one_cluster_stay_together(self):
        ids = np.repeat([f"g{i}" for i in range(500)], 7)
        flag = H.assign_split(ids)
        for g in range(500):
            seg = flag[g * 7:(g + 1) * 7]
            self.assertTrue(seg.all() or (~seg).all())

    def test_different_salt_changes_the_assignment_and_differs_from_reading_rule(self):
        ids = [f"game{i:07d}" for i in range(20000)]
        a = H.assign_split(ids)
        b = H.assign_split(ids, salt="another salt")
        self.assertLess(abs(float(np.mean(a == b)) - 0.5), 0.02)
        reading = np.array([int(hashlib.sha256(g.encode()).hexdigest()[:8], 16) % 2 == 1 for g in ids])
        self.assertLess(abs(float(np.mean(a == reading)) - 0.5), 0.02)


class HolmTests(unittest.TestCase):
    def test_known_values(self):
        # sorted: 0.001 -> 4*0.001 = 0.004; 0.02 -> 3*0.02 = 0.06; 0.04 -> max(0.06, 2*0.04) = 0.08; 0.3 -> 0.3
        p = np.array([0.001, 0.04, 0.02, 0.3])
        r = H.holm_stepdown(p, 0.05)
        self.assertTrue(np.allclose(r["p_adjusted"], [0.004, 0.08, 0.06, 0.3]))
        self.assertEqual(list(r["reject"]), [True, False, False, False])
        self.assertEqual(list(r["multiplier"]), [4.0, 3.0, 3.0, 3.0])

    def test_interval_excludes_zero_exactly_for_rejected(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            m = int(rng.integers(1, 9))
            est = rng.normal(0, 1.5, m)
            se = rng.uniform(0.2, 1.0, m)
            df = rng.integers(5, 400, m).astype(float)
            from scipy import stats

            p = 2 * stats.t.sf(np.abs(est / se), df)
            h = H.holm_stepdown(p, 0.05)
            for i in range(m):
                lo, hi = H._t_interval(est[i], se[i], df[i], 0.05 / h["multiplier"][i])
                self.assertEqual(bool(h["reject"][i]), not (lo <= 0.0 <= hi), msg=f"{p[i]} {h['multiplier'][i]}")

    def test_adjusted_p_never_below_raw(self):
        p = np.random.default_rng(2).uniform(0, 1, 20)
        h = H.holm_stepdown(p, 0.05)
        self.assertTrue(np.all(h["p_adjusted"] >= p - 1e-12))
        self.assertTrue(np.all(h["p_adjusted"] <= 1.0))


class ClusterRobustTests(unittest.TestCase):
    def test_standard_errors_match_statsmodels(self):
        import statsmodels.api as sm

        rng = np.random.default_rng(3)
        G, per = 150, 9
        cl = np.repeat(np.arange(G), per)
        n = cl.size
        X = np.column_stack([np.ones(n), (rng.random(n) < 0.3).astype(float), (rng.random(n) < 0.5).astype(float)])
        y = 1.0 + 0.5 * X[:, 1] + rng.normal(size=G)[cl] + rng.normal(size=n)
        mine = H.cluster_ols(X, y, cl, G)
        ref = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": cl, "use_correction": True})
        self.assertTrue(np.allclose(mine["beta"], ref.params))
        self.assertTrue(np.allclose(mine["se"], ref.bse, rtol=1e-8))

    def test_cluster_mean_matches_intercept_only_model(self):
        rng = np.random.default_rng(4)
        G, per = 80, 6
        cl = np.repeat(np.arange(G), per)
        y = rng.normal(size=cl.size) + rng.normal(size=G)[cl]
        m = H.cluster_mean(y, None, cl, G)
        fit = H.cluster_ols(np.ones((cl.size, 1)), y, cl, G)
        self.assertAlmostEqual(m["mean"], float(fit["beta"][0]), places=10)
        self.assertAlmostEqual(m["se"], float(fit["se"][0]), places=10)


class RuleTests(unittest.TestCase):
    def test_canonical_rule_merges_and_rejects_contradictions(self):
        r = H.canonical_rule([(0, ">=", 3.0), (0, ">=", 5.0), (1, "<", 2.0)])
        self.assertEqual(r, ((0, ">=", 5.0), (1, "<", 2.0)))
        self.assertIsNone(H.canonical_rule([(0, ">=", 5.0), (0, "<", 5.0)]))
        self.assertIsNone(H.canonical_rule([(0, ">=", 1.0), (1, ">=", 1.0), (2, ">=", 1.0), (3, ">=", 1.0)]))

    def test_atoms_are_false_on_missing_values(self):
        X = np.array([[1.0], [np.nan], [7.0]], dtype=np.float32)
        self.assertEqual(list(H.atom_mask(X, (0, ">=", 5.0))), [False, False, True])
        self.assertEqual(list(H.atom_mask(X, (0, "<", 5.0))), [True, False, False])

    def test_rule_matrix_matches_direct_evaluation(self):
        rng = np.random.default_rng(5)
        X = rng.integers(0, 6, (500, 4)).astype(np.float32)
        rules = [((0, ">=", 3.0),), ((1, "<", 2.0), (2, ">=", 1.0)), ((0, ">=", 2.0), (0, "<", 5.0), (3, ">=", 4.0))]
        M = H.rule_matrix(X, rules)
        self.assertTrue(np.array_equal(M[:, 0], X[:, 0] >= 3))
        self.assertTrue(np.array_equal(M[:, 1], (X[:, 1] < 2) & (X[:, 2] >= 1)))
        self.assertTrue(np.array_equal(M[:, 2], (X[:, 0] >= 2) & (X[:, 0] < 5) & (X[:, 3] >= 4)))

    def test_size_class_thresholds(self):
        self.assertEqual(H.size_class_for(4999), "small")
        self.assertEqual(H.size_class_for(5000), "medium")
        self.assertEqual(H.size_class_for(100000), "large")
        self.assertEqual(H.preset_config("large").min_support(1_000_000), 3000)
        self.assertEqual(H.preset_config("small").min_support(600), 30)


class EncoderTests(unittest.TestCase):
    def test_levels_nulls_and_constants(self):
        df = pd.DataFrame({
            "num": [1, 2, 3, None, 5, 6] * 20,
            "flag": [True, False, None, True, True, False] * 20,
            "cat": ["a", "b", "b", None, "a", "c"] * 20,
            "const": [7] * 120,
            "rare": ["x"] + ["y"] * 119,
        })
        kinds = {"num": "num", "flag": "bool", "cat": "cat", "const": "num", "rare": "cat"}
        enc = H.Encoder.fit(df, kinds, min_level_count=10)
        names = enc.names
        self.assertIn("num", names)
        self.assertIn("num=missing", names)
        self.assertNotIn("const", names)
        self.assertFalse(any(n.startswith("rare=x") for n in names))
        X = enc.transform(df)
        self.assertEqual(X.shape, (120, len(names)))
        j = names.index("num")
        self.assertTrue(np.isnan(X[3, j]) and X[0, j] == 1.0)
        self.assertEqual(float(X[3, names.index("num=missing")]), 1.0)
        self.assertEqual(float(X[0, names.index("flag=true")]), 1.0)
        self.assertEqual(float(X[2, names.index("flag=missing")]), 1.0)
        self.assertEqual(float(X[1, names.index("cat=b")]), 1.0)


class BlockStatisticsTests(unittest.TestCase):
    def test_block_sums_equal_direct_computation(self):
        rng = np.random.default_rng(6)
        n = 3000
        cl = rng.integers(0, 300, n)
        X = rng.integers(0, 8, (n, 5)).astype(np.float32)
        y = rng.normal(size=n)
        rules = [((0, ">=", 4.0),), ((1, "<", 3.0), (2, ">=", 2.0)), ((3, ">=", 5.0),)]
        codes, uniques = pd.factorize(pd.Series(cl).astype(str), sort=False)
        bs = H.compute_block_stats(X, y, np.asarray(codes), uniques, rules, 20)
        M = H.rule_matrix(X, rules).astype(np.float64)
        G, sx, sxy, sy, nn = bs.totals()
        self.assertTrue(np.allclose(G, M.T @ M))
        self.assertTrue(np.allclose(sx, M.sum(0)))
        self.assertTrue(np.allclose(sxy, M.T @ y))
        self.assertAlmostEqual(sy, float(y.sum()), places=8)
        self.assertEqual(nn, n)


class DisciplineTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_XGB, "needs xgboost")
    def test_discovery_does_not_depend_on_inference_half_outcomes(self):
        df, y, ids = make_data(n_clusters=500, seed=11)
        enc = H.Encoder.fit(df, KINDS, 30)
        X = enc.transform(df)
        cfg = small_cfg()
        a = H.run_honest_cre(X, y, ids, cfg, enc.specs, seed=5, nthread=4)
        is_inf = H.assign_split(ids)
        y2 = y.copy()
        y2[is_inf] = np.random.default_rng(99).normal(0, 50, is_inf.sum())
        b = H.run_honest_cre(X, y2, ids, cfg, enc.specs, seed=5, nthread=4)
        ra = [H.rule_key(c.rule) for c in a["discovery"].candidates]
        rb = [H.rule_key(c.rule) for c in b["discovery"].candidates]
        self.assertEqual(ra, rb)
        self.assertEqual(a["split"]["split_sha256"], b["split"]["split_sha256"])

    @unittest.skipUnless(HAVE_XGB, "needs xgboost")
    def test_trees_are_at_most_three_deep_and_rules_at_most_three_conditions(self):
        df, y, ids = make_data(n_clusters=400, seed=12)
        enc = H.Encoder.fit(df, KINDS, 30)
        X = enc.transform(df)
        cfg = small_cfg()
        booster = H.fit_tree_ensemble(X, y, cfg, X.shape[0], 3, 4)
        depth = 0
        for js in booster.get_dump(dump_format="json"):
            stack = [(json.loads(js), 0)]
            while stack:
                node, d = stack.pop()
                depth = max(depth, d)
                for ch in node.get("children", []):
                    stack.append((ch, d + 1))
        self.assertLessEqual(depth, 3)
        rules = H.extract_rules(booster, H._cut_values(X))
        self.assertTrue(rules)
        self.assertTrue(all(1 <= len(r) <= 3 for r in rules))


def region_union(M, cells, which):
    n = M.shape[0]
    mask = np.zeros(n, dtype=bool)
    for c in cells:
        if c["region"] != which:
            continue
        m = np.ones(n, dtype=bool)
        if c["in_rules"]:
            m &= M[:, c["in_rules"]].all(axis=1)
        if c["out_rules"]:
            m &= ~M[:, c["out_rules"]].any(axis=1)
        mask |= m
    return mask


def jaccard(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def one_replicate(seed, mode, effect):
    df, y, ids = make_data(seed=seed, mode=mode, effect=effect, n_clusters=1200 if mode == "two_layer" else 600)
    enc = H.Encoder.fit(df, KINDS, 30)
    X = enc.transform(df)
    cfg = small_cfg()
    out = H.run_honest_cre(X, y, ids, cfg, enc.specs, seed=seed + 7, nthread=4)
    inf = out["inference"]
    is_inf = H.assign_split(ids)
    res = {"n_candidates": len(out["discovery"].candidates), "n_passed": len(inf.passed)}
    if mode == "two_layer":
        Xi = X[is_inf]
        dfi = df[is_inf]
        cands = out["discovery"].candidates
        M = H.rule_matrix(Xi, [c.rule for c in cands]) if cands else np.zeros((Xi.shape[0], 0), bool)
        truth_pos = (dfi.x1 <= 3).to_numpy()
        truth_neg = ((dfi.x1 >= 4) & dfi.x2).to_numpy()
        # region level: union of positive / negative cells against the true S+ / S-
        pos = region_union(M, inf.cells, "positive") if inf.cells else np.zeros(Xi.shape[0], bool)
        neg = region_union(M, inf.cells, "negative") if inf.cells else np.zeros(Xi.shape[0], bool)
        res["jaccard_positive"] = jaccard(pos, truth_pos)
        res["jaccard_negative"] = jaccard(neg, truth_neg)
        res["region_recovered"] = bool(res["jaccard_positive"] >= 0.9 and res["jaccard_negative"] >= 0.9)
        # rule level: both true boundaries (x1>=4 and x1>=4 & x2) appear as passed rules with a negative additional
        # effect
        alpha = {r["candidate_index"]: r["additional_effect"] for r in inf.rules}
        layer1, layer2 = ~truth_pos, truth_neg
        f1 = any(jaccard(M[:, k], layer1) >= 0.95 and alpha[k] < 0 for k in inf.passed)
        f2 = any(jaccard(M[:, k], layer2) >= 0.95 and alpha[k] < 0 for k in inf.passed)
        res["rule_recovered"] = bool(f1 and f2)
        # near-null cells that were labelled positive or negative
        tau = effect * truth_pos - effect * truth_neg
        n_null = n_flag = 0
        for c in inf.cells:
            m = np.ones(Xi.shape[0], dtype=bool)
            if c["in_rules"]:
                m &= M[:, c["in_rules"]].all(axis=1)
            if c["out_rules"]:
                m &= ~M[:, c["out_rules"]].any(axis=1)
            if m.any() and abs(float(tau[m].mean())) < 0.3 * effect:
                n_null += 1
                n_flag += int(c["region"] in ("positive", "negative"))
        res["n_null_cells"], res["n_null_cells_flagged"] = n_null, n_flag
    return res


@unittest.skipUnless(HAVE_XGB, "needs xgboost")
class SyntheticValidationTests(unittest.TestCase):
    def test_planted_two_layer_boundary_is_recovered(self):
        """Both planted rules are found exactly in about nine of ten repetitions (72 of 80 on two platforms, whose
        versions of xgboost draw different subsamples); the others place one of the cuts a step away from its true
        value.  Six repetitions can therefore not be asked to reach 90%."""
        rows = [one_replicate(1000 + r, "two_layer", 3.0) for r in range(N_RECOVERY_REPS)]
        rule_rate = float(np.mean([r["rule_recovered"] for r in rows]))
        region_rate = float(np.mean([r["region_recovered"] for r in rows]))
        weak = [one_replicate(2000 + r, "two_layer", 1.5) for r in range(N_RECOVERY_REPS)]
        n_null = sum(r["n_null_cells"] for r in rows + weak)
        n_flag = sum(r["n_null_cells_flagged"] for r in rows + weak)
        self.assertGreaterEqual(rule_rate, 0.8 if FULL else 4 / 6)
        self.assertGreaterEqual(region_rate, 0.8)
        self.assertLessEqual(n_flag / max(n_null, 1), 0.15)

    def test_false_positive_rate_without_heterogeneity(self):
        for mode in ("null_zero", "null_const"):
            rows = [one_replicate(5000 + r, mode, 0.0) for r in range(N_NULL_REPS)]
            any_pass = float(np.mean([r["n_passed"] > 0 for r in rows]))
            self.assertLessEqual(any_pass, 0.10, msg=f"{mode}: {any_pass}")


if __name__ == "__main__":
    unittest.main()
