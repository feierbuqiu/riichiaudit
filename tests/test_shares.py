"""The shares of information of the public benchmark, computed a second time without the functions of the scorer."""

import numpy as np
import pytest

sm = pytest.importorskip("statsmodels.api")

from riichiaudit.benchmark import DATA_DIR  # noqa: E402
from riichiaudit.benchmark.score import information_shares, load_answers, load_key  # noqa: E402

MODELS = ("rule_table", "combinations_only", "counting_model", "our_reader")


def independent_shares():
    with np.load(DATA_DIR / "key.npz") as z:
        key = {k: z[k] for k in z.files}
    with np.load(DATA_DIR / "answers" / "rule_table.npz") as z:
        q, tile = z["q"].astype(int), z["kind"].astype(int)
    answers = {name: np.load(DATA_DIR / "answers" / f"{name}.npz")["p"] for name in MODELS}
    day = key["day"][q].astype(int)
    first_day = day.min()
    out = {}
    for group, asked_bit in (("riichi", 1), ("open_early", 2), ("open_late", 4)):
        cells = {"fit": [], "score": []}
        for r in range(3):
            state = key["ost"][q, r].astype(int)
            cuts = key["cuts"][q, r].astype(int)
            opened = (state % 2 == 0) & (state // 2 > 0)
            member = {"riichi": state % 2 == 1, "open_early": opened & (cuts <= 6),
                      "open_late": opened & (cuts > 6)}[group]
            live = np.bitwise_and(key["gen"][q, tile].astype(int), 1 << r) == 0
            member = member & live & (key["kinds"][q].astype(int) & asked_bit > 0)
            truth = key["truth"][q, r, tile].astype(float)
            game = key["game"][q]
            family = key["family"][q, r]
            for part, mask in (("fit", member & (day == first_day)), ("score", member & (day > first_day) & ~family)):
                rows = np.flatnonzero(mask)
                cells[part].append((rows, np.full(len(rows), r), truth[rows], game[rows]))
        fit_rows, fit_r, fit_y, _ = (np.concatenate(x) for x in zip(*cells["fit"]))
        rows, rs, y, game = (np.concatenate(x) for x in zip(*cells["score"]))

        def bits(prob):
            prob = np.minimum(np.maximum(prob, 1e-4), 0.95)
            return -np.where(y == 1, np.log2(prob), np.log2(1 - prob))

        base = bits(np.full(len(y), fit_y.mean()))
        gain = {}
        for name, p in answers.items():
            def feature(index, who):
                v = np.clip(p[index, who].astype(float), 1e-6, 1 - 1e-6)
                return sm.add_constant(np.log(v) - np.log1p(-v), has_constant="add")

            model = sm.Logit(fit_y, feature(fit_rows, fit_r)).fit(disp=0, tol=1e-10, maxiter=200)
            gain[name] = base - bits(model.predict(feature(rows, rs)))
        games = np.unique(game)
        n = len(games)
        per_game = {name: np.bincount(np.searchsorted(games, game), v, n) for name, v in gain.items()}
        top = per_game["our_reader"]
        out[group] = {}
        for name, value in per_game.items():
            ratio = value.sum() / top.sum()
            residual = value - ratio * top
            half = 2.5758 * np.sqrt(n / (n - 1) * np.sum((residual - residual.mean()) ** 2)) / top.sum()
            out[group][name] = (100 * ratio, 100 * (ratio - half), 100 * (ratio + half))
    return out


def test_shares_match_a_second_computation():
    key = load_key(DATA_DIR)
    first = load_answers(DATA_DIR / "answers" / "rule_table.npz", key)
    answers = {"rule_table": first}
    for name in MODELS[1:]:
        answers[name] = load_answers(DATA_DIR / "answers" / f"{name}.npz", key, (first[0], first[1]))
    shares = information_shares(key, answers)
    again = independent_shares()
    for group, models in again.items():
        for name, (value, low, high) in models.items():
            mine = shares[group][name]
            assert abs(mine[0] - value) < 1e-4, (group, name, mine, value)
            # resampled games against the linear approximation of the same interval
            assert abs(mine[1] - low) < 0.6 and abs(mine[2] - high) < 0.6, (group, name, mine, (low, high))
        assert shares[group]["our_reader"][0] == pytest.approx(100)
