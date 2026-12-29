"""Five-fold, game-clustered AIPW for a binary action and numeric outcome.

Pass decision-time covariates chosen before fitting. Each nuisance model uses
only training games. Trimming targets the retained population, and inference
resamples complete retained game clusters conditional on the out-of-fold scores.
"""

from __future__ import annotations

import ctypes
import importlib
import json
import math
import sys
from collections import deque
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from numbers import Integral
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import sklearn
from numpy.typing import ArrayLike, NDArray
from sklearn.model_selection import GroupKFold

from riichiaudit.guards.leakage import assert_no_gt_leakage


SEED = 20261128
N_SPLITS = 5
BOOTSTRAP_REPLICATES = 1000
EXTREME_PS_BOUNDS = (0.05, 0.95)
COMMON_SUPPORT_BOUNDS = (0.10, 0.90)
EXTREME_PS_LIMIT = 0.20
DEFAULT_PS_CLIP = (0.01, 0.99)
BOOSTING_ROUNDS = 100
_MAX_BIN = 255
_PARALLEL_BOOTSTRAP_MIN_GROUPS = 50_000
_PARALLEL_BOOTSTRAP_MAX_GROUPS = 250_000
_BOOTSTRAP_WORKERS = 4
_PARALLEL_BOOTSTRAP_BATCH = 4
Bounds = tuple[float, float]


@dataclass(frozen=True, slots=True)
class CrossFitResult:
    """Out-of-fold predictions, observed labels and game IDs in input row order."""

    e: NDArray[np.float64]
    mu0: NDArray[np.float64]
    mu1: NDArray[np.float64]
    T: NDArray[np.bool_]
    Y: NDArray[np.float64]
    groups: NDArray
    folds: NDArray[np.int8]
    metadata: dict


def _optional_module(name: str):
    try:
        return importlib.import_module(name)
    except (ImportError, OSError):
        return None


def _has_cuda(xgb) -> bool:
    if sys.platform != "linux" or xgb is None or not xgb.build_info().get("USE_CUDA"):
        return False
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
    except OSError:
        return False
    count = ctypes.c_int()
    return (
        cuda.cuInit(0) == 0
        and cuda.cuDeviceGetCount(ctypes.byref(count)) == 0
        and count.value > 0
    )


def cuda_available() -> bool:
    """Check the XGBoost wheel and Linux CUDA driver without fitting a model."""
    return _has_cuda(_optional_module("xgboost"))


def _resolve_learner(requested: str):
    if requested not in {"auto", "xgboost_cuda", "xgboost_cpu", "lightgbm_cpu"}:
        raise ValueError(f"Unknown nuisance learner: {requested}")

    if requested in {"auto", "xgboost_cuda", "xgboost_cpu"}:
        xgb = _optional_module("xgboost")
        if requested in {"auto", "xgboost_cuda"} and _has_cuda(xgb):
            return "xgboost_cuda", xgb
        if requested == "xgboost_cuda":
            raise RuntimeError("xgboost_cuda requires a CUDA-enabled XGBoost wheel and a visible device")
        if requested == "xgboost_cpu":
            if xgb is None:
                raise RuntimeError("xgboost_cpu requires the optional XGBoost package")
            return "xgboost_cpu", xgb

    lgb = _optional_module("lightgbm")
    if lgb is not None:
        return "lightgbm_cpu", lgb
    if requested == "auto" and xgb is not None:
        return "xgboost_cpu", xgb
    raise RuntimeError(f"No available package for nuisance learner {requested}")


def _feature_names(feature_cols: Sequence[str], labels: tuple[str, str, str]) -> tuple[str, ...]:
    if isinstance(feature_cols, str):
        raise ValueError("Pass covariate names as a sequence of strings")
    names = tuple(feature_cols)
    assert_no_gt_leakage(names)
    if not names or len(set(names)) != len(names):
        raise ValueError("Covariates must be nonempty and unique")
    if any(not isinstance(name, str) or not name.strip() for name in labels) or len(set(labels)) != len(labels):
        raise ValueError("Treatment, outcome and game columns must have distinct names")
    if any(name in labels or name.strip().casefold().startswith("action_") for name in names):
        raise ValueError("Covariates must precede treatment and exclude labels and game IDs")
    return names


def _project(table: pd.DataFrame | pa.Table, names: Sequence[str]) -> pd.DataFrame:
    if isinstance(table, pa.Table):
        columns = table.column_names
    elif isinstance(table, pd.DataFrame):
        columns = table.columns
    else:
        raise TypeError("Expected a pandas DataFrame or an Arrow Table")
    if len(set(columns)) != len(columns):
        raise ValueError("Input table column names must be unique")
    missing = set(names).difference(columns)
    if missing:
        raise ValueError(f"Required columns are missing: {sorted(missing)}")
    if isinstance(table, pa.Table):
        return table.select(names).to_pandas()
    return table.loc[:, list(names)]


def _labels(frame: pd.DataFrame, treatment_col: str, outcome_col: str, group_col: str):
    if any(pd.api.types.is_complex_dtype(frame[col]) for col in (treatment_col, outcome_col)):
        raise ValueError("Treatment and outcome must be real numbers")
    raw_treatment = frame[treatment_col].to_numpy(dtype=np.float64, na_value=np.nan)
    y = frame[outcome_col].to_numpy(dtype=np.float64, na_value=np.nan, copy=True)
    if not np.isin(raw_treatment, (0.0, 1.0)).all():
        raise ValueError("Treatment must contain only 0 and 1, with no missing values")
    if not np.isfinite(y).all():
        raise ValueError("The outcome must be finite on every row")
    group_series = frame[group_col]
    if group_series.isna().any():
        raise ValueError("Game IDs must be present on every row")
    return raw_treatment.astype(bool), y, group_series.to_numpy(copy=True)


def _feature_matrix(frame: pd.DataFrame, names: tuple[str, ...]):
    """Store integer category identities for comparison and numeric values as float32."""
    features = np.empty((len(frame), len(names)), dtype=np.float32)
    categorical_sizes = {}
    for column, name in enumerate(names):
        values = frame[name]
        kind = pd.api.types.infer_dtype(values, skipna=True)
        categorical = isinstance(values.dtype, pd.CategoricalDtype)
        if not categorical and kind in {"boolean", "integer", "floating", "mixed-integer-float", "decimal"}:
            numeric = values.to_numpy(dtype=np.float32, na_value=np.nan)
            if np.isinf(numeric).any():
                raise ValueError(f"Covariate contains infinity or exceeds float32: {name}")
            features[:, column] = numeric
        elif categorical or kind in {"string", "unicode", "empty"}:
            codes, levels = pd.factorize(values)
            if len(levels) > 2**24:
                raise ValueError(f"Categorical feature has too many distinct values: {name}")
            features[:, column] = codes + 1  # Zero represents missing values.
            categorical_sizes[column] = len(levels)
        else:
            raise ValueError(f"Covariate must be numeric, boolean, text or categorical: {name}")
    return features, categorical_sizes


def _model_matrices(features, categorical_sizes, train, held_out):
    train_x, held_x = features[train], features[held_out]
    for column, size in categorical_sizes.items():
        train_codes = train_x[:, column].astype(np.intp)
        known = pd.unique(train_codes)
        known = known[known != 0]
        mapping = np.full(size + 1, np.nan, dtype=np.float32)
        # Assign codes by training order. Unseen held-out levels stay missing.
        mapping[known] = np.arange(known.size, dtype=np.float32)
        train_x[:, column] = mapping[train_codes]
        held_x[:, column] = mapping[held_x[:, column].astype(np.intp)]
    return train_x, held_x


def _model_parameters(learner: str, seed: int, n_jobs: int) -> dict:
    shared = {"max_depth": 5, "learning_rate": 0.08, "max_bin": _MAX_BIN, "seed": seed}
    if learner == "lightgbm_cpu":
        return {
            **shared, "num_leaves": 31, "min_data_in_leaf": 40, "num_threads": n_jobs,
            "device_type": "cpu", "deterministic": True, "force_col_wise": True, "verbosity": -1,
        }
    return {
        **shared, "tree_method": "hist", "device": learner.split("_")[1],
        "min_child_weight": 10, "nthread": n_jobs,
    }


def _train_predict(library, learner, parameters, train_x, target, held_x, categorical, binary):
    started = perf_counter()
    if learner == "lightgbm_cpu":
        model_params = {**parameters, "objective": "binary" if binary else "regression"}
        matrix = library.Dataset(
            train_x, label=target, params=model_params, categorical_feature=categorical,
        ).construct()
        constructed = perf_counter()
        model = library.train(model_params, matrix, num_boost_round=BOOSTING_ROUNDS)
        fitted = perf_counter()
        device = model.params["device_type"]
        updater = None
        prediction = model.predict(held_x, num_threads=parameters["num_threads"])
    else:
        feature_types = ["c" if i in categorical else "q" for i in range(train_x.shape[1])]
        matrix_args = {
            "feature_types": feature_types, "enable_categorical": bool(categorical),
            "nthread": parameters["nthread"],
        }
        model_params = {**parameters, "objective": "binary:logistic" if binary else "reg:squarederror"}
        matrix = library.QuantileDMatrix(train_x, label=target, max_bin=_MAX_BIN, **matrix_args)
        constructed = perf_counter()
        model = library.train(model_params, matrix, num_boost_round=BOOSTING_ROUNDS)
        fitted = perf_counter()
        config = json.loads(model.save_config())["learner"]
        device = config["generic_param"]["device"]
        updater = config["gradient_booster"]["gbtree_train_param"]["updater"]
        if device.split(":")[0] != parameters["device"] or (
            parameters["device"] == "cuda" and "gpu" not in updater
        ):
            raise RuntimeError(f"XGBoost used {device}/{updater}, expected {parameters['device']}")
        prediction = model.predict(library.DMatrix(held_x, **matrix_args))
    if not np.isfinite(prediction).all() or (binary and ((prediction < 0) | (prediction > 1)).any()):
        raise ValueError("Nuisance learner produced invalid out-of-fold predictions")
    return prediction, {
        "effective_device": device, "updater": updater, "train_seconds": fitted - constructed,
        "fit_seconds": fitted - started, "predict_seconds": perf_counter() - fitted,
    }


def _validated_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    return int(seed)


def fit_crossfit(
    table: pd.DataFrame | pa.Table,
    feature_cols: Sequence[str],
    *,
    treatment_col: str,
    outcome_col: str,
    group_col: str = "game_id",
    learner: str = "auto",
    seed: int = SEED,
    n_jobs: int = 8,
) -> CrossFitResult:
    """Fit a propensity model and one outcome model per arm in each training fold.

    Numeric and boolean inputs use float32 matrices with NaN for missing values.
    Text and categorical columns use native categorical splits. Levels absent
    from a model's training data are treated as missing for that model.
    """
    label_names = (treatment_col, outcome_col, group_col)
    names = _feature_names(feature_cols, label_names)
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, Integral) or n_jobs < 1:
        raise ValueError("n_jobs must be a positive integer")
    n_jobs = int(n_jobs)
    seed = _validated_seed(seed)

    started = perf_counter()
    frame = _project(table, (*names, *label_names))
    treatment, y, groups = _labels(frame, *label_names)
    group_codes, unique_groups = pd.factorize(groups, sort=True)
    if len(unique_groups) < N_SPLITS:
        raise ValueError(f"Cross-fitting requires at least {N_SPLITS} distinct games")
    splitter = GroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    splits = list(splitter.split(treatment, groups=group_codes))
    fold_counts = []
    for fold, (train, held_out) in enumerate(splits):
        train_treated = int(treatment[train].sum())
        if train_treated in (0, train.size):
            raise ValueError(f"Training fold {fold} requires both treatment arms")
        fold_counts.append({
            "fold": fold, "train_rows": int(train.size), "train_treated": train_treated,
            "held_out_rows": int(held_out.size), "held_out_treated": int(treatment[held_out].sum()),
        })

    effective, library = _resolve_learner(learner)
    parameters = _model_parameters(effective, seed, n_jobs)
    features, categorical_sizes = _feature_matrix(frame, names)
    categorical = list(categorical_sizes)
    e = np.empty(y.size, dtype=np.float64)
    mu0 = np.empty_like(e)
    mu1 = np.empty_like(e)
    folds = np.empty(y.size, dtype=np.int8)
    timings = []
    for fold, (train, held_out) in enumerate(splits):
        treated = treatment[train]
        models = (
            ("propensity", train, treatment, e),
            ("mu0", train[~treated], y, mu0),
            ("mu1", train[treated], y, mu1),
        )
        for name, train_rows, target, output in models:
            train_x, held_x = _model_matrices(features, categorical_sizes, train_rows, held_out)
            output[held_out], timing = _train_predict(
                library, effective, parameters, train_x, target[train_rows], held_x,
                categorical, binary=name == "propensity",
            )
            timings.append({"fold": fold, "model": name, **timing})
        folds[held_out] = fold

    metadata = {
        "requested_learner": learner, "learner": effective, "device": timings[0]["effective_device"],
        "effective_device": timings[0]["effective_device"], "learner_version": library.__version__,
        "numpy_version": np.__version__, "scikit_learn_version": sklearn.__version__,
        "group_col": group_col, "treatment_col": treatment_col, "outcome_col": outcome_col,
        "feature_cols": list(names), "categorical_features": [names[i] for i in categorical],
        "n_splits": N_SPLITS, "seed": seed, "n_jobs": n_jobs, "boosting_rounds": BOOSTING_ROUNDS,
        "model_parameters": parameters, "model_timings": timings, "fold_counts": fold_counts,
        "train_seconds": sum(item["train_seconds"] for item in timings),
        "fit_seconds": sum(item["fit_seconds"] for item in timings),
        "elapsed_seconds": perf_counter() - started,
    }
    for values in (e, mu0, mu1, treatment, y, groups, folds):
        values.setflags(write=False)
    return CrossFitResult(e, mu0, mu1, treatment, y, groups, folds, metadata)


def _bounds(value: Bounds | None, name: str, *, internal: bool) -> Bounds | None:
    if value is None:
        return None
    lower, upper = map(float, value)
    if not 0 <= lower < upper <= 1 or (internal and (lower == 0 or upper == 1)):
        raise ValueError(f"Invalid probability bounds for {name}")
    return lower, upper


def _domain(e: NDArray, mask: ArrayLike | None) -> NDArray[np.bool_]:
    if mask is None:
        return np.ones(e.size, dtype=bool)
    selected = np.asarray(mask)
    if selected.shape != e.shape or selected.dtype != np.bool_:
        raise ValueError("mask must be a one-dimensional boolean array aligned to input rows")
    return selected


def _inside(e: NDArray, bounds: Bounds) -> NDArray[np.bool_]:
    return (e >= bounds[0]) & (e <= bounds[1])


def _retained(e: NDArray, domain: NDArray, trim: Bounds | None) -> NDArray:
    return domain if trim is None else domain & _inside(e, trim)


def _aipw_scores(fit: CrossFitResult, keep: NDArray, clip: Bounds | None) -> NDArray[np.float64]:
    e = fit.e[keep]
    if clip is not None:
        e = np.clip(e, *clip)
    if ((e <= 0) | (e >= 1)).any():
        raise ValueError("Propensity 0 or 1 makes the score undefined without clipping or trimming")
    t, y, mu0, mu1 = fit.T[keep], fit.Y[keep], fit.mu0[keep], fit.mu1[keep]
    scores = mu1 - mu0 + np.where(t, (y - mu1) / e, -(y - mu0) / (1 - e))
    if not np.isfinite(scores).all():
        raise ValueError("AIPW scores must be finite")
    return scores


def pseudo_outcomes(
    fit: CrossFitResult,
    *,
    mask: ArrayLike | None = None,
    ps_trim: Bounds | None = None,
    ps_clip: Bounds | None = DEFAULT_PS_CLIP,
) -> NDArray[np.float64]:
    """Export AIPW pseudo-outcomes in original order, with NaN outside the domain."""
    trim = _bounds(ps_trim, "ps_trim", internal=False)
    clip = _bounds(ps_clip, "ps_clip", internal=True)
    keep = _retained(fit.e, _domain(fit.e, mask), trim)
    output = np.full(fit.e.size, np.nan, dtype=np.float64)
    output[keep] = _aipw_scores(fit, keep, clip)
    return output


def _overlap(propensities: NDArray) -> dict:
    if not propensities.size:
        raise ValueError("The analysis domain is empty")
    extreme = float(np.mean(~_inside(propensities, EXTREME_PS_BOUNDS)))
    return {
        "n_input": int(propensities.size),
        "extreme_ps_ratio": extreme,
        "common_support_ratio": float(np.mean(_inside(propensities, COMMON_SUPPORT_BOUNDS))),
        "overlap_failed": extreme > EXTREME_PS_LIMIT,
    }


def overlap_diagnostics(fit: CrossFitResult, *, mask: ArrayLike | None = None) -> dict:
    """Diagnose the selected input domain on raw propensities, before trim and clip."""
    return _overlap(fit.e[_domain(fit.e, mask)])


def _cluster_bootstrap(sums: NDArray, counts: NDArray, seed: int) -> NDArray[np.float64]:
    """Draw G complete clusters per replicate and retain decision-row weights."""
    n_groups = counts.size
    rng = np.random.Generator(np.random.SFC64(seed))
    equal_sizes = np.all(counts == counts[0])
    n_rows = int(counts.sum())
    parallel = _PARALLEL_BOOTSTRAP_MIN_GROUPS <= n_groups <= _PARALLEL_BOOTSTRAP_MAX_GROUPS
    if parallel and not equal_sizes:
        counts = counts.astype(np.min_scalar_type(int(counts.max())))

    def batches(batch_size):
        for start in range(0, BOOTSTRAP_REPLICATES, batch_size):
            size = min(batch_size, BOOTSTRAP_REPLICATES - start)
            yield rng.integers(n_groups, size=(size, n_groups), dtype=np.int32)

    def collect(indices):
        denominator = n_rows if equal_sizes else counts[indices].sum(axis=1, dtype=np.int64)
        return sums[indices].sum(axis=1) / denominator

    if not parallel:
        batch_size = max(1, 500_000 // n_groups)
        return np.concatenate([collect(indices) for indices in batches(batch_size)])

    # A single RNG emits the original row-major sequence. Workers only reduce
    # consecutive draws, in submission order, with at most five batches in flight.
    pending = deque()
    results = []
    with ThreadPoolExecutor(max_workers=_BOOTSTRAP_WORKERS) as pool:
        for indices in batches(_PARALLEL_BOOTSTRAP_BATCH):
            pending.append(pool.submit(collect, indices))
            if len(pending) > _BOOTSTRAP_WORKERS:
                results.append(pending.popleft().result())
        results.extend(future.result() for future in pending)
    return np.concatenate(results)


def _cluster_mean_summary(values: NDArray, groups: NDArray, seed: int) -> tuple[dict, NDArray]:
    group_codes, unique_groups = pd.factorize(groups)
    if (group_codes < 0).any():
        raise ValueError("Game IDs must be present on every row")
    if len(unique_groups) < 2:
        raise ValueError("Cluster inference requires at least two retained games")
    start = perf_counter()
    cluster_sums = np.bincount(group_codes, weights=values)
    cluster_counts = np.bincount(group_codes)
    samples = _cluster_bootstrap(cluster_sums, cluster_counts, _validated_seed(seed))
    bootstrap_seconds = perf_counter() - start
    ci95_lo, ci90_lo, ci90_hi, ci95_hi = np.quantile(samples, (0.025, 0.05, 0.95, 0.975))
    return {
        "estimate": float(values.mean()),
        "ci95": (float(ci95_lo), float(ci95_hi)),
        "ci90": (float(ci90_lo), float(ci90_hi)),
        "se": float(samples.std(ddof=1)),
        "n_groups": len(unique_groups),
        "bootstrap_seconds": bootstrap_seconds,
    }, samples


def cluster_mean_interval(values: ArrayLike, groups: ArrayLike, *, seed: int = SEED) -> dict:
    """Cluster-bootstrap a row mean, including a paired difference of two scores."""
    if np.iscomplexobj(values):
        raise ValueError("Cluster mean values must be real numbers")
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    if values.ndim != 1 or groups.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("Expected one finite value and one game ID per row")
    stats, _ = _cluster_mean_summary(values, groups, seed)
    return stats


def continuous_e_value(estimate: float, ci95: Bounds, outcome_sd: float) -> dict:
    """Approximate E-values with RR = exp(0.91 * abs(estimate / SD(Y))).

    VanderWeele & Ding (2017), DOI 10.7326/M16-2607, Table 2. The CI value
    applies the same transformation to the bound nearest zero or is 1 if
    the interval contains zero. A constant outcome gives no standardized scale.
    """
    lower, upper = ci95
    if not all(map(math.isfinite, (estimate, lower, upper, outcome_sd))) or lower > upper or outcome_sd < 0:
        raise ValueError("E-value needs finite, ordered inputs and a nonnegative outcome SD")
    bound = lower if lower > 0 else min(upper, 0.0)
    result = {
        "scale": "exp(0.91 * abs(estimate / outcome_sd))",
        "outcome_sd": float(outcome_sd), "standardized_effect": None,
        "approximate_rr": None, "estimate": None, "ci95": None,
    }
    if outcome_sd == 0:
        return result

    def e_value(effect):
        log_rr = 0.91 * abs(effect / outcome_sd)
        return math.exp(log_rr) * (1 + math.sqrt(-math.expm1(-log_rr)))

    try:
        result.update(
            standardized_effect=float(estimate / outcome_sd),
            approximate_rr=math.exp(0.91 * abs(estimate / outcome_sd)),
            estimate=e_value(estimate), ci95=e_value(bound),
        )
    except OverflowError as error:
        raise ValueError("The standardized effect exceeds the representable E-value range") from error
    if not all(math.isfinite(x) for x in (result["estimate"], result["ci95"])):
        raise ValueError("The standardized effect exceeds the representable E-value range")
    return result


def summarize(
    fit: CrossFitResult,
    *,
    mask: ArrayLike | None = None,
    ps_trim: Bounds | None = None,
    ps_clip: Bounds | None = DEFAULT_PS_CLIP,
    equivalence_margin: float | None = None,
    seed: int = SEED,
) -> dict:
    """Estimate a decision-row mean with percentile intervals and bootstrap tail tests.

    Tail p-values use the corresponding percentile-bootstrap tails with a
    plus-one correction. The TOST decision follows the strictly open 90% CI
    criterion. Overlap diagnostics use all rows selected by the input mask.
    """
    trim = _bounds(ps_trim, "ps_trim", internal=False)
    clip = _bounds(ps_clip, "ps_clip", internal=True)
    margin = None if equivalence_margin is None else float(equivalence_margin)
    if margin is not None and (not math.isfinite(margin) or margin <= 0):
        raise ValueError("equivalence_margin must be positive and finite")
    domain = _domain(fit.e, mask)
    overlap = _overlap(fit.e[domain])
    keep = _retained(fit.e, domain, trim)
    treatment = fit.T[keep]
    if not treatment.any() or treatment.all():
        raise ValueError("The retained domain requires observations from both treatment arms")
    scores = _aipw_scores(fit, keep, clip)
    stats, samples = _cluster_mean_summary(scores, fit.groups[keep], seed)
    ci90 = stats["ci90"]

    def tail(condition):
        return (1 + int(condition.sum())) / (samples.size + 1)

    y = fit.Y[keep]
    return {
        **overlap,
        **stats,
        "p_value": min(1.0, 2 * min(tail(samples <= 0), tail(samples >= 0))),
        "equivalence_margin": margin,
        "tost_p_lower": None if margin is None else tail(samples <= -margin),
        "tost_p_upper": None if margin is None else tail(samples >= margin),
        "equivalent": None if margin is None else -margin < ci90[0] <= ci90[1] < margin,
        "n_used": int(treatment.size), "n_treated": int(treatment.sum()),
        "n_control": int((~treatment).sum()),
        "naive_difference": float(y[treatment].mean() - y[~treatment].mean()),
        "e_value": continuous_e_value(stats["estimate"], stats["ci95"], float(y.std(ddof=1))),
        "ps_trim": trim, "ps_clip": clip, "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": int(seed), "bootstrap_unit": fit.metadata.get("group_col", "game_id"),
        "metadata": fit.metadata,
    }


def negative_control(
    table: pd.DataFrame | pa.Table,
    feature_cols: Sequence[str],
    *,
    treatment_col: str,
    outcome_col: str,
    group_col: str = "game_id",
    learner: str = "auto",
    seed: int = SEED,
    n_jobs: int = 8,
    ps_trim: Bounds | None = None,
    ps_clip: Bounds | None = DEFAULT_PS_CLIP,
    equivalence_margin: float | None = None,
) -> dict:
    """Assign a random binary label per game and refit the entire AIPW pipeline."""
    label_names = (treatment_col, outcome_col, group_col)
    names = _feature_names(feature_cols, label_names)
    frame = _project(table, (*names, *label_names))
    group_series = frame[group_col]
    if group_series.isna().any():
        raise ValueError("Game IDs must be present on every row")
    codes, groups = pd.factorize(group_series, sort=True)
    if len(groups) < N_SPLITS:
        raise ValueError(f"Cross-fitting requires at least {N_SPLITS} distinct games")
    seed = _validated_seed(seed)
    rng = np.random.default_rng(seed)
    placebo = rng.permutation(len(groups)) < len(groups) // 2
    fit = fit_crossfit(
        frame.assign(**{treatment_col: placebo[codes]}), names,
        treatment_col=treatment_col, outcome_col=outcome_col, group_col=group_col,
        learner=learner, seed=seed, n_jobs=n_jobs,
    )
    result = summarize(
        fit, ps_trim=ps_trim, ps_clip=ps_clip, equivalence_margin=equivalence_margin, seed=seed,
    )
    lower, upper = result["ci95"]
    result.update(
        covers_zero=lower < 0 < upper,
        placebo_assignment="balanced randomized label per game",
        placebo_treated_games=int(placebo.sum()),
        placebo_control_games=int((~placebo).sum()),
    )
    return result
