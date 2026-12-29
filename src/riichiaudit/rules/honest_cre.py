"""Two-stage honest-split causal rule ensemble (CRE): where does an effect change sign or size?

Stage 1 sees only the discovery half of the clusters: a shallow XGBoost ensemble
(tree_method="hist", max_depth <= 3) is fitted to the individual effect target; every non-root
node of every tree is a conjunctive rule with at most three conditions; rules are screened with
block-wise sufficient statistics and a cluster-level subsampling stability selection that runs a
LASSO path (LARS with the lasso modification) until q rules are active.
Stage 2 sees only the inference half: tau_i = alpha_0 + sum_r alpha_r 1(x_i in r) + eps_i is fitted
by least squares with cluster-robust (CR1) standard errors, and Holm-Bonferroni step-down intervals
decide which rules pass.  Nothing from stage 2 flows back into stage 1.

The module has no knowledge of mahjong: the caller supplies a table of public features, one effect pseudo-outcome per
row (for instance from ``riichiaudit.rules.aipw``) and the cluster of each row.  Needs ``xgboost``.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
import zlib
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

SPLIT_SALT = "honest-cre/disc-inf-split/v1"
BLOCK_SALT = "honest-cre/stability-blocks/v1"
GLOBAL_SEED = 20261128
MAX_RULE_LEN = 3
ALPHA = 0.05

# --------------------------------------------------------------------------------------
# 1. Deterministic cluster split
# --------------------------------------------------------------------------------------


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inference_flag(cluster_id: str, salt: str = SPLIT_SALT) -> bool:
    """True when the salted SHA-256 of the cluster id is odd (inference); even means discovery."""
    digest = hashlib.sha256(f"{salt}|{cluster_id}".encode("utf-8")).hexdigest()
    return bool(int(digest, 16) & 1)


def assign_split(cluster_ids: Sequence[Any], salt: str = SPLIT_SALT) -> np.ndarray:
    """Row-wise boolean: True for the inference half, False for the discovery half."""
    series = pd.Series(list(cluster_ids)).astype(str)
    codes, uniques = pd.factorize(series, sort=False)
    flags = np.fromiter((inference_flag(str(u), salt) for u in uniques), dtype=bool, count=len(uniques))
    return flags[codes]


def split_digest(disc_ids: Iterable[Any], inf_ids: Iterable[Any], salt: str = SPLIT_SALT) -> dict:
    disc = sorted({str(x) for x in disc_ids})
    inf = sorted({str(x) for x in inf_ids})
    if not set(disc).isdisjoint(inf):
        raise AssertionError("discovery and inference clusters overlap")
    hd = sha256_text("\n".join(disc))
    hi = sha256_text("\n".join(inf))
    return {
        "n_discovery_clusters": len(disc),
        "n_inference_clusters": len(inf),
        "discovery_sha256": hd,
        "inference_sha256": hi,
        "split_sha256": sha256_text(f"{salt}|{hd}|{hi}"),
        "disjoint": True,
    }


# --------------------------------------------------------------------------------------
# 2. Configuration
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CREConfig:
    size_class: str = "custom"
    max_depth: int = 3
    n_trees: int = 60
    learning_rate: float = 0.1
    subsample: float = 0.5
    colsample_bytree: float = 0.7
    max_bin: int = 128
    reg_lambda: float = 1.0
    min_support_frac: float = 0.02
    min_support_abs: int = 30
    n_blocks: int = 100
    n_subsamples: int = 100
    subsample_fraction: float = 0.5
    pi_threshold: float = 0.8
    pfer: float = 1.0
    q_min: int = 3
    q_max: int = 20
    max_candidates: int = 12
    corr_drop: float = 0.995     # exact/near duplicates and complements are removed before selection
    group_corr: float = 0.8      # rules this correlated share one stability-selection group
    alpha: float = ALPHA

    def min_support(self, n_disc: int) -> int:
        return int(max(self.min_support_abs, math.ceil(self.min_support_frac * n_disc)))

    def min_child_weight(self, n_disc: int) -> float:
        return float(max(3.0, 0.5 * self.min_support(n_disc)))

    def q_for(self, n_rules: int) -> int:
        q = int(math.floor(math.sqrt(self.pfer * (2.0 * self.pi_threshold - 1.0) * max(n_rules, 1))))
        return int(min(max(q, self.q_min), self.q_max))

    def to_dict(self) -> dict:
        return asdict(self)


# Presets, chosen only from the number of discovery rows (never from outcomes).
PRESETS = {
    "large": dict(min_support_frac=0.003, min_support_abs=300),   # n_disc >= 100,000
    "medium": dict(min_support_frac=0.02, min_support_abs=200),   # 5,000 <= n_disc < 100,000
    "small": dict(min_support_frac=0.05, min_support_abs=30),     # n_disc < 5,000
}


def size_class_for(n_disc: int) -> str:
    if n_disc >= 100_000:
        return "large"
    if n_disc >= 5_000:
        return "medium"
    return "small"


def preset_config(size_class: str) -> CREConfig:
    return CREConfig(size_class=size_class, **PRESETS[size_class])


# --------------------------------------------------------------------------------------
# 3. Feature encoding (binary levels for categorical/boolean, numeric with NaN for null)
# --------------------------------------------------------------------------------------


@dataclass
class ColumnSpec:
    name: str
    source: str
    kind: str            # "num" or "bin"
    level: str | None = None
    int_valued: bool = False
    has_null: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


class Encoder:
    """Turns a predicate frame into a float32 matrix whose columns are rule atoms' variables.

    Numeric columns keep NaN for null; an atom is never true on null.  Categorical and boolean
    columns become 0/1 level indicators; a level needs at least ``min_level_count`` rows.
    The encoder only looks at features, never at outcomes.
    """

    def __init__(self, specs: list[ColumnSpec], source_kinds: dict[str, str]):
        self.specs = specs
        self.source_kinds = source_kinds

    @property
    def names(self) -> list[str]:
        return [s.name for s in self.specs]

    @classmethod
    def fit(cls, df: pd.DataFrame, kinds: dict[str, str], min_level_count: int) -> "Encoder":
        specs: list[ColumnSpec] = []
        n = len(df)
        for col, kind in kinds.items():
            if col not in df.columns:
                continue
            s = df[col]
            n_null = int(s.isna().sum())
            if kind == "num":
                vals = pd.to_numeric(s, errors="coerce")
                nn = vals.dropna()
                if len(nn) and nn.nunique() >= 2:
                    arr = nn.to_numpy(dtype=np.float64)
                    specs.append(ColumnSpec(col, col, "num", None, bool(np.all(np.mod(arr, 1.0) == 0.0)), n_null > 0))
                if min_level_count <= n_null < n:
                    specs.append(ColumnSpec(f"{col}=missing", col, "bin", "null"))
            elif kind == "bool":
                n_true = int(s.eq(True).sum())
                n_false = int(s.eq(False).sum())
                if n_null == 0:
                    if min_level_count <= n_true < n:
                        specs.append(ColumnSpec(f"{col}=true", col, "bin", "True"))
                else:
                    for lvl, cnt in (("True", n_true), ("False", n_false), ("null", n_null)):
                        if min_level_count <= cnt < n:
                            tag = {"True": "true", "False": "false", "null": "missing"}[lvl]
                            specs.append(ColumnSpec(f"{col}={tag}", col, "bin", lvl))
            else:  # categorical strings
                counts = s.dropna().astype(str).value_counts()
                for lvl, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0]))):
                    if min_level_count <= cnt < n:
                        specs.append(ColumnSpec(f"{col}={lvl}", col, "bin", str(lvl)))
                if min_level_count <= n_null < n:
                    specs.append(ColumnSpec(f"{col}=missing", col, "bin", "null"))
        return cls(specs, {k: v for k, v in kinds.items() if k in df.columns})

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        X = np.empty((n, len(self.specs)), dtype=np.float32)
        cat_codes: dict[str, tuple[np.ndarray, dict]] = {}
        for j, sp in enumerate(self.specs):
            s = df[sp.source]
            kind = self.source_kinds[sp.source]
            if sp.kind == "num":
                X[:, j] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32, na_value=np.nan)
            elif sp.level == "null":
                X[:, j] = s.isna().to_numpy()
            elif kind == "bool":
                X[:, j] = s.eq(sp.level == "True").to_numpy()
            else:
                if sp.source not in cat_codes:
                    cat = pd.Categorical(s)
                    cat_codes[sp.source] = (np.asarray(cat.codes), {str(c): i for i, c in enumerate(cat.categories)})
                codes, lookup = cat_codes[sp.source]
                code = lookup.get(sp.level)
                X[:, j] = (codes == code) if code is not None else 0.0
        return X

    def to_dict(self) -> dict:
        return {"columns": [s.to_dict() for s in self.specs], "source_kinds": self.source_kinds}


# --------------------------------------------------------------------------------------
# 4. Rules: atoms, canonical form, text
# --------------------------------------------------------------------------------------


Atom = tuple  # (column index, "<" | ">=", threshold)
Rule = tuple  # sorted tuple of atoms


def canonical_rule(atoms: Sequence[Atom]) -> Rule | None:
    """Merge atoms on the same column and operator; return None for contradictions."""
    lo: dict[int, float] = {}
    hi: dict[int, float] = {}
    for c, op, v in atoms:
        if op == ">=":
            lo[c] = max(lo.get(c, -np.inf), float(v))
        else:
            hi[c] = min(hi.get(c, np.inf), float(v))
    out: list[Atom] = []
    for c in sorted(set(lo) | set(hi)):
        if c in lo and c in hi and lo[c] >= hi[c]:
            return None
        if c in lo:
            out.append((c, ">=", lo[c]))
        if c in hi:
            out.append((c, "<", hi[c]))
    if not out or len(out) > MAX_RULE_LEN:
        return None
    return tuple(out)


def atom_mask(X: np.ndarray, atom: Atom) -> np.ndarray:
    c, op, v = atom
    col = X[:, c]
    with np.errstate(invalid="ignore"):
        return (col >= np.float32(v)) if op == ">=" else (col < np.float32(v))


def rule_mask(X: np.ndarray, rule: Rule) -> np.ndarray:
    m = atom_mask(X, rule[0])
    for a in rule[1:]:
        m &= atom_mask(X, a)
    return m


def rule_matrix(X: np.ndarray, rules: Sequence[Rule]) -> np.ndarray:
    """Boolean membership matrix (rows x rules); meant for short rule lists (the atom masks are cached)."""
    atoms = sorted({a for r in rules for a in r})
    cache = {a: atom_mask(X, a) for a in atoms}
    out = np.empty((X.shape[0], len(rules)), dtype=bool)
    for k, r in enumerate(rules):
        m = cache[r[0]].copy() if len(r) > 1 else cache[r[0]]
        for a in r[1:]:
            m &= cache[a]
        out[:, k] = m
    return out


def rule_key(rule: Rule) -> str:
    return ";".join(f"{c}{op}{v:.9g}" for c, op, v in rule)


def describe_atom(atom: Atom, specs: Sequence[ColumnSpec], gloss: dict[str, str] | None = None,
                  level_gloss: dict[str, dict[str, str]] | None = None) -> str:
    c, op, v = atom
    sp = specs[c]
    g = (gloss or {}).get(sp.source, sp.source)
    label = f"{g} ({sp.source})" if g != sp.source else sp.source
    if sp.kind == "num":
        if op == ">=":
            return f"{label} ≥ {v:g}"
        if sp.int_valued:
            return f"{label} ≤ {v - 1:g}"
        return f"{label} < {v:g}"
    lvl = sp.level
    lg = (level_gloss or {}).get(sp.source, {}).get(str(lvl), None)
    if lvl == "True":
        shown = "true"
    elif lvl == "False":
        shown = "false"
    elif lvl == "null":
        shown = "missing"
    else:
        shown = f"{lvl} ({lg})" if lg else f"{lvl}"
    if op == ">=":
        return f"{label} is {shown}"
    return f"{label} is not {shown}" if lvl not in ("True",) else f"{label} is false"


def describe_rule(rule: Rule, specs: Sequence[ColumnSpec], gloss=None, level_gloss=None) -> str:
    return " and ".join(describe_atom(a, specs, gloss, level_gloss) for a in rule)


def cell_text(in_rules: Sequence[int], out_rules: Sequence[int], rules: Sequence[Rule], specs: Sequence[ColumnSpec],
              gloss=None, level_gloss=None) -> str:
    """Words for a membership pattern: inside the listed rules and outside the others."""
    parts = []
    for k in in_rules:
        parts.append("[" + describe_rule(rules[k], specs, gloss, level_gloss) + "]")
    for k in out_rules:
        r = rules[k]
        if len(r) == 1 and not specs[r[0][0]].has_null:
            c, op, v = r[0]
            parts.append("[" + describe_atom((c, "<" if op == ">=" else ">=", v), specs, gloss, level_gloss) + "]")
        else:
            parts.append("not [" + describe_rule(r, specs, gloss, level_gloss) + "]")
    return " and ".join(parts) if parts else "in none of the passed rules"


def rule_to_json(rule: Rule, specs: Sequence[ColumnSpec], gloss=None, level_gloss=None) -> dict:
    return {
        "conditions": [
            {"column": specs[c].name, "source_field": specs[c].source, "operator": op, "value": float(v),
             "text": describe_atom((c, op, v), specs, gloss, level_gloss)}
            for c, op, v in rule
        ],
        "n_conditions": len(rule),
        "text": describe_rule(rule, specs, gloss, level_gloss),
    }


# --------------------------------------------------------------------------------------
# 5. Tree ensemble and rule extraction
# --------------------------------------------------------------------------------------


def fit_tree_ensemble(X: np.ndarray, y: np.ndarray, cfg: CREConfig, n_disc: int, seed: int, nthread: int):
    import xgboost as xgb  # imported lazily: an optional dependency

    dtrain = xgb.DMatrix(X, label=y, missing=np.nan, nthread=nthread)
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": "cpu",
        "max_depth": int(cfg.max_depth),
        "eta": float(cfg.learning_rate),
        "subsample": float(cfg.subsample),
        "colsample_bytree": float(cfg.colsample_bytree),
        "min_child_weight": float(cfg.min_child_weight(n_disc)),
        "lambda": float(cfg.reg_lambda),
        "max_bin": int(cfg.max_bin),
        "seed": int(seed),
        "nthread": int(nthread),
        "verbosity": 0,
    }
    if cfg.max_depth > MAX_RULE_LEN:
        raise ValueError("max_depth must not exceed 3")
    return xgb.train(params, dtrain, num_boost_round=int(cfg.n_trees))


def _cut_values(X: np.ndarray) -> list[np.ndarray]:
    cuts = []
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[~np.isnan(col)]
        cuts.append(np.unique(col))
    return cuts


def extract_rules(booster, cuts: list[np.ndarray]) -> list[Rule]:
    """All non-root nodes of all trees as canonical rules (<= 3 atoms), unique, in discovery order."""
    seen: dict[Rule, None] = {}
    for js in booster.get_dump(dump_format="json"):
        tree = json.loads(js)
        stack = [(tree, ())]
        while stack:
            node, path = stack.pop()
            if "children" not in node:
                continue
            feat = int(str(node["split"]).lstrip("f"))
            thr = float(node["split_condition"])
            vals = cuts[feat]
            k = int(np.searchsorted(vals, np.float32(thr), side="left"))
            for child in node["children"]:
                is_yes = child["nodeid"] == node["yes"]
                if k <= 0 or k >= len(vals):
                    # one side of this split is empty on the fit data; skip the branch
                    continue
                v = float(vals[k])
                atom = (feat, "<" if is_yes else ">=", v)
                new_path = path + (atom,)
                rule = canonical_rule(new_path)
                if rule is not None:
                    seen.setdefault(rule, None)
                stack.append((child, new_path))
    return list(seen)


# --------------------------------------------------------------------------------------
# 6. Block-wise sufficient statistics and stability selection
# --------------------------------------------------------------------------------------


@dataclass
class BlockStats:
    n: np.ndarray        # (B,)
    sx: np.ndarray       # (B, R)
    sy: np.ndarray       # (B,)
    sxy: np.ndarray      # (B, R)
    gram: np.ndarray     # (B, R, R) float32, X^T X per block
    n_clusters: np.ndarray  # (B,)

    def totals(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        n = float(self.n.sum())
        return self.gram.sum(0, dtype=np.float64), self.sx.sum(0), self.sxy.sum(0), self.sy.sum(), n


def block_ids_for_clusters(uniques: Sequence[Any], n_blocks: int) -> np.ndarray:
    return np.array([zlib.crc32(f"{BLOCK_SALT}|{u}".encode("utf-8")) % n_blocks for u in uniques], dtype=np.int64)


def compute_block_stats(X: np.ndarray, y: np.ndarray, codes: np.ndarray, uniques: Sequence[Any],
                        rules: Sequence[Rule], n_blocks: int) -> BlockStats:
    atoms = sorted({a for r in rules for a in r})
    atom_pos = {a: i for i, a in enumerate(atoms)}
    rule_atoms = [[atom_pos[a] for a in r] for r in rules]
    R = len(rules)
    block_of_cluster = block_ids_for_clusters(uniques, n_blocks)
    block_of_row = block_of_cluster[codes]
    order = np.argsort(block_of_row, kind="stable")
    bounds = np.searchsorted(block_of_row[order], np.arange(n_blocks + 1))
    gram = np.zeros((n_blocks, R, R), dtype=np.float32)
    sx = np.zeros((n_blocks, R))
    sxy = np.zeros((n_blocks, R))
    sy = np.zeros(n_blocks)
    nb = np.zeros(n_blocks)
    ncl = np.zeros(n_blocks)
    for b in range(n_blocks):
        rows = order[bounds[b]:bounds[b + 1]]
        if rows.size == 0:
            continue
        Xb = X[rows]
        A = np.empty((rows.size, len(atoms)), dtype=bool)
        for j, a in enumerate(atoms):
            A[:, j] = atom_mask(Xb, a)
        M = np.empty((rows.size, R), dtype=np.float32)
        for k, ia in enumerate(rule_atoms):
            m = A[:, ia[0]]
            for j in ia[1:]:
                m = m & A[:, j]
            M[:, k] = m
        yb = y[rows]
        gram[b] = M.T @ M
        sx[b] = M.sum(0, dtype=np.float64)
        sxy[b] = M.T.astype(np.float64) @ yb
        sy[b] = yb.sum()
        nb[b] = rows.size
        ncl[b] = np.unique(codes[rows]).size
    return BlockStats(nb, sx, sy, sxy, gram, ncl)


def filter_rules(stats_: BlockStats, rules: Sequence[Rule], min_support: int,
                 corr_drop: float) -> tuple[list[int], dict]:
    """Support, duplicate/complement and near-duplicate screening on discovery totals only."""
    G, sx, _, _, n = stats_.totals()
    support = np.diag(G).copy()
    n_atoms = np.array([len(r) for r in rules])
    ok = (support >= min_support) & (support <= n - min_support)
    info = {"n_input": len(rules), "n_support_ok": int(ok.sum())}
    idx = np.flatnonzero(ok)
    if idx.size == 0:
        info["n_kept"] = 0
        return [], info
    mean = sx[idx] / n
    cov = G[np.ix_(idx, idx)] / n - np.outer(mean, mean)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    corr = cov / np.outer(sd, sd)
    # keep simpler and larger rules first
    order = sorted(range(idx.size), key=lambda i: (n_atoms[idx[i]], -support[idx[i]], rule_key(rules[idx[i]])))
    kept: list[int] = []
    for i in order:
        if kept and np.max(np.abs(corr[i, kept])) >= corr_drop:
            continue
        kept.append(i)
    kept_global = sorted((int(idx[i]) for i in kept))
    info["n_kept"] = len(kept_global)
    info["n_dropped_correlated"] = int(idx.size - len(kept_global))
    return kept_global, info


def _lars_selected(Gc: np.ndarray, xyc: np.ndarray, n: float, q: int) -> np.ndarray | None:
    """Indices (into the columns of Gc) that are active when the LASSO path first reaches q rules.

    Returns None when the path could not be computed for numerical reasons (counted by the caller).
    """
    from sklearn.linear_model import lars_path_gram

    d = np.sqrt(np.diag(Gc))
    Gn = Gc / np.outer(d, d)
    xyn = xyc / d
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, _, coefs = lars_path_gram(xyn, Gn, n_samples=int(round(n)), max_iter=int(3 * q + 10),
                                         method="lasso", alpha_min=0.0)
        except (np.linalg.LinAlgError, FloatingPointError):
            return None
    nnz = (coefs != 0).sum(0)
    hit = np.flatnonzero(nnz >= q)
    step = int(hit[0]) if hit.size else coefs.shape[1] - 1
    return np.flatnonzero(coefs[:, step] != 0)


def stability_selection(stats_: BlockStats, keep: Sequence[int], q: int, cfg: CREConfig, seed: int
                        ) -> tuple[np.ndarray, np.ndarray, dict]:
    """Selection frequency of every kept rule over cluster-level half subsamples (block granularity).

    Returns (frequency per kept rule, boolean selection matrix subsamples x rules, bookkeeping).
    """
    keep = np.asarray(keep, dtype=int)
    Gk = stats_.gram[:, keep][:, :, keep]
    sxk = stats_.sx[:, keep]
    sxyk = stats_.sxy[:, keep]
    rng = np.random.default_rng(seed)
    populated = np.flatnonzero(stats_.n > 0)
    n_pick = max(1, int(round(cfg.subsample_fraction * populated.size)))
    counts = np.zeros(keep.size)
    selected_rows: list[np.ndarray] = []
    n_ok = 0
    n_fail = 0
    n_skipped = 0
    for _ in range(cfg.n_subsamples):
        chosen = rng.choice(populated, size=n_pick, replace=False)
        n = float(stats_.n[chosen].sum())
        if n < 10:
            n_skipped += 1
            continue
        G = Gk[chosen].sum(0, dtype=np.float64)
        sx = sxk[chosen].sum(0)
        sxy = sxyk[chosen].sum(0)
        sy = float(stats_.sy[chosen].sum())
        mx = sx / n
        Gc = G - n * np.outer(mx, mx)
        xyc = sxy - n * mx * (sy / n)
        var = np.diag(Gc) / n
        valid = np.flatnonzero(var > 1e-12)
        if valid.size < 2:
            n_skipped += 1
            continue
        sel = _lars_selected(Gc[np.ix_(valid, valid)], xyc[valid], n, min(q, valid.size))
        if sel is None:
            n_fail += 1
            continue
        counts[valid[sel]] += 1.0
        row = np.zeros(keep.size, dtype=bool)
        row[valid[sel]] = True
        selected_rows.append(row)
        n_ok += 1
    if n_ok == 0:
        raise RuntimeError(f"stability selection produced no usable subsample (failed={n_fail}, skipped={n_skipped})")
    info = {"n_subsamples_used": n_ok, "n_subsamples_failed": n_fail, "n_subsamples_skipped": n_skipped}
    return counts / n_ok, np.vstack(selected_rows), info


def group_stable_rules(selection: np.ndarray, freq: np.ndarray, corr: np.ndarray, n_atoms: np.ndarray,
                       support: np.ndarray, keys: Sequence[str], tau: float) -> list[dict]:
    """Group rules whose indicators are highly correlated; a group counts as selected in a subsample
    when any member is selected.  Groups are seeded in order of decreasing own frequency; the
    representative is the most readable member (fewest conditions, then highest own frequency, then
    larger support).  Only the discovery half is involved."""
    order = sorted(range(freq.size), key=lambda i: (-freq[i], n_atoms[i], -support[i], keys[i]))
    groups: list[list[int]] = []
    for i in order:
        for members in groups:
            if abs(corr[i, members[0]]) >= tau:
                members.append(i)
                break
        else:
            groups.append([i])
    out = []
    for members in groups:
        rep = min(members, key=lambda i: (n_atoms[i], -freq[i], -support[i], keys[i]))
        out.append({"representative": rep, "members": members,
                    "group_frequency": float(selection[:, members].any(axis=1).mean())})
    return out


@dataclass
class Candidate:
    rule: Rule
    frequency: float            # selection frequency of the rule itself
    support_discovery: int
    group_frequency: float = 0.0  # selection frequency of its correlation group (any member)
    group_size: int = 1


@dataclass
class DiscoveryResult:
    candidates: list[Candidate]
    diagnostics: dict
    filtered_rules: list[Rule] = field(default_factory=list)
    filtered_frequency: np.ndarray | None = None


def discover(X: np.ndarray, y: np.ndarray, cluster_ids: Sequence[Any], cfg: CREConfig, seed: int,
             nthread: int = 8, progress=None) -> DiscoveryResult:
    """Stage 1.  ``X``, ``y`` and ``cluster_ids`` must come from the discovery half only."""
    log = progress or (lambda msg: None)
    n = X.shape[0]
    codes, uniques = pd.factorize(pd.Series(list(cluster_ids)).astype(str), sort=False)
    min_support = cfg.min_support(n)
    diag: dict[str, Any] = {"n_discovery_rows": int(n), "n_discovery_clusters": int(len(uniques)),
                            "min_support": int(min_support)}
    cuts = _cut_values(X)
    log(f"fit {cfg.n_trees} trees on {n} rows x {X.shape[1]} columns")
    booster = fit_tree_ensemble(X, np.asarray(y, dtype=np.float64), cfg, n, seed, nthread)
    rules = extract_rules(booster, cuts)
    diag["n_rules_extracted"] = len(rules)
    if not rules:
        diag["n_rules_filtered"] = 0
        return DiscoveryResult([], diag)
    n_blocks = int(min(cfg.n_blocks, max(20, len(uniques) // 5)))
    diag["n_blocks"] = n_blocks
    log(f"block statistics for {len(rules)} rules, {n_blocks} blocks")
    bs = compute_block_stats(X, np.asarray(y, dtype=np.float64), codes, uniques, rules, n_blocks)
    keep, finfo = filter_rules(bs, rules, min_support, cfg.corr_drop)
    diag["filter"] = finfo
    diag["n_rules_filtered"] = len(keep)
    if len(keep) < 2:
        return DiscoveryResult([], diag, [rules[i] for i in keep], np.zeros(len(keep)))
    q = cfg.q_for(len(keep))
    diag["q"] = q
    log(f"stability selection over {len(keep)} rules, q={q}")
    freq, selection, sel_info = stability_selection(bs, keep, q, cfg, seed + 17)
    diag["stability"] = sel_info
    G, sx_tot, _, _, n_tot = bs.totals()
    support_all = np.diag(G)
    kk = np.asarray(keep)
    mean = sx_tot[kk] / n_tot
    cov = G[np.ix_(kk, kk)] / n_tot - np.outer(mean, mean)
    sd = np.sqrt(np.clip(np.diag(cov), 1e-18, None))
    corr = cov / np.outer(sd, sd)
    keys = [rule_key(rules[i]) for i in keep]
    n_atoms = np.array([len(rules[i]) for i in keep])
    groups = group_stable_rules(selection, freq, corr, n_atoms, support_all[kk], keys, cfg.group_corr)
    stable = [g for g in groups if g["group_frequency"] >= cfg.pi_threshold]
    stable.sort(key=lambda g: (-g["group_frequency"], -support_all[kk[g["representative"]]], keys[g["representative"]]))
    diag["n_stable_rules"] = int(np.sum(freq >= cfg.pi_threshold))
    diag["n_stable_groups"] = len(stable)
    diag["n_groups"] = len(groups)
    diag["max_frequency"] = float(freq.max()) if freq.size else 0.0
    chosen = stable[: cfg.max_candidates]
    cands = [Candidate(rules[keep[g["representative"]]], float(freq[g["representative"]]),
                       int(round(support_all[kk[g["representative"]]])), g["group_frequency"], len(g["members"]))
             for g in chosen]
    return DiscoveryResult(cands, diag, [rules[i] for i in keep], freq)


# --------------------------------------------------------------------------------------
# 7. Inference: cluster-robust least squares and Holm step-down intervals
# --------------------------------------------------------------------------------------


def holm_stepdown(p: np.ndarray, alpha: float = ALPHA) -> dict:
    """Holm-Bonferroni: adjusted p, rejections, and the multiplier used for the matching interval.

    Rules before the first failure get multiplier m - rank (0-based rank); the failing rule and
    everything after it share the multiplier of the first failure, so an interval at level
    alpha / multiplier excludes 0 exactly for the rejected rules.
    """
    p = np.asarray(p, dtype=float)
    m = p.size
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    reject = np.zeros(m, dtype=bool)
    mult = np.empty(m)
    first_fail = m
    for rank, i in enumerate(order):
        if p[i] <= alpha / (m - rank):
            reject[i] = True
            mult[i] = m - rank
        else:
            first_fail = rank
            break
    for rank in range(first_fail, m):
        mult[order[rank]] = max(m - first_fail, 1)
    return {"p_adjusted": adj, "reject": reject, "multiplier": mult}


def _t_interval(est: float, se: float, df: float, level_alpha: float) -> tuple[float, float]:
    crit = float(stats.t.ppf(1.0 - level_alpha / 2.0, max(df, 1.0)))
    return est - crit * se, est + crit * se


def cluster_ols(D: np.ndarray, y: np.ndarray, codes: np.ndarray, n_clusters: int) -> dict:
    n, k = D.shape
    XtX = D.T @ D
    XtXinv = np.linalg.inv(XtX)
    beta = XtXinv @ (D.T @ y)
    resid = y - D @ beta
    S = np.empty((n_clusters, k))
    for j in range(k):
        S[:, j] = np.bincount(codes, weights=D[:, j] * resid, minlength=n_clusters)
    meat = S.T @ S
    g = float(n_clusters)
    c = (g / max(g - 1.0, 1.0)) * ((n - 1.0) / max(n - k, 1.0))
    V = c * XtXinv @ meat @ XtXinv
    return {"beta": beta, "V": V, "se": np.sqrt(np.clip(np.diag(V), 0.0, None)), "resid": resid, "n": n, "k": k,
            "n_clusters": int(n_clusters)}


def cluster_mean(y: np.ndarray, mask: np.ndarray | None, codes: np.ndarray, n_clusters_total: int,
                 alpha: float = ALPHA) -> dict:
    """Mean of y over a subset with a cluster-robust standard error (CR1) and a t interval."""
    if mask is None:
        yy, cc = y, codes
    else:
        yy, cc = y[mask], codes[mask]
    n = int(yy.size)
    if n == 0:
        return {"n": 0, "n_clusters": 0, "mean": None, "se": None, "p": None, "ci95": [None, None], "df": None}
    mean = float(yy.mean())
    ucodes, inv = np.unique(cc, return_inverse=True)
    g = int(ucodes.size)
    s = np.bincount(inv, weights=yy - mean, minlength=g)
    if g > 1:
        var = (g / (g - 1.0)) * float(np.sum(s ** 2)) / (n ** 2)
        se = math.sqrt(max(var, 0.0))
        df = g - 1.0
    else:
        se, df = float("nan"), 1.0
    if not (se > 0 and math.isfinite(se)):
        return {"n": n, "n_clusters": g, "mean": mean, "se": None if not math.isfinite(se) else se, "p": None,
                "ci95": [None, None], "df": df}
    t = mean / se
    p = float(2.0 * stats.t.sf(abs(t), df))
    lo, hi = _t_interval(mean, se, df, alpha)
    return {"n": n, "n_clusters": g, "mean": mean, "se": se, "t": t, "p": p, "ci95": [lo, hi], "df": df}


@dataclass
class InferenceResult:
    alpha0: dict
    rules: list[dict]
    passed: list[int]
    dropped_collinear: list[int]
    cells: list[dict]
    overall: dict
    diagnostics: dict


def infer(X: np.ndarray, y: np.ndarray, cluster_ids: Sequence[Any], candidates: Sequence[Candidate],
          cfg: CREConfig, min_support: int, specs: Sequence[ColumnSpec] | None = None, gloss=None,
          level_gloss=None, max_cell_rules: int = 6) -> InferenceResult:
    """Stage 2.  ``X``, ``y`` and ``cluster_ids`` must come from the inference half only."""
    y = np.asarray(y, dtype=np.float64)
    codes, uniques = pd.factorize(pd.Series(list(cluster_ids)).astype(str), sort=False)
    codes = np.asarray(codes)
    G = len(uniques)
    n = y.size
    overall = cluster_mean(y, None, codes, G, cfg.alpha)
    overall["sd_y"] = float(y.std(ddof=1)) if n > 1 else None
    diag: dict[str, Any] = {"n_inference_rows": int(n), "n_inference_clusters": int(G)}
    if not candidates:
        return InferenceResult({}, [], [], [], [], overall, diag)
    rules = [c.rule for c in candidates]
    M = rule_matrix(X, rules)
    support = M.sum(0)
    # design-only screening: drop rules without support, then rank-deficient columns (no outcomes used)
    dropped: list[int] = []
    active = [k for k in range(len(rules)) if support[k] > 0]
    dropped += [k for k in range(len(rules)) if support[k] == 0]
    while True:
        D = np.column_stack([np.ones(n)] + [M[:, k].astype(np.float64) for k in active])
        rank = np.linalg.matrix_rank(D.T @ D) if D.shape[1] <= 64 else D.shape[1]
        if rank == D.shape[1] or len(active) == 0:
            break
        # drop the active rule with the lowest discovery frequency
        worst = min(active, key=lambda k: (candidates[k].frequency, -k))
        active.remove(worst)
        dropped.append(worst)
    diag["dropped_collinear_or_empty"] = sorted(dropped)
    if not active:
        return InferenceResult({}, [], [], sorted(dropped), [], overall, diag)
    fit = cluster_ols(D, y, codes, G)
    beta, se = fit["beta"], fit["se"]
    m = len(active)
    p_raw = np.empty(m)
    dfs = np.empty(m)
    g_rule = np.empty(m, dtype=int)
    for pos, k in enumerate(active):
        gr = int(np.unique(codes[M[:, k]]).size)
        g_rule[pos] = gr
        dfs[pos] = max(min(G, gr) - 1, 1)
        tstat = beta[pos + 1] / se[pos + 1] if se[pos + 1] > 0 else 0.0
        p_raw[pos] = float(2.0 * stats.t.sf(abs(tstat), dfs[pos]))
    holm = holm_stepdown(p_raw, cfg.alpha)
    rows: list[dict] = []
    passed: list[int] = []
    for pos, k in enumerate(active):
        est, s = float(beta[pos + 1]), float(se[pos + 1])
        mult = float(holm["multiplier"][pos])
        lo, hi = _t_interval(est, s, dfs[pos], cfg.alpha / mult)
        blo, bhi = _t_interval(est, s, dfs[pos], cfg.alpha / m)
        mask = M[:, k]
        inside = cluster_mean(y, mask, codes, G, cfg.alpha)
        outside = cluster_mean(y, ~mask, codes, G, cfg.alpha)
        ok = bool(holm["reject"][pos])
        row = {
            "candidate_index": int(k),
            "rule": rule_to_json(rules[k], specs, gloss, level_gloss) if specs is not None else {"rule": str(rules[k])},
            "discovery_frequency": candidates[k].frequency,
            "discovery_group_frequency": candidates[k].group_frequency,
            "discovery_group_size": candidates[k].group_size,
            "support_discovery": candidates[k].support_discovery,
            "support_inference": int(support[k]),
            "clusters_inference": int(g_rule[pos]),
            "additional_effect": est,
            "se_cluster": s,
            "t": est / s if s > 0 else None,
            "df": float(dfs[pos]),
            "p_raw": float(p_raw[pos]),
            "p_holm": float(holm["p_adjusted"][pos]),
            "holm_multiplier": mult,
            "ci95_holm": [lo, hi],
            "ci95_bonferroni": [blo, bhi],
            "passed": ok,
            "direction": ("positive: larger inside the rule than outside" if est > 0
                          else "negative: smaller inside the rule than outside") if ok else None,
            "inside_rule_mean": inside,
            "outside_rule_mean": outside,
        }
        rows.append(row)
        if ok:
            passed.append(k)
    alpha0 = {"estimate": float(beta[0]), "se_cluster": float(se[0])}
    cells = _cells(M, y, codes, G, passed, rows, rules, specs, gloss, level_gloss, cfg, min_support, max_cell_rules)
    diag["n_candidates_tested"] = int(m)
    return InferenceResult(alpha0, rows, passed, sorted(dropped), cells, overall, diag)


def _cells(M: np.ndarray, y: np.ndarray, codes: np.ndarray, G: int, passed: list[int], rows: list[dict],
           rules: Sequence[Rule], specs, gloss, level_gloss, cfg: CREConfig, min_support: int,
           max_cell_rules: int) -> list[dict]:
    """Direct mean effect in every membership pattern of the passed rules (descriptive regions)."""
    if not passed:
        return []
    chosen = passed
    if len(chosen) > max_cell_rules:
        by_p = {r["candidate_index"]: r["p_raw"] for r in rows}
        chosen = sorted(passed, key=lambda k: by_p[k])[:max_cell_rules]
    sub = M[:, chosen].astype(np.int64)
    pattern = sub @ (1 << np.arange(len(chosen), dtype=np.int64))
    cells = []
    for code in np.unique(pattern):
        mask = pattern == code
        if mask.sum() < min_support:
            continue
        st = cluster_mean(y, mask, codes, G, cfg.alpha)
        members = [chosen[i] for i in range(len(chosen)) if (int(code) >> i) & 1]
        outs = [int(k) for k in chosen if k not in members]
        text = cell_text(members, outs, rules, specs, gloss, level_gloss) if specs is not None else ""
        cells.append({"pattern_code": int(code), "in_rules": [int(k) for k in members], "out_rules": outs,
                      "text": text, **st})
    if not cells:
        return []
    pvals = np.array([c["p"] if c.get("p") is not None else 1.0 for c in cells])
    h = holm_stepdown(pvals, cfg.alpha)
    for i, c in enumerate(cells):
        mean = c.get("mean")
        if mean is None or c.get("se") in (None, 0):
            c["ci95_holm"] = [None, None]
            c["region"] = "undetermined"
            continue
        df = c.get("df") or 1.0
        lo, hi = _t_interval(mean, c["se"], df, cfg.alpha / float(h["multiplier"][i]))
        c["p_holm"] = float(h["p_adjusted"][i])
        c["ci95_holm"] = [lo, hi]
        if lo > 0:
            c["region"] = "positive"
        elif hi < 0:
            c["region"] = "negative"
        else:
            c["region"] = "undetermined"
    return cells


# --------------------------------------------------------------------------------------
# 8. End-to-end helper
# --------------------------------------------------------------------------------------


def run_honest_cre(X: np.ndarray, y: np.ndarray, cluster_ids: Sequence[Any], cfg: CREConfig,
                   specs: Sequence[ColumnSpec],
                   seed: int, nthread: int = 8, salt: str = SPLIT_SALT, gloss=None, level_gloss=None,
                   progress=None) -> dict:
    """Split by cluster, discover on one half, infer on the other.  Returns plain Python objects."""
    is_inf = assign_split(cluster_ids, salt)
    ids = np.asarray([str(c) for c in cluster_ids], dtype=object)
    digest = split_digest(ids[~is_inf], ids[is_inf], salt)
    Xd, yd, cd = X[~is_inf], y[~is_inf], ids[~is_inf]
    Xi, yi, ci = X[is_inf], y[is_inf], ids[is_inf]
    disc = discover(Xd, yd, cd, cfg, seed, nthread=nthread, progress=progress)
    inf = infer(Xi, yi, ci, disc.candidates, cfg, cfg.min_support(Xd.shape[0]), specs, gloss, level_gloss)
    return {"split": digest, "discovery": disc, "inference": inf}


def to_builtin(obj: Any) -> Any:
    """Recursively convert numpy scalars/arrays so that json.dump accepts the object."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_builtin(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj
