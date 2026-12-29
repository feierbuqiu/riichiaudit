"""Standardised effects, a bootstrap that resamples whole games, and Benjamini-Hochberg.

A comparison is described by aggregated tables: one row per (game, cell) with the number of units ``n`` and the sum of
the outcome ``s``.  Totals per cell for a bootstrap replicate are sparse-matrix products with the replicate's game
multiplicities, so no unit-level data is kept.

No conclusion is drawn from too few events: see ``enough_events``."""

from __future__ import annotations

from dataclasses import dataclass
import zlib

import numpy as np
import scipy.sparse as sp

SEED = 20261128
B_DEFAULT = 1000
KMIN = 30
MIN_EVENTS = 5.0


# ----------------------------------------------------------------------------------------------
# resampling
# ----------------------------------------------------------------------------------------------
def stat_rng(stat_id: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, zlib.crc32(stat_id.encode("utf-8"))]))


def multiplicities(stat_id: str, G: int, B: int = B_DEFAULT) -> np.ndarray:
    """(B, G) uint8: game multiplicities of B with-replacement resamples of G games (resample b: G draws)."""
    rng = stat_rng(stat_id)
    out = np.zeros((B, G), dtype=np.uint8)
    for b in range(B):
        out[b] = np.bincount(rng.integers(0, G, size=G), minlength=G)
    return out


def flip_masks(stat_id: str, G: int, B: int = B_DEFAULT) -> np.ndarray:
    """(B, G) bool: cluster label flips for the order-swap permutation test (each game flips with probability 1/2)."""
    rng = stat_rng(stat_id)
    return rng.random((B, G)) < 0.5


# ----------------------------------------------------------------------------------------------
# aggregated tables
# ----------------------------------------------------------------------------------------------
@dataclass
class Tab:
    """Aggregated units: g = game index (0..G-1), k = column id (0..K-1), n units, s sum of outcomes."""
    g: np.ndarray
    k: np.ndarray
    n: np.ndarray
    s: np.ndarray

    @staticmethod
    def empty() -> "Tab":
        z = np.zeros(0)
        return Tab(z.astype(np.int64), z.astype(np.int64), z, z)

    @property
    def nnz(self) -> int:
        return len(self.g)

    def total_n(self) -> float:
        return float(self.n.sum())


class Agg:
    """Streaming (game, column) aggregation: add chunks of units, `finish()` returns a Tab."""

    def __init__(self, width: int):
        self.width = int(width)                  # number of distinct columns, keys are g * width + k
        self.parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.rows = 0

    def add(self, g: np.ndarray, k: np.ndarray, y: np.ndarray | None = None, weight=None):
        if len(g) == 0:
            return
        key = g.astype(np.int64) * self.width + k.astype(np.int64)
        uk, inv = np.unique(key, return_inverse=True)
        n = np.bincount(inv, minlength=len(uk)).astype(np.float64) if weight is None else \
            np.bincount(inv, weights=weight, minlength=len(uk))
        s = np.zeros(len(uk)) if y is None else np.bincount(
            inv, weights=y.astype(np.float64), minlength=len(uk)
        )
        self.parts.append((uk, n, s))
        self.rows += len(g)
        if len(self.parts) >= 32:
            self._compact()

    def _compact(self):
        if len(self.parts) <= 1:
            return
        key = np.concatenate([p[0] for p in self.parts])
        n = np.concatenate([p[1] for p in self.parts])
        s = np.concatenate([p[2] for p in self.parts])
        uk, inv = np.unique(key, return_inverse=True)
        self.parts = [
            (
                uk, np.bincount(inv, weights=n, minlength=len(uk)),
                np.bincount(inv, weights=s, minlength=len(uk))
            )
        ]

    def finish(self) -> Tab:
        if not self.parts:
            return Tab.empty()
        self._compact()
        uk, n, s = self.parts[0]
        return Tab((uk // self.width).astype(np.int64), (uk % self.width).astype(np.int64), n, s)


def remap_columns(*tabs: Tab) -> tuple[list[Tab], np.ndarray]:
    """Give the columns that occur in any table compact ids; returns the tables and the original column ids."""
    allk = np.concatenate([t.k for t in tabs]) if tabs else np.zeros(0, dtype=np.int64)
    cols, _ = np.unique(allk, return_inverse=True)
    out = []
    for t in tabs:
        out.append(Tab(t.g, np.searchsorted(cols, t.k), t.n, t.s))
    return out, cols


def restrict_columns(tab: Tab, keep: np.ndarray) -> Tab:
    """Keep only rows whose column is in the boolean mask `keep` (indexed by column id)."""
    m = keep[tab.k]
    return Tab(tab.g[m], tab.k[m], tab.n[m], tab.s[m])


# ----------------------------------------------------------------------------------------------
# totals per column and replicate
# ----------------------------------------------------------------------------------------------
def totals(tab: Tab, K: int, G: int, M: np.ndarray | None, block: int = 100, max_nnz: int = 4_000_000):
    """(n, s) each (K, 1 + B): column 0 is the observed total (all multiplicities 1), columns 1.. the replicates.
    The sparse product is done in row (cell) blocks of at most `max_nnz` entries to bound memory."""
    B = 0 if M is None else M.shape[0]
    n_out = np.zeros((K, 1 + B))
    s_out = np.zeros((K, 1 + B))
    if tab.nnz == 0:
        return n_out, s_out
    n_out[:, 0] = np.bincount(tab.k, weights=tab.n, minlength=K)
    s_out[:, 0] = np.bincount(tab.k, weights=tab.s, minlength=K)
    if B == 0:
        return n_out, s_out
    gs, ginv = np.unique(tab.g, return_inverse=True)
    order = np.argsort(tab.k, kind="stable")
    ks = tab.k[order]
    cols = ginv[order].astype(np.int32)
    ns = tab.n[order].astype(np.float32)
    ss = tab.s[order].astype(np.float32)
    del order
    ptr = np.concatenate([[0], np.cumsum(np.bincount(ks, minlength=K))])
    spans = []
    r0 = 0
    while r0 < K:
        r1 = int(np.searchsorted(ptr, ptr[r0] + max_nnz, side="right")) - 1
        r1 = min(max(r1, r0 + 1), K)
        spans.append((r0, r1))
        r0 = r1
    for b0 in range(0, B, block):
        Mb = M[b0:b0 + block][:, gs].T.astype(np.float32)           # (games present, b)
        w = Mb.shape[1]
        for r0, r1 in spans:
            a, b = int(ptr[r0]), int(ptr[r1])
            if a == b:
                continue
            indptr = (ptr[r0:r1 + 1] - a).astype(np.int32)
            An = sp.csr_matrix((ns[a:b], cols[a:b], indptr), shape=(r1 - r0, len(gs)))
            As = sp.csr_matrix((ss[a:b], cols[a:b], indptr), shape=(r1 - r0, len(gs)))
            n_out[r0:r1, 1 + b0:1 + b0 + w] = An @ Mb
            s_out[r0:r1, 1 + b0:1 + b0 + w] = As @ Mb
    return n_out, s_out


def stream_totals(chunks, K_map: np.ndarray, K: int, G: int, M: np.ndarray | None, block: int = 100):
    """Control totals per column and replicate without ever holding the whole control table.
    chunks yields (g, cell, y) arrays; K_map maps a cell code to its column (-1 = not an exposure cell)."""
    B = 0 if M is None else M.shape[0]
    n_out = np.zeros((K, 1 + B))
    s_out = np.zeros((K, 1 + B))
    units = 0
    for g, cell, y in chunks:
        k = K_map[cell]
        keep = k >= 0
        if not keep.any():
            continue
        g, k, y = g[keep].astype(np.int64), k[keep].astype(np.int64), y[keep].astype(np.float64)
        units += len(g)
        key = g * K + k
        uk, inv = np.unique(key, return_inverse=True)
        n = np.bincount(inv, minlength=len(uk)).astype(np.float64)
        s = np.bincount(inv, weights=y, minlength=len(uk))
        ug, uc = uk // K, uk % K
        n_out[:, 0] += np.bincount(uc, weights=n, minlength=K)
        s_out[:, 0] += np.bincount(uc, weights=s, minlength=K)
        if B == 0:
            continue
        gs, ginv = np.unique(ug, return_inverse=True)
        An = sp.csr_matrix((n.astype(np.float32), (uc, ginv)), shape=(K, len(gs)))
        As = sp.csr_matrix((s.astype(np.float32), (uc, ginv)), shape=(K, len(gs)))
        for b0 in range(0, B, block):
            Mb = M[b0:b0 + block][:, gs].T.astype(np.float32)
            n_out[:, 1 + b0:1 + b0 + Mb.shape[1]] += An @ Mb
            s_out[:, 1 + b0:1 + b0 + Mb.shape[1]] += As @ Mb
    return n_out, s_out, units


def standardised(nE, sE, nC, sC, sel: np.ndarray | None = None, kmin: int = KMIN):
    """Standardised effect per replicate column.  Inputs (K, R).  sel: optional boolean (K,) subset of cells.
    Returns dict of arrays (R,): pE, pC, delta, coverage, ok (some cell retained)."""
    if sel is not None:
        nE, sE, nC, sC = nE[sel], sE[sel], nC[sel], sC[sel]
    expo = nE > 0
    keep = expo & (nC >= kmin)
    wE = np.where(keep, nE, 0.0)
    tot = wE.sum(axis=0)
    tot_all = nE.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pE = np.where(keep, sE, 0.0).sum(axis=0) / tot
        pC = (np.where(keep, wE * np.where(nC > 0, sC / np.where(nC > 0, nC, 1), 0.0), 0.0).sum(axis=0)) / tot
        cov = tot / tot_all
    return {"pE": pE, "pC": pC, "delta": pE - pC, "coverage": cov, "ok": tot > 0}


def percentile_ci(x: np.ndarray, level: float = 0.95):
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return (None, None)
    a = (1 - level) / 2
    return (float(np.percentile(x, 100 * a)), float(np.percentile(x, 100 * (1 - a))))


def enough_events(units: float, rate: float, null_rate: float, min_events: float = MIN_EVENTS) -> bool:
    """Whether a comparison of an observed ``rate`` among ``units`` with ``null_rate`` rests on enough events: at least
    ``min_events`` hits and ``min_events`` misses, counting the larger of the observed and the expected number."""
    if not all(np.isfinite(v) for v in (units, rate, null_rate)):
        return False
    return (units * max(rate, null_rate) >= min_events
            and units * max(1 - rate, 1 - null_rate) >= min_events)


def boot_p(delta_star: np.ndarray) -> float | None:
    """Two-sided bootstrap p value; None without finite replicates or when they do not vary."""
    x = delta_star[np.isfinite(delta_star)]
    B = len(x)
    if B == 0 or np.ptp(x) == 0:
        return None
    p = 2 * min((np.sum(x <= 0) + 1) / (B + 1), (np.sum(x >= 0) + 1) / (B + 1))
    return float(min(p, 1.0))


def summarise(obs: float, star: np.ndarray, *, units: float, rate: float, null_rate: float,
              extra: dict | None = None, min_events: float = MIN_EVENTS) -> dict:
    """Estimate, percentile intervals and p value of a statistic with bootstrap replicates ``star``.

    ``units``, ``rate`` and ``null_rate`` describe what the statistic was computed from: the number of exposed units,
    the outcome rate among them and the control rate.  With too few events (``enough_events``) no interval and no p
    value are given."""
    ok = enough_events(units, rate, null_rate, min_events)
    lo95, hi95 = percentile_ci(star, 0.95) if ok else (None, None)
    lo90, hi90 = percentile_ci(star, 0.90) if ok else (None, None)
    out = {"est": float(obs) if np.isfinite(obs) else None, "ci95": [lo95, hi95], "ci90": [lo90, hi90],
           "p": boot_p(star) if ok else None, "enough_events": ok}
    if extra:
        out.update(extra)
    return out


# ----------------------------------------------------------------------------------------------
# multiple comparison
# ----------------------------------------------------------------------------------------------
def benjamini_hochberg(p: list[float], q: float = 0.10) -> list[float]:
    """BH-adjusted q values (monotone), same order as the input."""
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p, kind="stable")
    ranked = np.asarray(p, dtype=float)[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out.tolist()


# ----------------------------------------------------------------------------------------------
# generic problem solver
# ----------------------------------------------------------------------------------------------
@dataclass
class MatchedResult:
    obs: dict
    star: dict
    K: int
    cols: np.ndarray
    totals: tuple


def solve_matched(E: list[Tab], C: Tab, G: int, M: np.ndarray | None, kmin: int = KMIN):
    """Standardised comparison of one or two exposure tables against one control table.
    With two exposure tables the effect is Delta(E0) - Delta(E1) (tile_contrast).
    Returns (obs dict, star dict (arrays over replicates), per-table totals for subset analyses)."""
    tabs, cols = remap_columns(*E, C)
    K = len(cols)
    totE = [totals(t, K, G, M) for t in tabs[:-1]]
    totC = totals(tabs[-1], K, G, M)
    return K, cols, totE, totC


def effect_from_totals(totE, totC, sel=None, kmin: int = KMIN, sign=(1, -1)):
    """-> dict with arrays over columns [obs, replicates...]."""
    res = [standardised(nE, sE, totC[0], totC[1], sel, kmin) for nE, sE in totE]
    if len(res) == 1:
        return res[0]
    out = {}
    for key in ("pE", "pC", "delta"):
        out[key] = sign[0] * res[0][key] + sign[1] * res[1][key]
    out["coverage"] = np.minimum(res[0]["coverage"], res[1]["coverage"])
    out["ok"] = res[0]["ok"] & res[1]["ok"]
    return out


def ratio(pE, pC):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(pC > 0, pE / pC, np.nan)


def solve_absolute(E: Tab, G: int, M: np.ndarray | None, ref: float):
    """No matching: pE = mean outcome of all exposure units; delta = pE - ref."""
    n, s = totals(Tab(E.g, np.zeros_like(E.k), E.n, E.s), 1, G, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        pE = s[0] / n[0]
    return {
        "pE": pE, "pC": np.full_like(pE, ref), "delta": pE - ref, "coverage": np.ones_like(pE),
        "ok": n[0] > 0, "n": n[0]
    }


def solve_two_sums(E: Tab, E2: Tab, G: int, M: np.ndarray | None):
    """Random placement: units carry two outcomes (observed in E.s, expectation in E2.s)."""
    n, s1 = totals(Tab(E.g, np.zeros_like(E.k), E.n, E.s), 1, G, M)
    _, s2 = totals(Tab(E2.g, np.zeros_like(E2.k), E2.n, E2.s), 1, G, M)
    with np.errstate(divide="ignore", invalid="ignore"):
        pE = s1[0] / n[0]
        pC = s2[0] / n[0]
    return {"pE": pE, "pC": pC, "delta": pE - pC, "coverage": np.ones_like(pE), "ok": n[0] > 0, "n": n[0]}
