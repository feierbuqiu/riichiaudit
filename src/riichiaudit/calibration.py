"""The calibration that both scoring programs apply to stated probabilities before they compare models.

A logistic curve with two parameters is fitted to the log-odds of the stated probabilities, so that a model is not
judged by the scale on which it states them.
"""

from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def log_odds(p: np.ndarray) -> np.ndarray:
    """Log-odds; probabilities below 1e-6 count as 1e-6 and those above 1 - 1e-6 as 1 - 1e-6."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_calibration(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(b0, b1) of the maximum-likelihood fit y ~ sigmoid(b0 + b1 * log_odds(p)).

    Newton steps are halved until the loss falls, so that the fit also converges for overconfident probabilities and
    for answers that take few different values.  If all values are equal, b1 is 0 and the curve gives the observed
    rate.
    """
    p, y = np.asarray(p, float), np.asarray(y, float)
    v = log_odds(p)
    rate = np.clip(y.mean(), 0.5 / len(y), 1 - 0.5 / len(y))
    b = np.array([np.log(rate / (1 - rate)), 0.0])
    if np.ptp(v) < 1e-9:
        return b
    middle, spread = v.mean(), v.std()
    x = np.column_stack([np.ones(len(v)), (v - middle) / spread])

    def loss(b):
        z = x @ b
        return float(np.sum(np.logaddexp(0, z) - y * z))

    now = loss(b)
    for _ in range(100):
        s = sigmoid(x @ b)
        gradient = x.T @ (y - s)
        step = np.linalg.solve((x * (s * (1 - s))[:, None]).T @ x + 1e-9 * np.eye(2), gradient)
        size = 1.0
        while size > 1e-10 and not loss(b + size * step) < now:
            size /= 2
        if size <= 1e-10:
            break
        b = b + size * step
        now = loss(b)
        if np.abs(size * step).max() < 1e-12:
            break
    return np.array([b[0] - b[1] * middle / spread, b[1] / spread])
