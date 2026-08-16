"""Leakage-safe nonnegative stacking helpers."""

from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def nonnegative_stacking_weights(
    predictions: np.ndarray,
    actual: np.ndarray,
) -> np.ndarray:
    values = np.asarray(predictions, dtype=np.float64)
    target = np.asarray(actual, dtype=np.float64)
    if values.ndim != 2 or target.shape != (values.shape[0],):
        raise ValueError("stacking shapes are incompatible")
    if values.shape[0] < values.shape[1] or not np.all(np.isfinite(values)):
        raise ValueError("stacking inputs are insufficient or nonfinite")
    weights, _residual = nnls(values, target)
    if weights.sum() <= 0:
        weights = np.ones(values.shape[1], dtype=np.float64)
    return weights / weights.sum()


def stacked_prediction(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = np.asarray(predictions, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if values.ndim != 2 or weights.shape != (values.shape[1],):
        raise ValueError("prediction and weight shapes are incompatible")
    return values @ weights
