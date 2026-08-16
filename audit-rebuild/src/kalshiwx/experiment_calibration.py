"""Reusable probability calibration for chronological Kalshi experiments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import math
from typing import Iterable, Protocol

import numpy as np
from scipy.special import ndtr

from .profitability import bucket_hit


DEFAULT_TEMPERATURE_GRID = np.arange(-40.0, 141.0, dtype=np.float64)
QUANTILES = np.asarray(
    [0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98],
    dtype=np.float64,
)


@dataclass(frozen=True)
class Prediction:
    date: str
    actual: float
    prediction: float
    baseline: float
    sigma: float | None = None
    site: str = ""
    kind: str = ""


class TemperatureCalibrator(Protocol):
    def fit(self, rows: Iterable[Prediction]) -> "TemperatureCalibrator": ...
    def pmf(self, row: Prediction, grid: np.ndarray) -> np.ndarray: ...


def _normal_integer_pmf(mean: float, sigma: float, grid: np.ndarray) -> np.ndarray:
    sigma = max(1e-4, float(sigma))
    values = ndtr((grid + 0.5 - mean) / sigma) - ndtr((grid - 0.5 - mean) / sigma)
    total = float(values.sum())
    if total <= 0 or not np.isfinite(total):
        raise ValueError("temperature probability mass is invalid")
    return values / total


def meta_features(rows: Iterable[Prediction]) -> np.ndarray:
    output = []
    for row in rows:
        day = date.fromisoformat(row.date).timetuple().tm_yday
        angle = 2.0 * math.pi * day / 365.25
        difference = row.prediction - row.baseline
        output.append([
            row.prediction,
            row.baseline,
            difference,
            abs(difference),
            math.sin(angle),
            math.cos(angle),
        ])
    return np.asarray(output, dtype=np.float32)


class GaussianResidualCalibrator:
    """A lane-level Gaussian residual distribution."""

    def fit(self, rows: Iterable[Prediction]) -> "GaussianResidualCalibrator":
        values = tuple(rows)
        residuals = np.asarray(
            [row.actual - row.prediction for row in values],
            dtype=np.float64,
        )
        if len(residuals) < 2:
            raise ValueError("Gaussian calibration needs at least two rows")
        self.bias = float(residuals.mean())
        self.sigma = float(residuals.std())
        if self.sigma <= 0:
            raise ValueError("Gaussian residual spread is zero")
        return self

    def pmf(self, row: Prediction, grid: np.ndarray) -> np.ndarray:
        return _normal_integer_pmf(
            row.prediction + self.bias,
            self.sigma,
            grid,
        )


class LearnedSigmaCalibrator:
    """Calibrate a model's row-specific sigma with one bias and scale."""

    def fit(self, rows: Iterable[Prediction]) -> "LearnedSigmaCalibrator":
        values = tuple(rows)
        if len(values) < 2 or any(row.sigma is None or row.sigma <= 0 for row in values):
            raise ValueError("learned-sigma calibration requires positive sigma values")
        residuals = np.asarray(
            [row.actual - row.prediction for row in values],
            dtype=np.float64,
        )
        sigmas = np.asarray([row.sigma for row in values], dtype=np.float64)
        self.bias = float(residuals.mean())
        centered = residuals - self.bias
        self.scale = float(np.sqrt(np.mean(np.square(centered / sigmas))))
        self.scale = max(self.scale, 1e-4)
        return self

    def pmf(self, row: Prediction, grid: np.ndarray) -> np.ndarray:
        if row.sigma is None or row.sigma <= 0:
            raise ValueError("prediction row has no usable learned sigma")
        return _normal_integer_pmf(
            row.prediction + self.bias,
            row.sigma * self.scale,
            grid,
        )


class ConditionalEmpiricalCalibrator:
    """Kernel-weight historical residuals by forecast, disagreement, and season."""

    _SCALE = np.asarray([10.0, 10.0, 3.0, 2.0, 0.75, 0.75])

    def __init__(self, bandwidth_f: float = 0.65) -> None:
        if bandwidth_f <= 0:
            raise ValueError("bandwidth must be positive")
        self.bandwidth_f = float(bandwidth_f)

    def fit(self, rows: Iterable[Prediction]) -> "ConditionalEmpiricalCalibrator":
        self.rows = tuple(rows)
        if len(self.rows) < 10:
            raise ValueError("conditional empirical calibration needs at least ten rows")
        self.features = meta_features(self.rows)
        self.residuals = np.asarray(
            [row.actual - row.prediction for row in self.rows],
            dtype=np.float64,
        )
        return self

    def pmf(self, row: Prediction, grid: np.ndarray) -> np.ndarray:
        feature = meta_features((row,))[0]
        distance = np.sum(np.square((self.features - feature) / self._SCALE), axis=1)
        weights = np.exp(-0.5 * distance) + 1e-12
        centers = row.prediction + self.residuals
        mass = (
            (
                ndtr((grid[None, :] + 0.5 - centers[:, None]) / self.bandwidth_f)
                - ndtr((grid[None, :] - 0.5 - centers[:, None]) / self.bandwidth_f)
            )
            * weights[:, None]
        ).sum(axis=0)
        return mass / mass.sum()


class QuantileXGBoostCalibrator:
    """Conditional residual quantiles converted to a discrete temperature PMF."""

    def __init__(self, seed: int = 42, trees: int = 250) -> None:
        self.seed = int(seed)
        self.trees = int(trees)

    def fit(self, rows: Iterable[Prediction]) -> "QuantileXGBoostCalibrator":
        from xgboost import XGBRegressor

        values = tuple(rows)
        if len(values) < 30:
            raise ValueError("quantile calibration needs at least thirty rows")
        features = meta_features(values)
        residuals = np.asarray(
            [row.actual - row.prediction for row in values],
            dtype=np.float32,
        )
        self.models = []
        for quantile in QUANTILES:
            model = XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=float(quantile),
                n_estimators=self.trees,
                max_depth=3,
                learning_rate=0.04,
                subsample=0.85,
                colsample_bytree=0.9,
                n_jobs=-1,
                random_state=self.seed,
            )
            model.fit(features, residuals)
            self.models.append(model)
        return self

    def pmf(self, row: Prediction, grid: np.ndarray) -> np.ndarray:
        features = meta_features((row,))
        residual_quantiles = np.sort(np.asarray([
            model.predict(features)[0] for model in self.models
        ]))
        residual_samples = np.interp(
            np.linspace(0.001, 0.999, 999),
            QUANTILES,
            residual_quantiles,
        )
        centers = row.prediction + residual_samples
        mass = (
            ndtr((grid[None, :] + 0.5 - centers[:, None]) / 0.35)
            - ndtr((grid[None, :] - 0.5 - centers[:, None]) / 0.35)
        ).sum(axis=0)
        return mass / mass.sum()


class DiscreteXGBoostCalibrator:
    """Classify rounded forecast residuals and emit an integer-temperature PMF."""

    def __init__(self, seed: int = 42, trees: int = 350, residual_limit_f: int = 15) -> None:
        self.seed = int(seed)
        self.trees = int(trees)
        self.residual_limit_f = int(residual_limit_f)

    def fit(self, rows: Iterable[Prediction]) -> "DiscreteXGBoostCalibrator":
        from xgboost import XGBClassifier

        values = tuple(rows)
        if len(values) < 30:
            raise ValueError("discrete calibration needs at least thirty rows")
        residuals = np.asarray([
            int(np.clip(
                np.rint(row.actual - row.prediction),
                -self.residual_limit_f,
                self.residual_limit_f,
            ))
            for row in values
        ])
        self.classes = np.unique(residuals)
        if len(self.classes) < 2:
            raise ValueError("discrete residual target has only one class")
        class_index = np.searchsorted(self.classes, residuals)
        self.model = XGBClassifier(
            objective="multi:softprob",
            num_class=len(self.classes),
            n_estimators=self.trees,
            max_depth=4,
            learning_rate=0.035,
            min_child_weight=2,
            subsample=0.85,
            colsample_bytree=0.9,
            reg_lambda=5.0,
            n_jobs=-1,
            random_state=self.seed,
        )
        self.model.fit(meta_features(values), class_index)
        return self

    def pmf(self, row: Prediction, grid: np.ndarray) -> np.ndarray:
        class_probability = self.model.predict_proba(meta_features((row,)))[0]
        centers = row.prediction + self.classes
        components = (
            ndtr((grid[None, :] + 0.5 - centers[:, None]) / 0.30)
            - ndtr((grid[None, :] - 0.5 - centers[:, None]) / 0.30)
        )
        mass = (class_probability[:, None] * components).sum(axis=0)
        return mass / mass.sum()


def make_calibrator(name: str, *, seed: int = 42) -> TemperatureCalibrator:
    if name == "gaussian":
        return GaussianResidualCalibrator()
    if name == "learned_sigma":
        return LearnedSigmaCalibrator()
    if name == "conditional_empirical":
        return ConditionalEmpiricalCalibrator()
    if name == "quantile_xgboost":
        return QuantileXGBoostCalibrator(seed=seed)
    if name == "discrete_xgboost":
        return DiscreteXGBoostCalibrator(seed=seed)
    raise ValueError(f"unknown calibrator: {name}")


def contract_probability(market: dict, grid: np.ndarray, pmf: np.ndarray) -> float | None:
    hits = np.asarray([bucket_hit(market, float(value)) for value in grid])
    if any(value is None for value in hits):
        return None
    return float(pmf[np.asarray(hits, dtype=bool)].sum())


def normalized_market_probabilities(records: Iterable[dict]) -> dict[str, float]:
    values = {}
    for record in records:
        quote = record["quote"]
        yes_ask = float(quote["yes_ask"])
        yes_bid = 1.0 - float(quote["no_ask"])
        values[record["market"]["ticker"]] = max(1e-8, (yes_bid + yes_ask) / 2.0)
    total = sum(values.values())
    return {
        ticker: value / total
        for ticker, value in values.items()
    } if total else {}


def normalize_probabilities(values: dict[str, float]) -> dict[str, float]:
    clipped = {key: max(1e-12, float(value)) for key, value in values.items()}
    total = sum(clipped.values())
    if total <= 0:
        raise ValueError("probabilities have no mass")
    return {key: value / total for key, value in clipped.items()}


def geometric_market_blend(
    model: dict[str, float],
    market: dict[str, float],
    market_weight: float,
) -> dict[str, float]:
    if not 0.0 <= market_weight <= 1.0 or set(model) != set(market):
        raise ValueError("blend weight or probability keys are invalid")
    model = normalize_probabilities(model)
    market = normalize_probabilities(market)
    values = {
        key: math.exp(
            (1.0 - market_weight) * math.log(model[key])
            + market_weight * math.log(market[key])
        )
        for key in model
    }
    return normalize_probabilities(values)


def shrink_to_market(
    model: dict[str, float],
    market: dict[str, float],
    strength: float,
) -> dict[str, float]:
    if not 0.0 <= strength <= 1.0 or set(model) != set(market):
        raise ValueError("shrinkage strength or probability keys are invalid")
    model = normalize_probabilities(model)
    market = normalize_probabilities(market)
    return normalize_probabilities({
        key: market[key] + strength * (model[key] - market[key])
        for key in model
    })


def temperature_scores(
    calibrator: TemperatureCalibrator,
    rows: Iterable[Prediction],
    grid: np.ndarray = DEFAULT_TEMPERATURE_GRID,
) -> dict[str, float]:
    log_losses = []
    crps = []
    for row in rows:
        probability = calibrator.pmf(row, grid)
        index = int(np.argmin(np.abs(grid - row.actual)))
        log_losses.append(-math.log(max(1e-12, float(probability[index]))))
        observed_cdf = (grid >= row.actual).astype(float)
        crps.append(float(np.square(np.cumsum(probability) - observed_cdf).sum()))
    return {
        "temperature_log_loss": float(np.mean(log_losses)),
        "temperature_crps_f": float(np.mean(crps)),
    }
