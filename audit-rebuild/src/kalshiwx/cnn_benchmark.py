"""Runtime projection helpers for the multi-patch CNN benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable


@dataclass(frozen=True, slots=True)
class CnnWorkload:
    """Aggregate work performed by a sequential CNN walk-forward run."""

    model_count: int
    normalization_samples: int
    training_batches_per_epoch: int
    validation_batches_per_epoch: int
    prediction_batches: int

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.model_count == 0:
            raise ValueError("model_count must be positive")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def runtime_band(hours: float) -> str:
    """Return a deliberately coarse sequential wall-clock category."""

    if not math.isfinite(hours) or hours < 0:
        raise ValueError("hours must be finite and nonnegative")
    if hours <= 12:
        return "overnight"
    if hours <= 72:
        return "one_to_three_days"
    return "multi_day"


def project_cnn_runtime(
    workload: CnnWorkload,
    *,
    dataset_initialization_seconds: float,
    normalization_seconds_per_sample: float,
    training_seconds_per_batch: float,
    evaluation_seconds_per_batch: float,
    epoch_counts: Iterable[int] = (10, 20, 60),
    trials: int = 1,
) -> dict[str, object]:
    """Project sequential runtime from measured representative operations.

    Each model initializes one lazy dataset and fits normalization once. Every
    hyperparameter trial performs the requested number of training and
    validation epochs. Only the selected trial performs final validation/test
    prediction.
    """

    rates = {
        "dataset_initialization_seconds": dataset_initialization_seconds,
        "normalization_seconds_per_sample": normalization_seconds_per_sample,
        "training_seconds_per_batch": training_seconds_per_batch,
        "evaluation_seconds_per_batch": evaluation_seconds_per_batch,
    }
    for name, value in rates.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if isinstance(trials, bool) or not isinstance(trials, int) or trials < 1:
        raise ValueError("trials must be a positive integer")
    epochs = tuple(epoch_counts)
    if not epochs or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in epochs
    ):
        raise ValueError("epoch_counts must contain positive integers")

    initialization = dataset_initialization_seconds * workload.model_count
    normalization = (
        normalization_seconds_per_sample * workload.normalization_samples
    )
    prediction = evaluation_seconds_per_batch * workload.prediction_batches
    results: dict[str, object] = {}
    for epoch_count in epochs:
        per_epoch = (
            training_seconds_per_batch * workload.training_batches_per_epoch
            + evaluation_seconds_per_batch * workload.validation_batches_per_epoch
        )
        trial_work = per_epoch * epoch_count * trials
        total = initialization + normalization + trial_work + prediction
        hours = total / 3600.0
        results[str(epoch_count)] = {
            "epochs": epoch_count,
            "trials": trials,
            "initialization_hours": initialization / 3600.0,
            "normalization_hours": normalization / 3600.0,
            "training_and_validation_hours": trial_work / 3600.0,
            "prediction_hours": prediction / 3600.0,
            "total_hours": hours,
            "total_days": hours / 24.0,
            "runtime_band": runtime_band(hours),
        }
    return results


__all__ = ["CnnWorkload", "project_cnn_runtime", "runtime_band"]
