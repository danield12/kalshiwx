"""Leakage-safe selection and split helpers for the final per-lane CNN refit."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
from typing import Mapping, Sequence

import numpy as np


FINAL_SELECTION_SCHEMA_VERSION = "kalshiwx_final_cnn_selection_v1"
CNN_PARAMETER_NAMES = (
    "temporal_width",
    "patch_width",
    "fusion_width",
    "dropout",
    "learning_rate",
    "weight_decay",
    "batch_size",
)


def _canonical_parameters(parameters: Mapping[str, object]) -> str:
    return json.dumps(
        {name: parameters[name] for name in CNN_PARAMETER_NAMES},
        sort_keys=True,
        separators=(",", ":"),
    )


def validate_final_cnn_selection(
    payload: object, *, source: str = "final CNN selection",
) -> dict[str, object]:
    if not isinstance(payload, dict) or payload.get("schema_version") != FINAL_SELECTION_SCHEMA_VERSION:
        raise ValueError(f"unsupported final CNN selection: {source}")
    parameters = payload.get("selected_parameters")
    if not isinstance(parameters, dict) or set(parameters) != set(CNN_PARAMETER_NAMES):
        raise ValueError(
            "final CNN selection parameters must be exactly "
            f"{list(CNN_PARAMETER_NAMES)}"
        )
    for name in ("temporal_width", "patch_width", "fusion_width", "batch_size"):
        value = parameters[name]
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"final CNN parameter {name} must be a positive integer")
    dropout = parameters["dropout"]
    if (
        not isinstance(dropout, (int, float))
        or isinstance(dropout, bool)
        or not 0.0 <= dropout < 1.0
    ):
        raise ValueError("final CNN parameter dropout must be in [0, 1)")
    for name in ("learning_rate", "weight_decay"):
        value = parameters[name]
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or value < 0.0
        ):
            raise ValueError(f"final CNN parameter {name} must be nonnegative")
    if parameters["learning_rate"] == 0.0:
        raise ValueError("final CNN parameter learning_rate must be positive")
    epochs = payload.get("fixed_epochs")
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs <= 0:
        raise ValueError("final CNN selection fixed_epochs must be a positive integer")
    fold_records = payload.get("fold_records")
    if not isinstance(fold_records, list) or not fold_records:
        raise ValueError("final CNN selection must contain pre-2025 fold_records")
    for record in fold_records:
        if not isinstance(record, dict):
            raise ValueError("final CNN selection fold_records must contain objects")
        validation_end = str(record.get("validation_end", ""))
        if not validation_end or validation_end > "2024-12-31":
            raise ValueError("final CNN selection may use validation only through 2024")
    return payload


def load_final_cnn_selection(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid final CNN selection {path}: {error}") from error
    return validate_final_cnn_selection(payload, source=str(path))


def final_refit_splits(
    dates: Sequence[object], refit_end: str, eligible: Sequence[bool],
) -> tuple[np.ndarray, np.ndarray]:
    dates_array = np.asarray(dates, dtype=str)
    eligible_array = np.asarray(eligible, dtype=bool)
    if dates_array.ndim != 1 or eligible_array.shape != dates_array.shape:
        raise ValueError("final-refit dates and eligibility must be matching vectors")
    train = eligible_array & (dates_array <= refit_end)
    evaluation = eligible_array & (dates_array > refit_end)
    if not train.any() or not evaluation.any():
        raise ValueError(
            "empty final-refit split after eligibility filtering: "
            f"train={int(train.sum())}, evaluation={int(evaluation.sum())}"
        )
    return train, evaluation


def build_final_cnn_selection(
    *,
    site: str,
    target: str,
    target_transform: str,
    selection_root: Path,
    fold_results: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Select one configuration by mean pre-2025 validation RMSE.

    ``fold_results`` contains one record per chronological fold. Each record
    must provide ``fold``, ``train_end``, ``validation_end``, ``metrics_path``,
    and the CNN ``trials`` list written by the production trainer.
    """

    if not fold_results:
        raise ValueError("at least one pre-2025 fold is required")
    per_fold: list[dict[str, tuple[dict[str, object], float, int]]] = []
    for fold in fold_results:
        validation_end = str(fold.get("validation_end", ""))
        if not validation_end or validation_end > "2024-12-31":
            raise ValueError("final CNN selection may use validation only through 2024")
        trials = fold.get("trials")
        if not isinstance(trials, list) or not trials:
            raise ValueError(f"fold {fold.get('fold')} has no CNN trials")
        configurations: dict[str, tuple[dict[str, object], float, int]] = {}
        for trial in trials:
            if not isinstance(trial, dict) or not isinstance(trial.get("parameters"), dict):
                raise ValueError(f"fold {fold.get('fold')} contains an invalid CNN trial")
            parameters = dict(trial["parameters"])
            if set(parameters) != set(CNN_PARAMETER_NAMES):
                raise ValueError(f"fold {fold.get('fold')} contains an incompatible CNN configuration")
            key = _canonical_parameters(parameters)
            if key in configurations:
                raise ValueError(f"fold {fold.get('fold')} repeats a CNN configuration")
            score = float(trial["validation_rmse_f"])
            epoch = int(trial["best_epoch"])
            if not np.isfinite(score) or epoch <= 0:
                raise ValueError(f"fold {fold.get('fold')} has invalid CNN trial results")
            configurations[key] = (parameters, score, epoch)
        per_fold.append(configurations)
    common = set(per_fold[0])
    for configurations in per_fold[1:]:
        common &= set(configurations)
    if not common:
        raise ValueError("pre-2025 folds have no common CNN configuration")
    ranked = []
    for key in sorted(common):
        records = [configurations[key] for configurations in per_fold]
        ranked.append((float(np.mean([item[1] for item in records])), key, records))
    mean_rmse, selected_key, records = min(ranked, key=lambda item: (item[0], item[1]))
    selected_parameters = records[0][0]
    fixed_epochs = int(statistics.median(item[2] for item in records))
    fold_records = []
    for fold, configurations in zip(fold_results, per_fold):
        _parameters, score, epoch = configurations[selected_key]
        fold_records.append({
            "fold": str(fold["fold"]),
            "train_end": str(fold["train_end"]),
            "validation_end": str(fold["validation_end"]),
            "metrics_path": str(fold["metrics_path"]),
            "validation_rmse_f": score,
            "best_epoch": epoch,
        })
    payload: dict[str, object] = {
        "schema_version": FINAL_SELECTION_SCHEMA_VERSION,
        "site": site,
        "target": target,
        "target_transform": target_transform,
        "selection_root": str(selection_root),
        "selection_rule": "lowest_mean_pre_2025_validation_rmse",
        "epoch_rule": "median_best_epoch_for_selected_configuration",
        "selected_parameters": selected_parameters,
        "fixed_epochs": fixed_epochs,
        "mean_validation_rmse_f": mean_rmse,
        "fold_records": fold_records,
    }
    return validate_final_cnn_selection(payload)


__all__ = [
    "CNN_PARAMETER_NAMES",
    "FINAL_SELECTION_SCHEMA_VERSION",
    "build_final_cnn_selection",
    "final_refit_splits",
    "load_final_cnn_selection",
    "validate_final_cnn_selection",
]
