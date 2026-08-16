"""Leakage-safe selection and evaluation helpers for the CNN ensemble pipeline."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


POOLED_TRANSFORM_SELECTION_SCHEMA = "kalshiwx_pooled_cnn_transform_selection_v1"
ENSEMBLE_EVALUATION_SCHEMA = "kalshiwx_city_cnn_xgboost_ensemble_evaluation_v1"
TRANSFORMS = ("absolute_temperature", "baseline_residual")
SELECTION_FOLDS = (
    ("fold-2022", "2021-12-31", "2022"),
    ("fold-2023", "2022-12-31", "2023"),
    ("fold-2024", "2023-12-31", "2024"),
)
STACK_COLUMNS = ("ensemble_mean", "xgboost_summary", "patch_fusion_cnn")


def _read_json(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return payload


def select_pooled_cnn_transform(
    root: Path,
    *,
    transforms: Sequence[str] = TRANSFORMS,
    folds: Sequence[tuple[str, str, str]] = SELECTION_FOLDS,
    targets: Sequence[str] = ("high", "low"),
) -> dict[str, object]:
    """Select one transform by pooled RMSE across pre-2025 validation years."""

    records: dict[str, list[dict[str, object]]] = {}
    scores: dict[str, float] = {}
    for transform in transforms:
        transform_records = []
        squared_error_total = 0.0
        sample_total = 0
        for fold, refit_end, validation_year in folds:
            if validation_year > "2024":
                raise ValueError("pooled CNN transform selection may not use post-2024 labels")
            for target in targets:
                path = root / transform / fold / target / "metrics.json"
                payload = _read_json(path)
                if (
                    payload.get("target") != target
                    or payload.get("target_transform") != transform
                    or payload.get("refit_end") != refit_end
                ):
                    raise ValueError(f"pooled CNN selection metric identity mismatch: {path}")
                by_year = payload.get("evaluation_by_year")
                yearly = by_year.get(validation_year) if isinstance(by_year, dict) else None
                if not isinstance(yearly, dict):
                    raise ValueError(f"missing validation year {validation_year}: {path}")
                samples = yearly.get("samples")
                score = yearly.get("pooled_cnn_rmse_f")
                if (
                    not isinstance(samples, int)
                    or isinstance(samples, bool)
                    or samples < 1
                    or not isinstance(score, (int, float))
                    or isinstance(score, bool)
                    or not math.isfinite(score)
                    or score < 0.0
                ):
                    raise ValueError(f"invalid pooled CNN validation score: {path}")
                squared_error_total += samples * float(score) ** 2
                sample_total += samples
                transform_records.append({
                    "fold": fold,
                    "target": target,
                    "refit_end": refit_end,
                    "validation_year": validation_year,
                    "samples": samples,
                    "rmse_f": float(score),
                    "metrics_path": str(path),
                })
        if sample_total == 0:
            raise ValueError(f"pooled CNN transform has no validation samples: {transform}")
        scores[transform] = math.sqrt(squared_error_total / sample_total)
        records[transform] = transform_records
    selected = min(scores, key=lambda name: (scores[name], name))
    return {
        "schema_version": POOLED_TRANSFORM_SELECTION_SCHEMA,
        "selection_rule": "lowest_sample_weighted_rmse_on_2022_2024_only",
        "selected_target_transform": selected,
        "selected_rmse_f": scores[selected],
        "candidate_rmse_f": scores,
        "validation_years": [fold[2] for fold in folds],
        "uses_post_2024_labels": False,
        "records": records,
    }


def evaluate_stacked_predictions(
    paths: Sequence[tuple[str, str, Path]],
    *,
    columns: Sequence[str] = (
        "ensemble_mean", "xgboost_summary", "patch_fusion_cnn", "stacked_mean",
    ),
) -> dict[str, object]:
    """Aggregate city/lane prediction files without changing their row weights."""

    rows = []
    for site, target, path in paths:
        try:
            with path.open(newline="", encoding="utf-8") as stream:
                loaded = list(csv.DictReader(stream))
        except OSError as error:
            raise ValueError(f"could not read ensemble predictions {path}: {error}") from error
        if not loaded or not {"date", "actual_f", *columns}.issubset(loaded[0]):
            raise ValueError(f"ensemble prediction columns are incomplete: {path}")
        for row in loaded:
            rows.append((site, target, row))
    if not rows:
        raise ValueError("ensemble evaluation has no rows")

    def metrics(selected) -> dict[str, object]:
        actual = np.asarray([float(row["actual_f"]) for _, _, row in selected])
        baseline = np.asarray([float(row["ensemble_mean"]) for _, _, row in selected])
        baseline_rmse = float(np.sqrt(np.mean(np.square(actual - baseline))))
        result: dict[str, object] = {"samples": len(selected)}
        for column in columns:
            predicted = np.asarray([float(row[column]) for _, _, row in selected])
            score = float(np.sqrt(np.mean(np.square(actual - predicted))))
            result[column] = {
                "rmse_f": score,
                "mae_f": float(np.mean(np.abs(actual - predicted))),
                "bias_f": float(np.mean(predicted - actual)),
                "skill_vs_ensemble_rmse": (
                    0.0 if column == "ensemble_mean" else 1.0 - score / baseline_rmse
                ),
            }
        return result

    targets = sorted({target for _, target, _ in rows})
    sites = sorted({site for site, _, _ in rows})
    return {
        "schema_version": ENSEMBLE_EVALUATION_SCHEMA,
        "evaluation_period": {
            "start": min(row["date"] for _, _, row in rows),
            "end": max(row["date"] for _, _, row in rows),
        },
        "overall": metrics(rows),
        "by_target": {
            target: metrics([item for item in rows if item[1] == target])
            for target in targets
        },
        "by_site": {
            site: metrics([item for item in rows if item[0] == site])
            for site in sites
        },
    }


def validate_city_ensemble_artifacts(
    *,
    city_walk_forward_dir: Path,
    xgboost_walk_forward_dir: Path | None = None,
    final_cnn_dir: Path,
    ensemble_dir: Path,
    sites: Sequence[str],
    targets: Sequence[str] = ("high", "low"),
) -> dict[str, object]:
    """Validate every model and weight needed for city-wise prediction."""

    xgboost_walk_forward_dir = xgboost_walk_forward_dir or city_walk_forward_dir

    stacking_path = ensemble_dir / "stacking-manifest.json"
    stacking = _read_json(stacking_path)
    if stacking.get("fit_year") != 2022 or stacking.get("columns") != list(STACK_COLUMNS):
        raise ValueError(f"unexpected stacking contract: {stacking_path}")
    stacking_lanes = stacking.get("lanes")
    if not isinstance(stacking_lanes, dict):
        raise ValueError(f"stacking manifest has no lanes: {stacking_path}")

    inventory = {}
    for site in sites:
        for target in targets:
            lane = f"{site}/{target}"
            lane_weights = stacking_lanes.get(lane)
            weights = lane_weights.get("weights") if isinstance(lane_weights, dict) else None
            if not isinstance(weights, dict) or set(weights) != set(STACK_COLUMNS):
                raise ValueError(f"invalid stacking weights for {lane}: {stacking_path}")
            numeric_weights = {name: float(weights[name]) for name in STACK_COLUMNS}
            if (
                not all(math.isfinite(value) and value >= 0.0 for value in numeric_weights.values())
                or not math.isclose(sum(numeric_weights.values()), 1.0, abs_tol=1e-8)
            ):
                raise ValueError(f"invalid normalized stacking weights for {lane}")

            xgboost = (
                xgboost_walk_forward_dir / "fold-2024" / site / target
                / "xgboost_all_patches.joblib"
            )
            cnn = final_cnn_dir / site / target / "all_patch_fusion_cnn.pt"
            predictions = (
                ensemble_dir / "fold-2024" / site / target / "test_predictions.csv"
            )
            missing = [path for path in (xgboost, cnn, predictions) if not path.is_file()]
            if missing:
                raise ValueError(f"predictor artifact is missing for {lane}: {missing[0]}")
            inventory[lane] = {
                "weights": numeric_weights,
                "xgboost_model": str(xgboost),
                "cnn_model": str(cnn),
                "test_predictions": str(predictions),
            }
    expected = len(tuple(sites)) * len(tuple(targets))
    if len(inventory) != expected:
        raise ValueError(f"predictor inventory has {len(inventory)} lanes; expected {expected}")
    return {
        "stacking_fit_year": 2022,
        "columns": list(STACK_COLUMNS),
        "lane_count": len(inventory),
        "lanes": inventory,
    }


def validate_reusable_xgboost_walk_forward(
    root: Path,
    *,
    target_transform: str,
    sites: Sequence[str],
    targets: Sequence[str] = ("high", "low"),
) -> dict[str, object]:
    """Verify a completed XGBoost walk-forward run before reusing it."""

    manifest_path = root / "walk-forward-manifest.json"
    manifest = _read_json(manifest_path)
    if (
        manifest.get("target_transform") != target_transform
        or manifest.get("models") != ["xgboost_summary"]
    ):
        raise ValueError(f"XGBoost walk-forward manifest mismatch: {manifest_path}")
    lanes = {}
    for fold, train_end, validation_year in SELECTION_FOLDS:
        validation_end = f"{validation_year}-12-31"
        for site in sites:
            for target in targets:
                lane = root / fold / site / target
                metrics_path = lane / "metrics.json"
                metrics = _read_json(metrics_path)
                models = metrics.get("models")
                model = (
                    models.get("xgboost_summary", {})
                    if isinstance(models, dict) else {}
                )
                if (
                    metrics.get("target") != target
                    or metrics.get("target_transform") != target_transform
                    or metrics.get("split_dates") != {
                        "train_end": train_end,
                        "validation_end": validation_end,
                    }
                    or not isinstance(model, dict)
                    or model.get("target_transform") != target_transform
                ):
                    raise ValueError(f"XGBoost lane identity mismatch: {metrics_path}")
                required = (
                    lane / "xgboost_all_patches.joblib",
                    lane / "validation_predictions.csv",
                    lane / "test_predictions.csv",
                )
                missing = next((path for path in required if not path.is_file()), None)
                if missing is not None:
                    raise ValueError(f"XGBoost artifact is missing: {missing}")
                for predictions in required[1:]:
                    try:
                        with predictions.open(newline="", encoding="utf-8") as stream:
                            reader = csv.DictReader(stream)
                            row = next(reader, None)
                            columns = set(reader.fieldnames or ())
                    except OSError as error:
                        raise ValueError(
                            f"could not read XGBoost predictions {predictions}: {error}"
                        ) from error
                    expected = {"date", "actual_f", "ensemble_mean", "xgboost_summary"}
                    if row is None or not expected.issubset(columns):
                        raise ValueError(
                            f"XGBoost prediction columns are incomplete: {predictions}"
                        )
                lanes[f"{fold}/{site}/{target}"] = {
                    "model": str(required[0]),
                    "validation_predictions": str(required[1]),
                    "test_predictions": str(required[2]),
                }
    return {
        "root": str(root),
        "target_transform": target_transform,
        "lane_count": len(lanes),
        "lanes": lanes,
    }


__all__ = [
    "ENSEMBLE_EVALUATION_SCHEMA",
    "POOLED_TRANSFORM_SELECTION_SCHEMA",
    "SELECTION_FOLDS",
    "STACK_COLUMNS",
    "TRANSFORMS",
    "evaluate_stacked_predictions",
    "select_pooled_cnn_transform",
    "validate_city_ensemble_artifacts",
    "validate_reusable_xgboost_walk_forward",
]
