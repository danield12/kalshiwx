#!/usr/bin/env python3
"""Fit lane-level model-stack weights on 2022 and apply them forward."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

from kalshiwx.locations import LOCATIONS
from kalshiwx.stacking import nonnegative_stacking_weights, stacked_prediction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--walk-forward-dir",
        type=Path,
        default=Path("artifacts/walk-forward"),
        help="default root used for both model families",
    )
    parser.add_argument(
        "--xgboost-walk-forward-dir", type=Path,
        help="optional completed XGBoost-only walk-forward root",
    )
    parser.add_argument(
        "--cnn-walk-forward-dir", type=Path,
        help="optional completed CNN-only walk-forward root",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/stacked-model"),
    )
    parser.add_argument("--model-column", action="append")
    return parser.parse_args()


def read(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def matrix(rows: list[dict], columns: tuple[str, ...]) -> np.ndarray:
    if not rows or not set(columns).issubset(rows[0]):
        raise ValueError(f"prediction file is missing one of: {columns}")
    return np.asarray(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=np.float64,
    )


def merge_prediction_rows(
    xgboost_rows: list[dict], cnn_rows: list[dict], *, source: str,
) -> list[dict]:
    """Join independently trained model predictions on an exact lane/date grid."""

    if len(xgboost_rows) != len(cnn_rows) or not xgboost_rows:
        raise ValueError(f"prediction row count differs between model roots: {source}")
    merged = []
    for xgboost, cnn in zip(xgboost_rows, cnn_rows, strict=True):
        if xgboost.get("date") != cnn.get("date"):
            raise ValueError(f"prediction dates differ between model roots: {source}")
        for column in ("actual_f", "ensemble_mean"):
            try:
                left, right = float(xgboost[column]), float(cnn[column])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    f"prediction identity column {column} is invalid: {source}"
                ) from error
            if not np.isclose(left, right, rtol=0.0, atol=1e-6):
                raise ValueError(
                    f"prediction {column} differs between model roots on "
                    f"{xgboost['date']}: {source}"
                )
        if "xgboost_summary" not in xgboost or "patch_fusion_cnn" not in cnn:
            raise ValueError(f"model prediction column is missing: {source}")
        merged.append({**xgboost, **cnn})
    return merged


def write(path: Path, rows: list[dict], prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    column = "stacked_mean"
    fields = [key for key in rows[0] if key != column] + [column]
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, value in zip(rows, prediction, strict=True):
            writer.writerow({**row, column: float(value)})
    os.replace(temporary, path)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    xgboost_root = args.xgboost_walk_forward_dir or args.walk_forward_dir
    cnn_root = args.cnn_walk_forward_dir or args.walk_forward_dir
    columns = tuple(args.model_column or (
        "ensemble_mean",
        "xgboost_summary",
        "patch_fusion_cnn",
    ))
    manifest = {
        "fit_year": 2022,
        "columns": list(columns),
        "xgboost_walk_forward_dir": str(xgboost_root),
        "cnn_walk_forward_dir": str(cnn_root),
        "lanes": {},
    }
    for site in LOCATIONS:
        for kind in ("high", "low"):
            relative = Path("fold-2022") / site / kind / "validation_predictions.csv"
            xgboost_fit_path = xgboost_root / relative
            cnn_fit_path = cnn_root / relative
            if not xgboost_fit_path.exists() or not cnn_fit_path.exists():
                missing = xgboost_fit_path if not xgboost_fit_path.exists() else cnn_fit_path
                raise SystemExit(f"missing stacking input: {missing}")
            fit_rows = merge_prediction_rows(
                read(xgboost_fit_path), read(cnn_fit_path), source=str(relative),
            )
            weights = nonnegative_stacking_weights(
                matrix(fit_rows, columns),
                np.asarray([float(row["actual_f"]) for row in fit_rows]),
            )
            manifest["lanes"][f"{site}/{kind}"] = {
                "weights": {
                    column: float(value)
                    for column, value in zip(columns, weights, strict=True)
                },
                "fit_rows": len(fit_rows),
            }
            for fold, filename in (
                ("fold-2023", "validation_predictions.csv"),
                ("fold-2024", "validation_predictions.csv"),
                ("fold-2024", "test_predictions.csv"),
            ):
                relative = Path(fold) / site / kind / filename
                xgboost_source = xgboost_root / relative
                cnn_source = cnn_root / relative
                if not xgboost_source.exists() or not cnn_source.exists():
                    missing = xgboost_source if not xgboost_source.exists() else cnn_source
                    raise SystemExit(f"missing stacking input: {missing}")
                rows = merge_prediction_rows(
                    read(xgboost_source), read(cnn_source), source=str(relative),
                )
                prediction = stacked_prediction(matrix(rows, columns), weights)
                write(args.output_dir / fold / site / kind / filename, rows, prediction)
    atomic_json(args.output_dir / "stacking-manifest.json", manifest)
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
