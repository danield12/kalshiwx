#!/usr/bin/env python3
"""Benchmark completed pooled CNN blends and prepare 2025/2026 backtest rows."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from kalshiwx.stacking import nonnegative_stacking_weights, stacked_prediction


KINDS = ("high", "low")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--absolute-cnn-dir", type=Path,
        default=Path("artifacts/pooled-cnn-v1"),
    )
    parser.add_argument(
        "--residual-cnn-dir", type=Path,
        default=Path("artifacts/pooled-cnn-residual-v1"),
    )
    parser.add_argument(
        "--absolute-xgb-dir", type=Path,
        default=Path("artifacts/walk-forward-absolute-hrrr-v2/fold-2024"),
    )
    parser.add_argument(
        "--residual-xgb-dir", type=Path,
        default=Path("artifacts/walk-forward-residual-hrrr-v2/fold-2024"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/completed-pooled-blend-v1"),
    )
    return parser.parse_args()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_xgb(root: Path, kind: str, name: str) -> pd.DataFrame:
    frames = []
    for path in sorted(root.glob(f"*/{kind}/test_predictions.csv")):
        frame = pd.read_csv(path)
        frame.insert(0, "site", path.parent.parent.name)
        frames.append(frame.rename(columns={"xgboost_summary": name}))
    if not frames:
        raise ValueError(f"no {kind} XGBoost predictions found under {root}")
    return pd.concat(frames, ignore_index=True)


def load_kind(args: argparse.Namespace, kind: str) -> pd.DataFrame:
    keys = ["site", "date"]
    absolute = pd.read_csv(
        args.absolute_cnn_dir / kind / "test_predictions.csv",
    ).rename(columns={
        "pooled_cnn": "absolute_cnn",
        "pooled_cnn_sigma_f": "absolute_cnn_sigma_f",
    })
    residual = pd.read_csv(
        args.residual_cnn_dir / kind / "test_predictions.csv",
    ).rename(columns={
        "pooled_cnn": "residual_cnn",
        "pooled_cnn_sigma_f": "residual_cnn_sigma_f",
    })
    merged = absolute.merge(
        residual[
            keys + [
                "actual_f", "ensemble_mean", "residual_cnn",
                "residual_cnn_sigma_f",
            ]
        ],
        on=keys,
        validate="one_to_one",
        suffixes=("", "_residual"),
    )
    merged = merged.merge(
        load_xgb(args.absolute_xgb_dir, kind, "xgb_absolute"),
        on=keys,
        validate="one_to_one",
        suffixes=("", "_xgb_absolute"),
    ).merge(
        load_xgb(args.residual_xgb_dir, kind, "xgb_residual"),
        on=keys,
        validate="one_to_one",
        suffixes=("", "_xgb_residual"),
    )
    for suffix in ("_residual", "_xgb_absolute", "_xgb_residual"):
        if not np.allclose(merged["actual_f"], merged[f"actual_f{suffix}"]):
            raise ValueError(f"{kind} actual labels differ for {suffix}")
        if not np.allclose(
            merged["ensemble_mean"], merged[f"ensemble_mean{suffix}"],
        ):
            raise ValueError(f"{kind} weather baselines differ for {suffix}")
    merged["kind"] = kind
    merged["year"] = merged["date"].astype(str).str[:4]
    return merged


def score(frame: pd.DataFrame, column: str) -> dict[str, float | int]:
    error = frame[column].to_numpy(float) - frame["actual_f"].to_numpy(float)
    baseline_error = (
        frame["ensemble_mean"].to_numpy(float)
        - frame["actual_f"].to_numpy(float)
    )
    model_rmse = float(np.sqrt(np.mean(np.square(error))))
    baseline_rmse = float(np.sqrt(np.mean(np.square(baseline_error))))
    return {
        "samples": len(frame),
        "rmse_f": model_rmse,
        "mae_f": float(np.mean(np.abs(error))),
        "bias_f": float(np.mean(error)),
        "skill_vs_weather_ensemble": 1.0 - model_rmse / baseline_rmse,
    }


def prepare_variant(
    frame: pd.DataFrame,
    *,
    name: str,
    columns_by_kind: dict[str, tuple[str, ...]],
    output_dir: Path,
) -> dict[str, object]:
    variant = frame.copy()
    fit = variant["year"] == "2025"
    test = variant["year"] == "2026"
    if not fit.any() or not test.any():
        raise ValueError("blend benchmark requires both 2025 and 2026 rows")
    variant["equal_blend"] = np.nan
    variant["current_blend"] = np.nan
    variant["posthoc_blend"] = np.nan
    variant["selected_xgb"] = np.nan
    equal_weights_by_kind = {}
    fit_weights_by_kind = {}
    posthoc_weights_by_kind = {}
    for kind in KINDS:
        columns = columns_by_kind[kind]
        kind_rows = variant["kind"] == kind
        kind_fit = kind_rows & fit
        matrix = variant.loc[kind_rows, columns].to_numpy(float)
        equal_weights = np.full(len(columns), 1.0 / len(columns))
        fit_weights = nonnegative_stacking_weights(
            variant.loc[kind_fit, columns].to_numpy(float),
            variant.loc[kind_fit, "actual_f"].to_numpy(float),
        )
        posthoc_weights = nonnegative_stacking_weights(
            matrix, variant.loc[kind_rows, "actual_f"].to_numpy(float),
        )
        variant.loc[kind_rows, "equal_blend"] = stacked_prediction(
            matrix, equal_weights,
        )
        variant.loc[kind_rows, "current_blend"] = stacked_prediction(
            matrix, fit_weights,
        )
        variant.loc[kind_rows, "posthoc_blend"] = stacked_prediction(
            matrix, posthoc_weights,
        )
        variant.loc[kind_rows, "selected_xgb"] = variant.loc[
            kind_rows, columns[-1]
        ]
        equal_weights_by_kind[kind] = dict(
            zip(columns, equal_weights, strict=True),
        )
        fit_weights_by_kind[kind] = dict(zip(columns, fit_weights, strict=True))
        posthoc_weights_by_kind[kind] = dict(
            zip(columns, posthoc_weights, strict=True),
        )

    root = output_dir / name
    for (site, kind), lane in variant.groupby(["site", "kind"]):
        fields = [
            "date", "actual_f", "ensemble_mean", *columns_by_kind[str(kind)],
            "selected_xgb", "equal_blend", "current_blend",
        ]
        lane_dir = root / str(site) / str(kind)
        lane_dir.mkdir(parents=True, exist_ok=True)
        lane.loc[lane["year"] == "2025", fields].to_csv(
            lane_dir / "validation_predictions.csv", index=False,
        )
        lane.loc[lane["year"] == "2026", fields].to_csv(
            lane_dir / "test_predictions.csv", index=False,
        )

    periods = {
        "all_2025_plus": np.ones(len(variant), dtype=bool),
        "weight_fit_2025": fit.to_numpy(),
        "untouched_test_2026": test.to_numpy(),
    }
    metrics = {}
    component_columns = tuple(sorted({
        column for columns in columns_by_kind.values() for column in columns
    }))
    for period, selection in periods.items():
        selected = variant.loc[selection]
        metrics[period] = {
            "overall": {
                column: score(selected, column)
                for column in (
                    "ensemble_mean", *component_columns,
                    "equal_blend", "current_blend",
                    "posthoc_blend",
                )
            },
            "by_kind": {
                kind: {
                    column: score(selected[selected["kind"] == kind], column)
                    for column in (
                        "ensemble_mean", *columns_by_kind[kind], "equal_blend",
                        "current_blend", "posthoc_blend",
                    )
                }
                for kind in KINDS
            },
        }
    return {
        "name": name,
        "columns_by_kind": {
            kind: list(columns) for kind, columns in columns_by_kind.items()
        },
        "equal_weights_by_kind": equal_weights_by_kind,
        "weights_fit_on_2025_by_kind": fit_weights_by_kind,
        "posthoc_weights_fit_on_all_2025_plus_by_kind": posthoc_weights_by_kind,
        "metrics": metrics,
        "prediction_root": str(root),
    }


def main() -> int:
    args = parse_args()
    frame = pd.concat(
        [load_kind(args, kind) for kind in KINDS], ignore_index=True,
    )
    variants = [
        prepare_variant(
            frame,
            name="residual-xgb",
            columns_by_kind={kind: (
                "absolute_cnn", "residual_cnn", "xgb_residual",
            ) for kind in KINDS},
            output_dir=args.output_dir,
        ),
        prepare_variant(
            frame,
            name="absolute-xgb",
            columns_by_kind={kind: (
                "absolute_cnn", "residual_cnn", "xgb_absolute",
            ) for kind in KINDS},
            output_dir=args.output_dir,
        ),
        prepare_variant(
            frame,
            name="both-xgb",
            columns_by_kind={kind: (
                "absolute_cnn", "residual_cnn", "xgb_absolute", "xgb_residual",
            ) for kind in KINDS},
            output_dir=args.output_dir,
        ),
        prepare_variant(
            frame,
            name="hybrid-xgb",
            columns_by_kind={
                "high": ("absolute_cnn", "residual_cnn", "xgb_residual"),
                "low": ("absolute_cnn", "residual_cnn", "xgb_absolute"),
            },
            output_dir=args.output_dir,
        ),
    ]
    result = {
        "schema_version": "kalshiwx_completed_pooled_blend_benchmark_v1",
        "role": (
            "diagnostic only; 2025-fitted weights are evaluated on 2026 and "
            "must not replace the separate pre-2025 production selection"
        ),
        "rows": len(frame),
        "rows_by_year": {
            year: int(count) for year, count in frame["year"].value_counts().items()
        },
        "variants": variants,
    }
    atomic_json(args.output_dir / "metrics.json", result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
