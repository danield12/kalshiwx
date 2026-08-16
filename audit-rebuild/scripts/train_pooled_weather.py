#!/usr/bin/env python3
"""Train one compact, site-balanced weather model across all 40 lanes."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path

import numpy as np

from kalshiwx.locations import LOCATIONS
from kalshiwx.pooled_features import canonical_feature_union, summarize_sequence
from kalshiwx.settlement_audit import conflict_dates_for


FOLDS = (
    ("fold-2022", "2021-12-31", "2022-12-31"),
    ("fold-2023", "2022-12-31", "2023-12-31"),
    ("fold-2024", "2023-12-31", "2024-12-31"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/pooled-weather"),
    )
    parser.add_argument(
        "--settlement-audit",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument("--trees", type=int, default=700)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_predictions(path: Path, rows: list[int], table: dict, prediction) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "date",
            "actual_f",
            "ensemble_mean",
            "pooled_weather_xgboost",
        ])
        for index, value in zip(rows, prediction, strict=True):
            writer.writerow([
                table["dates"][index],
                float(table["target"][index]),
                float(table["baseline"][index]),
                float(value),
            ])
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.trees < 1 or not args.settlement_audit.exists():
        raise SystemExit("positive --trees and an existing settlement audit are required")
    paths = [
        args.dataset_dir / f"{site}_{kind}_patch_fusion_v1.npz"
        for site in LOCATIONS
        for kind in ("high", "low")
    ]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} prepared datasets are missing; first: {missing[0]}")
    name_groups = []
    for path in paths:
        with np.load(path, allow_pickle=False) as arrays:
            name_groups.append(tuple(str(value) for value in arrays["base_feature_names"]))
    canonical_names = canonical_feature_union(name_groups)
    site_names = tuple(LOCATIONS)
    feature_parts = []
    dates = []
    targets = []
    baselines = []
    sites = []
    kinds = []
    lane_eligible = []
    for path in paths:
        with np.load(path, allow_pickle=False) as arrays:
            site = str(arrays["site"])
            kind = str(arrays["target_kind"])
            print(f"[features] {site}/{kind}", flush=True)
            summarized = summarize_sequence(
                arrays["base_sequence"],
                arrays["base_feature_names"],
                canonical_names,
            )
            lane_dates = np.asarray(arrays["dates"], dtype=str)
            day = np.asarray([
                __import__("datetime").date.fromisoformat(value).timetuple().tm_yday
                for value in lane_dates
            ])
            angle = 2.0 * math.pi * day / 365.25
            location = LOCATIONS[site]
            metadata = np.column_stack([
                np.asarray(arrays["baseline"], dtype=np.float32),
                np.sin(angle),
                np.cos(angle),
                np.full(len(day), location.latitude / 90.0),
                np.full(len(day), location.longitude / 180.0),
                np.full(len(day), location.elevation_m / 2000.0),
                np.full(len(day), float(kind == "low")),
                *[
                    np.full(len(day), float(site == candidate))
                    for candidate in site_names
                ],
            ]).astype(np.float32)
            feature_parts.append(np.concatenate((metadata, summarized), axis=1))
            dates.extend(lane_dates)
            targets.extend(np.asarray(arrays["target"], dtype=np.float32))
            baselines.extend(np.asarray(arrays["baseline"], dtype=np.float32))
            sites.extend([site] * len(lane_dates))
            kinds.extend([kind] * len(lane_dates))
            required = [
                str(value) for value in arrays["patch_block_names"]
                if str(value).startswith("nbm_core_co_surface")
            ]
            eligible = np.logical_and.reduce([
                np.asarray(arrays[f"{name}_present"], dtype=bool)
                for name in required
            ])
            conflicts = set(conflict_dates_for(args.settlement_audit, site, kind))
            eligible &= ~np.isin(lane_dates, list(conflicts))
            lane_eligible.extend(eligible)
    table = {
        "features": np.concatenate(feature_parts, axis=0),
        "dates": np.asarray(dates, dtype=str),
        "target": np.asarray(targets, dtype=np.float32),
        "baseline": np.asarray(baselines, dtype=np.float32),
        "site": np.asarray(sites, dtype=str),
        "kind": np.asarray(kinds, dtype=str),
        "eligible": np.asarray(lane_eligible, dtype=bool),
    }
    del feature_parts
    from joblib import dump
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from xgboost import XGBRegressor

    def new_model():
        return make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            XGBRegressor(
                n_estimators=args.trees,
                max_depth=5,
                learning_rate=0.025,
                min_child_weight=5,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_lambda=10.0,
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=args.seed,
            ),
        )

    metrics = {
        "model": "pooled_weather_xgboost",
        "target_transform": "baseline_residual",
        "canonical_point_features": len(canonical_names),
        "summary_statistics_per_feature": 5,
        "matrix_features": int(table["features"].shape[1]),
        "folds": {},
        "test_metrics_withheld": True,
    }
    for fold, train_end, validation_end in FOLDS:
        train = table["eligible"] & (table["dates"] <= train_end)
        validation = (
            table["eligible"]
            & (table["dates"] > train_end)
            & (table["dates"] <= validation_end)
        )
        test = table["eligible"] & (table["dates"] > validation_end)
        def balanced_weights(selection):
            lane_count = defaultdict(int)
            for site, kind in zip(
                table["site"][selection],
                table["kind"][selection],
                strict=True,
            ):
                lane_count[(site, kind)] += 1
            result = np.asarray([
                1.0 / lane_count[(site, kind)]
                for site, kind in zip(
                    table["site"][selection],
                    table["kind"][selection],
                    strict=True,
                )
            ])
            return result * (len(result) / result.sum())

        weights = balanced_weights(train)
        target_residual = table["target"] - table["baseline"]
        model = new_model()
        model.fit(
            table["features"][train],
            target_residual[train],
            xgbregressor__sample_weight=weights,
        )
        validation_prediction = (
            table["baseline"][validation]
            + model.predict(table["features"][validation])
        )
        validation_indices = np.flatnonzero(validation)
        fold_root = args.output_dir / fold
        for site in site_names:
            for kind in ("high", "low"):
                selection = [
                    index for index in validation_indices
                    if table["site"][index] == site and table["kind"][index] == kind
                ]
                positions = np.flatnonzero([
                    table["site"][index] == site and table["kind"][index] == kind
                    for index in validation_indices
                ])
                write_predictions(
                    fold_root / site / kind / "validation_predictions.csv",
                    selection,
                    table,
                    validation_prediction[positions],
                )
        validation_rmse = float(np.sqrt(np.mean(np.square(
            table["target"][validation] - validation_prediction
        ))))
        if fold == "fold-2024":
            combined = train | validation
            final = new_model()
            final.fit(
                table["features"][combined],
                target_residual[combined],
                xgbregressor__sample_weight=balanced_weights(combined),
            )
            test_prediction = (
                table["baseline"][test] + final.predict(table["features"][test])
            )
            test_indices = np.flatnonzero(test)
            for site in site_names:
                for kind in ("high", "low"):
                    selection = [
                        index for index in test_indices
                        if table["site"][index] == site and table["kind"][index] == kind
                    ]
                    positions = np.flatnonzero([
                        table["site"][index] == site and table["kind"][index] == kind
                        for index in test_indices
                    ])
                    write_predictions(
                        fold_root / site / kind / "test_predictions.csv",
                        selection,
                        table,
                        test_prediction[positions],
                    )
            dump(final, fold_root / "pooled_weather_xgboost_final.joblib")
        dump(model, fold_root / "pooled_weather_xgboost_validation.joblib")
        metrics["folds"][fold] = {
            "train_end": train_end,
            "validation_end": validation_end,
            "train_rows": int(train.sum()),
            "validation_rows": int(validation.sum()),
            "test_rows": int(test.sum()),
            "validation_rmse_f": validation_rmse,
        }
        atomic_json(args.output_dir / "metrics.json", metrics)
    atomic_json(args.output_dir / "feature-schema.json", {
        "canonical_feature_names": list(canonical_names),
        "statistics": ["mean", "minimum", "maximum", "last", "coverage"],
        "site_order": list(site_names),
    })
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
