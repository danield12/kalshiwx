import csv
import json
from pathlib import Path
import tempfile
import unittest

from kalshiwx.cnn_pipeline import (
    evaluate_stacked_predictions,
    select_pooled_cnn_transform,
    validate_city_ensemble_artifacts,
    validate_reusable_xgboost_walk_forward,
)
from scripts.build_stacked_predictions import merge_prediction_rows


class CnnPipelineTests(unittest.TestCase):
    def test_separate_model_predictions_merge_only_on_matching_rows(self):
        xgboost = [{
            "date": "2024-01-01", "actual_f": "50", "ensemble_mean": "49",
            "xgboost_summary": "51",
        }]
        cnn = [{
            "date": "2024-01-01", "actual_f": "50.0", "ensemble_mean": "49.0",
            "patch_fusion_cnn": "50.5",
        }]
        merged = merge_prediction_rows(xgboost, cnn, source="test")
        self.assertEqual(merged[0]["xgboost_summary"], "51")
        self.assertEqual(merged[0]["patch_fusion_cnn"], "50.5")
        cnn[0]["actual_f"] = "51"
        with self.assertRaisesRegex(ValueError, "actual_f differs"):
            merge_prediction_rows(xgboost, cnn, source="test")

    def test_transform_selection_uses_only_declared_pre_2025_years(self):
        folds = (
            ("fold-2023", "2022-12-31", "2023"),
            ("fold-2024", "2023-12-31", "2024"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for transform, rmse in (
                ("absolute_temperature", 2.5),
                ("baseline_residual", 2.0),
            ):
                for fold, refit_end, year in folds:
                    for target in ("high", "low"):
                        path = root / transform / fold / target / "metrics.json"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps({
                            "target": target,
                            "target_transform": transform,
                            "refit_end": refit_end,
                            "evaluation_by_year": {
                                year: {"samples": 10, "pooled_cnn_rmse_f": rmse},
                                "2025": {"samples": 10, "pooled_cnn_rmse_f": 0.01},
                            },
                        }), encoding="utf-8")
            selected = select_pooled_cnn_transform(root, folds=folds)
            self.assertEqual(
                selected["selected_target_transform"], "baseline_residual",
            )
            self.assertEqual(selected["validation_years"], ["2023", "2024"])
            self.assertFalse(selected["uses_post_2024_labels"])

    def test_stacked_evaluation_aggregates_matching_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=(
                    "date", "actual_f", "ensemble_mean", "xgboost_summary",
                    "patch_fusion_cnn", "stacked_mean",
                ))
                writer.writeheader()
                writer.writerows((
                    {
                        "date": "2025-01-01", "actual_f": 10,
                        "ensemble_mean": 8, "xgboost_summary": 9,
                        "patch_fusion_cnn": 11, "stacked_mean": 10,
                    },
                    {
                        "date": "2025-01-02", "actual_f": 12,
                        "ensemble_mean": 10, "xgboost_summary": 11,
                        "patch_fusion_cnn": 13, "stacked_mean": 12,
                    },
                ))
            result = evaluate_stacked_predictions((("chicago", "high", path),))
            self.assertEqual(result["overall"]["samples"], 2)
            self.assertEqual(result["overall"]["stacked_mean"]["rmse_f"], 0.0)
            self.assertEqual(result["evaluation_period"]["start"], "2025-01-01")

    def test_predictor_inventory_requires_models_and_normalized_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            city, xgb = root / "city", root / "xgb"
            final, ensemble = root / "final", root / "ensemble"
            paths = (
                xgb / "fold-2024" / "chicago" / "high" / "xgboost_all_patches.joblib",
                final / "chicago" / "high" / "all_patch_fusion_cnn.pt",
                ensemble / "fold-2024" / "chicago" / "high" / "test_predictions.csv",
            )
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            manifest = ensemble / "stacking-manifest.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps({
                "fit_year": 2022,
                "columns": [
                    "ensemble_mean", "xgboost_summary", "patch_fusion_cnn",
                ],
                "lanes": {
                    "chicago/high": {
                        "weights": {
                            "ensemble_mean": 0.2,
                            "xgboost_summary": 0.5,
                            "patch_fusion_cnn": 0.3,
                        },
                    },
                },
            }), encoding="utf-8")
            inventory = validate_city_ensemble_artifacts(
                city_walk_forward_dir=city,
                xgboost_walk_forward_dir=xgb,
                final_cnn_dir=final,
                ensemble_dir=ensemble,
                sites=("chicago",),
                targets=("high",),
            )
            self.assertEqual(inventory["lane_count"], 1)
            self.assertEqual(
                inventory["lanes"]["chicago/high"]["weights"]["xgboost_summary"],
                0.5,
            )

    def test_reusable_xgboost_inventory_validates_all_fold_identities(self):
        folds = (
            ("fold-2022", "2021-12-31", "2022-12-31"),
            ("fold-2023", "2022-12-31", "2023-12-31"),
            ("fold-2024", "2023-12-31", "2024-12-31"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "walk-forward-manifest.json").write_text(json.dumps({
                "target_transform": "baseline_residual",
                "models": ["xgboost_summary"],
            }), encoding="utf-8")
            for fold, train_end, validation_end in folds:
                lane = root / fold / "chicago" / "high"
                lane.mkdir(parents=True)
                (lane / "metrics.json").write_text(json.dumps({
                    "target": "high",
                    "target_transform": "baseline_residual",
                    "split_dates": {
                        "train_end": train_end,
                        "validation_end": validation_end,
                    },
                    "models": {"xgboost_summary": {
                        "target_transform": "baseline_residual",
                    }},
                }), encoding="utf-8")
                (lane / "xgboost_all_patches.joblib").touch()
                for name in ("validation_predictions.csv", "test_predictions.csv"):
                    with (lane / name).open("w", newline="", encoding="utf-8") as stream:
                        writer = csv.DictWriter(stream, fieldnames=(
                            "date", "actual_f", "ensemble_mean", "xgboost_summary",
                        ))
                        writer.writeheader()
                        writer.writerow({
                            "date": "2025-01-01", "actual_f": 1,
                            "ensemble_mean": 1, "xgboost_summary": 1,
                        })
            inventory = validate_reusable_xgboost_walk_forward(
                root,
                target_transform="baseline_residual",
                sites=("chicago",),
                targets=("high",),
            )
            self.assertEqual(inventory["lane_count"], 3)


if __name__ == "__main__":
    unittest.main()
