import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from kalshiwx.final_cnn import (
    build_final_cnn_selection,
    final_refit_splits,
    load_final_cnn_selection,
)
from scripts.train_all_patch_fusion import (
    final_evaluation_by_year,
    train_final_cnn,
)


def parameters(width, batch_size=4):
    return {
        "temporal_width": width,
        "patch_width": 32,
        "fusion_width": 96,
        "dropout": 0.1,
        "learning_rate": 1e-3,
        "weight_decay": 1e-5,
        "batch_size": batch_size,
    }


class FinalCnnSelectionTests(unittest.TestCase):
    def fold(self, name, validation_end, scores, epochs):
        return {
            "fold": name,
            "train_end": f"{int(validation_end[:4]) - 1}-12-31",
            "validation_end": validation_end,
            "metrics_path": f"{name}/metrics.json",
            "trials": [
                {
                    "parameters": parameters(width),
                    "validation_rmse_f": score,
                    "best_epoch": epoch,
                }
                for width, score, epoch in zip((16, 32), scores, epochs)
            ],
        }

    def test_selects_mean_validation_winner_and_median_epoch(self):
        folds = [
            self.fold("fold-2022", "2022-12-31", (2.0, 2.3), (5, 10)),
            self.fold("fold-2023", "2023-12-31", (3.0, 2.0), (7, 20)),
            self.fold("fold-2024", "2024-12-31", (3.0, 2.1), (9, 30)),
        ]
        result = build_final_cnn_selection(
            site="chicago",
            target="high",
            target_transform="absolute_temperature",
            selection_root=Path("artifacts/walk-forward-cnn-v1"),
            fold_results=folds,
        )
        self.assertEqual(result["selected_parameters"]["temporal_width"], 32)
        self.assertEqual(result["fixed_epochs"], 20)
        self.assertAlmostEqual(result["mean_validation_rmse_f"], 2.1333333333)
        self.assertEqual(len(result["fold_records"]), 3)

    def test_rejects_post_2024_selection_and_invalid_files(self):
        folds = [self.fold("fold-2025", "2025-12-31", (2.0, 2.1), (5, 6))]
        with self.assertRaisesRegex(ValueError, "through 2024"):
            build_final_cnn_selection(
                site="chicago",
                target="high",
                target_transform="absolute_temperature",
                selection_root=Path("selection"),
                fold_results=folds,
            )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "selection.json"
            path.write_text(json.dumps({"schema_version": "wrong"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported"):
                load_final_cnn_selection(path)

    def test_final_split_never_places_post_cutoff_rows_in_training(self):
        dates = np.asarray([
            "2023-01-01", "2024-12-31", "2025-01-01", "2026-07-12",
        ])
        train, evaluation = final_refit_splits(
            dates, "2024-12-31", [True, False, True, True],
        )
        np.testing.assert_array_equal(np.flatnonzero(train), [0])
        np.testing.assert_array_equal(np.flatnonzero(evaluation), [2, 3])
        self.assertFalse(np.any(train & evaluation))

    def test_fixed_epoch_refit_writes_checkpoint_and_evaluates_by_year(self):
        samples = 6
        arrays = {
            "base_sequence": np.arange(samples * 3 * 2, dtype=np.float32).reshape(samples, 3, 2),
            "target": np.asarray([60, 61, 62, 63, 64, 65], dtype=np.float32),
            "target_kind": np.asarray("high"),
            "site": np.asarray("chicago"),
            "core": np.ones((samples, 2, 1, 8, 8), dtype=np.float32),
            "core_mask": np.ones((samples, 2, 1, 8, 8), dtype=bool),
            "core_channels": np.asarray(["temperature"]),
        }
        train = np.asarray([True, True, True, True, False, False])
        evaluation = ~train
        selection = {
            "selected_parameters": {
                "temporal_width": 8,
                "patch_width": 8,
                "fusion_width": 16,
                "dropout": 0.0,
                "learning_rate": 1e-3,
                "weight_decay": 0.0,
                "batch_size": 2,
            },
            "fixed_epochs": 1,
        }
        args = SimpleNamespace(
            seed=7,
            torch_threads=1,
            loader_workers=0,
            prefetch_factor=2,
            device="cpu",
            target_transform="absolute_temperature",
            refit_end="2024-12-31",
        )
        with tempfile.TemporaryDirectory() as directory:
            prediction, info = train_final_cnn(
                arrays, ("core",), train, evaluation, args,
                Path(directory), selection,
            )
            self.assertTrue((Path(directory) / "all_patch_fusion_cnn.pt").exists())
            self.assertEqual(info["fixed_epochs"], 1)
            self.assertEqual(prediction["mean"].shape, (2,))
            self.assertTrue(np.isfinite(prediction["sigma"]).all())
            checkpoint = torch.load(
                Path(directory) / "all_patch_fusion_cnn.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(checkpoint["training_mode"], "final_refit")
        yearly = final_evaluation_by_year(
            ["2025-01-01", "2026-01-01"],
            [60.0, 62.0],
            [59.0, 61.0],
            [60.0, 62.0],
            [1.0, 1.0],
        )
        self.assertEqual(yearly["2025"]["samples"], 1)
        self.assertEqual(yearly["2026"]["samples"], 1)


if __name__ == "__main__":
    unittest.main()
