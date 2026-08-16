from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.check_training_readiness import dataset_errors


class TrainingReadinessTests(unittest.TestCase):
    def write_lane(self, path: Path, *, blocks=(), dates=None, present=None) -> None:
        dates = dates or ["2024-01-01"]
        arrays = {
            "dataset_schema_version": np.asarray("patch_fusion_v2"),
            "site": np.asarray("chicago"),
            "target_kind": np.asarray("high"),
            "dates": np.asarray(dates),
            "target": np.ones(len(dates), dtype=np.float32),
            "baseline": np.ones(len(dates), dtype=np.float32),
            "base_sequence": np.ones((len(dates), 2, 3), dtype=np.float32),
            "patch_block_names": np.asarray(blocks),
        }
        for block in blocks:
            arrays[f"{block}_present"] = np.asarray(
                present if present is not None else np.ones(len(dates)),
                dtype=bool,
            )
        np.savez_compressed(path, **arrays)

    def test_rejects_manifested_dataset_without_spatial_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lane.npz"
            self.write_lane(path)
            errors = dataset_errors(path, "chicago", "high")
        self.assertIn("dataset has no spatial patch blocks", errors)
        self.assertIn("dataset has no required NBM core patch block", errors)

    def test_rejects_lane_that_cannot_populate_every_walk_forward_split(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lane.npz"
            self.write_lane(
                path,
                blocks=("nbm_core_co_surface_f001_f018_v1_fine",),
            )
            errors = dataset_errors(path, "chicago", "high")
        self.assertTrue(any("fold-2022 has insufficient" in value for value in errors))

    def test_accepts_identity_core_coverage_and_three_complete_folds(self):
        dates = []
        for year in range(2021, 2026):
            dates.extend(f"{year}-01-{day:02d}" for day in range(1, 32))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "lane.npz"
            self.write_lane(
                path,
                blocks=("nbm_core_co_surface_f001_f018_v1_fine",),
                dates=dates,
            )
            errors = dataset_errors(path, "chicago", "high")
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()
