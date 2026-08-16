import sqlite3
import tempfile
import unittest
from pathlib import Path

from kalshiwx.database import connect, record_sample_status, sample_is_complete, upsert_grid


class DatasetStatusTests(unittest.TestCase):
    def test_records_explicit_data_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "test.sqlite3"
            with connect(path) as db:
                grid_id = upsert_grid(db, "test", 40.0, -75.0)
                record_sample_status(db, grid_id, "2020-01-01", False, failure_reason="missing obs")
                self.assertEqual(
                    db.execute(
                        "SELECT status, data_flag, failure_reason FROM dataset_samples"
                    ).fetchone(),
                    ("incomplete", "MISSING_DATA", "missing obs"),
                )
                self.assertFalse(sample_is_complete(db, grid_id, "2020-01-01"))
                record_sample_status(db, grid_id, "2020-01-01", True, 6, 8, 8)
                self.assertEqual(
                    db.execute(
                        "SELECT status, data_flag FROM dataset_samples"
                    ).fetchone(),
                    ("complete", "OK"),
                )
                self.assertTrue(sample_is_complete(db, grid_id, "2020-01-01"))

    def test_migrates_existing_status_table(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.sqlite3"
            db = sqlite3.connect(path)
            db.executescript(
                "CREATE TABLE dataset_samples ("
                "grid_id INTEGER NOT NULL, target_date TEXT NOT NULL, "
                "status TEXT NOT NULL, model_component_count INTEGER NOT NULL DEFAULT 0, "
                "high_observation_hours INTEGER NOT NULL DEFAULT 0, "
                "low_observation_hours INTEGER NOT NULL DEFAULT 0, failure_reason TEXT, "
                "checked_at TEXT NOT NULL, PRIMARY KEY(grid_id, target_date));"
                "INSERT INTO dataset_samples VALUES "
                "(1, '2020-01-01', 'complete', 6, 8, 8, NULL, 'now');"
            )
            db.commit()
            db.close()
            with connect(path) as migrated:
                self.assertEqual(
                    migrated.execute(
                        "SELECT data_flag FROM dataset_samples"
                    ).fetchone()[0],
                    "OK",
                )


if __name__ == "__main__":
    unittest.main()
