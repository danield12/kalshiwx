from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile
import unittest

from kalshiwx.asos_retry import failed_asos_dates, retry_failed_asos
from kalshiwx.locations import LOCATIONS


class AsosRetryTests(unittest.TestCase):
    def sample_state(self) -> dict:
        return {
            "schema_version": "historical_backfill_v3",
            "status": "complete_with_errors",
            "config": {
                "schema_version": "historical_backfill_v3",
                "data_root": "data",
                "sites": list(LOCATIONS),
                "max_storage_gb": 900.0,
                "reserve_free_gb": 0.0,
                "stations_per_site": 8,
                "station_radius_km": 300.0,
            },
            "tasks": {
                "2022-07-31/asos": {"status": "failed"},
                "2022-08-01/asos": {"status": "verified"},
                "2022-07-31/ndfd-high": {"status": "failed"},
            },
        }

    def test_failed_dates_only_select_asos(self):
        self.assertEqual(
            failed_asos_dates(self.sample_state()),
            [date(2022, 7, 31)],
        )

    def test_retry_checkpoints_verified_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = self.sample_state()
            state["config"]["data_root"] = str(root / "data")
            path = root / "state.json"
            path.write_text(json.dumps(state))

            def runner(start, end, locations, catalog, **kwargs):
                self.assertEqual(start.date(), date(2022, 7, 31))
                return {
                    "manifest_path": "manifest.json",
                    "row_count": 123,
                    "station_count": 10,
                }

            result = retry_failed_asos(path, catalog=(), runner=runner)
            self.assertEqual(result["repaired"], 1)
            saved = json.loads(path.read_text())
            self.assertEqual(saved["tasks"]["2022-07-31/asos"]["status"], "verified")
            self.assertEqual(saved["failed_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
