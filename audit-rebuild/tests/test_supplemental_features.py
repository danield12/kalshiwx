from datetime import date, datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from kalshiwx.supplemental_features import _guidance_value, append_downloaded_tabular_features

UTC = timezone.utc


class SupplementalFeatureJoinTests(unittest.TestCase):
    def test_categorical_guidance_is_encoded(self):
        self.assertEqual(_guidance_value({"is_missing": False, "numeric_value": None, "raw_value": "OV"}), 4.0)
        self.assertEqual(_guidance_value({"is_missing": False, "numeric_value": None, "raw_value": "NG"}), -1.0)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    @staticmethod
    def write_rows(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path)

    def test_nbm_lmp_and_nearby_asos_are_appended_cutoff_safely(self):
        target = date(2024, 7, 14)
        nbm_manifest = self.root / "station_guidance/manifests/nbm/2024/07/14/a.json"
        nbm_manifest.parent.mkdir(parents=True)
        nbm_manifest.write_text(json.dumps({"elements": ["TMP"]}))
        nbm_path = self.root / "station_guidance/nbm/product=nbh/year=2024/month=07/day=14/blend_nbhtx.t12z.parquet"
        self.write_rows(nbm_path, [{
            "site": "chicago", "element": "TMP", "numeric_value": 77.0,
            "is_missing": False, "available_at_proxy": datetime(2024, 7, 14, 12, 30, tzinfo=UTC),
            "upstream_available_at": None, "valid_at": datetime(2024, 7, 14, 15, tzinfo=UTC),
        }])

        lmp_manifest = self.root / "station_guidance/manifests/lmp/2024/07/a.json"
        lmp_manifest.parent.mkdir(parents=True)
        lmp_manifest.write_text(json.dumps({"elements": ["TMP"]}))
        lmp_path = self.root / "station_guidance/lmp/year=2024/month=07/lmp_lavtxt.202407.1230z.parquet"
        self.write_rows(lmp_path, [{
            "site": "chicago", "element": "TMP", "numeric_value": 78.0,
            "is_missing": False, "available_at_proxy": datetime(2024, 7, 14, 12, 45, tzinfo=UTC),
            "valid_at": datetime(2024, 7, 14, 16, tzinfo=UTC),
            "archive_cycle_at": datetime(2024, 7, 14, 12, 30, tzinfo=UTC),
        }])

        asos_path = self.root / "nearby_asos/2024/07/20240714T0600Z-20240715T0600Z.parquet"
        self.write_rows(asos_path, [{
            "station": "MDW", "valid": "2024-07-14T07:40:00+00:00",
            "tmpf": "70", "drct": "180", "skyc1": "OVC", "wxcodes": "RA",
        }])
        asos_path.with_suffix(".manifest.json").write_text(json.dumps({
            "stations_by_site": {"chicago": ["IL_ASOS:MDW"]},
            "selected_stations": {"IL_ASOS:MDW": {"sid": "MDW"}},
        }))

        base = {
            "dates": np.asarray([target.isoformat()]),
            "sequence": np.zeros((1, 25, 2), dtype=np.float32),
            "target": np.asarray([85.0], dtype=np.float32),
            "baseline": np.asarray([84.0], dtype=np.float32),
            "feature_names": np.asarray(["a", "b"]),
        }
        joined = append_downloaded_tabular_features(
            base, self.root, site="chicago", target_kind="high", stations_per_site=1,
        )
        names = joined["feature_names"].tolist()
        self.assertEqual(joined["sequence"].shape[2], len(names))
        self.assertEqual(joined["sequence"][0, 9, names.index("nbm_text_12z_nbh_TMP")], 77.0)
        self.assertEqual(joined["sequence"][0, 10, names.index("lmp_1230z_TMP")], 78.0)
        self.assertEqual(joined["sequence"][0, 1, names.index("nearby_asos_station_00_tmpf")], 70.0)
        self.assertEqual(joined["sequence"][0, 1, names.index("nearby_asos_station_00_rain")], 1.0)


if __name__ == "__main__":
    unittest.main()
