from datetime import date, datetime, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kalshiwx.supplemental import (
    DownloadedAsset,
    download_hrrr,
    download_indexed_grib,
    goes_scan_start,
    parse_grib_index,
    parse_integer_ranges,
    select_grib_index,
)
from kalshiwx.timing import (
    chicago_decision_time,
    chicago_research_timeline,
    chicago_settlement_window,
    hourly_index,
)


class SupplementalHelpersTests(unittest.TestCase):
    def test_integer_ranges(self):
        self.assertEqual(parse_integer_ranges(["1-3", "3,5", "8"]), [1, 2, 3, 5, 8])
        with self.assertRaisesRegex(ValueError, "descending"):
            parse_integer_ranges(["4-2"])

    def test_goes_scan_start(self):
        key = (
            "ABI-L2-ACMC/2026/195/13/"
            "OR_ABI-L2-ACMC-M6_G19_s20261951326177_e20261951328552_c20261951329308.nc"
        )
        self.assertEqual(
            goes_scan_start(key),
            datetime(2026, 7, 14, 13, 26, 17, tzinfo=timezone.utc),
        )

    def test_hrrr_archive_paths_are_exact(self):
        initialized = datetime(2019, 8, 24, 0, tzinfo=timezone.utc)
        returned = DownloadedAsset(
            source="test",
            url="https://example.test/hrrr",
            local_path="ignored",
            fetched_at="2026-07-26T00:00:00+00:00",
            byte_count=1,
            sha256="sha",
        )
        with patch(
            "kalshiwx.supplemental.download_s3_object",
            return_value=returned,
        ) as download:
            assets = download_hrrr(
                initialized,
                (0, 18),
                Path("archive"),
                indexes_only=True,
            )
        self.assertEqual(assets, [returned, returned])
        first_item, first_destination = download.call_args_list[0].args
        last_item, last_destination = download.call_args_list[-1].args
        self.assertEqual(
            first_item.key,
            "hrrr.20190824/conus/hrrr.t00z.wrfsfcf00.grib2.idx",
        )
        self.assertEqual(
            last_item.key,
            "hrrr.20190824/conus/hrrr.t00z.wrfsfcf18.grib2.idx",
        )
        self.assertEqual(
            first_destination,
            Path(
                "archive/hrrr.20190824/conus/"
                "hrrr.t00z.wrfsfcf00.grib2.idx"
            ),
        )
        self.assertEqual(first_item.bucket, "noaa-hrrr-bdp-pds")

    def test_grib_index_ranges_and_regex_selection(self):
        entries = parse_grib_index(
            "1:0:d=2026071412:TMP:2 m above ground:1 hour fcst:\n"
            "2:100:d=2026071412:TMP:2 m above ground:1 hour fcst:ens std dev\n"
            "3:250:d=2026071412:DPT:2 m above ground:1 hour fcst:\n"
        )
        self.assertEqual((entries[0].start, entries[0].end), (0, 99))
        self.assertIsNone(entries[-1].end)
        selected = select_grib_index(entries, [r":TMP:2 m above ground:[^:]+:$"])
        self.assertEqual([entry.message for entry in selected], [1])
        with self.assertRaisesRegex(ValueError, "matched no messages"):
            select_grib_index(entries, [r":WIND:"])

    def test_indexed_grib_cache_rejects_different_selection(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            index_path = root / "input.grib2.idx"
            index_path.write_text("1:0:d=x:TMP:surface:1 hour fcst:\n", encoding="utf-8")
            index = DownloadedAsset(
                source="test", url="https://example.test/input.grib2.idx",
                local_path=str(index_path), fetched_at="2026-01-01T00:00:00+00:00",
                byte_count=index_path.stat().st_size,
                sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(), metadata={},
            )
            destination = root / "selected.grib2"
            destination.write_bytes(b"GRIB7777")
            sidecar = destination.with_suffix(destination.suffix + ".metadata.json")
            sidecar.write_text(json.dumps({
                "source": "test selected", "url": "https://example.test/input.grib2",
                "local_path": str(destination), "fetched_at": "2026-01-01T00:00:00+00:00",
                "byte_count": 8, "sha256": hashlib.sha256(b"GRIB7777").hexdigest(),
                "upstream_last_modified": None, "upstream_etag": None,
                "metadata": {"selection_patterns": [":TMP:"], "index_sha256": index.sha256},
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "different patterns"):
                download_indexed_grib(index, destination, [":DPT:"])
            with patch("kalshiwx.supplemental._request_range") as request_range:
                cached = download_indexed_grib(index, destination, [":TMP:"])
            request_range.assert_not_called()
            self.assertEqual(cached.local_path, str(destination))


class ChicagoTimingTests(unittest.TestCase):
    def test_fixed_local_standard_settlement_day(self):
        start, end = chicago_settlement_window(date(2026, 7, 3))
        self.assertEqual(start, datetime(2026, 7, 3, 6, tzinfo=timezone.utc))
        self.assertEqual(end, datetime(2026, 7, 4, 6, tzinfo=timezone.utc))

    def test_high_and_low_research_axes(self):
        high_start, high_end = chicago_research_timeline(date(2026, 7, 3), "high")
        low_start, low_end = chicago_research_timeline(date(2026, 7, 3), "low")
        self.assertEqual(high_start, datetime(2026, 7, 3, 6, tzinfo=timezone.utc))
        self.assertEqual(low_start, datetime(2026, 7, 2, 18, tzinfo=timezone.utc))
        self.assertEqual(high_end, low_end)
        self.assertEqual(chicago_decision_time(date(2026, 7, 3), "high").hour, 14)
        self.assertEqual(chicago_decision_time(date(2026, 7, 3), "low").hour, 2)

    def test_hourly_index_rejects_off_axis_values(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        self.assertEqual(hourly_index(start, start, 25), 0)
        self.assertEqual(hourly_index(start.replace(hour=13), start, 25), 7)
        self.assertIsNone(hourly_index(start.replace(minute=30), start, 25))


if __name__ == "__main__":
    unittest.main()
