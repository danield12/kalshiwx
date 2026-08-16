import unittest
import json
from pathlib import Path
import sqlite3
import tempfile

from kalshiwx.settlement_audit import (
    SCHEMA_VERSION,
    audit_records,
    conflict_dates_for,
    load_labels,
)


class SettlementAuditTest(unittest.TestCase):
    def test_conflict_is_reported(self):
        records = [{
            "market": {
                "ticker": "TEST-25JAN01-T90",
                "event_ticker": "TEST-25JAN01",
                "result": "yes",
                "strike_type": "greater",
                "floor_strike": 90,
            },
            "quote": {},
        }]
        labels = {
            ("austin", "2025-01-01"): {
                "high_f": 72,
                "low_f": 50,
                "product_id": "CLI",
                "raw_link": "example",
            },
        }
        result = audit_records(
            location="austin",
            kind="high",
            records=records,
            labels=labels,
        )
        self.assertEqual(result["records_checked"], 1)
        self.assertEqual(len(result["conflicts"]), 1)
        self.assertEqual(result["conflicts"][0]["date"], "2025-01-01")

    def test_missing_and_unsupported_are_counted(self):
        records = [
            {
                "market": {
                    "ticker": "MISSING",
                    "event_ticker": "TEST-25JAN01",
                    "result": "no",
                    "strike_type": "greater",
                    "floor_strike": 90,
                },
            },
            {
                "market": {
                    "ticker": "CUSTOM",
                    "event_ticker": "TEST-25JAN02",
                    "result": "yes",
                    "strike_type": "custom",
                },
            },
        ]
        labels = {
            ("austin", "2025-01-02"): {
                "high_f": 72,
                "low_f": 50,
                "product_id": None,
                "raw_link": None,
            },
        }
        result = audit_records(
            location="austin",
            kind="high",
            records=records,
            labels=labels,
        )
        self.assertEqual(result["records_missing_local_label"], 1)
        self.assertEqual(result["records_with_unsupported_strike"], 1)

    def test_conflict_dates_are_scoped_to_lane(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.json"
            path.write_text(json.dumps({
                "schema_version": SCHEMA_VERSION,
                "conflict_dates": {
                    "austin": {"high": ["2025-01-01"], "low": ["2025-01-02"]},
                },
            }))
            self.assertEqual(
                conflict_dates_for(path, "austin", "high"),
                ("2025-01-01",),
            )
            self.assertEqual(conflict_dates_for(path, "boston", "high"), ())

    def test_exact_expiration_value_catches_same_bucket_label_error(self):
        records = [{
            "market": {
                "ticker": "TEST-25JAN01-B70.5",
                "event_ticker": "TEST-25JAN01",
                "result": "yes",
                "expiration_value": "71.00",
                "strike_type": "between",
                "floor_strike": 70,
                "cap_strike": 72,
            },
        }]
        labels = {
            ("austin", "2025-01-01"): {
                "high_f": 72,
                "low_f": 50,
                "provider": "nws_cli",
                "status": "official",
            },
        }
        result = audit_records(
            location="austin", kind="high", records=records, labels=labels,
        )
        self.assertEqual(result["records_with_exact_label_mismatch"], 1)
        self.assertFalse(result["conflicts"][0]["bucket_conflict"])
        self.assertTrue(result["conflicts"][0]["exact_label_conflict"])

    def test_provider_switch_rejects_post_transition_cli_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "labels.sqlite"
            connection = sqlite3.connect(database)
            try:
                connection.executescript(
                    "CREATE TABLE grids (id INTEGER PRIMARY KEY, name TEXT);"
                    "CREATE TABLE climate_labels ("
                    "grid_id INTEGER, valid_date TEXT, high_f REAL, low_f REAL, "
                    "product_id TEXT, raw_link TEXT);"
                    "INSERT INTO grids VALUES (1, 'atlanta');"
                    "INSERT INTO climate_labels VALUES "
                    "(1, '2026-08-13', 93, 71, 'CLIATL', 'pre'),"
                    "(1, '2026-08-14', 99, 70, 'CLIATL', 'must-not-fallback');"
                )
                connection.commit()
            finally:
                connection.close()
            twc = root / "first_official.jsonl"
            twc.write_text(json.dumps({
                "target_date": "2026-08-14",
                "station_id": "KATL",
                "max_temp_f": 94,
                "min_temp_f": 72,
                "provider": "the_weather_company",
                "status": "official",
                "captured_at": "2026-08-15T12:00:00Z",
                "checksum_sha256": "abc",
                "raw_capture": "raw.json",
            }) + "\n")
            labels = load_labels(database, twc_first_official=twc)
            self.assertEqual(labels[("atlanta", "2026-08-13")]["high_f"], 93)
            self.assertEqual(labels[("atlanta", "2026-08-14")]["high_f"], 94)
            self.assertEqual(
                labels[("atlanta", "2026-08-14")]["provider"],
                "the_weather_company",
            )


if __name__ == "__main__":
    unittest.main()
