import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from kalshiwx.twc_settlements import (
    PROVIDER,
    capture_twc_primary,
    load_first_official,
    parse_twc_primary,
)


def result(
    icao: str,
    cli: str,
    city: str,
    *,
    status: str,
    maximum: int,
    minimum: int,
    official: bool,
) -> dict:
    return {
        "station": {
            "icao": icao,
            "cliId": cli,
            "city": city,
        },
        "data": {
            "stationId": cli,
            "location": city,
            "reportDate": "2026-08-12",
            "maxTemp": maximum,
            "minTemp": minimum,
            "isOfficial": official,
            "issueTime": "",
        },
        "status": status,
    }


def payload(*rows: dict) -> bytes:
    return json.dumps({
        "date": "2026-08-12",
        "results": list(rows),
    }, separators=(",", ":")).encode()


def opener_for(raw: bytes):
    def opener(request, timeout):
        if "date=2026-08-12" not in request.full_url or timeout != 30:
            raise AssertionError("unexpected TWC request")
        return io.BytesIO(raw)
    return opener


class TWCSettlementTests(unittest.TestCase):
    def test_parser_keeps_preliminary_for_audit_but_not_as_official(self):
        raw = payload(
            result(
                "KATL", "ATL", "Atlanta", status="official",
                maximum=93, minimum=71, official=True,
            ),
            result(
                "KAUS", "AUS", "Austin", status="preliminary",
                maximum=102, minimum=77, official=False,
            ),
        )
        rows = parse_twc_primary(
            raw,
            captured_at="2026-08-13T01:02:03Z",
            raw_capture="raw/2026-08-12/example.json",
            expected_date="2026-08-12",
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0].is_official)
        self.assertFalse(rows[1].is_official)
        self.assertEqual(rows[0].station_id, "KATL")
        self.assertEqual(rows[0].target_date, "2026-08-12")
        self.assertEqual(rows[0].provider, PROVIDER)
        self.assertEqual(rows[0].settlement_source, "https://weather.com/kalshi")
        self.assertEqual(rows[0].max_temp_f, 93)
        self.assertEqual(rows[0].checksum_sha256, hashlib.sha256(raw).hexdigest())

    def test_parser_fails_closed_on_contradictory_official_fields(self):
        raw = payload(result(
            "KATL", "ATL", "Atlanta", status="official",
            maximum=93, minimum=71, official=False,
        ))
        with self.assertRaisesRegex(ValueError, "contradictory"):
            parse_twc_primary(
                raw,
                captured_at="2026-08-13T01:02:03Z",
                raw_capture="raw/example.json",
            )

    def test_capture_writes_raw_manifest_and_only_official_label(self):
        raw = payload(
            result(
                "KATL", "ATL", "Atlanta", status="official",
                maximum=93, minimum=71, official=True,
            ),
            result(
                "KAUS", "AUS", "Austin", status="preliminary",
                maximum=102, minimum=77, official=False,
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture = capture_twc_primary(
                "2026-08-12",
                root,
                captured_at="2026-08-13T01:02:03.456789Z",
                opener=opener_for(raw),
            )
            self.assertEqual(capture.raw_path.read_bytes(), raw)
            self.assertEqual(len(capture.labels.accepted), 1)
            self.assertEqual(capture.labels.accepted[0].station_id, "KATL")
            labels = load_first_official(root / "first_official.jsonl")
            self.assertEqual(set(labels), {("2026-08-12", "KATL")})
            label = labels[("2026-08-12", "KATL")]
            self.assertEqual(label["status"], "official")
            self.assertEqual(label["raw_capture"], capture.records[0].raw_capture)
            self.assertEqual(label["checksum_sha256"], capture.checksum_sha256)
            manifest = [json.loads(line) for line in (
                root / "captures.jsonl"
            ).read_text().splitlines()]
            self.assertEqual(len(manifest), 1)
            self.assertEqual(manifest[0]["record_count"], 2)
            self.assertEqual(manifest[0]["official_record_count"], 1)
            self.assertEqual(manifest[0]["raw_capture"], capture.records[0].raw_capture)
            observations = [json.loads(line) for line in (
                root / "observations.jsonl"
            ).read_text().splitlines()]
            self.assertEqual([row["status"] for row in observations], [
                "official", "preliminary",
            ])
            self.assertTrue(all(row["raw_capture"] for row in observations))

    def test_later_official_value_never_replaces_first_observation(self):
        first = payload(result(
            "KATL", "ATL", "Atlanta", status="official",
            maximum=93, minimum=71, official=True,
        ))
        revised = payload(result(
            "KATL", "ATL", "Atlanta", status="official",
            maximum=94, minimum=71, official=True,
        ))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            capture_twc_primary(
                "2026-08-12", root,
                captured_at="2026-08-13T01:00:00Z",
                opener=opener_for(first),
            )
            second = capture_twc_primary(
                "2026-08-12", root,
                captured_at="2026-08-13T02:00:00Z",
                opener=opener_for(revised),
            )
            labels = load_first_official(root / "first_official.jsonl")
            self.assertEqual(labels[("2026-08-12", "KATL")]["max_temp_f"], 93)
            self.assertEqual(len(second.labels.accepted), 0)
            self.assertEqual(len(second.labels.conflicts), 1)
            self.assertEqual(len(list((root / "raw" / "2026-08-12").glob("*.json"))), 2)
            self.assertEqual(len((root / "captures.jsonl").read_text().splitlines()), 2)

    def test_preliminary_capture_can_be_followed_by_first_official(self):
        preliminary = payload(result(
            "KATL", "ATL", "Atlanta", status="preliminary",
            maximum=93, minimum=71, official=False,
        ))
        official = payload(result(
            "KATL", "ATL", "Atlanta", status="official",
            maximum=93, minimum=71, official=True,
        ))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initial = capture_twc_primary(
                "2026-08-12", root,
                captured_at="2026-08-13T01:00:00Z",
                opener=opener_for(preliminary),
            )
            self.assertEqual(initial.labels.accepted, ())
            final = capture_twc_primary(
                "2026-08-12", root,
                captured_at="2026-08-13T02:00:00Z",
                opener=opener_for(official),
            )
            self.assertEqual(len(final.labels.accepted), 1)


if __name__ == "__main__":
    unittest.main()
