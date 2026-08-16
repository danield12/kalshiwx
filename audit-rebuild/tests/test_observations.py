import http.client
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from unittest.mock import patch
import urllib.error

from kalshiwx.locations import get_location
from kalshiwx.observations import (
    _normalize_cli_row,
    _validate_asos_identities,
    _validate_cli_identities,
    _whole_fahrenheit,
)
from kalshiwx.observations import ObservationClient
from kalshiwx.locations import LOCATIONS


class CliLabelTests(unittest.TestCase):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return b"recovered"

    def test_retries_connection_reset(self):
        client = ObservationClient()
        error = urllib.error.URLError(ConnectionResetError("temporary reset"))
        with (
            patch(
                "kalshiwx.observations.urllib.request.urlopen",
                side_effect=[error, self.Response()],
            ) as opener,
            patch("kalshiwx.observations.time.sleep") as sleeper,
        ):
            self.assertEqual(client._get("http://example.com"), b"recovered")
        self.assertEqual(opener.call_count, 2)
        sleeper.assert_called_once_with(1)

    def test_rejects_cli_station_identifier_mismatch(self):
        with self.assertRaisesRegex(ValueError, "CLI station identifier mismatch"):
            _validate_cli_identities(
                LOCATIONS["atlanta"],
                [{"valid": "2020-01-01", "station": "KBOS"}],
            )

    def test_new_orleans_cli_identifier_boundary(self):
        _validate_cli_identities(
            LOCATIONS["new-orleans"],
            [
                {"valid": "2022-09-30", "station": "KNEW"},
                {"valid": "2022-10-01", "station": "KMSY"},
            ],
        )

    def test_rejects_asos_station_identifier_mismatch(self):
        with self.assertRaisesRegex(ValueError, "ASOS station identifier mismatch"):
            _validate_asos_identities(
                LOCATIONS["atlanta"], [{"station": "BOS"}]
            )

    def test_normalizes_settlement_fields(self):
        row = _normalize_cli_row(
            {
                "valid": "2025-12-31",
                "high": 52,
                "low": "M",
                "high_time": "442 PM",
                "low_time": "MM",
                "link": "/api/1/nwstext/example",
            }
        )
        self.assertEqual(row["high"], 52)
        self.assertIsNone(row["low"])
        self.assertEqual(row["high_time"], "442 PM")
        self.assertIsNone(row["low_time"])
        self.assertEqual(row["link"], "https://mesonet.agron.iastate.edu/api/1/nwstext/example")

    def test_rejects_fractional_temperature(self):
        with self.assertRaises(ValueError):
            _whole_fahrenheit(52.5)

    def test_retries_incomplete_chunked_read(self):
        client = ObservationClient()

        class FakeResponse:
            def __init__(self):
                self.calls = 0

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                self.calls += 1
                if self.calls == 1:
                    raise http.client.IncompleteRead(b"", 0)
                return b"hello"

        response = FakeResponse()
        with patch("kalshiwx.observations.urllib.request.urlopen", return_value=response):
            self.assertEqual(client._get("http://example.com"), b"hello")

    def test_new_orleans_stitches_clinew_and_climsy(self):
        payloads = {
            "KNEW": {
                "results": [
                    {"valid": "2022-09-30", "station": "KNEW", "high": 80, "low": 60, "product": "CLINEW"},
                    {"valid": "2022-10-01", "station": "KNEW", "high": 81, "low": 61, "product": "CLINEW"},
                ]
            },
            "KMSY": {
                "results": [
                    {"valid": "2022-09-30", "station": "KMSY", "high": 82, "low": 62, "product": "CLIMSY"},
                    {"valid": "2022-10-01", "station": "KMSY", "high": 83, "low": 63, "product": "CLIMSY"},
                ]
            },
        }

        class FakeClient(ObservationClient):
            def _get(self, url):
                station = "KNEW" if "station=KNEW" in url else "KMSY"
                return json.dumps(payloads[station]).encode()

        with TemporaryDirectory() as directory:
            rows = FakeClient().cli_year(
                get_location("new-orleans"), 2022, Path(directory) / "2022.json"
            )
        self.assertEqual(
            [(row["valid"], row["high"], row["product"]) for row in rows],
            [("2022-09-30", 80, "CLINEW"), ("2022-10-01", 83, "CLIMSY")],
        )


if __name__ == "__main__":
    unittest.main()
