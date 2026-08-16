from datetime import datetime, timezone
import unittest
from unittest.mock import patch
import urllib.error

from kalshiwx.archive import ArchiveClient, haversine_km
from kalshiwx.bufkit import parse, parse_surface, station_from_header

SAMPLE = """SNPARM = PRES;TMPC;DWPC;HGHT
STNPRM = CAPE

STID = TST STNM = 999999 TIME = 260703/0400
SLAT = 40.00 SLON = -75.00 SELV = 100.0
STIM = 0
CAPE = 10.0

PRES TMPC DWPC HGHT
1000.0 20.0 10.0 100.0
900.0 15.0 -9999.0 1000.0

STID = TST STNM = 999999 TIME = 260703/2800
SLAT = 40.00 SLON = -75.00 SELV = 100.0
STIM = 24
PRES TMPC DWPC HGHT
1000.0 21.0 11.0 100.0

STID = TST STNM = 999999 TIME = 260704/0500
SLAT = 40.00 SLON = -75.00 SELV = 100.0
STIM = 25
PRES TMPC DWPC HGHT
1000.0 22.0 12.0 100.0
""".replace("TIME = 260703/2800", "TIME = 260704/0400")

SURFACE = """STN YYMMDD/HHMM PMSL T2MS
TD2M
999999 260703/0400 1012.0 20.0
10.0
999999 260703/0500 1011.0 21.0
-9999.0
999999 260704/0500 1010.0 22.0
11.0
"""

OLD_GFS_SAMPLE = SAMPLE.replace("STID = TST STNM", "STID = STNM")


class BufkitTests(unittest.TestCase):
    class Response:
        def __init__(self, payload=b"ok", declared_length=None):
            self.payload = payload
            self.headers = {
                "Content-Length": str(
                    len(payload) if declared_length is None else declared_length
                ),
            }

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def read(self):
            return self.payload

    def test_archive_client_retries_connection_refused(self):
        client = ArchiveClient(timeout=1)
        error = urllib.error.URLError(ConnectionRefusedError("temporarily refused"))
        with (
            patch(
                "kalshiwx.archive.urllib.request.urlopen",
                side_effect=[error, self.Response(b"recovered")],
            ) as opener,
            patch("kalshiwx.archive.time.sleep") as sleeper,
        ):
            self.assertEqual(client._get("https://example.invalid/data"), b"recovered")
        self.assertEqual(opener.call_count, 2)
        sleeper.assert_called_once_with(1)

    def test_archive_client_retries_truncated_body(self):
        client = ArchiveClient(timeout=1)
        with (
            patch(
                "kalshiwx.archive.urllib.request.urlopen",
                side_effect=[
                    self.Response(b"partial", declared_length=100),
                    self.Response(b"complete"),
                ],
            ) as opener,
            patch("kalshiwx.archive.time.sleep"),
        ):
            self.assertEqual(client._get("https://example.invalid/data"), b"complete")
        self.assertEqual(opener.call_count, 2)

    def test_archive_client_does_not_retry_definite_http_404(self):
        client = ArchiveClient(timeout=1)
        error = urllib.error.HTTPError(
            "https://example.invalid/missing", 404, "not found", {}, None,
        )
        with (
            patch("kalshiwx.archive.urllib.request.urlopen", side_effect=error) as opener,
            patch("kalshiwx.archive.time.sleep") as sleeper,
            self.assertRaises(urllib.error.HTTPError),
        ):
            client._get("https://example.invalid/missing")
        self.assertEqual(opener.call_count, 1)
        sleeper.assert_not_called()

    def test_station_header(self):
        station = station_from_header(SAMPLE)
        self.assertEqual((station.station_id, station.latitude, station.longitude), ("tst", 40.0, -75.0))
        self.assertTrue(station.station_id_present)

    def test_historical_blank_station_id_uses_filename_hint(self):
        station = station_from_header(OLD_GFS_SAMPLE, "KATL")
        self.assertEqual((station.station_id, station.station_number), ("katl", "999999"))
        self.assertFalse(station.station_id_present)
        profiles = parse(OLD_GFS_SAMPLE, 24, "KATL")
        self.assertEqual(len(profiles), 2)
        self.assertTrue(all(profile.station.station_id == "katl" for profile in profiles))
        self.assertTrue(all(
            not profile.station.station_id_present for profile in profiles
        ))

    def test_parse_includes_24_and_converts_missing(self):
        profiles = parse(SAMPLE, 24)
        self.assertEqual(len(profiles), 2)
        self.assertEqual(profiles[0].initialized_at, datetime(2026, 7, 3, 4, tzinfo=timezone.utc))
        self.assertEqual(profiles[1].lead_hours, 24)
        self.assertIsNone(profiles[0].levels[1]["DWPC"])

    def test_haversine(self):
        self.assertEqual(haversine_km(40, -75, 40, -75), 0)

    def test_parse_surface_filters_to_24_hours(self):
        initialized = datetime(2026, 7, 3, 4, tzinfo=timezone.utc)
        forecasts = parse_surface(SURFACE, initialized, 24)
        self.assertEqual(len(forecasts), 2)
        self.assertEqual(forecasts[0].values["T2MS"], 20.0)
        self.assertIsNone(forecasts[1].values["TD2M"])

    def test_parse_returns_rotated_profile_blocks_in_lead_order(self):
        # Mirror of the surface-section rotation: a year-crossing file can
        # list later-lead profile blocks first; lead order is canonical.
        first = SAMPLE.find("STID")
        second = SAMPLE.find("STID", first + 1)
        if second == -1:
            self.skipTest("fixture has a single profile block")
        rotated = SAMPLE[:first] + SAMPLE[second:] + SAMPLE[first:second]
        initialized = datetime(2026, 7, 3, 4, tzinfo=timezone.utc)
        straight = parse(SAMPLE, 24, "tst")
        shuffled = parse(rotated, 24, "tst")
        self.assertEqual(
            [profile.lead_hours for profile in shuffled],
            sorted(profile.lead_hours for profile in straight),
        )

    def test_parse_surface_returns_year_boundary_rows_in_time_order(self):
        # IEM-archived year-boundary files can list the January rows before
        # the December rows; valid time, not file order, is canonical.
        text = (
            "STN YYMMDD/HHMM PMSL T2MS\n"
            "TD2M\n"
            "999999 210101/0000 1010.0 22.0\n"
            "11.0\n"
            "999999 210101/0100 1009.0 23.0\n"
            "12.0\n"
            "999999 201230/2100 1012.0 20.0\n"
            "10.0\n"
            "999999 201230/2200 1011.0 21.0\n"
            "9.0\n"
        )
        initialized = datetime(2020, 12, 30, 21, tzinfo=timezone.utc)
        forecasts = parse_surface(text, initialized, 31)
        self.assertEqual(
            [forecast.valid_at for forecast in forecasts],
            sorted(forecast.valid_at for forecast in forecasts),
        )
        self.assertEqual(forecasts[0].valid_at, initialized)
        self.assertEqual(forecasts[0].values["T2MS"], 20.0)
        self.assertEqual(
            forecasts[-1].valid_at,
            datetime(2021, 1, 1, 1, tzinfo=timezone.utc),
        )
