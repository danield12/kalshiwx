from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from kalshiwx.chicago_features import _hourly_observations
from kalshiwx.bufkit import Profile, Station, SurfaceForecast
from kalshiwx.completeness import (
    assess_observation_window,
    validate_observation_window,
    validate_primary_model_component,
)


class CompletenessTests(unittest.TestCase):
    @staticmethod
    def _primary_component(initialized, end):
        station = Station("ksfo", "72494", 37.62, -122.36, 3.0, True)
        profiles = [
            Profile(
                station, initialized, initialized + timedelta(hours=lead), lead,
                ("PRES", "TMPC"),
                (
                    {"PRES": 1000.0, "TMPC": 20.0},
                    {"PRES": 500.0, "TMPC": -10.0},
                ),
            )
            for lead in range(end + 1)
        ]
        surfaces = [
            SurfaceForecast(
                initialized + timedelta(hours=lead), {"T2MS": 280.0},
            )
            for lead in range(end + 1)
        ]
        return profiles, surfaces

    def test_primary_validator_binds_every_profile_to_expected_cycle(self):
        initialized = datetime(2024, 1, 1, 6, tzinfo=timezone.utc)
        profiles, surfaces = self._primary_component(initialized, 2)
        shifted, _ = self._primary_component(initialized + timedelta(days=7), 2)
        with self.assertRaisesRegex(ValueError, "cycle/valid-time"):
            validate_primary_model_component(
                shifted, surfaces, initialized, model="gfs", required_lead=2,
                target_kind="high", site_timezone="America/New_York",
            )
        validate_primary_model_component(
            profiles, surfaces, initialized, model="gfs", required_lead=2,
            target_kind="high", site_timezone="America/New_York",
        )

    def test_primary_hrrr_structural_tail_is_only_pacific_low_f37(self):
        initialized = datetime(2024, 1, 1, 18, tzinfo=timezone.utc)
        profiles, surfaces = self._primary_component(initialized, 36)
        validate_primary_model_component(
            profiles, surfaces, initialized, model="hrrr", required_lead=37,
            target_kind="low", site_timezone="America/Los_Angeles",
        )
        for kind, zone, lead in (
            ("high", "America/Los_Angeles", 37),
            ("low", "America/Denver", 37),
            ("low", "America/Los_Angeles", 99),
        ):
            with self.subTest(kind=kind, zone=zone, lead=lead), self.assertRaises(
                ValueError
            ):
                validate_primary_model_component(
                    profiles, surfaces, initialized, model="hrrr",
                    required_lead=lead, target_kind=kind, site_timezone=zone,
                )

    def test_primary_validator_rejects_internal_required_t2ms_hole(self):
        initialized = datetime(2024, 1, 1, 6, tzinfo=timezone.utc)
        profiles, surfaces = self._primary_component(initialized, 2)
        surfaces[1] = SurfaceForecast(surfaces[1].valid_at, {"T2MS": None})
        with self.assertRaisesRegex(ValueError, "finite T2MS"):
            validate_primary_model_component(
                profiles, surfaces, initialized, model="gfs", required_lead=2,
                target_kind="high", site_timezone="America/New_York",
            )

    def test_observation_window_requires_each_hour(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        end = datetime(2026, 7, 3, 13, tzinfo=timezone.utc)
        rows = [
            {
                "valid": (start + timedelta(hours=hour, minutes=52)).strftime("%Y-%m-%d %H:%M"),
                "tmpf": "70",
            }
            for hour in range(8)
        ]
        self.assertEqual(validate_observation_window(rows, start, end), 8)
        with self.assertRaises(ValueError):
            validate_observation_window(rows[:-1], start, end)

    def test_one_gap_is_accepted_only_under_explicit_causal_mask_policy(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        end = datetime(2026, 7, 3, 13, tzinfo=timezone.utc)
        rows = [
            {
                "valid": (start + timedelta(hours=hour, minutes=52)).strftime(
                    "%Y-%m-%d %H:%M"
                ),
                "tmpf": "70",
            }
            for hour in range(8)
            if hour != 3
        ]
        # A later report cannot be used to fill the missing 09Z valid-time bin.
        rows.append({"valid": "2026-07-03 14:01", "tmpf": "71"})
        assessment = assess_observation_window(
            rows, start, end, cutoff=datetime(2026, 7, 3, 14, tzinfo=timezone.utc),
        )
        self.assertEqual(assessment.numeric_hours, 7)
        self.assertEqual(
            assessment.missing_bins,
            (datetime(2026, 7, 3, 9, tzinfo=timezone.utc),),
        )
        self.assertIsNone(assessment.values[3])
        self.assertEqual(
            validate_observation_window(
                rows,
                start,
                end,
                minimum_numeric_hours=7,
                maximum_missing_hours=1,
                cutoff=datetime(2026, 7, 3, 14, tzinfo=timezone.utc),
            ),
            7,
        )
        with self.assertRaises(ValueError):
            validate_observation_window(rows, start, end)

    def test_two_gaps_and_nonfinite_temperatures_fail_closed(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        end = datetime(2026, 7, 3, 13, tzinfo=timezone.utc)
        rows = [
            {
                "valid": (start + timedelta(hours=hour)).strftime("%Y-%m-%d %H:%M"),
                "tmpf": "nan" if hour == 2 else "70",
            }
            for hour in range(8)
            if hour != 5
        ]
        with self.assertRaises(ValueError):
            validate_observation_window(
                rows, start, end,
                minimum_numeric_hours=7, maximum_missing_hours=1,
            )

    def test_finite_tmpf_precedes_later_same_hour_metar_fallback(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {"valid": "2026-07-03 06:52", "tmpf": "70", "metar": ""},
            {
                "station": "XXX", "valid": "2026-07-03 06:55", "tmpf": "M",
                "metar": "KXXX 030655Z 00000KT 10SM CLR 30/20 "
                "RMK T03000200 MADISHF",
            },
        ]
        assessment = assess_observation_window(rows, start, start)
        self.assertEqual(assessment.values, (70.0,))
        self.assertEqual(assessment.temperature_sources, ("tmpf",))
        self.assertEqual(
            assessment.report_valid_times,
            (datetime(2026, 7, 3, 6, 52, tzinfo=timezone.utc),),
        )

    def test_metar_t_group_recovers_positive_and_negative_temperature(self):
        start = datetime(2019, 9, 18, 8, tzinfo=timezone.utc)
        rows = [
            {
                "station": "ATL", "valid": "2019-09-18 08:55", "tmpf": "M",
                "metar": "KATL 180855Z AUTO 03009KT 10SM CLR 26/19 "
                "A2996 RMK T02600190 MADISHF",
            },
            {
                "station": "DEN", "valid": "2019-09-18 09:55", "tmpf": "M",
                "metar": "KDEN 180955Z AUTO 00000KT 10SM CLR M05/M10 "
                "RMK T10501100 MADISHF",
            },
        ]
        assessment = assess_observation_window(
            rows, start, start + timedelta(hours=1),
        )
        self.assertAlmostEqual(assessment.values[0], 78.8)
        self.assertAlmostEqual(assessment.values[1], 23.0)
        self.assertEqual(
            assessment.temperature_sources,
            ("madishf_metar_t_whole_c", "madishf_metar_t_whole_c"),
        )

    def test_coarse_metar_token_is_explicit_fallback_and_malformed_is_missing(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {
                "station": "XXX", "valid": "2026-07-03 06:55", "tmpf": "M",
                "metar": "KXXX 030655Z AUTO 00000KT 10SM CLR M02/M05",
            },
            {
                "station": "XXX", "valid": "2026-07-03 07:55", "tmpf": "M",
                "metar": "KXXX 030755Z AUTO 00000KT T29999999 99/99",
            },
        ]
        assessment = assess_observation_window(
            rows, start, start + timedelta(hours=1),
        )
        self.assertAlmostEqual(assessment.values[0], 28.4)
        self.assertIsNone(assessment.values[1])
        self.assertEqual(
            assessment.temperature_sources,
            ("metar_temperature_token_whole_c", None),
        )

    def test_metar_fallback_never_crosses_bin_or_decision_cutoff(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [{
            "station": "XXX", "valid": "2026-07-03 07:01", "tmpf": "M",
            "metar": "KXXX 030701Z AUTO 00000KT 10SM CLR 20/10 RMK T02000100",
        }]
        assessment = assess_observation_window(
            rows, start, start,
            cutoff=datetime(2026, 7, 3, 7, tzinfo=timezone.utc),
        )
        self.assertEqual(assessment.numeric_hours, 0)
        self.assertEqual(assessment.temperature_sources, (None,))

    def test_metar_fallback_rejects_identity_time_correction_and_conflict(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {
                "station": "XXX", "valid": "2026-07-03 06:52", "tmpf": "M",
                "metar": "KYYY 030652Z 00000KT 10SM CLR 20/10 RMK T02000100",
            },
            {
                "station": "XXX", "valid": "2026-07-03 06:53", "tmpf": "M",
                "metar": "KXXX 030652Z 00000KT 10SM CLR 20/10 RMK T02000100",
            },
            {
                "station": "XXX", "valid": "2026-07-03 06:54", "tmpf": "M",
                "metar": "KXXX 030654Z COR 00000KT 10SM CLR 20/10 RMK T02000100",
            },
            {
                "station": "XXX", "valid": "2026-07-03 06:55", "tmpf": "M",
                "metar": "KXXX 030655Z 00000KT 10SM CLR 20/10 RMK T02000100",
            },
            {
                "station": "XXX", "valid": "2026-07-03 06:55", "tmpf": "M",
                "metar": "KXXX 030655Z 00000KT 10SM CLR 21/10 RMK T02100100",
            },
        ]
        assessment = assess_observation_window(rows, start, start)
        self.assertEqual(assessment.numeric_hours, 0)

    def test_official_tenths_group_is_distinct_from_madishf_whole_c(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [{
            "station": "XXX", "valid": "2026-07-03 06:52", "tmpf": "M",
            "metar": "KXXX 030652Z 00000KT 10SM CLR 26/18 RMK T02610183",
        }]
        assessment = assess_observation_window(rows, start, start)
        self.assertAlmostEqual(assessment.values[0], 78.98)
        self.assertEqual(
            assessment.temperature_sources, ("metar_t_group_tenths_c",),
        )

    def test_official_t_group_precedes_later_madishf_and_handles_negative_dew(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {
                "station": "XXX", "valid": "2026-07-03 06:52", "tmpf": "M",
                "metar": "KXXX 030652Z 00000KT 10SM CLR 22/M02 "
                "RMK T02201020",
            },
            {
                "station": "XXX", "valid": "2026-07-03 06:55", "tmpf": "M",
                "metar": "KXXX 030655Z 00000KT 10SM CLR 23/M02 "
                "RMK T02301020 MADISHF",
            },
        ]
        assessment = assess_observation_window(rows, start, start)
        self.assertAlmostEqual(assessment.values[0], 71.6)
        self.assertEqual(
            assessment.temperature_sources, ("metar_t_group_tenths_c",),
        )
        self.assertEqual(
            assessment.report_valid_times[0],
            datetime(2026, 7, 3, 6, 52, tzinfo=timezone.utc),
        )

    def test_coarse_body_accepts_missing_dew_but_rejects_malformed_tokens(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {
                "station": "XXX", "valid": "2026-07-03 06:52", "tmpf": "M",
                "metar": "KXXX 030652Z 00000KT 10SM CLR 02/",
            },
            {
                "station": "XXX", "valid": "2026-07-03 07:52", "tmpf": "M",
                "metar": "KXXX 030752Z 00000KT 10SM CLR 02///",
            },
            {
                "station": "XXX", "valid": "2026-07-03 08:52", "tmpf": "M",
                "metar": "KXXX 030852Z 00000KT 10SM CLR M/M",
            },
        ]
        assessment = assess_observation_window(
            rows, start, start + timedelta(hours=2),
        )
        self.assertAlmostEqual(assessment.values[0], 35.6)
        self.assertEqual(assessment.values[1:], (None, None))

    def test_multiple_or_pre_rmk_t_groups_and_negative_zero_fail_closed(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {
                "station": "XXX", "valid": "2026-07-03 06:52", "tmpf": "M",
                "metar": "KXXX 030652Z 00000KT 10SM T02000100 "
                "CLR 20/10 RMK T02000100 T02000100",
            },
            {
                "station": "XXX", "valid": "2026-07-03 07:52", "tmpf": "M",
                "metar": "KXXX 030752Z 00000KT 10SM T02000100 CLR 20/10",
            },
            {
                "station": "XXX", "valid": "2026-07-03 08:52", "tmpf": "M",
                "metar": "KXXX 030852Z 00000KT 10SM CLR 00/M01 "
                "RMK T10001010 MADISHF",
            },
        ]
        assessment = assess_observation_window(
            rows, start, start + timedelta(hours=2),
        )
        self.assertEqual(assessment.numeric_hours, 0)

    def test_implausible_native_and_t_group_temperatures_fail_closed(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {"valid": "2026-07-03 06:52", "tmpf": "999", "metar": ""},
            {
                "station": "XXX", "valid": "2026-07-03 07:52", "tmpf": "M",
                "metar": "KXXX 030752Z 00000KT 10SM CLR 70/20 RMK T07000200",
            },
        ]
        assessment = assess_observation_window(
            rows, start, start + timedelta(hours=1),
        )
        self.assertEqual(assessment.numeric_hours, 0)

    def test_native_tmpf_must_agree_with_same_report_metar_temperature(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        rows = [
            {
                "station": "XXX", "valid": "2026-07-03 06:52", "tmpf": "70",
                "metar": "KXXX 030652Z 00000KT 10SM CLR 40/20 RMK T04000200",
            },
            {
                "station": "XXX", "valid": "2026-07-03 07:52", "tmpf": "79",
                "metar": "KXXX 030752Z 00000KT 10SM CLR 26/18 RMK T02610183",
            },
        ]
        assessment = assess_observation_window(
            rows, start, start + timedelta(hours=1),
        )
        self.assertIsNone(assessment.values[0])
        self.assertEqual(assessment.values[1], 79.0)
        self.assertEqual(assessment.temperature_sources, (None, "tmpf"))

    def test_feature_tensor_preserves_gap_as_nan_with_zero_availability(self):
        start = datetime(2026, 7, 3, 6, tzinfo=timezone.utc)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "asos.csv"
            rows = ["valid,tmpf"]
            rows.extend(
                f"{start + timedelta(hours=hour):%Y-%m-%d %H:%M},70"
                for hour in range(8)
                if hour != 3
            )
            # This is after the decision and must neither count nor fill 09Z.
            rows.append("2026-07-03 14:01,99")
            path.write_text("\n".join(rows) + "\n", encoding="utf-8")
            values, available, assessment = _hourly_observations(
                path,
                start,
                datetime(2026, 7, 3, 14, tzinfo=timezone.utc),
                np,
            )
        self.assertEqual(assessment.numeric_hours, 7)
        self.assertTrue(np.isnan(values[3]))
        self.assertEqual(available.tolist(), [1, 1, 1, 0, 1, 1, 1, 1])
        self.assertNotIn(99.0, values[np.isfinite(values)].tolist())


if __name__ == "__main__":
    unittest.main()
