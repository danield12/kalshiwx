import unittest

import numpy as np

from kalshiwx.seasonality import append_seasonality, encode_seasonality


class SeasonalityEncoderTests(unittest.TestCase):
    def test_none_and_combined_feature_contracts(self):
        dates = np.asarray(["2024-01-01", "2024-07-01"])
        empty, empty_names = encode_seasonality(
            dates, latitude=41.78412, longitude=-87.75515, mode="none",
        )
        self.assertEqual(empty.shape, (2, 0))
        self.assertEqual(empty_names, ())
        combined, names = encode_seasonality(
            dates, latitude=41.78412, longitude=-87.75515, mode="combined",
        )
        self.assertEqual(combined.shape, (2, 8))
        self.assertEqual(len(names), 8)
        self.assertEqual(names[0], "ordinal_day_fraction")
        self.assertEqual(names[-1], "decision_is_daylight")
        self.assertTrue(np.all(np.isfinite(combined)))

    def test_solar_features_follow_chicago_seasons(self):
        values, names = encode_seasonality(
            ["2024-01-15", "2024-07-15"],
            latitude=41.78412, longitude=-87.75515, mode="solar",
            timestamps=["2024-01-15T18:00:00Z", "2024-07-15T18:00:00Z"],
        )
        daylight = names.index("theoretical_daylight_fraction")
        noon_elevation = names.index("solar_noon_elevation_sin")
        declination = names.index("solar_declination_sin")
        self.assertGreater(values[1, daylight], values[0, daylight])
        self.assertGreater(values[1, noon_elevation], values[0, noon_elevation])
        self.assertGreater(values[1, declination], values[0, declination])

    def test_decision_time_sun_angle_distinguishes_day_and_night(self):
        values, names = encode_seasonality(
            ["2024-07-15", "2024-07-15"],
            latitude=41.78412, longitude=-87.75515, mode="solar",
            timestamps=["2024-07-15T14:00:00Z", "2024-07-15T02:00:00Z"],
        )
        elevation = names.index("decision_solar_elevation_sin")
        daylight = names.index("decision_is_daylight")
        self.assertGreater(values[0, elevation], 0.0)
        self.assertLess(values[1, elevation], 0.0)
        np.testing.assert_array_equal(values[:, daylight], [1.0, 0.0])

    def test_append_broadcasts_across_temporal_axis(self):
        sequence = np.zeros((2, 4, 3), dtype=np.float32)
        result, names = append_seasonality(
            sequence, ["2024-01-01", "2024-07-01"],
            latitude=41.78412, longitude=-87.75515, mode="cyclical",
        )
        self.assertEqual(result.shape, (2, 4, 5))
        self.assertEqual(names, ("annual_cycle_sin", "annual_cycle_cos"))
        np.testing.assert_array_equal(result[:, 0, 3:], result[:, -1, 3:])


if __name__ == "__main__":
    unittest.main()
