from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from kalshiwx.legacy_feature_store import (
    CONTAMINATED_FEATURES,
    build_safe_feature_matrix,
    chronological_folds,
    contract_latent_bounds,
    exclude_nonbinary_settlement_events,
    normal_interval_probability,
    normalize_complete_event_curves,
    per_ticker_weights,
)


class LegacyFeatureStoreTests(unittest.TestCase):
    def test_integer_contract_titles_get_correct_latent_support(self):
        self.assertEqual(
            contract_latent_bounds("Will it be 38-39°?", "", 38.5, 39.5),
            (37.5, 39.5, "title_integer_range"),
        )
        self.assertEqual(
            contract_latent_bounds("Will it be <38°?", "under", -62, 38),
            (float("-inf"), 37.5, "title_integer_under"),
        )
        self.assertEqual(
            contract_latent_bounds("Will it be >45°?", "over", 45, 145),
            (45.5, float("inf"), "title_integer_over"),
        )

    def test_normal_interval_probability_is_bounded_and_symmetric(self):
        middle = normal_interval_probability(50, 2, 49.5, 50.5)
        left = normal_interval_probability(50, 2, float("-inf"), 49.5)
        right = normal_interval_probability(50, 2, 50.5, float("inf"))
        self.assertGreater(middle, 0)
        self.assertLess(middle, 1)
        self.assertAlmostEqual(left, right, places=12)

    def test_folds_are_strictly_expanding(self):
        dates = [f"2026-01-{day:02d}" for day in range(1, 9)]
        folds = chronological_folds(dates, 4)
        self.assertEqual(folds[0]["test_date"], "2026-01-06")
        self.assertEqual(folds[0]["embargo_dates"], ["2026-01-05"])
        for fold in folds:
            self.assertLess(max(fold["prior_dates"]), fold["test_date"])
            self.assertLess(max(fold["prior_dates"]), min(fold["embargo_dates"]))
            self.assertLess(max(fold["embargo_dates"]), fold["test_date"])

    def test_scalar_settlement_excludes_entire_event(self):
        frame = pd.DataFrame({
            "event_ticker": ["BINARY", "BINARY", "SCALAR", "SCALAR"],
            "ticker": ["B0", "B1", "S0", "S1"],
            "yes_outcome": [0.0, 1.0, 0.99, 0.0],
        })
        kept, report = exclude_nonbinary_settlement_events(frame)
        self.assertEqual(kept["event_ticker"].unique().tolist(), ["BINARY"])
        self.assertEqual(report["events"], ["SCALAR"])
        self.assertEqual(report["rows"], 2)
        self.assertEqual(report["tickers"], 2)

    def test_equal_total_weight_per_ticker(self):
        weights = per_ticker_weights(["A", "A", "A", "B"])
        self.assertAlmostEqual(float(weights[:3].sum()), float(weights[3]))
        self.assertAlmostEqual(float(weights.sum()), 4.0)

    def test_safe_matrix_excludes_legacy_predictions(self):
        frame = pd.DataFrame({
            "city": ["a", "b"], "temp_type": ["tmax", "tmin"],
            "tail_type": ["", "under"], "base_model_prob": [0.9, 0.1],
            "corrected_temp": [100, -100], "ens_mean": [50, 60],
            "ens_std": [2, 3],
        })
        _matrix, names, vocabularies = build_safe_feature_matrix(
            frame, np.asarray([0.4, 0.6]),
        )
        for name in CONTAMINATED_FEATURES:
            self.assertNotIn(name, names)
        self.assertIn("raw_gefs_probability", names)
        self.assertEqual(vocabularies["city"], ["a", "b"])

    def test_curve_normalization_fails_closed_when_a_contract_is_missing(self):
        frame = pd.DataFrame({
            "event_ticker": ["FULL", "FULL", "PARTIAL"],
            "ticker": ["F0", "F1", "P0"],
            "snapshot_time": pd.to_datetime([
                "2026-01-01T12:00Z", "2026-01-01T12:00Z", "2026-01-01T12:00Z",
            ]),
            "target_date": ["2026-01-02"] * 3,
            "ml_probability": [0.4, 0.4, 0.9],
            "base_probability": [0.3, 0.7, 0.8],
            "mid_price_dollars": [0.45, 0.45, 0.8],
        })
        normalized = normalize_complete_event_curves(
            frame, {"FULL": 2, "PARTIAL": 2},
        )
        full = normalized[normalized["event_ticker"] == "FULL"]
        partial = normalized[normalized["event_ticker"] == "PARTIAL"]
        self.assertTrue(full["complete_contract_curve"].all())
        self.assertAlmostEqual(full["ml_probability_curve_normalized"].sum(), 1.0)
        self.assertFalse(partial["complete_contract_curve"].any())
        self.assertTrue(partial["ml_probability_curve_normalized"].isna().all())


if __name__ == "__main__":
    unittest.main()
