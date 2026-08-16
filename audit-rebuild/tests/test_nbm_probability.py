from datetime import datetime, timezone
import unittest

from kalshiwx.nbm_probability import (
    NbmExtremeForecast,
    contract_probability,
    forecasts_from_nbp_rows,
    quantiles_to_integer_pmf,
)


UTC = timezone.utc


def _rows(valid_at: datetime) -> list[dict]:
    values = {"TXNP1": 71, "TXNP2": 73, "TXNP5": 75, "TXNP7": 77, "TXNP9": 79}
    return [
        {
            "product": "NBP",
            "site": "atlanta",
            "station_id": "KATL",
            "initialized_at": datetime(2026, 8, 13, 13, tzinfo=UTC),
            "available_at_proxy": datetime(2026, 8, 13, 13, tzinfo=UTC),
            "valid_at": valid_at,
            "element": element,
            "numeric_value": value,
            "is_missing": False,
            "source_sha256": "abc123",
        }
        for element, value in values.items()
    ]


class NbmProbabilityTests(unittest.TestCase):
    def test_maps_noaa_valid_times_to_the_correct_target_lane(self):
        rows = _rows(datetime(2026, 8, 14, 12, tzinfo=UTC))
        rows += _rows(datetime(2026, 8, 15, 0, tzinfo=UTC))
        forecasts = forecasts_from_nbp_rows(
            rows,
            captured_at=datetime(2026, 8, 13, 13, 1, tzinfo=UTC),
        )
        self.assertEqual([(item.target_date.isoformat(), item.kind) for item in forecasts], [
            ("2026-08-14", "high"),
            ("2026-08-14", "low"),
        ])

    def test_prospective_cutoff_requires_local_receipt_before_decision(self):
        rows = _rows(datetime(2026, 8, 14, 12, tzinfo=UTC))
        forecasts = forecasts_from_nbp_rows(
            rows,
            captured_at=datetime(2026, 8, 14, 2, 1, tzinfo=UTC),
            decision_time=datetime(2026, 8, 14, 2, 0, tzinfo=UTC),
        )
        self.assertEqual(forecasts, [])

    def test_quantile_distribution_is_normalized_and_conservative(self):
        pmf = quantiles_to_integer_pmf((70, 72, 74, 76, 78))
        self.assertAlmostEqual(sum(pmf.values()), 1.0)
        self.assertLess(min(pmf), 70)
        self.assertGreater(max(pmf), 78)
        self.assertGreater(pmf.get(74, 0), 0)

    def test_crossed_quantiles_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "crossing"):
            NbmExtremeForecast(
                site="atlanta",
                station_id="KATL",
                target_date=datetime(2026, 8, 14).date(),
                kind="high",
                initialized_at=datetime(2026, 8, 13, 13, tzinfo=UTC),
                available_at=datetime(2026, 8, 13, 13, tzinfo=UTC),
                quantiles_f=(90, 88, 89, 92, 94),
            )

    def test_bucket_probability_uses_integer_settlement_grid(self):
        pmf = {70: 0.2, 71: 0.3, 72: 0.5}
        self.assertAlmostEqual(
            contract_probability(
                {"strike_type": "between", "floor_strike": 71, "cap_strike": 72},
                pmf,
            ),
            0.8,
        )


if __name__ == "__main__":
    unittest.main()
