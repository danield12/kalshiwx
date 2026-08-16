from datetime import datetime, timezone
import unittest

from kalshiwx.nbm_probability import NbmExtremeForecast
from kalshiwx.public_scanner import (
    candidates_for_forecast,
    decision_time_for_target,
    event_target_date,
    latest_nbp_cycle,
    nbp_cycle_for_target,
    nbp_ready_at,
    official_quadratic_fee,
)


UTC = timezone.utc


class PublicScannerTests(unittest.TestCase):
    def test_event_date_and_cycle_schedule(self):
        self.assertEqual(
            event_target_date("KXHIGHTATL-26AUG14-B95.5").isoformat(),
            "2026-08-14",
        )
        self.assertEqual(
            latest_nbp_cycle(datetime(2026, 8, 13, 17, tzinfo=UTC)),
            datetime(2026, 8, 13, 13, tzinfo=UTC),
        )
        self.assertEqual(
            latest_nbp_cycle(datetime(2026, 8, 13, 8, 10, tzinfo=UTC)),
            datetime(2026, 8, 13, 1, tzinfo=UTC),
        )
        target = datetime(2026, 8, 14).date()
        self.assertEqual(
            nbp_cycle_for_target(target, "high"),
            datetime(2026, 8, 14, 1, tzinfo=UTC),
        )
        self.assertEqual(
            nbp_cycle_for_target(target, "low"),
            datetime(2026, 8, 13, 13, tzinfo=UTC),
        )
        self.assertEqual(
            nbp_ready_at(datetime(2026, 8, 13, 13, tzinfo=UTC)),
            datetime(2026, 8, 13, 13, 5, tzinfo=UTC),
        )
        self.assertEqual(
            decision_time_for_target(target, "low"),
            datetime(2026, 8, 14, 2, tzinfo=UTC),
        )

    def test_fee_uses_current_centicent_trade_rounding(self):
        self.assertEqual(official_quadratic_fee(0.50), 0.0175)
        self.assertEqual(official_quadratic_fee(0.01), 0.0007)

    def test_candidates_include_both_sides_and_filter_wide_books(self):
        forecast = NbmExtremeForecast(
            site="atlanta",
            station_id="KATL",
            target_date=datetime(2026, 8, 14).date(),
            kind="high",
            initialized_at=datetime(2026, 8, 13, 13, tzinfo=UTC),
            available_at=datetime(2026, 8, 13, 13, 5, tzinfo=UTC),
            quantiles_f=(91, 93, 95, 97, 99),
            source_sha256="abc",
        )
        markets = [
            {
                "ticker": "KXHIGHTATL-26AUG14-B94.5",
                "event_ticker": "KXHIGHTATL-26AUG14",
                "status": "active",
                "strike_type": "between",
                "floor_strike": 94,
                "cap_strike": 95,
                "yes_bid_dollars": "0.20",
                "yes_ask_dollars": "0.22",
                "no_bid_dollars": "0.77",
                "no_ask_dollars": "0.79",
            },
            {
                "ticker": "KXHIGHTATL-26AUG14-T99",
                "event_ticker": "KXHIGHTATL-26AUG14",
                "status": "active",
                "strike_type": "greater",
                "floor_strike": 99,
                "yes_bid_dollars": "0.01",
                "yes_ask_dollars": "0.30",
                "no_bid_dollars": "0.69",
                "no_ask_dollars": "0.99",
            },
        ]
        candidates = candidates_for_forecast(
            forecast,
            markets,
            observed_at=datetime(2026, 8, 13, 17, tzinfo=UTC),
            series_ticker="KXHIGHTATL",
        )
        self.assertEqual({item["side"] for item in candidates}, {"yes", "no"})
        self.assertEqual({item["ticker"] for item in candidates}, {"KXHIGHTATL-26AUG14-B94.5"})
        self.assertTrue(all(item["model_status"] == "uncalibrated_shadow_baseline" for item in candidates))
        self.assertTrue(all("shadow_net_edge" in item for item in candidates))


if __name__ == "__main__":
    unittest.main()
