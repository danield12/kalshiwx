from __future__ import annotations

from datetime import datetime, timezone
import unittest

from kalshiwx.kalshi_fee_schedule import (
    resolve_fee,
    resolve_fee_strict_historical,
    series_for_market,
)


UTC = timezone.utc


def timestamp(value: str) -> int:
    return int(datetime.fromisoformat(value).replace(tzinfo=UTC).timestamp())


class KalshiFeeScheduleTests(unittest.TestCase):
    def test_quadratic_weather_series_has_taker_but_no_maker_fee(self):
        payload = {
            "series": {
                "KXHIGHCHI": {
                    "current": {
                        "fee_type": "quadratic",
                        "fee_multiplier": 1,
                    },
                    "changes": [],
                },
            },
        }
        taker = resolve_fee(
            market_ticker="KXHIGHCHI-26JUL25-B80.5",
            decision_ts=timestamp("2026-07-25T14:00:00"),
            mode="kalshi-taker",
            payload=payload,
        )
        maker = resolve_fee(
            market_ticker="KXHIGHCHI-26JUL25-B80.5",
            decision_ts=timestamp("2026-07-25T14:00:00"),
            mode="kalshi-maker",
            payload=payload,
        )
        self.assertEqual(taker["effective_rate"], 0.07)
        self.assertEqual(maker["effective_rate"], 0.0)

    def test_historical_change_and_multiplier_are_applied(self):
        payload = {
            "series": {
                "SERIES": {
                    "current": {
                        "fee_type": "quadratic_with_maker_fees",
                        "fee_multiplier": 1,
                    },
                    "changes": [{
                        "id": "change",
                        "fee_type": "quadratic_with_maker_fees",
                        "fee_multiplier": 2,
                        "scheduled_ts": "2025-01-01T00:00:00Z",
                    }],
                },
            },
        }
        result = resolve_fee(
            market_ticker="SERIES-EVENT-MARKET",
            decision_ts=timestamp("2025-02-01T00:00:00"),
            mode="kalshi-maker",
            payload=payload,
        )
        self.assertEqual(result["effective_rate"], 0.035)
        self.assertEqual(result["source"], "historical_change")

    def test_longest_series_prefix_wins(self):
        payload = {"series": {"HIGH": {}, "HIGHCHI": {}}}
        self.assertEqual(
            series_for_market("HIGHCHI-26JUL25-T80", payload),
            "HIGHCHI",
        )

    def test_strict_history_rejects_decision_before_earliest_change(self):
        payload = {
            "series": {
                "SERIES": {
                    "current": {
                        "fee_type": "quadratic_with_maker_fees",
                        "fee_multiplier": 1,
                    },
                    "changes": [{
                        "id": "change",
                        "fee_type": "quadratic_with_maker_fees",
                        "fee_multiplier": 2,
                        "scheduled_ts": "2025-01-01T00:00:00Z",
                    }],
                },
            },
        }
        with self.assertRaisesRegex(ValueError, "does not prove"):
            resolve_fee_strict_historical(
                market_ticker="SERIES-EVENT-MARKET",
                decision_ts=timestamp("2024-12-31T00:00:00"),
                mode="kalshi-taker",
                payload=payload,
            )

    def test_strict_no_change_history_is_explicit(self):
        payload = {
            "series": {
                "SERIES": {
                    "current": {"fee_type": "quadratic", "fee_multiplier": 1},
                    "changes": [],
                },
            },
        }
        result = resolve_fee_strict_historical(
            market_ticker="SERIES-EVENT-MARKET",
            decision_ts=timestamp("2025-01-01T00:00:00"),
            mode="kalshi-taker",
            payload=payload,
        )
        self.assertEqual(
            result["source"],
            "current_series_no_historical_changes_reported",
        )


if __name__ == "__main__":
    unittest.main()
