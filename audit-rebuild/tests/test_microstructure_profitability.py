from __future__ import annotations

from datetime import datetime, timezone
import unittest

from kalshiwx.microstructure_profitability import (
    attach_execution_quotes,
    decision_timestamp,
    summarize_date,
)


UTC = timezone.utc


class MicrostructureProfitabilityTests(unittest.TestCase):
    def test_summary_is_point_in_time_and_uses_executable_quote(self):
        cutoff = decision_timestamp("2025-01-02", "high")
        candles = [
            {
                "event_ticker": "EVENT",
                "ticker": "MARKET",
                "end_period_ts": cutoff - 3600,
                "yes_bid_close": 0.39,
                "yes_ask_close": 0.51,
                "volume": 3,
                "open_interest": 40,
            },
            {
                "event_ticker": "EVENT",
                "ticker": "MARKET",
                "end_period_ts": cutoff - 60,
                "yes_bid_close": 0.44,
                "yes_ask_close": 0.48,
                "volume": 2,
                "open_interest": 45,
            },
            {
                "event_ticker": "EVENT",
                "ticker": "MARKET",
                "end_period_ts": cutoff + 60,
                "yes_bid_close": 0.80,
                "yes_ask_close": 0.90,
                "volume": 100,
                "open_interest": 100,
            },
        ]
        trades = [
            {
                "ticker": "MARKET",
                "trade_id": "before",
                "created_ts": cutoff - 1800,
                "count": 4,
                "yes_price": 0.46,
            },
            {
                "ticker": "MARKET",
                "trade_id": "after",
                "created_ts": cutoff + 1,
                "count": 99,
                "yes_price": 0.85,
            },
        ]
        rows = summarize_date(
            candles,
            trades,
            location="chicago",
            kind="high",
            target_date="2025-01-02",
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["yes_ask"], 0.48)
        self.assertEqual(row["no_ask"], 0.56)
        self.assertEqual(row["quote_age_seconds"], 60)
        self.assertAlmostEqual(row["bid_ask_spread"], 0.04)
        self.assertEqual(row["recent_candle_volume"], 5)
        self.assertEqual(row["recent_trade_contracts"], 4)
        self.assertEqual(row["last_trade_age_seconds"], 1800)

    def test_execution_index_replaces_cache_quote_and_records_coverage(self):
        records = {
            "2025-01-02": [{
                "market": {"ticker": "MARKET"},
                "quote": {
                    "yes_ask": 0.55,
                    "no_ask": 0.55,
                    "snapshot_ts": decision_timestamp("2025-01-02", "high") - 120,
                },
            }],
        }
        execution = {
            ("2025-01-02", "MARKET"): {
                "ticker": "MARKET",
                "target_date": "2025-01-02",
                "quote_ts": decision_timestamp("2025-01-02", "high") - 60,
                "quote_age_seconds": 60,
                "yes_bid": 0.48,
                "yes_ask": 0.50,
                "no_bid": 0.50,
                "no_ask": 0.52,
                "bid_ask_spread": 0.02,
            },
        }
        attached, coverage = attach_execution_quotes(
            records,
            execution,
            kind="high",
            fallback="error",
        )
        record = attached["2025-01-02"][0]
        self.assertEqual(record["quote"]["yes_ask"], 0.50)
        self.assertEqual(record["quote"]["no_ask"], 0.52)
        self.assertEqual(record["execution"]["source"], "microstructure")
        self.assertEqual(coverage["microstructure_records"], 1)

    def test_quote_cache_fallback_has_point_in_time_diagnostics(self):
        cutoff = int(datetime(2025, 1, 2, 14, tzinfo=UTC).timestamp())
        records = {
            "2025-01-02": [{
                "market": {"ticker": "MARKET"},
                "quote": {
                    "yes_ask": 0.60,
                    "no_ask": 0.45,
                    "snapshot_ts": cutoff - 300,
                },
            }],
        }
        attached, coverage = attach_execution_quotes(
            records,
            {},
            kind="high",
            fallback="quote-cache",
        )
        execution = attached["2025-01-02"][0]["execution"]
        self.assertEqual(execution["quote_age_seconds"], 300)
        self.assertAlmostEqual(execution["bid_ask_spread"], 0.05)
        self.assertEqual(coverage["fallback_records"], 1)

    def test_newer_cache_quote_requires_explicit_permissive_fallback(self):
        cutoff = decision_timestamp("2025-01-02", "high")
        records = {
            "2025-01-02": [{
                "market": {"ticker": "MARKET"},
                "quote": {
                    "yes_ask": 0.51,
                    "no_ask": 0.52,
                    "snapshot_ts": cutoff - 60,
                },
            }],
        }
        execution = {
            ("2025-01-02", "MARKET"): {
                "ticker": "MARKET",
                "target_date": "2025-01-02",
                "quote_ts": cutoff - 4000,
                "quote_age_seconds": 4000,
                "yes_bid": 0.40,
                "yes_ask": 0.60,
                "no_bid": 0.40,
                "no_ask": 0.60,
                "bid_ask_spread": 0.20,
                "recent_trade_contracts": 10,
            },
        }
        with self.assertRaisesRegex(ValueError, "older than quote cache"):
            attach_execution_quotes(
                records,
                execution,
                kind="high",
                fallback="error",
            )
        attached, coverage = attach_execution_quotes(
            records,
            execution,
            kind="high",
            fallback="quote-cache",
        )
        value = attached["2025-01-02"][0]
        self.assertEqual(value["quote"]["yes_ask"], 0.51)
        self.assertEqual(value["execution"]["source"], "quote-cache-newer")
        self.assertEqual(value["execution"]["quote_age_seconds"], 60)
        self.assertEqual(value["execution"]["recent_trade_contracts"], 10)
        self.assertEqual(coverage["newer_quote_cache_records"], 1)

    def test_post_decision_quotes_fail_closed(self):
        cutoff = decision_timestamp("2025-01-02", "high")
        records = {
            "2025-01-02": [{
                "market": {"ticker": "MARKET"},
                "quote": {
                    "yes_ask": 0.51,
                    "no_ask": 0.52,
                    "snapshot_ts": cutoff + 1,
                },
            }],
        }
        with self.assertRaisesRegex(ValueError, "post-decision quote-cache"):
            attach_execution_quotes(
                records,
                {},
                kind="high",
                fallback="quote-cache",
            )

        records["2025-01-02"][0]["quote"]["snapshot_ts"] = cutoff - 60
        execution = {
            ("2025-01-02", "MARKET"): {
                "ticker": "MARKET",
                "target_date": "2025-01-02",
                "quote_ts": cutoff + 1,
            },
        }
        with self.assertRaisesRegex(ValueError, "post-decision microstructure"):
            attach_execution_quotes(
                records,
                execution,
                kind="high",
                fallback="error",
            )


if __name__ == "__main__":
    unittest.main()
