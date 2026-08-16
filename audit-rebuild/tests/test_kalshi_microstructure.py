from __future__ import annotations

from datetime import datetime, timezone
import tempfile
from pathlib import Path
import unittest

import pyarrow.parquet as pq

from kalshiwx.kalshi_microstructure import (
    decision_window,
    download_lane,
    fetch_candles,
    fetch_market_catalog,
    fetch_trades,
    normalize_candle,
    normalize_trade,
    market_lifetime_window,
    validate_manifest_partitions,
)


UTC = timezone.utc


def sample_market() -> dict:
    return {
        "ticker": "KXHIGHCHI-24JAN02-T40",
        "event_ticker": "KXHIGHCHI-24JAN02",
        "status": "finalized",
        "result": "yes",
        "settlement_ts": "2024-01-03T00:00:00Z",
        "open_time": "2024-01-01T14:00:00Z",
        "close_time": "2024-01-03T04:59:00Z",
        "strike_type": "greater",
        "floor_strike": 40,
    }


def sample_candle(ts: int) -> dict:
    return {
        "end_period_ts": ts,
        "yes_bid": {
            "open_dollars": "0.40",
            "low_dollars": "0.39",
            "high_dollars": "0.42",
            "close_dollars": "0.41",
        },
        "yes_ask": {"open": 44, "low": 43, "high": 46, "close": 45},
        "price": {"open": 42, "low": 40, "high": 44, "close": 43, "mean": 42},
        "volume_fp": "12.50",
        "open_interest_fp": "44.00",
    }


def sample_trade(ts: datetime, trade_id: str = "trade-1") -> dict:
    return {
        "ticker": "KXHIGHCHI-24JAN02-T40",
        "trade_id": trade_id,
        "created_time": ts.isoformat().replace("+00:00", "Z"),
        "count_fp": "3.00",
        "yes_price_dollars": "0.43",
        "no_price_dollars": "0.57",
        "taker_side": "yes",
        "taker_outcome_side": "yes",
        "taker_book_side": "yes",
    }


class KalshiMicrostructureTests(unittest.TestCase):
    def test_decision_windows_use_target_specific_utc_hour(self):
        high = decision_window("2024-01-02", "high")
        low = decision_window("2024-01-02", "low")
        self.assertEqual(high[0], datetime(2024, 1, 2, 8, tzinfo=UTC))
        self.assertEqual(high[1], datetime(2024, 1, 2, 16, tzinfo=UTC))
        self.assertEqual(low[0], datetime(2024, 1, 1, 20, tzinfo=UTC))
        self.assertEqual(low[1], datetime(2024, 1, 2, 4, tzinfo=UTC))

    def test_market_lifetime_uses_exchange_open_and_close(self):
        self.assertEqual(
            market_lifetime_window(sample_market()),
            (
                datetime(2024, 1, 1, 14, tzinfo=UTC),
                datetime(2024, 1, 3, 4, 59, tzinfo=UTC),
            ),
        )

    def test_normalization_converts_legacy_cents_and_fixed_dollars(self):
        ts = int(datetime(2024, 1, 2, 12, tzinfo=UTC).timestamp())
        candle = normalize_candle(
            location="chicago",
            kind="high",
            target_date="2024-01-02",
            market=sample_market(),
            candle=sample_candle(ts),
        )
        self.assertEqual(candle["yes_bid_close"], 0.41)
        self.assertEqual(candle["yes_ask_close"], 0.45)
        self.assertEqual(candle["price_mean"], 0.42)
        self.assertEqual(candle["volume"], 12.5)

        legacy_trade = sample_trade(datetime.fromtimestamp(ts, UTC))
        legacy_trade.pop("yes_price_dollars")
        legacy_trade.pop("no_price_dollars")
        legacy_trade["yes_price"] = 43
        legacy_trade["no_price"] = 57
        trade = normalize_trade(
            location="chicago",
            kind="high",
            target_date="2024-01-02",
            market=sample_market(),
            trade=legacy_trade,
        )
        self.assertEqual(trade["yes_price"], 0.43)
        self.assertEqual(trade["no_price"], 0.57)

    def test_market_catalog_paginates_partitions_and_deduplicates(self):
        calls = []

        def requester(path, query):
            calls.append((path, dict(query)))
            if path == "/historical/markets" and "cursor" not in query:
                return {"markets": [{"ticker": "A"}], "cursor": "next"}
            if path == "/historical/markets":
                return {"markets": [{"ticker": "B"}]}
            return {"markets": [{"ticker": "B"}, {"ticker": "C"}]}

        values = fetch_market_catalog("SERIES", requester=requester)
        self.assertEqual({value["ticker"] for value in values}, {"A", "B", "C"})
        self.assertEqual(
            next(value for value in values if value["ticker"] == "B")["_partition"],
            "live",
        )
        self.assertEqual(len(calls), 3)

    def test_candles_and_trades_route_by_cutoff_and_deduplicate(self):
        start = datetime(2024, 1, 2, 8, tzinfo=UTC)
        end = datetime(2024, 1, 2, 16, tzinfo=UTC)
        middle = datetime(2024, 1, 2, 12, tzinfo=UTC)
        paths = []

        def requester(path, query):
            paths.append(path)
            if "candlesticks" in path:
                return {"candlesticks": [sample_candle(int(middle.timestamp()))]}
            return {"trades": [sample_trade(middle)]}

        candles = fetch_candles(
            sample_market(),
            start,
            end,
            requester=requester,
            market_cutoff=datetime(2025, 1, 1, tzinfo=UTC),
        )
        trades = fetch_trades(
            sample_market(),
            start,
            end,
            requester=requester,
            trades_cutoff=middle,
        )
        self.assertEqual(len(candles), 1)
        self.assertEqual(len(trades), 1)
        self.assertEqual(
            paths,
            [
                "/historical/markets/KXHIGHCHI-24JAN02-T40/candlesticks",
                "/historical/trades",
                "/markets/trades",
            ],
        )

    def test_download_resume_and_partition_validation(self):
        middle = datetime(2024, 1, 2, 12, tzinfo=UTC)
        data_calls = []

        def requester(path, query=None):
            if path == "/historical/cutoff":
                return {
                    "market_settled_ts": "2025-01-01T00:00:00Z",
                    "trades_created_ts": "2025-01-01T00:00:00Z",
                    "orders_updated_ts": "2025-01-01T00:00:00Z",
                }
            data_calls.append(path)
            if "candlesticks" in path:
                return {"candlesticks": [sample_candle(int(middle.timestamp()))]}
            if path == "/historical/trades":
                return {"trades": [sample_trade(middle)]}
            raise AssertionError(path)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            kwargs = {
                "location": "chicago",
                "kind": "high",
                "series_tickers": ["KXHIGHCHI"],
                "root": root,
                "requester": requester,
                "market_fetcher": lambda _series: [sample_market()],
            }
            first = download_lane(**kwargs)
            second = download_lane(**kwargs)
            self.assertEqual(first["downloaded_this_run"], 1)
            self.assertEqual(second["downloaded_this_run"], 0)
            self.assertEqual(len(data_calls), 2)

            manifest_path = root / "chicago" / "high" / "manifest.json"
            validation = validate_manifest_partitions(
                manifest_path,
                verify_checksums=True,
            )
            self.assertTrue(validation["valid"], validation["errors"])
            self.assertEqual(validation["candle_rows"], 1)
            self.assertEqual(validation["trade_rows"], 1)
            candle_path = (
                root
                / "chicago"
                / "high"
                / "candles"
                / "2024"
                / "2024-01-02.parquet"
            )
            self.assertEqual(pq.read_table(candle_path).num_rows, 1)

    def test_date_workers_preserve_atomic_date_partitions(self):
        first_market = sample_market()
        second_market = {
            **sample_market(),
            "ticker": "KXHIGHCHI-24JAN03-T40",
            "event_ticker": "KXHIGHCHI-24JAN03",
            "open_time": "2024-01-02T14:00:00Z",
            "close_time": "2024-01-04T04:59:00Z",
            "settlement_ts": "2024-01-04T12:00:00Z",
        }

        def requester(path, query=None):
            if path == "/historical/cutoff":
                return {
                    "market_settled_ts": "2025-01-01T00:00:00Z",
                    "trades_created_ts": "2025-01-01T00:00:00Z",
                    "orders_updated_ts": "2025-01-01T00:00:00Z",
                }
            lower = query.get("start_ts", query.get("min_ts"))
            upper = query.get("end_ts", query.get("max_ts"))
            timestamp = int(datetime.fromtimestamp(
                (lower + upper) / 2,
                UTC,
            ).timestamp())
            if "candlesticks" in path:
                return {"candlesticks": [sample_candle(timestamp)]}
            if path == "/historical/trades":
                ticker = str(query["ticker"])
                return {"trades": [{
                    **sample_trade(datetime.fromtimestamp(timestamp, UTC), ticker),
                    "ticker": ticker,
                }]}
            raise AssertionError(path)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "first"
            summary = download_lane(
                location="chicago",
                kind="high",
                series_tickers=["KXHIGHCHI"],
                root=root,
                date_workers=2,
                requester=requester,
                market_fetcher=lambda _series: [first_market, second_market],
            )
            second_root = Path(directory) / "second"
            second_summary = download_lane(
                location="chicago",
                kind="high",
                series_tickers=["KXHIGHCHI"],
                root=second_root,
                date_workers=2,
                requester=requester,
                market_fetcher=lambda _series: [second_market, first_market],
            )
            validation = validate_manifest_partitions(
                root / "chicago" / "high" / "manifest.json",
                verify_checksums=True,
            )
            import json
            first_manifest = json.loads(
                (root / "chicago" / "high" / "manifest.json").read_text(),
            )
            second_manifest = json.loads(
                (second_root / "chicago" / "high" / "manifest.json").read_text(),
            )
            first_manifest.pop("last_refreshed_at")
            second_manifest.pop("last_refreshed_at")
            self.assertEqual(first_manifest, second_manifest)
            self.assertFalse(any(Path(directory).rglob("*.part")))
        self.assertEqual(summary["completed_dates"], 2)
        self.assertEqual(second_summary["completed_dates"], 2)
        self.assertTrue(validation["valid"], validation["errors"])
        self.assertEqual(validation["partitions_checked"], 4)

    def test_market_lifetime_manifest_records_per_market_bounds(self):
        middle = datetime(2024, 1, 2, 12, tzinfo=UTC)

        def requester(path, query=None):
            if path == "/historical/cutoff":
                return {
                    "market_settled_ts": "2025-01-01T00:00:00Z",
                    "trades_created_ts": "2025-01-01T00:00:00Z",
                    "orders_updated_ts": "2025-01-01T00:00:00Z",
                }
            if "candlesticks" in path:
                return {"candlesticks": [sample_candle(int(middle.timestamp()))]}
            if path == "/historical/trades":
                return {"trades": [sample_trade(middle)]}
            raise AssertionError(path)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summary = download_lane(
                location="chicago",
                kind="high",
                series_tickers=["KXHIGHCHI"],
                root=root,
                window_mode="market_lifetime",
                requester=requester,
                market_fetcher=lambda _series: [sample_market()],
            )
            self.assertEqual(summary["window_mode"], "market_lifetime")
            manifest_path = root / "chicago" / "high" / "manifest.json"
            validation = validate_manifest_partitions(manifest_path)
            self.assertTrue(validation["valid"], validation["errors"])
            import json
            manifest = json.loads(manifest_path.read_text())
            partition = manifest["dates"]["2024-01-02"]
            self.assertEqual(partition["requested_markets"], 1)
            self.assertIn(sample_market()["ticker"], partition["market_windows"])


if __name__ == "__main__":
    unittest.main()
