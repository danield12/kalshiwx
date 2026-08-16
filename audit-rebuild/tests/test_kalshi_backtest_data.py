from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import threading
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from kalshiwx import kalshi_backtest_data as subject
from kalshiwx.chicago_features import site_research_timeline, site_settlement_window


def market(ticker: str, target: str, partition: str = "historical") -> dict:
    return {
        "ticker": ticker,
        "event_ticker": ticker.rsplit("-", 1)[0],
        "occurrence_datetime": f"{target}T14:00:00Z",
        "status": "finalized",
        "result": "yes",
        "_partition": partition,
    }


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []
        self.lock = threading.Lock()

    def monotonic(self):
        with self.lock:
            return self.now

    def sleep(self, delay):
        with self.lock:
            self.sleeps.append(delay)
            self.now += delay


class FrozenDateTime(datetime):
    @classmethod
    def now(cls, tz=None):
        value = cls(2026, 8, 13, 20, 0, tzinfo=timezone.utc)
        return value if tz is None else value.astimezone(tz)


def dated_market(target: str, suffix: str) -> dict:
    return market(f"TICKER-{target.replace('-', '')}-{suffix}", target)


class KalshiBacktestDataTests(unittest.TestCase):
    def tearDown(self):
        subject.configure_public_requests()

    @patch.object(subject, "urlopen")
    def test_request_json_retries_transient_network_errors(self, opener):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"ok":true}'

        opener.side_effect = [URLError("temporary DNS failure"), Response()]
        clock = FakeClock()
        subject.configure_public_requests(
            max_get_rate=4,
            retry_attempts=3,
            retry_backoff_cap_seconds=5,
            retry_jitter_seconds=0.25,
            clock=clock.monotonic,
            sleeper=clock.sleep,
            random_fraction=lambda: 0.5,
        )
        self.assertEqual(subject.request_json("/test"), {"ok": True})
        self.assertEqual(opener.call_count, 2)
        self.assertEqual(clock.sleeps, [1.125])
        telemetry = subject.public_request_telemetry()
        self.assertEqual(telemetry["attempts"], 2)
        self.assertEqual(telemetry["retry_attempts"], 1)
        self.assertEqual(telemetry["network_errors"], 1)
        self.assertEqual(telemetry["status_counts"], {"200": 1, "network_error": 1})

    @patch.object(subject, "urlopen")
    def test_request_raw_json_preserves_exact_transport_bytes_and_url(self, opener):
        raw = b'{\n  "markets": [], "cursor": ""\n}'

        class Headers:
            def items(self):
                return [("Content-Type", "application/json"), ("ETag", "abc")]

        class Response:
            headers = Headers()

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return raw

            def getcode(self):
                return 200

            def geturl(self):
                return (
                    subject.API
                    + "/historical/markets?series_ticker=KXTEST&limit=1000"
                )

        opener.return_value = Response()
        subject.configure_public_requests(
            max_get_rate=4,
            clock=lambda: 0.0,
            sleeper=lambda _delay: None,
        )
        response = subject.request_raw_json(
            "/historical/markets", {"series_ticker": "KXTEST", "limit": 1000},
        )
        self.assertEqual(response.body, raw)
        self.assertEqual(response.payload, {"markets": [], "cursor": ""})
        self.assertEqual(response.status, 200)
        self.assertEqual(
            response.headers,
            (("content-type", "application/json"), ("etag", "abc")),
        )
        self.assertTrue(response.url.startswith(subject.API + "/historical/markets?"))

    @patch.object(subject, "urlopen")
    def test_request_raw_json_rejects_redirected_transport(self, opener):
        class Response:
            headers = None

            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def geturl(self):
                return "https://redirected.invalid/markets"

        opener.return_value = Response()
        subject.configure_public_requests(
            max_get_rate=4,
            clock=lambda: 0.0,
            sleeper=lambda _delay: None,
        )
        with self.assertRaisesRegex(RuntimeError, "was redirected"):
            subject.request_raw_json("/markets", {"limit": 1000})

    def test_shared_pacer_assigns_monotonic_slots_across_workers(self):
        clock = FakeClock()
        runtime = subject.PublicGetRuntime(
            subject.PublicRequestConfig(max_get_rate=4),
            clock=clock.monotonic,
            sleeper=clock.sleep,
            random_fraction=lambda: 0,
        )
        with ThreadPoolExecutor(max_workers=12) as pool:
            slots = list(pool.map(
                lambda _value: runtime.wait_for_slot(retry=False),
                range(40),
            ))
        ordered = sorted(slots)
        self.assertEqual(len(ordered), len(set(ordered)))
        self.assertTrue(all(
            right - left >= (1 / 4) - 1e-12
            for left, right in zip(ordered, ordered[1:])
        ))
        self.assertEqual(runtime.telemetry()["attempts"], 40)

    @patch.object(subject, "urlopen")
    def test_retry_telemetry_counts_429_and_5xx_with_bounded_jitter(self, opener):
        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"ok":true}'

        opener.side_effect = [
            HTTPError("https://example", 429, "rate", {}, None),
            HTTPError("https://example", 503, "busy", {}, None),
            Response(),
        ]
        clock = FakeClock()
        subject.configure_public_requests(
            retry_attempts=3,
            retry_backoff_cap_seconds=3,
            retry_jitter_seconds=0.5,
            clock=clock.monotonic,
            sleeper=clock.sleep,
            random_fraction=lambda: 1,
        )
        self.assertEqual(subject.request_json("/test"), {"ok": True})
        self.assertEqual(clock.sleeps, [1.5, 58.5, 2.5])
        telemetry = subject.public_request_telemetry()
        self.assertEqual(telemetry["http_429"], 1)
        self.assertEqual(telemetry["http_5xx"], 1)
        self.assertEqual(telemetry["retry_attempts"], 2)
        self.assertEqual(telemetry["status_counts"], {"200": 1, "429": 1, "503": 1})
        self.assertEqual(telemetry["configured_max_get_rate_per_second"], 4)
        self.assertEqual(telemetry["effective_get_rate_per_second"], 2)
        self.assertEqual(telemetry["rate_decrease_events"], 1)
        self.assertEqual(telemetry["shared_cooldown_events"], 1)

        # Even a very late exponential attempt cannot exceed the configured cap.
        self.assertEqual(subject._PUBLIC_GET_RUNTIME.retry_delay(20), 3)
        self.assertEqual(clock.sleeps[-1], 3)

    def test_any_429_globally_slows_and_cools_other_workers(self):
        clock = FakeClock()
        runtime = subject.PublicGetRuntime(
            subject.PublicRequestConfig(
                max_get_rate=4,
                http_429_cooldown_seconds=30,
                rate_recovery_interval_seconds=60,
            ),
            clock=clock.monotonic,
            sleeper=clock.sleep,
            random_fraction=lambda: 0,
        )
        self.assertEqual(runtime.wait_for_slot(retry=False), 0)
        runtime.record_attempt(status=429, latency=0, retry_after=90)
        telemetry = runtime.telemetry()
        self.assertEqual(telemetry["effective_get_rate_per_second"], 2)
        self.assertEqual(telemetry["minimum_effective_get_rate_per_second"], 2)
        self.assertEqual(telemetry["shared_cooldown_remaining_seconds"], 90)

        # This represents a different worker: the shared gate makes it honor
        # the same Retry-After deadline even though it is not itself a retry.
        self.assertEqual(runtime.wait_for_slot(retry=False), 90)
        self.assertEqual(clock.sleeps, [90])

    def test_repeated_429_decreases_multiplicatively_then_recovers_slowly(self):
        clock = FakeClock()
        runtime = subject.PublicGetRuntime(
            subject.PublicRequestConfig(
                max_get_rate=4,
                http_429_cooldown_seconds=30,
                rate_recovery_interval_seconds=60,
            ),
            clock=clock.monotonic,
            sleeper=clock.sleep,
            random_fraction=lambda: 0,
        )
        runtime.record_attempt(status=429, latency=0)
        runtime.record_attempt(status=429, latency=0)
        self.assertEqual(runtime.telemetry()["effective_get_rate_per_second"], 1)

        # Recovery cannot begin until one full interval after the cooldown.
        clock.sleep(89)
        self.assertEqual(runtime.telemetry()["effective_get_rate_per_second"], 1)
        clock.sleep(1)
        self.assertEqual(runtime.telemetry()["effective_get_rate_per_second"], 1.25)
        clock.sleep(60 * 20)
        telemetry = runtime.telemetry()
        self.assertEqual(telemetry["effective_get_rate_per_second"], 4)
        self.assertLessEqual(
            telemetry["effective_get_rate_per_second"],
            telemetry["configured_max_get_rate_per_second"],
        )
        self.assertEqual(telemetry["rate_decrease_events"], 2)
        self.assertEqual(telemetry["minimum_effective_get_rate_per_second"], 1)

    def test_429_forces_atomic_telemetry_sidecar(self):
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request-telemetry.json"
            runtime = subject.PublicGetRuntime(
                subject.PublicRequestConfig(
                    max_get_rate=4,
                    http_429_cooldown_seconds=30,
                    rate_recovery_interval_seconds=60,
                ),
                clock=clock.monotonic,
                sleeper=clock.sleep,
                random_fraction=lambda: 0,
                telemetry_path=path,
            )
            runtime.begin_request()
            runtime.wait_for_slot(retry=False)
            runtime.record_attempt(status=429, latency=0.25, retry_after=45)

            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(
                payload["schema_version"],
                "kalshiwx_public_get_telemetry_v1",
            )
            self.assertEqual(payload["metrics"]["http_429"], 1)
            self.assertEqual(
                payload["metrics"]["effective_get_rate_per_second"],
                2,
            )
            self.assertEqual(
                payload["metrics"]["shared_cooldown_remaining_seconds"],
                45,
            )
            self.assertFalse(path.with_name(path.name + ".part").exists())

    def test_retry_after_numeric_header_is_parsed(self):
        error = HTTPError(
            "https://example",
            429,
            "rate",
            {"Retry-After": "90"},
            None,
        )
        self.assertEqual(subject._retry_after_seconds(error), 90)

    def test_public_request_policy_rejects_values_above_safety_caps(self):
        with self.assertRaisesRegex(ValueError, "max_get_rate"):
            subject.PublicRequestConfig(max_get_rate=5.01)
        with self.assertRaisesRegex(ValueError, "retry_attempts"):
            subject.PublicRequestConfig(retry_attempts=9)
        with self.assertRaisesRegex(ValueError, "retry_backoff_cap_seconds"):
            subject.PublicRequestConfig(retry_backoff_cap_seconds=30.01)
        with self.assertRaisesRegex(ValueError, "retry_jitter_seconds"):
            subject.PublicRequestConfig(retry_jitter_seconds=1.01)
        with self.assertRaisesRegex(ValueError, "http_429_cooldown_seconds"):
            subject.PublicRequestConfig(http_429_cooldown_seconds=29.99)
        with self.assertRaisesRegex(ValueError, "rate_recovery_interval_seconds"):
            subject.PublicRequestConfig(rate_recovery_interval_seconds=59.99)
        with self.assertRaisesRegex(ValueError, "must not exceed 24"):
            subject.download_group(
                location="chicago", kind="high",
                series_tickers=[], output=Path("unused.json"), workers=25,
            )

    def test_site_settlement_windows_use_local_standard_time(self):
        target = date(2026, 7, 19)
        chicago = site_settlement_window(target, "chicago")
        new_york = site_settlement_window(target, "new-york")
        los_angeles = site_settlement_window(target, "los-angeles")
        self.assertEqual(chicago[0].hour, 6)
        self.assertEqual(new_york[0].hour, 5)
        self.assertEqual(los_angeles[0].hour, 8)
        self.assertEqual(chicago[1] - chicago[0], timedelta(days=1))

    def test_low_research_timeline_includes_bundle_observations(self):
        target = date(2026, 1, 2)
        settlement = site_settlement_window(date(2026, 1, 2), "denver")
        timeline = site_research_timeline(target, "low", "denver")
        self.assertEqual(
            timeline[0],
            datetime(2026, 1, 1, 18, tzinfo=timezone.utc),
        )
        self.assertLess(timeline[0], settlement[0] - timedelta(hours=12))
        self.assertEqual(timeline[1], settlement[1])

    def test_high_research_timeline_includes_bundle_observations(self):
        target = date(2026, 1, 2)
        timeline = site_research_timeline(target, "high", "los-angeles")
        self.assertEqual(
            timeline[0],
            datetime(2026, 1, 2, 6, tzinfo=timezone.utc),
        )

    def test_market_date_prefers_event_ticker_over_settlement_timestamp(self):
        item = market("KXHIGHTATL-26JUL19-T97", "2026-07-20")
        item["event_ticker"] = "KXHIGHTATL-26JUL19"
        self.assertEqual(subject.market_date(item), "2026-07-19")

    def test_price_prefers_decimal_dollars_and_converts_legacy_cents(self):
        self.assertEqual(subject._price({"yes_ask": {"close_dollars": "0.42", "close": 42}}, "yes_ask"), 0.42)
        self.assertEqual(subject._price({"yes_ask": {"close": 42}}, "yes_ask"), 0.42)

    @patch.object(subject, "request_json")
    def test_snapshot_uses_last_candle_before_decision(self, request):
        decision = datetime(2026, 1, 2, 14, tzinfo=timezone.utc)
        end = int(decision.timestamp())
        request.return_value = {"candlesticks": [
            {
                "end_period_ts": end - 120,
                "yes_ask": {"close_dollars": "0.42"},
                "yes_bid": {"close_dollars": "0.39"},
            },
            {
                "end_period_ts": end - 60,
                "yes_ask": {"close_dollars": "0.45"},
                "yes_bid": {"close_dollars": "0.41"},
            },
        ]}
        quote = subject.snapshot(market("TICKER-A", "2026-01-02"), decision)
        self.assertEqual(quote["yes_ask"], 0.45)
        self.assertAlmostEqual(quote["no_ask"], 0.59)
        self.assertEqual(quote["snapshot_ts"], end - 60)

    def test_bare_list_cache_imports_completed_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.json"
            path.write_text(json.dumps([
                {"market": market("TICKER-A", "2026-01-02"), "quote": {"yes_ask": 0.5}}
            ]))
            cache = subject.load_cache(path, "chicago", "high", 14)
        self.assertEqual(cache["completed_dates"], ["2026-01-02"])
        self.assertEqual(len(cache["records"]), 1)

    @patch.object(subject, "snapshot")
    @patch.object(subject, "fetch_markets")
    def test_download_group_resumes_completed_dates(self, fetch, snapshot):
        fetch.return_value = [
            market("TICKER-A", "2026-01-01"),
            market("TICKER-B", "2026-01-02"),
        ]
        snapshot.return_value = {"yes_ask": 0.4, "no_ask": 0.6, "snapshot_ts": 1}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "quotes.json"
            first = subject.download_group(
                location="chicago",
                kind="high",
                series_tickers=["KXHIGHCHI"],
                output=output,
                end_date=date(2026, 1, 2),
                date_workers=4,
                checkpoint_dates=1,
            )
            first_payload = json.loads(output.read_text())
            second = subject.download_group(
                location="chicago",
                kind="high",
                series_tickers=["KXHIGHCHI"],
                output=output,
                end_date=date(2026, 1, 2),
            )
            payload = json.loads(output.read_text())
            self.assertFalse(output.with_name(output.name + ".part").exists())
        self.assertEqual(first["record_count"], 2)
        self.assertEqual(second["record_count"], 2)
        self.assertEqual(snapshot.call_count, 2)
        self.assertEqual(payload["completed_dates"], ["2026-01-01", "2026-01-02"])
        self.assertEqual(payload["records"], first_payload["records"])

    @patch.object(subject, "fetch_markets")
    def test_global_market_pool_keeps_working_past_a_date_straggler(self, fetch):
        markets = [
            dated_market("2026-01-01", "A-SLOW"),
            dated_market("2026-01-01", "B-FAST"),
            dated_market("2026-01-02", "A-LATER"),
            dated_market("2026-01-02", "B-LATER"),
        ]
        fetch.return_value = markets
        slow_started = threading.Event()
        later_started = threading.Event()
        release = threading.Event()
        starts = []
        progress = []

        def controlled_snapshot(item, _issuance):
            ticker = item["ticker"]
            starts.append(ticker)
            if ticker.endswith("A-SLOW"):
                slow_started.set()
                if not release.wait(2):
                    raise TimeoutError("test did not release straggler")
            if "20260102" in ticker:
                later_started.set()
            return {"yes_ask": 0.4, "no_ask": 0.6, "snapshot_ts": 1}

        with tempfile.TemporaryDirectory() as directory, patch.object(
            subject, "snapshot", side_effect=controlled_snapshot,
        ):
            output = Path(directory) / "quotes.json"
            with ThreadPoolExecutor(max_workers=1) as caller:
                result = caller.submit(
                    subject.download_group,
                    location="chicago",
                    kind="high",
                    series_tickers=["KXHIGHCHI"],
                    output=output,
                    workers=2,
                    checkpoint_dates=1,
                    progress=progress.append,
                )
                self.assertTrue(slow_started.wait(1))
                self.assertTrue(
                    later_started.wait(1),
                    "a free global worker should start the later date",
                )
                release.set()
                summary = result.result(timeout=3)
            payload = json.loads(output.read_text())
        self.assertEqual(summary["completed_dates"], 2)
        self.assertIn(markets[2]["ticker"], starts)
        self.assertEqual(payload["completed_dates"], ["2026-01-01", "2026-01-02"])
        quote_progress = [value for value in progress if value.startswith("[quotes]")]
        self.assertIn("2026-01-01", quote_progress[0])
        self.assertIn("2026-01-02", quote_progress[1])

    @patch.object(subject, "fetch_markets")
    def test_market_failure_checkpoints_only_complete_prefix_and_resumes(self, fetch):
        markets = [
            dated_market("2026-01-01", "A"),
            dated_market("2026-01-01", "B"),
            dated_market("2026-01-02", "A-FAIL"),
            dated_market("2026-01-02", "B"),
            dated_market("2026-01-03", "A"),
        ]
        fetch.return_value = markets
        allow_failure = threading.Event()

        def failing_snapshot(item, _issuance):
            if item["ticker"].endswith("A-FAIL"):
                if not allow_failure.wait(2):
                    raise TimeoutError("first date was not committed")
                raise URLError("injected terminal failure")
            return {"yes_ask": 0.4, "no_ask": 0.6, "snapshot_ts": 1}

        def progress(message):
            if "2026-01-01" in message:
                allow_failure.set()

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "quotes.json"
            with patch.object(subject, "snapshot", side_effect=failing_snapshot):
                with self.assertRaises(URLError):
                    subject.download_group(
                        location="chicago", kind="high",
                        series_tickers=["KXHIGHCHI"], output=output,
                        workers=1, checkpoint_dates=10, progress=progress,
                    )
            interrupted = json.loads(output.read_text())
            self.assertEqual(interrupted["completed_dates"], ["2026-01-01"])
            self.assertEqual(
                {subject.market_date(row["market"]) for row in interrupted["records"]},
                {"2026-01-01"},
            )
            resumed_calls = []
            with patch.object(
                subject,
                "snapshot",
                side_effect=lambda item, _issuance: (
                    resumed_calls.append(item["ticker"])
                    or {"yes_ask": 0.4, "no_ask": 0.6, "snapshot_ts": 1}
                ),
            ):
                subject.download_group(
                    location="chicago", kind="high",
                    series_tickers=["KXHIGHCHI"], output=output,
                    workers=3, checkpoint_dates=10,
                )
            resumed = json.loads(output.read_text())
        self.assertEqual(resumed["completed_dates"], [
            "2026-01-01", "2026-01-02", "2026-01-03",
        ])
        self.assertEqual(len(resumed_calls), 3)
        tickers = [row["market"]["ticker"] for row in resumed["records"]]
        self.assertEqual(len(tickers), len(set(tickers)))

    @patch.object(subject, "snapshot")
    @patch.object(subject, "fetch_markets")
    def test_interruption_checkpoints_complete_date_and_resume_has_no_duplicates(
        self, fetch, snapshot,
    ):
        markets = [dated_market(f"2026-01-0{day}", "A") for day in (1, 2, 3)]
        fetch.return_value = markets
        snapshot.return_value = {"yes_ask": 0.4, "no_ask": 0.6, "snapshot_ts": 1}
        messages = []

        def interrupt(message):
            messages.append(message)
            if "2026-01-02" in message:
                raise KeyboardInterrupt("injected interruption")

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "quotes.json"
            with self.assertRaises(KeyboardInterrupt):
                subject.download_group(
                    location="chicago", kind="high",
                    series_tickers=["KXHIGHCHI"], output=output,
                    workers=1, checkpoint_dates=25, progress=interrupt,
                )
            partial = json.loads(output.read_text())
            self.assertEqual(partial["completed_dates"], ["2026-01-01", "2026-01-02"])
            snapshot.reset_mock()
            subject.download_group(
                location="chicago", kind="high",
                series_tickers=["KXHIGHCHI"], output=output,
                workers=24, checkpoint_dates=25,
            )
            final = json.loads(output.read_text())
        self.assertEqual(snapshot.call_count, 1)
        self.assertEqual(final["completed_dates"], [
            "2026-01-01", "2026-01-02", "2026-01-03",
        ])
        tickers = [row["market"]["ticker"] for row in final["records"]]
        self.assertEqual(len(tickers), len(set(tickers)))

    @patch.object(subject, "snapshot")
    @patch.object(subject, "fetch_markets")
    def test_duplicate_catalog_market_is_fetched_once(self, fetch, snapshot):
        duplicate = dated_market("2026-01-01", "A")
        fetch.side_effect = [
            [duplicate],
            [{**duplicate, "_partition": "live"}],
        ]
        snapshot.return_value = {"yes_ask": 0.4, "no_ask": 0.6, "snapshot_ts": 1}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "quotes.json"
            subject.download_group(
                location="chicago", kind="high",
                series_tickers=["A", "B"], output=output, workers=24,
            )
            payload = json.loads(output.read_text())
        self.assertEqual(snapshot.call_count, 1)
        self.assertEqual(len(payload["records"]), 1)

    @patch.object(subject, "snapshot")
    @patch.object(subject, "fetch_markets")
    def test_global_pool_bytes_match_legacy_nested_topology(self, fetch, snapshot):
        markets = [
            dated_market("2026-01-02", "B"),
            dated_market("2026-01-01", "B"),
            dated_market("2026-01-02", "A"),
            dated_market("2026-01-01", "A"),
        ]
        fetch.return_value = markets
        quotes = {
            item["ticker"]: {
                "yes_ask": 0.30 + index / 100,
                "no_ask": 0.70 - index / 100,
                "snapshot_ts": index + 1,
            }
            for index, item in enumerate(markets)
        }
        snapshot.side_effect = lambda item, _issuance: quotes[item["ticker"]]

        with tempfile.TemporaryDirectory() as directory, patch.object(
            subject, "datetime", FrozenDateTime,
        ):
            root = Path(directory)
            global_path = root / "global.json"
            subject.download_group(
                location="chicago", kind="high",
                series_tickers=["KXHIGHCHI"], output=global_path,
                workers=24, date_workers=4, checkpoint_dates=1,
            )

            # Literal payload produced by the former nested date/market
            # topology, using the same frozen source rows and timestamp.
            nested_records = []
            with ThreadPoolExecutor(max_workers=2) as date_pool:
                def old_fetch_date(value):
                    day = sorted(
                        (item for item in markets if subject.market_date(item) == value),
                        key=lambda item: item["ticker"],
                    )
                    with ThreadPoolExecutor(max_workers=len(day)) as market_pool:
                        values = list(market_pool.map(
                            lambda item: quotes[item["ticker"]], day,
                        ))
                    return list(zip(day, values, strict=True))

                for rows in date_pool.map(old_fetch_date, ("2026-01-01", "2026-01-02")):
                    nested_records.extend(
                        {"market": item, "quote": quote}
                        for item, quote in rows
                    )
            expected = subject._new_cache("chicago", "high", 14)
            expected.update({
                "series_tickers": ["KXHIGHCHI"],
                "completed_dates": ["2026-01-01", "2026-01-02"],
                "no_quote_dates": [],
                "records": sorted(
                    nested_records,
                    key=lambda row: (
                        subject.market_date(row["market"]), row["market"]["ticker"],
                    ),
                ),
                "market_count": 4,
                "last_refreshed_at": FrozenDateTime.now(timezone.utc).isoformat(),
            })
            legacy_path = root / "legacy.json"
            subject._atomic_json(legacy_path, expected)
            self.assertEqual(global_path.read_bytes(), legacy_path.read_bytes())


if __name__ == "__main__":
    unittest.main()
