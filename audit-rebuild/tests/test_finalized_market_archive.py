from __future__ import annotations

from datetime import date
import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urlencode

from kalshiwx.finalized_market_archive import (
    build_finalized_market_archive,
    validate_event,
    verify_finalized_market_archive,
)
from kalshiwx.kalshi_backtest_data import API, RawJsonResponse


EVENT = "KXTEST-24JAN01"
SETTLED = "2024-01-02T13:00:00Z"


def market(
    suffix: str,
    strike_type: str,
    *,
    floor=None,
    cap=None,
    result="no",
    expiration="75.00",
    event=EVENT,
):
    return {
        "ticker": f"{event}-{suffix}",
        "event_ticker": event,
        "market_type": "binary",
        "status": "finalized",
        "result": result,
        "settlement_ts": SETTLED,
        "expiration_value": expiration,
        "strike_type": strike_type,
        "floor_strike": floor,
        "cap_strike": cap,
    }


def complete_event(*, expiration="75.00", event=EVENT):
    return [
        market("T49", "less", cap=50, expiration=expiration, event=event),
        market("B54.5", "between", floor=50, cap=59, expiration=expiration, event=event),
        market("B64.5", "between", floor=60, cap=69, expiration=expiration, event=event),
        market(
            "B74.5", "between", floor=70, cap=79, result="yes",
            expiration=expiration, event=event,
        ),
        market("B84.5", "between", floor=80, cap=89, expiration=expiration, event=event),
        market("T89", "greater", floor=89, expiration=expiration, event=event),
    ]


class FakeRequester:
    def __init__(self, pages):
        self.pages = pages
        self.calls = []

    def __call__(self, path, query):
        cursor = query.get("cursor")
        key = (path, cursor)
        self.calls.append(key)
        payload = self.pages[key]
        body = json.dumps(payload, indent=2).encode()
        return RawJsonResponse(
            url=f"{API}{path}?{urlencode(query)}",
            status=200,
            fetched_at="2026-08-13T20:00:00Z",
            headers=(("content-type", "application/json"),),
            body=body,
            payload=payload,
        )


def paginated(markets):
    return {
        ("/historical/markets", None): {
            "markets": markets[:3], "cursor": "page-two",
        },
        ("/historical/markets", "page-two"): {
            "markets": markets[3:], "cursor": "",
        },
        ("/markets", None): {"markets": [], "cursor": ""},
    }


class FinalizedMarketArchiveTests(unittest.TestCase):
    def test_complete_raw_pages_produce_exchange_exact_label(self):
        requester = FakeRequester(paginated(complete_event()))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1),
                end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")},
                requester=requester,
            )
            self.assertEqual(manifest["event_count"], 1)
            self.assertEqual(manifest["exact_event_count"], 1)
            self.assertEqual(manifest["exact_lane_date_count"], 1)
            label = json.loads((root / "labels.jsonl").read_text())
            self.assertEqual(label["source_tier"], "kalshi_finalized_expiration_value")
            self.assertTrue(label["exchange_exact"])
            self.assertEqual(label["value_f"], 75)
            self.assertEqual(label["available_at"], SETTLED)
            verified = verify_finalized_market_archive(
                root / "manifest.json", require_full=False,
            )
            self.assertTrue(verified["complete_for_declared_registry"])
            self.assertFalse(verified["full_registry_complete"])
            with self.assertRaisesRegex(RuntimeError, "diagnostic series subset"):
                verify_finalized_market_archive(root / "manifest.json")
            self.assertEqual(len(requester.calls), 3)

    def test_cached_pages_resume_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = FakeRequester(paginated(complete_event()))
            build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")}, requester=first,
            )
            second = FakeRequester({})
            build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")}, requester=second,
            )
            self.assertEqual(second.calls, [])

    def test_missing_expiration_value_retains_pnl_but_not_exact_label(self):
        requester = FakeRequester(paginated(complete_event(expiration=None)))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")}, requester=requester,
            )
            self.assertEqual(manifest["event_count"], 1)
            self.assertEqual(manifest["exact_event_count"], 0)
            label = json.loads((root / "labels.jsonl").read_text())
            self.assertEqual(label["status"], "unavailable")
            self.assertFalse(label["exchange_exact"])
            event = json.loads((root / "events.jsonl").read_text())
            self.assertEqual(event["status"], "finalized_no_exact_value")
            self.assertEqual(event["yes_ticker"], f"{EVENT}-B74.5")

    def test_cross_partition_market_conflict_fails_closed(self):
        markets = complete_event()
        conflict = dict(markets[0], result="yes")
        pages = paginated(markets)
        pages[("/markets", None)] = {"markets": [conflict], "cursor": ""}
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "differs across"):
                build_finalized_market_archive(
                    output_root=Path(temporary),
                    start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                    registry={"KXTEST": ("atlanta", "high")},
                    requester=FakeRequester(pages),
                )

    def test_uniform_scalar_settlement_is_classified_not_fatal(self):
        markets = [
            dict(row, result="scalar", expiration_value=None)
            for row in complete_event()
        ]
        requester = FakeRequester(paginated(markets))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")},
                requester=requester,
            )
            self.assertEqual(manifest["event_count"], 1)
            self.assertEqual(manifest["scalar_settlement_event_count"], 1)
            self.assertEqual(manifest["exact_event_count"], 0)
            event = json.loads((root / "events.jsonl").read_text())
            self.assertEqual(event["status"], "finalized_scalar_settlement")
            self.assertIsNone(event["yes_ticker"])
            self.assertEqual(event["yes_tickers"], [])
            self.assertIn(
                "scalar settlement without a YES bucket outcome",
                event["semantic_validation"]["issues"],
            )
            self.assertEqual(
                set(event["result_by_ticker"].values()), {"scalar"},
            )
            label = json.loads((root / "labels.jsonl").read_text())
            self.assertEqual(label["status"], "unavailable")
            self.assertFalse(label["exchange_exact"])
            self.assertFalse(label["training_usable"])
            verify_finalized_market_archive(
                root / "manifest.json", require_full=False,
            )

    def test_expiration_prose_annotation_is_retained_without_parsing(self):
        markets = complete_event()
        markets[0] = dict(
            markets[0],
            expiration_value=(
                "75. Although the Daily Climate Report was not finalized, "
                "hourly data indicates a high of 75 degrees."
            ),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")},
                requester=FakeRequester(paginated(markets)),
            )
            self.assertEqual(manifest["exact_event_count"], 1)
            event = json.loads((root / "events.jsonl").read_text())
            self.assertEqual(event["status"], "finalized_exact")
            self.assertEqual(event["exact_expiration_value_f"], 75)
            self.assertEqual(
                list(event["annotated_expiration_values"]),
                [markets[0]["ticker"]],
            )
            self.assertTrue(any(
                "annotation retained" in issue
                for issue in event["semantic_validation"]["issues"]
            ))
            label = json.loads((root / "labels.jsonl").read_text())
            self.assertTrue(label["exchange_exact"])
            self.assertEqual(label["value_f"], 75)

    def test_noninteger_numeric_expiration_still_fails_closed(self):
        markets = complete_event()
        markets[0] = dict(markets[0], expiration_value="75.5")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "not a finite integer"):
                build_finalized_market_archive(
                    output_root=Path(temporary),
                    start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                    registry={"KXTEST": ("atlanta", "high")},
                    requester=FakeRequester(paginated(markets)),
                )

    def test_partial_scalar_without_yes_is_classified_not_fatal(self):
        markets = [
            dict(row, result="no", expiration_value=None)
            for row in complete_event()
        ]
        markets[3] = dict(markets[3], result="scalar", expiration_value="No")
        markets[4] = dict(markets[4], result="scalar", expiration_value="No")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")},
                requester=FakeRequester(paginated(markets)),
            )
            self.assertEqual(manifest["scalar_settlement_event_count"], 1)
            event = json.loads((root / "events.jsonl").read_text())
            self.assertEqual(event["status"], "finalized_scalar_settlement")
            self.assertEqual(
                sorted(set(event["result_by_ticker"].values())),
                ["no", "scalar"],
            )

    def test_scalar_mixed_with_yes_fails_closed(self):
        markets = complete_event()
        markets[0] = dict(markets[0], result="scalar")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "identity/finality differs"):
                build_finalized_market_archive(
                    output_root=Path(temporary),
                    start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                    registry={"KXTEST": ("atlanta", "high")},
                    requester=FakeRequester(paginated(markets)),
                )

    def test_closed_unsettled_event_is_enumerated_and_excluded(self):
        markets = [
            dict(
                row, status="closed", result="",
                expiration_value="", settlement_ts=None,
            )
            for row in complete_event()
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")},
                requester=FakeRequester(paginated(markets)),
            )
            self.assertEqual(manifest["event_count"], 0)
            self.assertEqual(manifest["unsettled_event_count"], 1)
            self.assertEqual(manifest["unsettled_event_tickers"], [EVENT])
            self.assertEqual(manifest["unsettled_market_count"], 6)
            self.assertEqual(manifest["lane_date_count"], 0)

    def test_closed_mixed_with_finalized_fails_closed(self):
        markets = complete_event()
        markets[0] = dict(markets[0], status="closed", result="")
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "identity/finality differs"):
                build_finalized_market_archive(
                    output_root=Path(temporary),
                    start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                    registry={"KXTEST": ("atlanta", "high")},
                    requester=FakeRequester(paginated(markets)),
                )

    def test_legacy_monthly_ticker_is_enumerated_and_excluded(self):
        markets = complete_event()
        monthly = dict(
            markets[0],
            ticker="KXTEST-21DEC-T20",
            event_ticker="KXTEST-21DEC",
        )
        pages = paginated(markets + [monthly])
        pages[("/historical/markets", "page-two")] = {
            "markets": markets[3:] + [monthly], "cursor": "",
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")},
                requester=FakeRequester(pages),
            )
            self.assertEqual(manifest["event_count"], 1)
            self.assertEqual(manifest["monthly_legacy_market_count"], 1)
            self.assertEqual(
                manifest["monthly_legacy_market_tickers"], ["KXTEST-21DEC-T20"],
            )
            self.assertEqual(manifest["raw_market_count"], 7)

    def test_unparseable_daily_ticker_still_fails_closed(self):
        markets = complete_event()
        bogus = dict(
            markets[0],
            ticker="KXTEST-BOGUS-T20",
            event_ticker="KXTEST-BOGUS",
        )
        pages = paginated(markets + [bogus])
        pages[("/historical/markets", "page-two")] = {
            "markets": markets[3:] + [bogus], "cursor": "",
        }
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(RuntimeError, "no target date"):
                build_finalized_market_archive(
                    output_root=Path(temporary),
                    start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                    registry={"KXTEST": ("atlanta", "high")},
                    requester=FakeRequester(pages),
                )

    def test_cross_partition_activity_counter_divergence_is_retained(self):
        markets = [
            dict(row, open_interest_fp="0.00") for row in complete_event()
        ]
        live_copy = dict(markets[0], open_interest_fp="1235.25")
        pages = paginated(markets)
        pages[("/markets", None)] = {"markets": [live_copy], "cursor": ""}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")},
                requester=FakeRequester(pages),
            )
            self.assertEqual(manifest["event_count"], 1)
            self.assertEqual(manifest["exact_event_count"], 1)
            series = json.loads(
                (root / "series" / "KXTEST.json").read_text()
            )
            records = {
                row["market"]["ticker"]: row for row in series["markets"]
            }
            diverged = records[markets[0]["ticker"]]
            # The historical snapshot is canonical; the live value is retained
            # as evidence, never merged.
            self.assertEqual(diverged["market"]["open_interest_fp"], "0.00")
            self.assertEqual(diverged["partition_divergences"], [{
                "field": "open_interest_fp",
                "canonical": "0.00",
                "observed": "1235.25",
                "partition": "live",
                "page_body_sha256": diverged["partition_divergences"][0][
                    "page_body_sha256"
                ],
            }])
            clean = records[markets[1]["ticker"]]
            self.assertEqual(clean["partition_divergences"], [])
            verify_finalized_market_archive(
                root / "manifest.json", require_full=False,
            )

    def test_result_disagreement_downgrades_semantics_but_preserves_exchange_fields(self):
        values = complete_event()
        values[3] = dict(values[3], result="no")
        values[4] = dict(values[4], result="yes")
        records = [
            {"market": value, "market_sha256": "a" * 64, "sources": []}
            for value in values
        ]
        result = validate_event(
            location="atlanta", kind="high", event_ticker=EVENT,
            target_date="2024-01-01", market_records=records,
        )
        self.assertEqual(result["exact_expiration_value_f"], 75)
        self.assertFalse(result["semantic_validation"]["coherent_bucket_partition"])
        self.assertEqual(
            result["semantic_validation"]["expiration_result_disagreement_tickers"],
            [f"{EVENT}-B74.5", f"{EVENT}-B84.5"],
        )

    def test_legacy_independent_thresholds_allow_multiple_yes_and_async_settlement(self):
        first = market(
            "T56", "ignored", result="yes", expiration="59", event="HIGHCHI-21DEC02",
        )
        first.update({
            "strike_type": None, "floor_strike": None, "cap_strike": None,
            "title": "Will the high in Chicago be over 56° on Thursday?",
            "settlement_ts": "2021-12-04T15:00:00.100000Z",
        })
        second = dict(first)
        second.update({
            "ticker": "HIGHCHI-21DEC02-T58",
            "title": "Will the high in Chicago be over 58° on Thursday?",
            "settlement_ts": "2021-12-04T15:00:00.200000Z",
        })
        records = [
            {"market": value, "market_sha256": "a" * 64, "sources": []}
            for value in (first, second)
        ]
        result = validate_event(
            location="chicago", kind="high", event_ticker="HIGHCHI-21DEC02",
            target_date="2021-12-02", market_records=records,
        )
        self.assertEqual(result["exact_expiration_value_f"], 59)
        self.assertEqual(result["yes_tickers"], [
            "HIGHCHI-21DEC02-T56", "HIGHCHI-21DEC02-T58",
        ])
        self.assertIsNone(result["yes_ticker"])
        self.assertEqual(result["label_available_at"], "2021-12-04T15:00:00.200000Z")
        self.assertEqual(
            result["semantic_validation"]["shape"],
            "independent_binary_or_unverified",
        )

    def test_availability_uses_datetime_order_not_iso_string_order(self):
        values = complete_event()
        values[0] = dict(values[0], settlement_ts="2024-01-02T13:00:00Z")
        values[1] = dict(values[1], settlement_ts="2024-01-02T13:00:00.900000Z")
        records = [
            {"market": value, "market_sha256": "a" * 64, "sources": []}
            for value in values
        ]
        result = validate_event(
            location="atlanta", kind="high", event_ticker=EVENT,
            target_date="2024-01-01", market_records=records,
        )
        self.assertEqual(result["label_available_at"], "2024-01-02T13:00:00.900000Z")

    def test_noninteger_or_conflicting_expiration_value_fails_closed(self):
        for label, changed in (
            ("noninteger", dict(complete_event()[0], expiration_value="75.5")),
            ("conflict", dict(complete_event()[0], expiration_value="76.00")),
        ):
            values = complete_event()
            values[0] = changed
            records = [
                {"market": value, "market_sha256": "a" * 64, "sources": []}
                for value in values
            ]
            with self.subTest(label=label), self.assertRaises(ValueError):
                validate_event(
                    location="atlanta", kind="high", event_ticker=EVENT,
                    target_date="2024-01-01", market_records=records,
                )

    def test_raw_page_tamper_is_detected(self):
        requester = FakeRequester(paginated(complete_event()))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            build_finalized_market_archive(
                output_root=root,
                start_date=date(2024, 1, 1), end_date=date(2024, 1, 1),
                registry={"KXTEST": ("atlanta", "high")}, requester=requester,
            )
            body = root / "raw" / "KXTEST" / "historical" / "000000.json"
            body.write_bytes(body.read_bytes() + b" ")
            with self.assertRaisesRegex(RuntimeError, "raw page differs"):
                verify_finalized_market_archive(
                    root / "manifest.json", require_full=False,
                )


if __name__ == "__main__":
    unittest.main()
