from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
import tempfile
import unittest

from kalshiwx.kalshi_backtest_data import SCHEMA_VERSION
from scripts.finalize_kalshi_replay_corpus import validate_quote_cache


class ReplayCorpusTests(unittest.TestCase):
    def quote_payload(self, snapshot_ts: int) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "location": "atlanta",
            "kind": "high",
            "decision_hour_utc": 14,
            "series_tickers": ["KXHIGHTATL"],
            "completed_dates": ["2026-08-06"],
            "no_quote_dates": [],
            "records": [{
                "market": {
                    "ticker": "KXHIGHTATL-26AUG06-T90",
                    "event_ticker": "KXHIGHTATL-26AUG06",
                    "status": "finalized",
                    "result": "yes",
                    "settlement_ts": "2026-08-07T10:00:00Z",
                },
                "quote": {
                    "yes_ask": 0.51,
                    "no_ask": 0.52,
                    "snapshot_ts": snapshot_ts,
                },
            }],
        }

    def settlement_tickers(self) -> dict[str, dict]:
        return {
            "KXHIGHTATL-26AUG06-T90": {
                "ticker": "KXHIGHTATL-26AUG06-T90",
                "event_ticker": "KXHIGHTATL-26AUG06",
                "location": "atlanta",
                "kind": "high",
                "target_date": "2026-08-06",
                "result": "yes",
                "settlement_ts": "2026-08-07T10:00:00Z",
                "market_sha256": "0" * 64,
            },
        }

    def validate(
        self, payload: dict, settlements: dict[str, dict] | None = None
    ) -> tuple[dict, list[str]]:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quotes.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            return validate_quote_cache(
                path,
                location="atlanta",
                kind="high",
                start_date=date(2026, 8, 1),
                end_date=date(2026, 8, 12),
                settlements=(
                    self.settlement_tickers() if settlements is None else settlements
                ),
            )

    def test_fixed_predecision_quote_is_valid(self):
        cutoff = int(datetime(2026, 8, 6, 14, tzinfo=timezone.utc).timestamp())
        record, errors = self.validate(self.quote_payload(cutoff - 60))
        self.assertEqual(errors, [])
        self.assertEqual(record["quoted_markets"], 1)
        self.assertEqual(record["quoted_dates"], 1)
        self.assertEqual(record["settlement_archive_matches"], 1)

    def test_settlement_ts_compares_as_instant_not_string(self):
        # Kalshi drops trailing microsecond zeros; the archive pads them.
        cutoff = int(datetime(2026, 8, 6, 14, tzinfo=timezone.utc).timestamp())
        payload = self.quote_payload(cutoff - 60)
        payload["records"][0]["market"]["settlement_ts"] = (
            "2026-08-07T10:00:00.63221Z"
        )
        settlements = self.settlement_tickers()
        settlements["KXHIGHTATL-26AUG06-T90"]["settlement_ts"] = (
            "2026-08-07T10:00:00.632210Z"
        )
        record, errors = self.validate(payload, settlements)
        self.assertEqual(errors, [])
        self.assertEqual(record["settlement_archive_matches"], 1)

    def test_quote_ticker_absent_from_settlement_archive_is_rejected(self):
        cutoff = int(datetime(2026, 8, 6, 14, tzinfo=timezone.utc).timestamp())
        _record, errors = self.validate(self.quote_payload(cutoff - 60), settlements={})
        self.assertTrue(
            any("absent from raw settlement archive" in value for value in errors)
        )

    def test_quote_settlement_identity_mismatch_is_rejected(self):
        cutoff = int(datetime(2026, 8, 6, 14, tzinfo=timezone.utc).timestamp())
        settlements = self.settlement_tickers()
        settlements["KXHIGHTATL-26AUG06-T90"]["result"] = "no"
        record, errors = self.validate(self.quote_payload(cutoff - 60), settlements)
        self.assertTrue(
            any("quote/settlement identity or result differs" in value for value in errors)
        )
        self.assertEqual(record["settlement_archive_matches"], 0)

    def test_postdecision_and_stale_quotes_are_rejected(self):
        cutoff = int(datetime(2026, 8, 6, 14, tzinfo=timezone.utc).timestamp())
        _record, errors = self.validate(self.quote_payload(cutoff + 1))
        self.assertTrue(any("outside fixed pre-decision hour" in value for value in errors))
        _record, errors = self.validate(self.quote_payload(cutoff - 3601))
        self.assertTrue(any("outside fixed pre-decision hour" in value for value in errors))

    def test_crossed_complementary_asks_are_enumerated_not_fatal(self):
        cutoff = int(datetime(2026, 8, 6, 14, tzinfo=timezone.utc).timestamp())
        payload = self.quote_payload(cutoff - 60)
        payload["records"][0]["quote"].update({"yes_ask": 0.40, "no_ask": 0.50})
        record, errors = self.validate(payload)
        self.assertFalse(any("crossed" in value for value in errors))
        self.assertEqual(
            record["crossed_quote_tickers"], ["KXHIGHTATL-26AUG06-T90"],
        )


if __name__ == "__main__":
    unittest.main()
