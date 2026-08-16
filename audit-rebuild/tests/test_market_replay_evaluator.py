from __future__ import annotations

from datetime import datetime, timezone
import unittest

from kalshiwx.market_replay_evaluator import (
    CONTRACT_SHA256,
    EDGE_THRESHOLDS,
    MAX_QUOTE_AGE_SECONDS,
    PRIMARY_EDGE_THRESHOLD,
    PRIMARY_SLIPPAGE,
    SLIPPAGE_STRESSES,
    evaluate_predeclared_matrix,
    parse_pmf_event,
    prepare_event,
)
from kalshiwx.microstructure_profitability import decision_timestamp


UTC = timezone.utc


def pmf_record(**changes):
    decision = decision_timestamp("2026-02-04", "high")
    value = {
        "location": "atlanta",
        "kind": "high",
        "target_date": "2026-02-04",
        "model_version": "test-model-v1",
        "model_fit_cutoff_ts": decision - 86_400 * 30,
        "evidence_cutoff_ts": decision - 21_600,
        "forecast_issue_ts": decision - 18_000,
        "forecast_available_ts": decision - 17_000,
        "decision_ts": decision,
        "support_f": [0, 1, 2, 3, 4, 5],
        "probabilities": [0.05, 0.10, 0.20, 0.30, 0.20, 0.15],
        "source_assets": [{
            "name": "forecast-input",
            "source_event_ts": decision - 21_600,
            "available_ts": decision - 20_000,
            "ingested_ts": decision - 19_000,
            "sha256": "ab" * 32,
            "bytes": 123,
        }],
    }
    value.update(changes)
    return value


def market_records(*, quote_age=60, missing=0):
    decision = decision_timestamp("2026-02-04", "high")
    specifications = [
        ("less", None, 1),
        ("between", 1, 1),
        ("between", 2, 2),
        ("between", 3, 3),
        ("between", 4, 4),
        ("greater", 4, None),
    ]
    probabilities = [0.05, 0.10, 0.20, 0.30, 0.20, 0.15]
    records, execution = [], {}
    for index, ((strike, floor, cap), probability) in enumerate(
        zip(specifications, probabilities, strict=True)
    ):
        ticker = f"SERIES-26FEB04-{index}"
        yes_ask = probability + 0.02
        no_ask = 1.0 - probability + 0.02
        result = "yes" if index == 3 else "no"
        market = {
            "ticker": ticker,
            "event_ticker": "SERIES-26FEB04",
            "status": "finalized",
            "result": result,
            "settlement_value_dollars": "1.0000" if result == "yes" else "0.0000",
            "settlement_ts": datetime.fromtimestamp(decision + 86_400, UTC).isoformat(),
            "strike_type": strike,
            "floor_strike": floor,
            "cap_strike": cap,
        }
        quote = {
            "snapshot_ts": decision - quote_age,
            "yes_ask": yes_ask,
            "no_ask": no_ask,
        }
        records.append({"market": market, "quote": quote})
        execution[("2026-02-04", ticker)] = {
            "target_date": "2026-02-04",
            "ticker": ticker,
            "decision_ts": decision,
            "quote_ts": decision - quote_age,
            "quote_age_seconds": quote_age,
            "yes_ask": yes_ask,
            "no_ask": no_ask,
        }
    return records[: len(records) - missing], execution


def fees():
    return {
        "schema_version": "kalshi_series_fee_schedules_v1",
        "series": {
            "SERIES": {
                "current": {
                    "fee_type": "quadratic",
                    "fee_multiplier": 1,
                    "last_updated_ts": None,
                },
                "changes": [],
            },
        },
    }


class MarketReplayEvaluatorTests(unittest.TestCase):
    def test_pmf_requires_strict_point_in_time_chronology(self):
        valid = parse_pmf_event(pmf_record())
        self.assertEqual(valid.decision_ts, decision_timestamp("2026-02-04", "high"))
        with self.assertRaisesRegex(ValueError, "chronology"):
            parse_pmf_event(pmf_record(
                forecast_available_ts=valid.decision_ts + 1,
            ))
        # Safe observation evidence may be newer than the NWP issue while a
        # separately frozen model fit is older. Each must precede forecast
        # production; they need not be ordered relative to one another.
        valid = parse_pmf_event(pmf_record(
            model_fit_cutoff_ts=valid.decision_ts - 86_400 * 30,
            evidence_cutoff_ts=valid.decision_ts - 19_000,
            forecast_issue_ts=valid.decision_ts - 18_000,
            source_assets=[{
                "name": "cutoff-safe-observation",
                "source_event_ts": valid.decision_ts - 19_000,
                "available_ts": valid.decision_ts - 18_500,
                "ingested_ts": valid.decision_ts - 18_100,
                "sha256": "cd" * 32,
                "bytes": 456,
            }],
        ))
        self.assertLessEqual(valid.evidence_cutoff_ts, valid.forecast_issue_ts)

    def test_pmf_requires_asset_level_availability_and_ingestion_provenance(self):
        with self.assertRaisesRegex(ValueError, "nonempty source_assets"):
            parse_pmf_event(pmf_record(source_assets=[]))
        record = pmf_record()
        record["source_assets"][0]["ingested_ts"] = record["forecast_issue_ts"] + 1
        with self.assertRaisesRegex(ValueError, "independently available"):
            parse_pmf_event(record)

    def test_complete_event_uses_exact_six_bucket_curve_and_60_second_quote(self):
        pmf = parse_pmf_event(pmf_record())
        records, execution = market_records()
        event = prepare_event(pmf, records, execution, fees())
        self.assertEqual(len(event["contracts"]), 6)
        self.assertAlmostEqual(
            sum(value["yes_probability"] for value in event["contracts"]),
            1.0,
        )
        self.assertTrue(all(
            value["quote_age_seconds"] == MAX_QUOTE_AGE_SECONDS
            for value in event["contracts"]
        ))
        self.assertTrue(all(
            value["fee"]["effective_rate"] == 0.07
            for value in event["contracts"]
        ))

    def test_missing_contract_or_stale_quote_fails_event_closed(self):
        pmf = parse_pmf_event(pmf_record())
        records, execution = market_records(missing=1)
        with self.assertRaisesRegex(ValueError, "event_contract_count"):
            prepare_event(pmf, records, execution, fees())
        records, execution = market_records(quote_age=61)
        with self.assertRaisesRegex(ValueError, "quote_age_over_60_seconds"):
            prepare_event(pmf, records, execution, fees())

    def test_quote_cache_and_execution_index_must_match_exactly(self):
        pmf = parse_pmf_event(pmf_record())
        records, execution = market_records()
        execution[("2026-02-04", "SERIES-26FEB04-0")]["no_ask"] += 0.01
        with self.assertRaisesRegex(ValueError, "price_not_exact"):
            prepare_event(pmf, records, execution, fees())

    def test_explicit_binary_settlement_value_is_required(self):
        pmf = parse_pmf_event(pmf_record())
        records, execution = market_records()
        records[0]["market"].pop("settlement_value_dollars")
        with self.assertRaisesRegex(ValueError, "missing explicit settlement value"):
            prepare_event(pmf, records, execution, fees())
        records, execution = market_records()
        records[0]["market"]["settlement_value_dollars"] = "1.0000"
        with self.assertRaisesRegex(ValueError, "settlement value/result mismatch"):
            prepare_event(pmf, records, execution, fees())

    def test_matrix_is_exactly_predeclared_and_primary_is_one_contract(self):
        pmf = parse_pmf_event(pmf_record())
        records, execution = market_records()
        event = prepare_event(pmf, records, execution, fees())
        result = evaluate_predeclared_matrix(
            [event],
            starting_cash=19.61,
            evaluation_status="partial_contract_smoke_non_evaluative",
        )
        self.assertEqual(result["contract_sha256"], CONTRACT_SHA256)
        self.assertEqual(len(result["scenarios"]), len(EDGE_THRESHOLDS) * len(SLIPPAGE_STRESSES))
        self.assertEqual(result["evaluation_status"], "partial_contract_smoke_non_evaluative")
        primary = [value for value in result["scenarios"] if value["is_primary_scenario"]]
        self.assertEqual(len(primary), 1)
        self.assertEqual(primary[0]["minimum_net_edge"], PRIMARY_EDGE_THRESHOLD)
        self.assertEqual(primary[0]["slippage_per_contract"], PRIMARY_SLIPPAGE)
        self.assertLessEqual(
            primary[0]["one_contract_executable_primary"]["contracts"],
            primary[0]["one_contract_executable_primary"]["trade_count"],
        )
        self.assertIn("capacity_warning", primary[0]["isolated_full_kelly_capacity_counterfactual"])


if __name__ == "__main__":
    unittest.main()
