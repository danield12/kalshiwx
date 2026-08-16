from __future__ import annotations

import unittest

from kalshiwx.edge_strategies import (
    EdgeOpportunity,
    paired_daily_difference,
    scan_complete_set_arbitrage,
    score_opportunity,
    select_scored,
    signal_probability,
    stable_config_seed,
)


def opportunity(**overrides) -> EdgeOpportunity:
    values = dict(
        period="validation",
        date="2024-01-02",
        site="chicago",
        kind="high",
        ticker="A",
        side="yes",
        outcome=True,
        ask=0.40,
        model_probabilities={"a": 0.60, "b": 0.50},
        market_probability=0.42,
        model_mean_f=50.0,
        baseline_f=48.0,
        sigma_f=2.0,
        snapshot_ts=1,
        quote_source="microstructure",
        quote_age_seconds=0,
        bid_ask_spread=0.04,
        open_interest=100.0,
        recent_candle_volume=10.0,
        recent_trade_count=2,
        recent_trade_contracts=5.0,
        last_trade_age_seconds=10,
        strike_type="between",
        floor_strike=48.0,
        cap_strike=52.0,
        fee_series_ticker="SERIES",
        fee_type="quadratic",
        fee_multiplier=1.0,
        fee_schedule_source="test",
        fee_mode="kalshi-taker",
        fixed_fee_per_contract=0.0,
        fee_rate=0.07,
    )
    values.update(overrides)
    return EdgeOpportunity(**values)


class EdgeStrategyTests(unittest.TestCase):
    def test_confidence_signal_penalizes_model_disagreement(self):
        value = opportunity()
        self.assertLess(
            signal_probability(value, "confidence_lower", confidence_z=1.0),
            signal_probability(value, "consensus_mean"),
        )

    def test_score_includes_fee_and_slippage(self):
        scored = score_opportunity(
            opportunity(), signal="consensus_mean", metric="net_edge", slippage=0.01,
        )
        self.assertIsNotNone(scored)
        self.assertAlmostEqual(scored.execution_price, 0.41)
        self.assertAlmostEqual(scored.net_edge, 0.55 - 0.41 - scored.fee)

    def test_global_rank_selects_one_event_per_day(self):
        first = score_opportunity(
            opportunity(), signal="consensus_mean", metric="net_edge", slippage=0.01,
        )
        second = score_opportunity(
            opportunity(site="austin", ticker="B", ask=0.30),
            signal="consensus_mean", metric="net_edge", slippage=0.01,
        )
        selected = select_scored(
            [first, second], selector="top_global_day", threshold=0.0, top_k=1,
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0].opportunity.site, "austin")

    def test_complete_set_detects_guaranteed_yes_basket(self):
        values = [
            opportunity(ticker="A", ask=0.20, model_probabilities={"a": 0.5}),
            opportunity(ticker="A", side="no", ask=0.80, outcome=False, model_probabilities={"a": 0.5}),
            opportunity(ticker="B", ask=0.20, model_probabilities={"a": 0.5}),
            opportunity(ticker="B", side="no", ask=0.80, outcome=False, model_probabilities={"a": 0.5}),
        ]
        rows = scan_complete_set_arbitrage(values, slippage=0.0)
        self.assertTrue(any(row["basket_type"] == "all_yes_buckets" for row in rows))

    def test_paired_daily_difference_uses_missing_days_as_zero(self):
        result = paired_daily_difference(
            [{"date": "2024-01-01", "pnl": 1.0}],
            [{"date": "2024-01-02", "pnl": 0.25}],
            samples=20,
        )
        self.assertEqual(result["days"], 2)
        self.assertEqual(result["total_difference"], 0.75)

    def test_config_seed_is_independent_of_list_position(self):
        identifier = "1234abcd5678"
        self.assertEqual(
            stable_config_seed(42, identifier),
            stable_config_seed(42, identifier),
        )
        self.assertNotEqual(
            stable_config_seed(42, identifier),
            stable_config_seed(42, identifier, 1),
        )


if __name__ == "__main__":
    unittest.main()
