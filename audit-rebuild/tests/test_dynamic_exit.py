from __future__ import annotations

from datetime import datetime, timezone
import unittest

from kalshiwx.dynamic_exit import (
    ExitPolicy,
    conditional_yes_probability,
    executable_bid,
    simulate_exit,
    weather_states,
)


class DynamicExitTests(unittest.TestCase):
    def trade(self) -> dict:
        return {
            "date": "2024-07-15",
            "site": "chicago",
            "kind": "high",
            "ticker": "KXHIGHCHI-24JUL15-B85",
            "side": "yes",
            "model_mean_f": 84.0,
            "sigma_f": 3.0,
            "snapshot_ts": 1_720_000_000,
            "price": 0.60,
            "execution_price": 0.61,
            "contracts": 1,
            "fee": 0.02,
            "capital_deployed": 0.63,
            "pnl": 0.37,
            "fee_mode": "kalshi-taker",
            "fee_rate": 0.07,
            "fixed_fee_per_contract": 0.0,
        }

    def candle(self, minutes: int, bid: float, ask: float = 0.50) -> dict:
        return {
            "ticker": self.trade()["ticker"],
            "end_period_ts": self.trade()["snapshot_ts"] + minutes * 60,
            "yes_bid_close": bid,
            "yes_ask_close": ask,
            "strike_type": "between",
            "floor_strike": 82.0,
            "cap_strike": 86.0,
        }

    def test_no_bid_is_complement_of_yes_ask(self):
        self.assertAlmostEqual(
            executable_bid({"yes_ask_close": 0.63}, "no"),
            0.37,
        )

    def test_stop_loss_sells_and_charges_second_fee(self):
        result = simulate_exit(
            self.trade(),
            [self.candle(30, 0.55), self.candle(60, 0.49)],
            ExitPolicy(stop_loss=0.10, minimum_hold_minutes=60),
            exit_slippage_per_contract=0.01,
        )
        self.assertTrue(result["exited_early"])
        self.assertEqual(result["exit_reason"], "stop_loss")
        self.assertEqual(result["exit_execution_price"], 0.48)
        self.assertGreater(result["exit_fee"], 0)
        self.assertAlmostEqual(
            result["dynamic_pnl"],
            0.48 - result["exit_fee"] - 0.63,
        )

    def test_hold_policy_preserves_original_settlement_pnl(self):
        result = simulate_exit(
            self.trade(),
            [self.candle(60, 0.20)],
            ExitPolicy(),
        )
        self.assertFalse(result["exited_early"])
        self.assertEqual(result["dynamic_pnl"], self.trade()["pnl"])

    def test_observed_high_can_rule_out_a_between_bucket(self):
        probability = conditional_yes_probability(
            kind="high",
            mean_f=84,
            sigma_f=3,
            observed_extreme_f=87,
            strike_type="between",
            floor_strike=82,
            cap_strike=86,
        )
        self.assertEqual(probability, 0.0)

    def test_weather_state_applies_latency_and_daily_extreme(self):
        entry = int(datetime(2024, 7, 15, 14, tzinfo=timezone.utc).timestamp())
        states = weather_states(
            [(entry - 600, 80.0), (entry + 300, 82.0)],
            [entry, entry + 1200],
            site="chicago",
            target_date="2024-07-15",
            kind="high",
            latency_minutes=10,
            trend_minutes=60,
        )
        self.assertEqual(states[entry]["latest_temp_f"], 80.0)
        self.assertEqual(states[entry + 1200]["observed_extreme_f"], 82.0)


if __name__ == "__main__":
    unittest.main()
