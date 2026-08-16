import unittest

from kalshiwx.profitability import (
    bootstrap_mean_ci,
    kalshi_fee,
    max_drawdown,
    max_drawdown_fraction,
    settled_yes,
    trade_economics,
)


class ProfitabilityTest(unittest.TestCase):
    def test_fee_formula_rounds_each_order_up_to_cent(self):
        self.assertEqual(kalshi_fee(0.50), 0.02)
        self.assertEqual(kalshi_fee(0.50, 100), 1.75)
        self.assertEqual(kalshi_fee(0.50, 100, 0.0175), 0.44)
        self.assertEqual(kalshi_fee(0.01), 0.01)

    def test_finalized_result_wins_over_conflicting_label(self):
        market = {
            "result": "yes",
            "strike_type": "greater",
            "floor_strike": 90,
        }
        self.assertEqual(settled_yes(market, 72), (True, "kalshi_finalized"))

    def test_local_label_is_only_a_fallback(self):
        market = {"strike_type": "between", "floor_strike": 70, "cap_strike": 72}
        self.assertEqual(settled_yes(market, 71), (True, "local_label"))

    def test_trade_economics_include_fee_and_slippage(self):
        result = trade_economics(
            price=0.50,
            won=True,
            contracts=1,
            fee_mode="kalshi-taker",
            slippage_per_contract=0.01,
        )
        self.assertAlmostEqual(result["execution_price"], 0.51)
        self.assertAlmostEqual(result["gross_pnl_dollars"], 0.50)
        self.assertAlmostEqual(result["execution_gross_pnl_dollars"], 0.49)
        self.assertAlmostEqual(result["fee_dollars"], 0.02)
        self.assertAlmostEqual(result["net_pnl_dollars"], 0.47)
        self.assertAlmostEqual(result["capital_deployed_dollars"], 0.53)

    def test_max_drawdown_uses_daily_aggregate(self):
        trades = [
            {"date": "2025-01-01", "pnl": 2.0},
            {"date": "2025-01-02", "pnl": -1.0},
            {"date": "2025-01-02", "pnl": -2.0},
            {"date": "2025-01-03", "pnl": 1.0},
        ]
        self.assertEqual(max_drawdown(trades), 3.0)

    def test_fractional_drawdown_uses_dynamic_peak_equity(self):
        trades = [
            {"date": "2025-01-01", "pnl": 20.0},
            {"date": "2025-01-02", "pnl": -30.0},
            {"date": "2025-01-03", "pnl": 5.0},
        ]
        self.assertEqual(
            max_drawdown_fraction(trades, starting_equity=100.0),
            0.25,
        )
        with self.assertRaisesRegex(ValueError, "starting equity"):
            max_drawdown_fraction(trades, starting_equity=0.0)

    def test_bootstrap_is_deterministic(self):
        self.assertEqual(
            bootstrap_mean_ci([1.0, -1.0, 2.0], samples=100, seed=9),
            bootstrap_mean_ci([1.0, -1.0, 2.0], samples=100, seed=9),
        )


if __name__ == "__main__":
    unittest.main()
