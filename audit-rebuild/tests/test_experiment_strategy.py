import unittest

from kalshiwx.experiment_strategy import (
    Candidate,
    contract_count,
    select_candidates,
    settle_candidates,
    summarize_trades,
)


def candidate(ticker, edge_probability, *, date="2025-01-01", site="austin"):
    return Candidate(
        period="test",
        date=date,
        site=site,
        kind="high",
        ticker=ticker,
        side="yes",
        probability=edge_probability,
        price=0.50,
        outcome=True,
        model_mean_f=75.0,
        baseline_f=70.0,
        sigma_f=2.0,
        snapshot_ts=1,
        fee_mode="none",
    )


class ExperimentStrategyTests(unittest.TestCase):
    def test_best_event_keeps_largest_edge(self):
        selected = select_candidates(
            [candidate("a", 0.60), candidate("b", 0.70)],
            threshold=0.01,
            selector="best_event",
        )
        self.assertEqual([item.ticker for item in selected], ["b"])

    def test_global_daily_constraint(self):
        selected = select_candidates(
            [
                candidate("a", 0.70, site="austin"),
                candidate("b", 0.65, site="boston"),
            ],
            threshold=0.01,
            selector="every",
            max_trades_per_day=1,
        )
        self.assertEqual([item.ticker for item in selected], ["a"])

    def test_fractional_kelly_is_capped(self):
        count = contract_count(
            candidate("a", 0.80),
            method="fractional_kelly",
            bankroll=1000,
            fixed_risk_dollars=5,
            kelly_fraction=0.10,
            max_contracts=7,
            max_bankroll_fraction=0.01,
        )
        self.assertEqual(count, 7)

    def test_sizing_returns_zero_when_allocation_cannot_buy_a_contract(self):
        value = candidate("a", 0.80)
        self.assertEqual(
            contract_count(
                value,
                method="one_contract",
                bankroll=0.49,
                fixed_risk_dollars=5,
                kelly_fraction=0.10,
                max_contracts=7,
                max_bankroll_fraction=1.0,
            ),
            0,
        )
        self.assertEqual(
            contract_count(
                value,
                method="fixed_risk",
                bankroll=20,
                fixed_risk_dollars=0.49,
                kelly_fraction=0.10,
                max_contracts=7,
                max_bankroll_fraction=1.0,
            ),
            0,
        )

    def test_kelly_uses_fee_in_all_in_loss(self):
        value = Candidate(
            **{
                **candidate("a", 0.51).__dict__,
                "fee_mode": "kalshi-taker",
            },
        )
        self.assertEqual(
            contract_count(
                value,
                method="fractional_kelly",
                bankroll=1000,
                fixed_risk_dollars=5,
                kelly_fraction=1.0,
                max_contracts=100,
                max_bankroll_fraction=1.0,
            ),
            0,
        )

    def test_settlement_and_summary(self):
        trades = settle_candidates([candidate("a", 0.70)])
        summary = summarize_trades(trades, bootstrap_samples=20)
        self.assertEqual(summary["trades"], 1)
        self.assertGreater(summary["net_pnl_dollars"], 0)

    def test_settlement_reinvests_only_after_target_date_settles(self):
        trades = settle_candidates(
            [
                candidate("first", 0.70, date="2025-01-01"),
                candidate("second", 0.70, date="2025-01-02"),
            ],
            sizing="fixed_risk",
            bankroll=1.0,
            fixed_risk_dollars=10.0,
            max_contracts=10,
            max_bankroll_fraction=1.0,
        )
        self.assertEqual([trade["contracts"] for trade in trades], [2, 4])
        self.assertEqual(trades[0]["bankroll_before"], 1.0)
        self.assertEqual(trades[0]["bankroll_after"], 2.0)
        self.assertEqual(trades[1]["bankroll_before"], 2.0)
        self.assertEqual(trades[1]["bankroll_after"], 4.0)

    def test_same_day_positions_cannot_overdeploy_or_reinvest_outcomes(self):
        trades = settle_candidates(
            [candidate(ticker, 0.70) for ticker in ("a", "b", "c")],
            sizing="one_contract",
            bankroll=1.0,
        )
        self.assertEqual([trade["ticker"] for trade in trades], ["a", "b"])
        self.assertEqual(sum(trade["capital_deployed"] for trade in trades), 1.0)
        self.assertTrue(all(trade["bankroll_before"] == 1.0 for trade in trades))
        self.assertTrue(all(trade["bankroll_after"] == 2.0 for trade in trades))

    def test_bankruptcy_stops_later_trades(self):
        loser = Candidate(**{**candidate("loss", 0.70).__dict__, "outcome": False})
        trades = settle_candidates(
            [loser, candidate("later", 0.70, date="2025-01-02")],
            sizing="fixed_risk",
            bankroll=1.0,
            fixed_risk_dollars=10.0,
            max_contracts=10,
            max_bankroll_fraction=1.0,
        )
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["bankroll_after"], 0.0)

    def test_edge_charges_fee_on_post_slippage_execution_price(self):
        value = Candidate(
            **{
                **candidate("a", 0.60).__dict__,
                "price": 0.49,
                "fee_mode": "kalshi-taker",
                "slippage_per_contract": 0.01,
            },
        )
        self.assertAlmostEqual(value.edge, 0.08)


if __name__ == "__main__":
    unittest.main()
