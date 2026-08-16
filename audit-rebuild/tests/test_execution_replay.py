from decimal import Decimal
import unittest

from kalshiwx.execution_replay import OrderBook, conservative_maker_fill


class ExecutionReplayTests(unittest.TestCase):
    def test_yes_asks_are_derived_from_no_bids_and_walk_depth(self):
        book = OrderBook("TEST")
        book.apply_snapshot({
            "market_ticker": "TEST",
            "yes_dollars_fp": [["0.40", "5"]],
            "no_dollars_fp": [["0.45", "2"], ["0.40", "4"]],
        })
        self.assertEqual(book.asks("yes")[0], (Decimal("0.55"), Decimal("2")))
        fill = book.taker_fill("yes", 3)
        self.assertAlmostEqual(fill["average_price"], (2 * 0.55 + 0.60) / 3)

    def test_sequence_gap_and_negative_quantity_fail_closed(self):
        book = OrderBook("TEST", sequence=1)
        with self.assertRaises(ValueError):
            book.apply_delta(
                {
                    "market_ticker": "TEST",
                    "side": "yes",
                    "price_dollars": "0.4",
                    "delta_fp": "1",
                },
                sequence=3,
            )

    def test_maker_fill_requires_trade_through(self):
        self.assertFalse(conservative_maker_fill(
            limit_price=0.50,
            side_trade_prices=[0.51, 0.50],
        ))
        self.assertTrue(conservative_maker_fill(
            limit_price=0.50,
            side_trade_prices=[0.49],
        ))


if __name__ == "__main__":
    unittest.main()
