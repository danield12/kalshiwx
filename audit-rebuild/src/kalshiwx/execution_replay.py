"""Order-book reconstruction and conservative fill models for prospective logs."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Iterable


def _price(value) -> Decimal:
    result = Decimal(str(value))
    if not Decimal("0") <= result <= Decimal("1"):
        raise ValueError("order-book price must be in [0, 1]")
    return result


def _quantity(value) -> Decimal:
    result = Decimal(str(value))
    if result < 0:
        raise ValueError("order-book quantity must be non-negative")
    return result


@dataclass
class OrderBook:
    ticker: str
    yes_bids: dict[Decimal, Decimal] = field(default_factory=dict)
    no_bids: dict[Decimal, Decimal] = field(default_factory=dict)
    sequence: int | None = None

    def apply_snapshot(self, message: dict) -> None:
        if message.get("market_ticker") not in {None, self.ticker}:
            raise ValueError("snapshot ticker differs")
        self.yes_bids = self._levels(
            message.get("yes_dollars_fp", message.get("yes_dollars", ())),
        )
        self.no_bids = self._levels(
            message.get("no_dollars_fp", message.get("no_dollars", ())),
        )

    @staticmethod
    def _levels(values: Iterable) -> dict[Decimal, Decimal]:
        output = {}
        for price, quantity in values:
            parsed_quantity = _quantity(quantity)
            if parsed_quantity:
                output[_price(price)] = parsed_quantity
        return output

    def apply_delta(self, message: dict, *, sequence: int | None = None) -> None:
        if message.get("market_ticker") not in {None, self.ticker}:
            raise ValueError("delta ticker differs")
        if (
            sequence is not None
            and self.sequence is not None
            and sequence != self.sequence + 1
        ):
            raise ValueError("order-book sequence gap")
        side = str(message["side"]).lower()
        levels = self.yes_bids if side == "yes" else self.no_bids if side == "no" else None
        if levels is None:
            raise ValueError("delta side must be yes or no")
        price = _price(message.get("price_dollars", message.get("price_dollars_fp")))
        delta = Decimal(str(message.get("delta_fp", message.get("delta"))))
        remaining = levels.get(price, Decimal("0")) + delta
        if remaining < 0:
            raise ValueError("order-book delta makes quantity negative")
        if remaining:
            levels[price] = remaining
        else:
            levels.pop(price, None)
        if sequence is not None:
            self.sequence = sequence

    def asks(self, side: str) -> list[tuple[Decimal, Decimal]]:
        opposite = self.no_bids if side == "yes" else self.yes_bids if side == "no" else None
        if opposite is None:
            raise ValueError("side must be yes or no")
        return sorted(
            ((Decimal("1") - price, quantity) for price, quantity in opposite.items()),
            key=lambda item: item[0],
        )

    def taker_fill(self, side: str, contracts: Decimal | int | float) -> dict | None:
        remaining = _quantity(contracts)
        requested = remaining
        notional = Decimal("0")
        levels = 0
        for price, quantity in self.asks(side):
            filled = min(remaining, quantity)
            notional += filled * price
            remaining -= filled
            levels += 1
            if remaining == 0:
                return {
                    "contracts": float(requested),
                    "average_price": float(notional / requested),
                    "notional_dollars": float(notional),
                    "levels_consumed": levels,
                }
        return None


def conservative_maker_fill(
    *,
    limit_price: float,
    side_trade_prices: Iterable[float],
) -> bool:
    """Count a maker buy only after a subsequent trade strictly through its bid."""

    limit = _price(limit_price)
    return any(_price(value) < limit for value in side_trade_prices)


def validate_capture(record: dict) -> None:
    required = {
        "received_at",
        "market_ticker",
        "message_type",
        "sequence",
        "payload",
    }
    missing = required - set(record)
    if missing:
        raise ValueError(f"capture record is missing: {sorted(missing)}")
    if record["message_type"] not in {
        "orderbook_snapshot",
        "orderbook_delta",
        "trade",
        "ticker",
        "market_lifecycle",
    }:
        raise ValueError("unknown capture message type")
