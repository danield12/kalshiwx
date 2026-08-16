"""Conservative settlement and profitability helpers for Kalshi backtests."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, ROUND_CEILING
import math
import random
import statistics
from typing import Iterable


FEE_RATES = {
    "kalshi-taker": 0.07,
    "kalshi-maker": 0.0175,
}


def bucket_hit(market: dict, actual: float) -> bool | None:
    """Return whether a local observation falls in a supported market bucket."""

    floor = market.get("floor_strike")
    cap = market.get("cap_strike")
    strike = market.get("strike_type")
    if strike == "greater" and floor is not None:
        return actual > float(floor)
    if strike == "less" and cap is not None:
        return actual < float(cap)
    if strike == "between" and floor is not None and cap is not None:
        return float(floor) <= actual <= float(cap)
    return None


def settled_yes(market: dict, actual: float | None = None) -> tuple[bool | None, str]:
    """Prefer the exchange's finalized result, falling back to a local label."""

    result = str(market.get("result", "")).lower()
    if result in {"yes", "no"}:
        return result == "yes", "kalshi_finalized"
    if actual is None:
        return None, "unavailable"
    return bucket_hit(market, actual), "local_label"


def kalshi_fee(price: float, contracts: int = 1, rate: float = 0.07) -> float:
    """Estimate an isolated retail order's fee, rounded up to a cent.

    This deliberately remains a conservative backtest estimate.  Exact live
    fees can depend on account precision and Kalshi's rounding accumulator
    across fills, neither of which is represented by this stateless interface.
    A production ledger should ingest the exchange-reported fee instead of
    treating this estimate as an accounting value.
    """

    if contracts < 1:
        raise ValueError("contracts must be positive")
    if not 0.0 <= price <= 1.0 or rate < 0.0:
        raise ValueError("price must be in [0, 1] and rate must be non-negative")
    p = Decimal(str(price))
    raw = Decimal(str(rate)) * Decimal(contracts) * p * (Decimal(1) - p)
    return float(raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def order_fee(
    price: float,
    contracts: int,
    mode: str,
    *,
    fixed_per_contract: float = 0.0,
    rate: float | None = None,
) -> float:
    if not 0.0 <= price <= 1.0:
        raise ValueError("price must be in [0, 1]")
    if mode == "none":
        return 0.0
    if mode == "fixed":
        if fixed_per_contract < 0:
            raise ValueError("fixed fee must be non-negative")
        return contracts * fixed_per_contract
    if mode not in FEE_RATES:
        raise ValueError(f"unknown fee mode: {mode}")
    return kalshi_fee(price, contracts, FEE_RATES[mode] if rate is None else rate)


def trade_economics(
    *,
    price: float,
    won: bool,
    contracts: int,
    fee_mode: str,
    fixed_fee_per_contract: float = 0.0,
    fee_rate: float | None = None,
    slippage_per_contract: float = 0.0,
) -> dict[str, float]:
    execution_price = price + slippage_per_contract
    if (
        not 0.0 <= price <= 1.0
        or slippage_per_contract < 0
        or execution_price > 1.0
    ):
        raise ValueError("quote/slippage produces an invalid execution price")
    fee = order_fee(
        execution_price,
        contracts,
        fee_mode,
        fixed_per_contract=fixed_fee_per_contract,
        rate=fee_rate,
    )
    slippage = contracts * slippage_per_contract
    quote_gross = contracts * ((1.0 - price) if won else -price)
    execution_gross = (
        contracts * ((1.0 - execution_price) if won else -execution_price)
    )
    capital = contracts * execution_price + fee
    return {
        "quote_price": price,
        "execution_price": execution_price,
        "fee_dollars": fee,
        "slippage_dollars": slippage,
        "capital_deployed_dollars": capital,
        "gross_pnl_dollars": quote_gross,
        "execution_gross_pnl_dollars": execution_gross,
        "net_pnl_dollars": quote_gross - slippage - fee,
        "all_in_price_per_contract": execution_price + fee / contracts,
    }


def max_drawdown(trades: Iterable[dict]) -> float:
    """Return the largest peak-to-trough loss from date-ordered daily P&L."""

    daily: dict[str, float] = defaultdict(float)
    for trade in trades:
        daily[str(trade["date"])] += float(trade["pnl"])
    equity = peak = drawdown = 0.0
    for value in sorted(daily):
        equity += daily[value]
        peak = max(peak, equity)
        drawdown = max(drawdown, peak - equity)
    return drawdown


def max_drawdown_fraction(
    trades: Iterable[dict],
    *,
    starting_equity: float,
) -> float:
    """Return peak-to-trough drawdown as a fraction of dynamic peak equity."""

    if not math.isfinite(starting_equity) or starting_equity <= 0:
        raise ValueError("starting equity must be finite and positive")
    daily: dict[str, float] = defaultdict(float)
    for trade in trades:
        daily[str(trade["date"])] += float(trade["pnl"])
    equity = peak = float(starting_equity)
    drawdown = 0.0
    for value in sorted(daily):
        equity += daily[value]
        peak = max(peak, equity)
        drawdown = max(drawdown, (peak - equity) / peak)
    return drawdown


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    samples: int = 2000,
    seed: int = 42,
) -> list[float] | None:
    """Bootstrap a 95% confidence interval for a mean."""

    data = tuple(float(value) for value in values)
    if not data or samples < 1:
        return None
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(data[rng.randrange(len(data))] for _ in data)
        for _ in range(samples)
    )
    low = means[max(0, math.floor(0.025 * (samples - 1)))]
    high = means[min(samples - 1, math.ceil(0.975 * (samples - 1)))]
    return [low, high]
