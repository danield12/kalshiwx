"""Fixed-decision, cash-locked replay helpers for the legacy weather model.

The legacy research data contains many hourly rows per contract.  These helpers
make the decision rule explicit before looking at prices: lows are evaluated at
02:00 UTC and highs at 14:00 UTC, using only the latest already-complete row.
They also keep entry cash unavailable until the exchange settlement timestamp.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timezone
from decimal import Decimal, ROUND_CEILING
import math
from typing import Iterable, Mapping


DECISION_HOURS_UTC = {"tmin": 2, "tmax": 14}


def _aware_utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamps must be timezone-aware")
    return value.astimezone(timezone.utc)


def fixed_decision_time(target_date: date | str, temp_type: str) -> datetime:
    """Return the predeclared UTC decision time for a target lane."""

    if temp_type not in DECISION_HOURS_UTC:
        raise ValueError(f"unsupported temperature type: {temp_type}")
    if isinstance(target_date, str):
        target_date = date.fromisoformat(target_date)
    return datetime.combine(
        target_date,
        time(DECISION_HOURS_UTC[temp_type], tzinfo=timezone.utc),
    )


def conservative_order_fee(
    price: float | Decimal,
    contracts: int = 1,
    *,
    rate: float = 0.07,
) -> float:
    """Conservative isolated-order fee rounded up to the next account cent."""

    p = Decimal(str(price))
    if not Decimal(0) <= p <= Decimal(1):
        raise ValueError("price must be in [0, 1]")
    if contracts < 1:
        raise ValueError("contracts must be positive")
    if rate < 0:
        raise ValueError("rate must be non-negative")
    raw = Decimal(str(rate)) * Decimal(contracts) * p * (Decimal(1) - p)
    return float(raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING))


def full_kelly_fraction(probability: float, all_in_cost: float) -> float:
    """Full Kelly allocation for a contract paying one dollar on success."""

    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be in [0, 1]")
    if not 0.0 < all_in_cost <= 1.0:
        raise ValueError("all-in cost must be in (0, 1]")
    if probability <= all_in_cost or all_in_cost == 1.0:
        return 0.0
    return (probability - all_in_cost) / (1.0 - all_in_cost)


def select_fixed_snapshots(
    records: Iterable[Mapping],
    *,
    maximum_age_seconds: int = 3600,
) -> list[dict]:
    """Choose the last predecision record per ticker without price lookahead."""

    if maximum_age_seconds < 0:
        raise ValueError("maximum age must be non-negative")
    best: dict[str, tuple[datetime, dict]] = {}
    for source in records:
        row = dict(source)
        ticker = str(row.get("ticker") or "")
        if not ticker:
            raise ValueError("record is missing ticker")
        cutoff = fixed_decision_time(str(row["target_date"]), str(row["temp_type"]))
        snapshot = _aware_utc(row["snapshot_time"])
        age = (cutoff - snapshot).total_seconds()
        if age < 0 or age > maximum_age_seconds:
            continue
        previous = best.get(ticker)
        if previous is None or snapshot > previous[0]:
            row["decision_time"] = cutoff.isoformat()
            row["snapshot_time"] = snapshot.isoformat()
            row["quote_age_seconds"] = int(age)
            best[ticker] = (snapshot, row)
    return [best[ticker][1] for ticker in sorted(best)]


def select_fixed_complete_event_curves(
    records: Iterable[Mapping],
    *,
    probability_column: str,
    expected_contracts: int = 6,
    maximum_age_seconds: int = 3600,
    probability_sum_tolerance: float = 1e-5,
) -> list[dict]:
    """Choose the latest contemporaneous complete probability curve per event.

    A normalized weather-event curve is only meaningful as one atomic snapshot.
    Selecting the latest row independently for each ticker can mix timestamps or
    leave a one- or two-bucket fragment when the latest source rows are sparse.
    This selector instead requires exactly ``expected_contracts`` unique tickers,
    a true training-time completeness flag, and probabilities summing to one at
    the same snapshot before considering that event snapshot eligible.
    """

    if expected_contracts < 1:
        raise ValueError("expected contracts must be positive")
    if maximum_age_seconds < 0:
        raise ValueError("maximum age must be non-negative")
    if not math.isfinite(probability_sum_tolerance) or probability_sum_tolerance < 0:
        raise ValueError("probability sum tolerance must be finite and non-negative")

    grouped: dict[tuple[str, datetime, datetime], list[dict]] = {}
    for source in records:
        row = dict(source)
        ticker = str(row.get("ticker") or "")
        event_ticker = str(row.get("event_ticker") or "")
        if not ticker or not event_ticker:
            raise ValueError("complete-curve records require ticker and event_ticker")
        cutoff = fixed_decision_time(str(row["target_date"]), str(row["temp_type"]))
        snapshot = _aware_utc(row["snapshot_time"])
        age = (cutoff - snapshot).total_seconds()
        if age < 0 or age > maximum_age_seconds:
            continue
        try:
            complete = float(row.get("complete_contract_curve")) == 1.0
        except (TypeError, ValueError):
            complete = False
        if not complete:
            continue
        try:
            probability = float(row.get(probability_column))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
            continue
        row[probability_column] = probability
        row["decision_time"] = cutoff.isoformat()
        row["snapshot_time"] = snapshot.isoformat()
        row["quote_age_seconds"] = int(age)
        grouped.setdefault((event_ticker, cutoff, snapshot), []).append(row)

    best: dict[tuple[str, datetime], tuple[datetime, list[dict]]] = {}
    for (event_ticker, cutoff, snapshot), rows in grouped.items():
        tickers = {str(row["ticker"]) for row in rows}
        if len(rows) != expected_contracts or len(tickers) != expected_contracts:
            continue
        total_probability = math.fsum(
            float(row[probability_column]) for row in rows
        )
        if not math.isclose(
            total_probability,
            1.0,
            rel_tol=0.0,
            abs_tol=probability_sum_tolerance,
        ):
            continue
        key = (event_ticker, cutoff)
        previous = best.get(key)
        if previous is None or snapshot > previous[0]:
            best[key] = (snapshot, rows)

    selected = [row for _, rows in best.values() for row in rows]
    return sorted(
        selected,
        key=lambda row: (
            str(row["decision_time"]),
            str(row["event_ticker"]),
            str(row["ticker"]),
        ),
    )


@dataclass(frozen=True)
class ReplayCandidate:
    ticker: str
    event_ticker: str
    target_date: str
    city: str
    temp_type: str
    side: str
    probability: float
    quoted_ask: float
    outcome: bool
    decision_at: str
    settlement_at: str
    quote_age_seconds: int
    settlement_payout: float | None = None
    slippage_per_contract: float = 0.0
    fee_rate: float = 0.07

    @property
    def execution_price_decimal(self) -> Decimal:
        """Exact decimal sum of the quoted price and configured slippage."""

        return Decimal(str(self.quoted_ask)) + Decimal(str(self.slippage_per_contract))

    @property
    def execution_price(self) -> float:
        return float(self.execution_price_decimal)

    @property
    def one_contract_fee(self) -> float:
        if self.execution_price_decimal > Decimal(1):
            return math.inf
        return conservative_order_fee(self.execution_price_decimal, rate=self.fee_rate)

    @property
    def all_in_cost(self) -> float:
        return self.execution_price + self.one_contract_fee

    @property
    def edge(self) -> float:
        return self.probability - self.all_in_cost

    @property
    def payout(self) -> float:
        value = float(self.outcome) if self.settlement_payout is None else float(self.settlement_payout)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("settlement payout must be in [0, 1]")
        return value


def candidates_from_snapshots(
    snapshots: Iterable[Mapping],
    *,
    probability_column: str,
    side_policy: str = "no",
    slippage_per_contract: float = 0.0,
    fee_rate: float = 0.07,
) -> list[ReplayCandidate]:
    """Turn fixed rows into fee-adjusted YES/NO candidates."""

    if side_policy not in {"no", "yes", "best"}:
        raise ValueError(f"unsupported side policy: {side_policy}")
    if slippage_per_contract < 0:
        raise ValueError("slippage must be non-negative")
    values = []
    for row in snapshots:
        raw_probability = row.get(probability_column)
        if raw_probability is None:
            continue
        yes_probability = float(raw_probability)
        if not math.isfinite(yes_probability) or not 0.0 <= yes_probability <= 1.0:
            continue
        yes_ask = row.get("yes_ask_close_dollars")
        yes_bid = row.get("yes_bid_close_dollars")
        if yes_ask is None or yes_bid is None:
            continue
        yes_ask = float(yes_ask)
        no_ask = 1.0 - float(yes_bid)
        if not (0.0 <= yes_ask <= 1.0 and 0.0 <= no_ask <= 1.0):
            continue

        options = []
        for side, probability, ask in (
            ("yes", yes_probability, yes_ask),
            ("no", 1.0 - yes_probability, no_ask),
        ):
            execution = Decimal(str(ask)) + Decimal(str(slippage_per_contract))
            if execution > Decimal(1):
                continue
            fee = conservative_order_fee(execution, rate=fee_rate)
            options.append((probability - float(execution) - fee, side, probability, ask))
        if not options:
            continue
        if side_policy == "best":
            _, side, probability, ask = max(options, key=lambda item: (item[0], item[1]))
        else:
            matching = [item for item in options if item[1] == side_policy]
            if not matching:
                continue
            _, side, probability, ask = matching[0]

        result = str(row.get("result") or "").lower()
        outcome_value = row.get("yes_outcome")
        try:
            numeric_outcome = float(outcome_value)
        except (TypeError, ValueError):
            numeric_outcome = math.nan
        if math.isfinite(numeric_outcome):
            if not 0.0 <= numeric_outcome <= 1.0:
                continue
            yes_payout = numeric_outcome
        elif result in {"yes", "no"}:
            yes_payout = 1.0 if result == "yes" else 0.0
        else:
            continue
        selected_payout = yes_payout if side == "yes" else 1.0 - yes_payout
        settlement = str(row.get("settlement_ts") or "")
        if not settlement:
            continue
        # Parsing here makes malformed or timezone-naive source rows fail closed.
        settlement_at = _aware_utc(settlement).isoformat()
        decision_at = _aware_utc(str(row["decision_time"])).isoformat()
        if settlement_at <= decision_at:
            continue
        values.append(ReplayCandidate(
            ticker=str(row["ticker"]),
            event_ticker=str(row.get("event_ticker") or row["ticker"]),
            target_date=str(row["target_date"]),
            city=str(row.get("city") or ""),
            temp_type=str(row["temp_type"]),
            side=side,
            probability=probability,
            quoted_ask=ask,
            outcome=(selected_payout > 0.5),
            decision_at=decision_at,
            settlement_at=settlement_at,
            quote_age_seconds=int(row["quote_age_seconds"]),
            settlement_payout=selected_payout,
            slippage_per_contract=slippage_per_contract,
            fee_rate=fee_rate,
        ))
    return values


def select_candidates(
    candidates: Iterable[ReplayCandidate],
    *,
    minimum_edge: float,
    selector: str = "best_event",
    maximum_signals_per_day: int | None = None,
) -> list[ReplayCandidate]:
    """Apply a frozen edge threshold and contemporaneous portfolio limits."""

    if minimum_edge < 0:
        raise ValueError("minimum edge must be non-negative")
    if selector not in {"every", "best_event"}:
        raise ValueError(f"unsupported selector: {selector}")
    eligible = [item for item in candidates if item.edge >= minimum_edge]
    if selector == "best_event":
        best = {}
        for item in eligible:
            key = item.event_ticker
            if key not in best or (item.edge, item.ticker) > (best[key].edge, best[key].ticker):
                best[key] = item
        eligible = list(best.values())
    ordered = sorted(
        eligible,
        key=lambda item: (
            item.decision_at,
            -item.edge,
            item.event_ticker,
            item.ticker,
            item.side,
        ),
    )
    if maximum_signals_per_day is None:
        return ordered
    if maximum_signals_per_day < 0:
        raise ValueError("maximum signals per day must be non-negative")
    counts: dict[str, int] = {}
    limited = []
    for item in ordered:
        used = counts.get(item.target_date, 0)
        if used >= maximum_signals_per_day:
            continue
        counts[item.target_date] = used + 1
        limited.append(item)
    return limited


def select_one_per_ticker(
    candidates: Iterable[ReplayCandidate],
    *,
    minimum_edge: float,
    policy: str,
) -> list[ReplayCandidate]:
    """Select a deployable first crossing or a diagnostic hindsight price.

    ``first_crossing`` is online: once a ticker's edge first reaches the frozen
    threshold, the trade is committed. ``hindsight_best_edge`` deliberately
    scans the complete window and is provided only to reproduce the legacy
    backtest's lookahead-contaminated headline.
    """

    if minimum_edge < 0:
        raise ValueError("minimum edge must be non-negative")
    if policy not in {"first_crossing", "hindsight_best_edge"}:
        raise ValueError(f"unsupported ticker policy: {policy}")
    selected: dict[str, ReplayCandidate] = {}
    eligible = sorted(
        (item for item in candidates if item.edge >= minimum_edge),
        key=lambda item: (item.decision_at, item.ticker, item.side),
    )
    for item in eligible:
        current = selected.get(item.ticker)
        if current is None:
            selected[item.ticker] = item
        elif policy == "hindsight_best_edge" and (
            item.edge,
            item.decision_at,
        ) > (
            current.edge,
            current.decision_at,
        ):
            selected[item.ticker] = item
    return sorted(
        selected.values(),
        key=lambda item: (item.decision_at, item.ticker, item.side),
    )


def _exact_order_cost(candidate: ReplayCandidate, contracts: int) -> float:
    if contracts < 1:
        return 0.0
    gross = candidate.execution_price_decimal * Decimal(contracts)
    fee = Decimal(str(conservative_order_fee(
        candidate.execution_price_decimal,
        contracts,
        rate=candidate.fee_rate,
    )))
    return float(
        gross + fee
    )


def _fit_contracts(candidate: ReplayCandidate, requested: int, cash: float) -> int:
    low, high = 0, max(0, requested)
    while low < high:
        middle = (low + high + 1) // 2
        if _exact_order_cost(candidate, middle) <= cash + 1e-12:
            low = middle
        else:
            high = middle - 1
    return low


def replay_wallet(
    candidates: Iterable[ReplayCandidate],
    *,
    starting_cash: float,
    sizing: str,
    maximum_contracts: int = 1_000_000,
) -> dict:
    """Replay entries and actual settlement cash flows without leverage.

    Full Kelly is deliberately left unscaled for this research diagnostic.  It
    is still limited by available cash, aggregate order fees, and the absence
    of historical depth.  It must not be interpreted as executable capacity.
    """

    if not math.isfinite(starting_cash) or starting_cash <= 0:
        raise ValueError("starting cash must be finite and positive")
    if sizing not in {"one_contract", "full_kelly"}:
        raise ValueError(f"unsupported sizing: {sizing}")
    if maximum_contracts < 1:
        raise ValueError("maximum contracts must be positive")

    ordered = sorted(
        candidates,
        key=lambda item: (
            item.decision_at,
            -item.edge,
            item.event_ticker,
            item.ticker,
            item.side,
        ),
    )
    cash = float(starting_cash)
    realized_pnl = 0.0
    open_positions: list[dict] = []
    trades = []
    equity_curve = [(None, float(starting_cash))]

    def settle_through(timestamp: datetime | None) -> None:
        nonlocal cash, realized_pnl, open_positions
        remaining = []
        due = sorted(
            open_positions,
            key=lambda value: (value["settlement_at"], value["ticker"]),
        )
        for position in due:
            if timestamp is not None and position["settlement_at"] > timestamp:
                remaining.append(position)
                continue
            payout = position["contracts"] * position["settlement_payout"]
            cash += payout
            pnl = payout - position["cost"]
            realized_pnl += pnl
            trades[position["trade_index"]]["settled_pnl"] = pnl
            trades[position["trade_index"]]["cash_after_settlement"] = cash
            trades[position["trade_index"]]["realized_equity_after_settlement"] = (
                starting_cash + realized_pnl
            )
            equity_curve.append((position["settlement_at"].isoformat(), starting_cash + realized_pnl))
        open_positions = remaining

    skipped_cash = 0
    for candidate in ordered:
        decision = _aware_utc(candidate.decision_at)
        settle_through(decision)
        realized_equity = max(0.0, starting_cash + realized_pnl)
        if sizing == "one_contract":
            requested = 1
            kelly = None
        else:
            kelly = full_kelly_fraction(candidate.probability, candidate.all_in_cost)
            requested = math.floor(
                realized_equity * kelly / candidate.all_in_cost + 1e-12
            ) if candidate.all_in_cost > 0 else 0
        requested = min(maximum_contracts, requested)
        contracts = _fit_contracts(candidate, requested, cash)
        if contracts < 1:
            if requested > 0:
                skipped_cash += 1
            continue
        cost = _exact_order_cost(candidate, contracts)
        fee = cost - candidate.execution_price * contracts
        cash_before = cash
        cash -= cost
        if -1e-9 <= cash < 0.0:
            cash = 0.0
        elif cash < 0.0:
            raise AssertionError("cash accounting allowed leveraged entry")
        trade = {
            **asdict(candidate),
            "settlement_payout": candidate.payout,
            "edge": candidate.edge,
            "sizing": sizing,
            "full_kelly_fraction": kelly,
            "requested_contracts": requested,
            "contracts": contracts,
            "execution_price": candidate.execution_price,
            "fee": fee,
            "cost": cost,
            "cash_before_entry": cash_before,
            "cash_after_entry": cash,
            "realized_equity_before_entry": realized_equity,
            "settled_pnl": None,
            "cash_after_settlement": None,
            "realized_equity_after_settlement": None,
        }
        trades.append(trade)
        open_positions.append({
            "ticker": candidate.ticker,
            "settlement_at": _aware_utc(candidate.settlement_at),
            "contracts": contracts,
            "outcome": candidate.outcome,
            "settlement_payout": candidate.payout,
            "cost": cost,
            "trade_index": len(trades) - 1,
        })
    settle_through(None)

    peak = float(starting_cash)
    maximum_drawdown = 0.0
    for _, equity in equity_curve:
        peak = max(peak, equity)
        maximum_drawdown = max(maximum_drawdown, peak - equity)
    total_cost = sum(float(item["cost"]) for item in trades)
    net = cash - starting_cash
    return {
        "starting_cash": starting_cash,
        "ending_cash": cash,
        "net_pnl": net,
        "wallet_return": net / starting_cash,
        "trade_count": len(trades),
        "contracts": sum(int(item["contracts"]) for item in trades),
        "wins": sum(bool(item["outcome"]) for item in trades),
        "losses": sum(not bool(item["outcome"]) for item in trades),
        "capital_deployed": total_cost,
        "roi_on_deployed": net / total_cost if total_cost else None,
        "fees": sum(float(item["fee"]) for item in trades),
        "maximum_drawdown_dollars": maximum_drawdown,
        "maximum_drawdown_fraction_of_peak": maximum_drawdown / peak if peak else None,
        "cash_limited_signals": skipped_cash,
        "capacity_warning": (
            "historical candles have no displayed depth; sizes above one contract "
            "are mathematical counterfactuals"
        ),
        "kelly_warning": (
            "full_kelly is a conservative isolated-signal calculation using the "
            "one-contract rounded fee; it is not joint portfolio Kelly and does "
            "not model cross-market dependence"
        ),
        "trades": trades,
    }


__all__ = [
    "DECISION_HOURS_UTC",
    "ReplayCandidate",
    "candidates_from_snapshots",
    "conservative_order_fee",
    "fixed_decision_time",
    "full_kelly_fraction",
    "replay_wallet",
    "select_candidates",
    "select_fixed_complete_event_curves",
    "select_fixed_snapshots",
    "select_one_per_ticker",
]
