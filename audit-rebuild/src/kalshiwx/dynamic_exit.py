"""Leakage-safe replay helpers for selling weather positions before settlement."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
import math
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

from .asos_backfill import settlement_station_id
from .locations import LOCATIONS
from .profitability import bootstrap_mean_ci, max_drawdown, order_fee


@dataclass(frozen=True, slots=True)
class ExitPolicy:
    stop_loss: float | None = None
    take_profit: float | None = None
    trailing_stop: float | None = None
    weather_probability_drop: float | None = None
    minimum_hold_minutes: int = 60

    def __post_init__(self) -> None:
        thresholds = (
            self.stop_loss,
            self.take_profit,
            self.trailing_stop,
            self.weather_probability_drop,
        )
        if any(value is not None and value <= 0 for value in thresholds):
            raise ValueError("exit thresholds must be positive")
        if self.minimum_hold_minutes < 0:
            raise ValueError("minimum hold time cannot be negative")

    @property
    def is_hold(self) -> bool:
        return all(
            value is None
            for value in (
                self.stop_loss,
                self.take_profit,
                self.trailing_stop,
                self.weather_probability_drop,
            )
        )

    @property
    def name(self) -> str:
        if self.is_hold:
            return "hold_to_settlement"
        parts = [f"min{self.minimum_hold_minutes}m"]
        for label, value in (
            ("stop", self.stop_loss),
            ("take", self.take_profit),
            ("trail", self.trailing_stop),
            ("weather", self.weather_probability_drop),
        ):
            if value is not None:
                parts.append(f"{label}{value:.2f}")
        return "_".join(parts)

    def to_dict(self) -> dict:
        return {"name": self.name, **asdict(self)}


def default_policy_grid() -> list[ExitPolicy]:
    """A bounded policy grid selected on validation, never on locked test."""

    policies = [ExitPolicy()]
    for hold in (30, 60, 120):
        policies.extend(
            ExitPolicy(stop_loss=stop, minimum_hold_minutes=hold)
            for stop in (0.05, 0.10, 0.15, 0.20)
        )
        policies.extend(
            ExitPolicy(trailing_stop=trail, minimum_hold_minutes=hold)
            for trail in (0.05, 0.10, 0.20)
        )
        policies.extend(
            ExitPolicy(weather_probability_drop=drop, minimum_hold_minutes=hold)
            for drop in (0.10, 0.20, 0.30)
        )
        policies.extend(
            ExitPolicy(
                stop_loss=stop,
                weather_probability_drop=drop,
                minimum_hold_minutes=hold,
            )
            for stop in (0.05, 0.10, 0.15, 0.20)
            for drop in (0.10, 0.20, 0.30)
        )
        policies.extend(
            ExitPolicy(
                stop_loss=stop,
                take_profit=take,
                minimum_hold_minutes=hold,
            )
            for stop in (0.05, 0.10, 0.15, 0.20)
            for take in (0.10, 0.20)
        )
    return policies


def executable_bid(candle: dict, side: str) -> float | None:
    """Return the displayed close bid for a held YES or NO position."""

    if side == "yes":
        value = candle.get("yes_bid_close")
    elif side == "no":
        ask = candle.get("yes_ask_close")
        value = None if ask is None else 1.0 - float(ask)
    else:
        raise ValueError(f"unknown side: {side}")
    if value is None:
        return None
    result = float(value)
    return result if 0.0 <= result <= 1.0 else None


def _normal_cdf(value: float, mean: float, sigma: float) -> float:
    return 0.5 * (1.0 + math.erf((value - mean) / (sigma * math.sqrt(2.0))))


def _interval_probability(
    lower: float,
    upper: float,
    mean: float,
    sigma: float,
) -> float:
    return max(0.0, _normal_cdf(upper, mean, sigma) - _normal_cdf(lower, mean, sigma))


def conditional_yes_probability(
    *,
    kind: str,
    mean_f: float,
    sigma_f: float,
    observed_extreme_f: float | None,
    strike_type: str,
    floor_strike: float | None,
    cap_strike: float | None,
) -> float | None:
    """Approximate the contract probability after a known daily extreme.

    High-temperature outcomes are conditioned on the final high being at least
    the observed maximum. Low-temperature outcomes are conditioned on the final
    low being at most the observed minimum. This is a transparent constraint
    update, not a replacement for a fully re-run weather model.
    """

    if sigma_f <= 0 or kind not in {"high", "low"}:
        return None
    lower = -math.inf
    upper = math.inf
    if strike_type == "greater" and floor_strike is not None:
        lower = float(floor_strike)
    elif strike_type == "less" and cap_strike is not None:
        upper = float(cap_strike)
    elif strike_type == "between" and floor_strike is not None and cap_strike is not None:
        lower, upper = float(floor_strike), float(cap_strike)
    else:
        return None

    cdf_lower = 0.0 if math.isinf(lower) else _normal_cdf(lower, mean_f, sigma_f)
    cdf_upper = 1.0 if math.isinf(upper) else _normal_cdf(upper, mean_f, sigma_f)
    if observed_extreme_f is None:
        return max(0.0, min(1.0, cdf_upper - cdf_lower))

    extreme = float(observed_extreme_f)
    if kind == "high":
        denominator = max(1e-12, 1.0 - _normal_cdf(extreme, mean_f, sigma_f))
        conditional_lower = max(lower, extreme)
        numerator = _interval_probability(
            conditional_lower,
            upper,
            mean_f,
            sigma_f,
        ) if conditional_lower < upper else 0.0
    else:
        denominator = max(1e-12, _normal_cdf(extreme, mean_f, sigma_f))
        conditional_upper = min(upper, extreme)
        numerator = _interval_probability(
            lower,
            conditional_upper,
            mean_f,
            sigma_f,
        ) if lower < conditional_upper else 0.0
    return max(0.0, min(1.0, numerator / denominator))


def _as_float(value) -> float | None:
    if value in {None, "", "M", "T"}:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def load_asos_observations(
    root: Path,
    *,
    site: str,
    target_date: str,
    start_ts: int,
    end_ts: int,
) -> list[tuple[int, float]]:
    """Load settlement-station temperatures spanning one replay interval."""

    import pyarrow.parquet as pq

    location = LOCATIONS[site]
    value = date.fromisoformat(target_date)
    station = settlement_station_id(location, value)
    first = datetime.fromtimestamp(start_ts, timezone.utc).date() - timedelta(days=1)
    last = datetime.fromtimestamp(end_ts, timezone.utc).date()
    paths = []
    current = first
    while current <= last:
        path = (
            Path(root)
            / f"{current:%Y/%m}"
            / f"{current:%Y%m%d}T0600Z-{current + timedelta(days=1):%Y%m%d}T0600Z.parquet"
        )
        if path.is_file():
            paths.append(path)
        current += timedelta(days=1)
    found = {}
    for path in paths:
        table = pq.read_table(path, columns=["station", "valid", "tmpf"])
        for row in table.to_pylist():
            if str(row.get("station", "")).upper() != station:
                continue
            temperature = _as_float(row.get("tmpf"))
            if temperature is None:
                continue
            valid = datetime.fromisoformat(str(row["valid"])).astimezone(timezone.utc)
            found[int(valid.timestamp())] = temperature
    return sorted(found.items())


def weather_states(
    observations: list[tuple[int, float]],
    timestamps: list[int],
    *,
    site: str,
    target_date: str,
    kind: str,
    latency_minutes: int = 10,
    trend_minutes: int = 60,
) -> dict[int, dict[str, float | int | None]]:
    """Build point-in-time ASOS features with an explicit availability delay."""

    if latency_minutes < 0 or trend_minutes < 1:
        raise ValueError("ASOS latency must be non-negative and trend window positive")
    location = LOCATIONS[site]
    local_start = datetime.combine(
        date.fromisoformat(target_date),
        time.min,
        ZoneInfo(location.timezone),
    ).astimezone(timezone.utc)
    local_end = local_start + timedelta(days=1)
    usable = [
        (timestamp, temperature)
        for timestamp, temperature in observations
        if int(local_start.timestamp()) <= timestamp < int(local_end.timestamp())
    ]
    result = {}
    known: deque[tuple[int, float]] = deque()
    index = 0
    extreme = None
    for timestamp in sorted(set(timestamps)):
        cutoff = timestamp - latency_minutes * 60
        while index < len(usable) and usable[index][0] <= cutoff:
            observed_ts, temperature = usable[index]
            known.append((observed_ts, temperature))
            extreme = (
                temperature
                if extreme is None
                else (max(extreme, temperature) if kind == "high" else min(extreme, temperature))
            )
            index += 1
        while len(known) > 1 and known[1][0] <= cutoff - trend_minutes * 60:
            known.popleft()
        latest = known[-1] if known else None
        trend = (
            latest[1] - known[0][1]
            if latest is not None and len(known) > 1
            else None
        )
        result[timestamp] = {
            "asos_valid_ts": latest[0] if latest else None,
            "latest_temp_f": latest[1] if latest else None,
            "observed_extreme_f": extreme,
            "temp_trend_f": trend,
            "asos_latency_minutes": latency_minutes,
        }
    return result


def simulate_exit(
    trade: dict,
    candles: list[dict],
    policy: ExitPolicy,
    *,
    weather_by_ts: dict[int, dict] | None = None,
    exit_slippage_per_contract: float = 0.01,
) -> dict:
    """Replay one owned position against subsequent executable candle bids."""

    if exit_slippage_per_contract < 0:
        raise ValueError("exit slippage cannot be negative")
    side = str(trade["side"]).lower()
    contracts = int(trade.get("contracts", 1))
    entry_ts = int(trade["snapshot_ts"])
    entry_price = float(trade.get("execution_price", trade["price"]))
    entry_fee = float(trade.get("fee", 0.0))
    entry_capital = float(
        trade.get("capital_deployed", contracts * entry_price + entry_fee),
    )
    hold_pnl = float(trade["pnl"])
    minimum_ts = entry_ts + policy.minimum_hold_minutes * 60
    fee_mode = str(trade.get("fee_mode", "kalshi-taker"))
    fixed_fee = float(trade.get("fixed_fee_per_contract", 0.0))
    fee_rate_value = trade.get("fee_rate")
    fee_rate = None if fee_rate_value in {None, ""} else float(fee_rate_value)
    peak_bid = None
    exit_details = None

    first_candle = candles[0] if candles else {}
    initial_weather = (weather_by_ts or {}).get(entry_ts, {})
    initial_proxy = conditional_yes_probability(
        kind=str(trade["kind"]),
        mean_f=float(trade["model_mean_f"]),
        sigma_f=float(trade["sigma_f"]),
        observed_extreme_f=initial_weather.get("observed_extreme_f"),
        strike_type=str(first_candle.get("strike_type", "")),
        floor_strike=_as_float(first_candle.get("floor_strike")),
        cap_strike=_as_float(first_candle.get("cap_strike")),
    )
    if initial_proxy is not None and side == "no":
        initial_proxy = 1.0 - initial_proxy

    for candle in sorted(candles, key=lambda row: int(row["end_period_ts"])):
        timestamp = int(candle["end_period_ts"])
        if timestamp <= entry_ts:
            continue
        bid = executable_bid(candle, side)
        if bid is None:
            continue
        peak_bid = bid if peak_bid is None else max(peak_bid, bid)
        if policy.is_hold or timestamp < minimum_ts:
            continue
        reason = None
        if policy.stop_loss is not None and entry_price - bid >= policy.stop_loss:
            reason = "stop_loss"
        weather = (weather_by_ts or {}).get(timestamp, {})
        current_proxy = conditional_yes_probability(
            kind=str(trade["kind"]),
            mean_f=float(trade["model_mean_f"]),
            sigma_f=float(trade["sigma_f"]),
            observed_extreme_f=weather.get("observed_extreme_f"),
            strike_type=str(candle.get("strike_type", "")),
            floor_strike=_as_float(candle.get("floor_strike")),
            cap_strike=_as_float(candle.get("cap_strike")),
        )
        if current_proxy is not None and side == "no":
            current_proxy = 1.0 - current_proxy
        if (
            reason is None
            and policy.weather_probability_drop is not None
            and initial_proxy is not None
            and current_proxy is not None
            and initial_proxy - current_proxy >= policy.weather_probability_drop
        ):
            reason = "weather_probability_drop"
        if (
            reason is None
            and policy.take_profit is not None
            and bid - entry_price >= policy.take_profit
        ):
            reason = "take_profit"
        if (
            reason is None
            and policy.trailing_stop is not None
            and peak_bid is not None
            and peak_bid - bid >= policy.trailing_stop
        ):
            reason = "trailing_stop"
        if reason is None:
            continue
        sale_price = max(0.0, bid - exit_slippage_per_contract)
        exit_fee = order_fee(
            sale_price,
            contracts,
            fee_mode,
            fixed_per_contract=fixed_fee,
            rate=fee_rate,
        )
        exit_details = {
            "exit_reason": reason,
            "exit_ts": timestamp,
            "exit_bid": bid,
            "exit_execution_price": sale_price,
            "exit_fee": exit_fee,
            "exit_pnl": contracts * sale_price - exit_fee - entry_capital,
            "weather_probability_at_entry": initial_proxy,
            "weather_probability_at_exit": current_proxy,
            **weather,
        }
        break

    pnl = hold_pnl if exit_details is None else float(exit_details["exit_pnl"])
    return {
        **trade,
        "exit_policy": policy.name,
        "exited_early": exit_details is not None,
        "exit_reason": None if exit_details is None else exit_details["exit_reason"],
        "exit_ts": None if exit_details is None else exit_details["exit_ts"],
        "exit_bid": None if exit_details is None else exit_details["exit_bid"],
        "exit_execution_price": (
            None if exit_details is None else exit_details["exit_execution_price"]
        ),
        "entry_fee": entry_fee,
        "exit_fee": 0.0 if exit_details is None else exit_details["exit_fee"],
        "total_fees": entry_fee + (
            0.0 if exit_details is None else float(exit_details["exit_fee"])
        ),
        "hold_pnl": hold_pnl,
        "dynamic_pnl": pnl,
        "pnl_improvement": pnl - hold_pnl,
        "capital_deployed": entry_capital,
        "weather_probability_at_entry": (
            initial_proxy if exit_details is None
            else exit_details["weather_probability_at_entry"]
        ),
        "weather_probability_at_exit": (
            None if exit_details is None else exit_details["weather_probability_at_exit"]
        ),
        "latest_temp_f_at_exit": (
            None if exit_details is None else exit_details.get("latest_temp_f")
        ),
        "observed_extreme_f_at_exit": (
            None if exit_details is None else exit_details.get("observed_extreme_f")
        ),
        "temp_trend_f_at_exit": (
            None if exit_details is None else exit_details.get("temp_trend_f")
        ),
    }


def summarize_exits(rows: list[dict], *, seed: int = 42) -> dict:
    daily = defaultdict(float)
    hold_daily = defaultdict(float)
    for row in rows:
        daily[str(row["date"])] += float(row["dynamic_pnl"])
        hold_daily[str(row["date"])] += float(row["hold_pnl"])
    daily_values = list(daily.values())
    net = sum(float(row["dynamic_pnl"]) for row in rows)
    hold_net = sum(float(row["hold_pnl"]) for row in rows)
    capital = sum(float(row["capital_deployed"]) for row in rows)
    drawdown_rows = [
        {"date": row["date"], "pnl": row["dynamic_pnl"]}
        for row in rows
    ]
    return {
        "trades": len(rows),
        "trade_days": len(daily),
        "early_exits": sum(bool(row["exited_early"]) for row in rows),
        "hold_to_settlement": sum(not bool(row["exited_early"]) for row in rows),
        "net_pnl_dollars": net,
        "hold_net_pnl_dollars": hold_net,
        "incremental_pnl_dollars": net - hold_net,
        "capital_deployed_dollars": capital,
        "roi_on_entry_capital": net / capital if capital else None,
        "entry_fees_dollars": sum(float(row["entry_fee"]) for row in rows),
        "exit_fees_dollars": sum(float(row["exit_fee"]) for row in rows),
        "total_fees_dollars": sum(float(row["total_fees"]) for row in rows),
        "mean_trade_pnl_dollars": statistics.fmean(
            float(row["dynamic_pnl"]) for row in rows
        ) if rows else None,
        "mean_daily_pnl_dollars": statistics.fmean(daily_values) if rows else None,
        "mean_daily_pnl_95pct_bootstrap_ci": bootstrap_mean_ci(
            daily_values,
            seed=seed,
        ),
        "max_drawdown_dollars": max_drawdown(drawdown_rows),
    }


__all__ = [
    "ExitPolicy",
    "conditional_yes_probability",
    "default_policy_grid",
    "executable_bid",
    "load_asos_observations",
    "simulate_exit",
    "summarize_exits",
    "weather_states",
]
