"""Trade selection, sizing, and portfolio evaluation for experiment matrices."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
import statistics
from typing import Iterable

from .profitability import (
    bootstrap_mean_ci,
    max_drawdown,
    max_drawdown_fraction,
    order_fee,
    trade_economics,
)


WEATHER_CLUSTERS = {
    "atlanta": "southeast",
    "austin": "texas",
    "boston": "northeast",
    "chicago": "great_lakes",
    "dallas": "texas",
    "dc": "mid_atlantic",
    "denver": "mountain",
    "houston": "texas_gulf",
    "las-vegas": "southwest",
    "los-angeles": "california",
    "miami": "florida",
    "minneapolis": "upper_midwest",
    "new-orleans": "gulf",
    "new-york": "northeast",
    "oklahoma-city": "southern_plains",
    "philadelphia": "mid_atlantic",
    "phoenix": "southwest",
    "san-antonio": "texas",
    "san-francisco": "california",
    "seattle": "pacific_northwest",
}


@dataclass(frozen=True)
class Candidate:
    period: str
    date: str
    site: str
    kind: str
    ticker: str
    side: str
    probability: float
    price: float
    outcome: bool
    model_mean_f: float
    baseline_f: float
    sigma_f: float
    snapshot_ts: int
    quote_source: str = "quote-cache"
    quote_age_seconds: int | None = None
    bid_ask_spread: float | None = None
    open_interest: float | None = None
    recent_candle_volume: float | None = None
    recent_trade_count: int | None = None
    recent_trade_contracts: float | None = None
    last_trade_age_seconds: int | None = None
    fee_series_ticker: str | None = None
    fee_type: str | None = None
    fee_multiplier: float | None = None
    fee_schedule_source: str | None = None
    fee_mode: str = "kalshi-taker"
    fixed_fee_per_contract: float = 0.0
    fee_rate: float | None = None
    slippage_per_contract: float = 0.0

    @property
    def edge(self) -> float:
        execution_price = self.price + self.slippage_per_contract
        if execution_price > 1.0:
            return -math.inf
        fee = order_fee(
            execution_price,
            1,
            self.fee_mode,
            fixed_per_contract=self.fixed_fee_per_contract,
            rate=self.fee_rate,
        )
        return self.probability - execution_price - fee

    @property
    def disagreement_f(self) -> float:
        return self.model_mean_f - self.baseline_f


def regime_allowed(candidate: Candidate, regime: str) -> bool:
    if regime == "all":
        return True
    if regime == "high_disagreement":
        return abs(candidate.disagreement_f) >= 3.0
    if regime == "low_uncertainty":
        return candidate.sigma_f <= 2.5
    if regime == "tail_contract":
        return candidate.price <= 0.25
    if regime == "central_contract":
        return 0.25 < candidate.price < 0.75
    raise ValueError(f"unknown regime: {regime}")


def select_candidates(
    candidates: Iterable[Candidate],
    *,
    threshold: float,
    selector: str,
    regime: str = "all",
    max_trades_per_day: int | None = None,
    max_trades_per_site_day: int | None = None,
    max_trades_per_cluster_day: int | None = None,
) -> list[Candidate]:
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    values = [
        candidate for candidate in candidates
        if candidate.edge >= threshold and regime_allowed(candidate, regime)
    ]
    if selector == "every":
        selected = values
    else:
        key_functions = {
            "best_event": lambda item: (item.site, item.kind, item.date),
            "best_site_day": lambda item: (item.site, item.date),
            "best_global_day": lambda item: (item.date,),
        }
        if selector not in key_functions:
            raise ValueError(f"unknown selector: {selector}")
        best = {}
        for candidate in values:
            key = key_functions[selector](candidate)
            if key not in best or candidate.edge > best[key].edge:
                best[key] = candidate
        selected = list(best.values())
    selected.sort(key=lambda item: (item.date, -item.edge, item.site, item.kind, item.ticker, item.side))

    if (
        max_trades_per_day is None
        and max_trades_per_site_day is None
        and max_trades_per_cluster_day is None
    ):
        return selected
    day_counts = defaultdict(int)
    site_counts = defaultdict(int)
    cluster_counts = defaultdict(int)
    constrained = []
    for candidate in sorted(selected, key=lambda item: (item.date, -item.edge)):
        site_key = (candidate.date, candidate.site)
        cluster_key = (
            candidate.date,
            WEATHER_CLUSTERS.get(candidate.site, candidate.site),
        )
        if max_trades_per_day is not None and day_counts[candidate.date] >= max_trades_per_day:
            continue
        if (
            max_trades_per_site_day is not None
            and site_counts[site_key] >= max_trades_per_site_day
        ):
            continue
        if (
            max_trades_per_cluster_day is not None
            and cluster_counts[cluster_key] >= max_trades_per_cluster_day
        ):
            continue
        constrained.append(candidate)
        day_counts[candidate.date] += 1
        site_counts[site_key] += 1
        cluster_counts[cluster_key] += 1
    return sorted(constrained, key=lambda item: (item.date, item.site, item.kind, item.ticker))


def contract_count(
    candidate: Candidate,
    *,
    method: str,
    bankroll: float,
    fixed_risk_dollars: float,
    kelly_fraction: float,
    max_contracts: int,
    max_bankroll_fraction: float,
) -> int:
    if not math.isfinite(bankroll) or bankroll < 0:
        raise ValueError("bankroll must be finite and non-negative")
    if max_contracts < 0:
        raise ValueError("maximum contracts must be non-negative")
    if fixed_risk_dollars < 0:
        raise ValueError("fixed risk must be non-negative")
    if not 0.0 <= kelly_fraction <= 1.0:
        raise ValueError("kelly fraction must be in [0, 1]")
    if not 0.0 <= max_bankroll_fraction <= 1.0:
        raise ValueError("maximum bankroll fraction must be in [0, 1]")
    if not 0.0 <= candidate.probability <= 1.0:
        raise ValueError("candidate probability must be in [0, 1]")
    if bankroll == 0 or max_contracts == 0:
        return 0
    execution_price = candidate.price + candidate.slippage_per_contract
    unit_cost = max(
        execution_price + order_fee(
            execution_price,
            1,
            candidate.fee_mode,
            fixed_per_contract=candidate.fixed_fee_per_contract,
            rate=candidate.fee_rate,
        ),
        0.01,
    )
    if method == "one_contract":
        return int(unit_cost <= bankroll)
    if method == "fixed_risk":
        allocation = min(
            fixed_risk_dollars,
            bankroll * max_bankroll_fraction,
            bankroll,
        )
        return min(max_contracts, math.floor((allocation + 1e-12) / unit_cost))
    if method == "fractional_kelly":
        # For a binary contract with all-in loss ``c`` and net win ``1-c``,
        # full Kelly allocates (p-c)/(1-c) of bankroll.  Fees and slippage
        # therefore belong in c; using the quote alone overstates sizing.
        if unit_cost >= 1.0:
            return 0
        full_kelly = max(
            0.0,
            (candidate.probability - unit_cost) / (1.0 - unit_cost),
        )
        allocation = min(
            bankroll * full_kelly * kelly_fraction,
            bankroll * max_bankroll_fraction,
            bankroll,
        )
        return min(max_contracts, math.floor((allocation + 1e-12) / unit_cost))
    raise ValueError(f"unknown sizing method: {method}")


def _fit_contracts_to_capital(
    candidate: Candidate,
    contracts: int,
    available_capital: float,
) -> tuple[int, dict[str, float] | None]:
    """Reduce an order until its exact modeled cash requirement fits."""

    if contracts <= 0 or available_capital <= 0:
        return 0, None

    def economics(count: int) -> dict[str, float]:
        return trade_economics(
            price=candidate.price,
            won=candidate.outcome,
            contracts=count,
            fee_mode=candidate.fee_mode,
            fixed_fee_per_contract=candidate.fixed_fee_per_contract,
            fee_rate=candidate.fee_rate,
            slippage_per_contract=candidate.slippage_per_contract,
        )

    low, high = 0, contracts
    fitted = None
    while low < high:
        middle = (low + high + 1) // 2
        value = economics(middle)
        if value["capital_deployed_dollars"] <= available_capital + 1e-12:
            low = middle
            fitted = value
        else:
            high = middle - 1
    if low == 0:
        return 0, None
    if fitted is None or low != contracts:
        fitted = economics(low)
    return low, fitted


def settle_candidates(
    candidates: Iterable[Candidate],
    *,
    sizing: str = "one_contract",
    bankroll: float = 1000.0,
    fixed_risk_dollars: float = 5.0,
    kelly_fraction: float = 0.10,
    max_contracts: int = 10,
    max_bankroll_fraction: float = 0.005,
    max_daily_capital: float | None = None,
) -> list[dict]:
    """Settle candidates chronologically with a non-levered dynamic bankroll.

    Profit from a target date becomes available only after all candidates for
    that date settle.  Same-day orders share the day's opening bankroll, so a
    backtest cannot reinvest an outcome it did not know when the order was
    placed or deploy more cash than it possessed.
    """

    if not math.isfinite(bankroll) or bankroll < 0:
        raise ValueError("bankroll must be finite and non-negative")
    if max_daily_capital is not None and (
        not math.isfinite(max_daily_capital) or max_daily_capital < 0
    ):
        raise ValueError("maximum daily capital must be finite and non-negative")

    ordered = sorted(
        enumerate(candidates),
        key=lambda item: (
            item[1].date,
            item[1].snapshot_ts,
            item[1].site,
            item[1].kind,
            item[1].ticker,
            item[1].side,
            item[0],
        ),
    )
    daily_capital = defaultdict(float)
    trades: list[dict] = []
    current_bankroll = float(bankroll)
    active_date: str | None = None
    pending_pnl = 0.0
    active_trade_indexes: list[int] = []

    def finalize_day() -> None:
        nonlocal current_bankroll, pending_pnl, active_trade_indexes
        if active_date is None:
            return
        current_bankroll = max(0.0, current_bankroll + pending_pnl)
        for index in active_trade_indexes:
            trades[index]["bankroll_after"] = current_bankroll
        pending_pnl = 0.0
        active_trade_indexes = []

    for _, candidate in ordered:
        if candidate.date != active_date:
            finalize_day()
            active_date = candidate.date

        contracts = contract_count(
            candidate,
            method=sizing,
            bankroll=current_bankroll,
            fixed_risk_dollars=fixed_risk_dollars,
            kelly_fraction=kelly_fraction,
            max_contracts=max_contracts,
            max_bankroll_fraction=max_bankroll_fraction,
        )
        capital_ceiling = current_bankroll
        if max_daily_capital is not None:
            capital_ceiling = min(capital_ceiling, max_daily_capital)
        available_capital = max(
            0.0,
            capital_ceiling - daily_capital[candidate.date],
        )
        contracts, economics = _fit_contracts_to_capital(
            candidate,
            contracts,
            available_capital,
        )
        if contracts == 0 or economics is None:
            continue
        daily_capital[candidate.date] += economics["capital_deployed_dollars"]
        pending_pnl += economics["net_pnl_dollars"]
        trades.append({
            **asdict(candidate),
            "edge": candidate.edge,
            "contracts": contracts,
            "execution_price": economics["execution_price"],
            "fee": economics["fee_dollars"],
            "slippage_cost": economics["slippage_dollars"],
            "capital_deployed": economics["capital_deployed_dollars"],
            "gross_pnl": economics["gross_pnl_dollars"],
            "execution_gross_pnl": economics["execution_gross_pnl_dollars"],
            "pnl": economics["net_pnl_dollars"],
            "bankroll_before": current_bankroll,
            "bankroll_after": None,
        })
        active_trade_indexes.append(len(trades) - 1)
    finalize_day()
    return trades


def summarize_trades(
    trades: Iterable[dict],
    *,
    bootstrap_samples: int = 2000,
    seed: int = 42,
) -> dict:
    values = tuple(trades)
    pnl = [float(item["pnl"]) for item in values]
    daily = defaultdict(float)
    for item in values:
        daily[str(item["date"])] += float(item["pnl"])
    daily_pnl = list(daily.values())
    gains = sum(value for value in pnl if value > 0)
    losses = -sum(value for value in pnl if value < 0)
    capital = sum(float(item["capital_deployed"]) for item in values)
    net = sum(pnl)
    starting_bankroll = (
        float(values[0]["bankroll_before"])
        if values and values[0].get("bankroll_before") is not None
        else None
    )
    ending_bankroll = (
        float(values[-1]["bankroll_after"])
        if values and values[-1].get("bankroll_after") is not None
        else None
    )
    return {
        "trades": len(values),
        "trade_days": len(daily),
        "contracts": sum(int(item["contracts"]) for item in values),
        "wins": sum(bool(item["outcome"]) for item in values),
        "win_rate": sum(bool(item["outcome"]) for item in values) / len(values) if values else None,
        "gross_pnl_dollars": sum(float(item["gross_pnl"]) for item in values),
        "fees_dollars": sum(float(item["fee"]) for item in values),
        "slippage_dollars": sum(float(item["slippage_cost"]) for item in values),
        "capital_deployed_dollars": capital,
        "net_pnl_dollars": net,
        "roi_on_deployed_capital": net / capital if capital else None,
        "mean_trade_pnl_dollars": statistics.fmean(pnl) if pnl else None,
        "mean_daily_pnl_dollars": statistics.fmean(daily_pnl) if daily_pnl else None,
        "mean_daily_pnl_95pct_bootstrap_ci": bootstrap_mean_ci(
            daily_pnl,
            samples=bootstrap_samples,
            seed=seed,
        ),
        "profit_factor": gains / losses if losses else None,
        "max_drawdown_dollars": max_drawdown(values),
        "max_drawdown_fraction": (
            max_drawdown_fraction(values, starting_equity=starting_bankroll)
            if starting_bankroll is not None
            else None
        ),
        "starting_bankroll_dollars": starting_bankroll,
        "ending_bankroll_dollars": ending_bankroll,
        "return_on_starting_bankroll": (
            net / starting_bankroll if starting_bankroll else None
        ),
    }


def tune_threshold(
    candidates: Iterable[Candidate],
    *,
    thresholds: Iterable[float],
    selector: str,
    regime: str,
    min_trades: int,
    sizing: str = "one_contract",
    objective: str = "net_pnl",
    seed: int = 42,
    **settlement_options,
) -> tuple[float, list[dict]]:
    values = tuple(candidates)
    results = []
    max_trades_per_day = settlement_options.get("max_trades_per_day")
    max_trades_per_site_day = settlement_options.get("max_trades_per_site_day")
    max_trades_per_cluster_day = settlement_options.get("max_trades_per_cluster_day")
    settle_options = {
        key: value for key, value in settlement_options.items()
        if key not in {
            "max_trades_per_day",
            "max_trades_per_site_day",
            "max_trades_per_cluster_day",
        }
    }
    for threshold in thresholds:
        selected = select_candidates(
            values,
            threshold=float(threshold),
            selector=selector,
            regime=regime,
            max_trades_per_day=max_trades_per_day,
            max_trades_per_site_day=max_trades_per_site_day,
            max_trades_per_cluster_day=max_trades_per_cluster_day,
        )
        trades = settle_candidates(selected, sizing=sizing, **settle_options)
        summary = summarize_trades(
            trades,
            bootstrap_samples=500 if objective == "lower_confidence" else 1,
            seed=seed,
        )
        if len(trades) < min_trades:
            score = -math.inf
        elif objective == "net_pnl":
            score = summary["net_pnl_dollars"]
        elif objective == "mean_daily_pnl":
            score = summary["mean_daily_pnl_dollars"]
        elif objective == "lower_confidence":
            interval = summary["mean_daily_pnl_95pct_bootstrap_ci"]
            score = interval[0] if interval else -math.inf
        else:
            raise ValueError(f"unknown threshold objective: {objective}")
        results.append({
            "threshold": float(threshold),
            "score": score,
            "summary": summary,
        })
    eligible = [item for item in results if math.isfinite(item["score"])]
    if not eligible:
        raise ValueError("no threshold meets the minimum trade count")
    winner = max(eligible, key=lambda item: (item["score"], item["threshold"]))
    return winner["threshold"], results
