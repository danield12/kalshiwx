"""Reusable signals and portfolio selectors for Kalshi edge experiments."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import date
import math
import random
import statistics
from typing import Iterable

import numpy as np

from .experiment_strategy import Candidate, WEATHER_CLUSTERS
from .profitability import order_fee


@dataclass(frozen=True, slots=True)
class EdgeOpportunity:
    period: str
    date: str
    site: str
    kind: str
    ticker: str
    side: str
    outcome: bool
    ask: float
    model_probabilities: dict[str, float]
    market_probability: float
    model_mean_f: float
    baseline_f: float
    sigma_f: float
    snapshot_ts: int
    quote_source: str
    quote_age_seconds: int
    bid_ask_spread: float | None
    open_interest: float | None
    recent_candle_volume: float | None
    recent_trade_count: int | None
    recent_trade_contracts: float | None
    last_trade_age_seconds: int | None
    strike_type: str
    floor_strike: float | None
    cap_strike: float | None
    fee_series_ticker: str
    fee_type: str
    fee_multiplier: float
    fee_schedule_source: str
    fee_mode: str
    fixed_fee_per_contract: float
    fee_rate: float
    nonlinear_probability: float | None = None

    @property
    def event_key(self) -> tuple[str, str, str]:
        return self.site, self.kind, self.date

    @property
    def model_values(self) -> tuple[float, ...]:
        return tuple(float(value) for value in self.model_probabilities.values())

    @property
    def consensus_mean(self) -> float:
        return statistics.fmean(self.model_values)

    @property
    def consensus_std(self) -> float:
        return statistics.pstdev(self.model_values) if len(self.model_values) > 1 else 0.0


@dataclass(frozen=True, slots=True)
class ScoredOpportunity:
    opportunity: EdgeOpportunity
    signal: str
    metric: str
    probability: float
    score: float
    net_edge: float
    execution_price: float
    fee: float
    slippage: float

    @property
    def event_key(self) -> tuple[str, str, str]:
        return self.opportunity.event_key


def signal_probability(
    opportunity: EdgeOpportunity,
    signal: str,
    *,
    confidence_z: float = 1.0,
) -> float:
    values = opportunity.model_values
    if signal in opportunity.model_probabilities:
        result = opportunity.model_probabilities[signal]
    elif signal == "consensus_mean":
        result = statistics.fmean(values)
    elif signal == "consensus_median":
        result = statistics.median(values)
    elif signal == "consensus_min":
        result = min(values)
    elif signal == "confidence_lower":
        result = statistics.fmean(values) - confidence_z * opportunity.consensus_std
    elif signal == "nonlinear_market":
        if opportunity.nonlinear_probability is None:
            raise ValueError("nonlinear probability is unavailable")
        result = opportunity.nonlinear_probability
    else:
        raise ValueError(f"unknown signal: {signal}")
    return min(1.0, max(0.0, float(result)))


def stable_config_seed(base_seed: int, identifier: str, offset: int = 0) -> int:
    """Derive a reproducible seed that is independent of configuration ordering."""

    if len(identifier) < 8:
        raise ValueError("configuration identifier must contain at least eight hex digits")
    return (int(base_seed) + int(identifier[:8], 16) + int(offset)) % (2**32 - 1)


def liquidity_penalty(opportunity: EdgeOpportunity) -> float:
    """Conservative score penalty; actual P&L still uses explicit slippage."""

    spread = float(opportunity.bid_ask_spread or 1.0)
    recent = float(opportunity.recent_trade_contracts or 0.0)
    stale = max(0.0, opportunity.quote_age_seconds / 3600.0)
    return min(
        0.15,
        0.25 * max(0.0, spread - 0.05)
        + 0.01 / math.sqrt(1.0 + recent)
        + 0.005 * stale,
    )


def score_opportunity(
    opportunity: EdgeOpportunity,
    *,
    signal: str,
    metric: str,
    slippage: float,
    confidence_z: float = 1.0,
) -> ScoredOpportunity | None:
    if slippage < 0:
        raise ValueError("slippage cannot be negative")
    probability = signal_probability(
        opportunity,
        signal,
        confidence_z=confidence_z,
    )
    execution_price = opportunity.ask + slippage
    if execution_price > 1.0:
        return None
    fee = order_fee(
        execution_price,
        1,
        opportunity.fee_mode,
        fixed_per_contract=opportunity.fixed_fee_per_contract,
        rate=opportunity.fee_rate,
    )
    cost = execution_price + fee
    edge = probability - cost
    if metric == "net_edge":
        score = edge
    elif metric == "return_on_capital":
        score = edge / max(0.01, cost)
    elif metric == "standardized_edge":
        score = edge / max(0.03, opportunity.consensus_std)
    elif metric == "curve_residual":
        score = probability - opportunity.market_probability
    elif metric == "liquidity_adjusted":
        score = edge - liquidity_penalty(opportunity)
    else:
        raise ValueError(f"unknown edge metric: {metric}")
    return ScoredOpportunity(
        opportunity=opportunity,
        signal=signal,
        metric=metric,
        probability=probability,
        score=score,
        net_edge=edge,
        execution_price=execution_price,
        fee=fee,
        slippage=slippage,
    )


def regime_allowed(item: ScoredOpportunity, regime: str) -> bool:
    opportunity = item.opportunity
    if regime == "all":
        return True
    if regime in {"high", "low"}:
        return opportunity.kind == regime
    if regime == "tail":
        return opportunity.market_probability <= 0.20
    if regime == "central":
        return opportunity.market_probability >= 0.20
    if regime == "low_disagreement":
        return opportunity.consensus_std <= 0.05
    if regime == "high_disagreement":
        return opportunity.consensus_std >= 0.08
    if regime == "liquid":
        return (
            opportunity.bid_ask_spread is not None
            and opportunity.bid_ask_spread <= 0.10
            and opportunity.recent_trade_contracts is not None
            and opportunity.recent_trade_contracts >= 1.0
        )
    raise ValueError(f"unknown regime: {regime}")


def select_scored(
    values: Iterable[ScoredOpportunity],
    *,
    selector: str,
    threshold: float,
    regime: str = "all",
    top_k: int = 1,
    minimum_net_edge: float | None = None,
) -> list[ScoredOpportunity]:
    """Select at most one side/contract per event before portfolio ranking."""

    if top_k < 1:
        raise ValueError("top_k must be positive")
    filtered = [
        item for item in values
        if item.score >= threshold
        and (minimum_net_edge is None or item.net_edge >= minimum_net_edge)
        and regime_allowed(item, regime)
    ]
    best_event: dict[tuple[str, str, str], ScoredOpportunity] = {}
    for item in filtered:
        existing = best_event.get(item.event_key)
        if existing is None or (item.score, item.net_edge) > (existing.score, existing.net_edge):
            best_event[item.event_key] = item
    events = sorted(
        best_event.values(),
        key=lambda item: (
            item.opportunity.date,
            -item.score,
            item.opportunity.site,
            item.opportunity.kind,
        ),
    )
    if selector == "best_event":
        return events

    selected = []
    counts = defaultdict(int)
    clusters = set()
    for item in events:
        day = item.opportunity.date
        if selector == "top_global_day":
            if counts[day] >= top_k:
                continue
        elif selector == "top_cluster_day":
            cluster = WEATHER_CLUSTERS.get(item.opportunity.site, item.opportunity.site)
            key = day, cluster
            if key in clusters or counts[day] >= top_k:
                continue
            clusters.add(key)
        else:
            raise ValueError(f"unknown selector: {selector}")
        selected.append(item)
        counts[day] += 1
    return sorted(
        selected,
        key=lambda item: (
            item.opportunity.date,
            item.opportunity.site,
            item.opportunity.kind,
        ),
    )


def to_candidate(item: ScoredOpportunity) -> Candidate:
    value = item.opportunity
    return Candidate(
        period=value.period,
        date=value.date,
        site=value.site,
        kind=value.kind,
        ticker=value.ticker,
        side=value.side,
        probability=item.probability,
        price=value.ask,
        outcome=value.outcome,
        model_mean_f=value.model_mean_f,
        baseline_f=value.baseline_f,
        sigma_f=value.sigma_f,
        snapshot_ts=value.snapshot_ts,
        quote_source=value.quote_source,
        quote_age_seconds=value.quote_age_seconds,
        bid_ask_spread=value.bid_ask_spread,
        open_interest=value.open_interest,
        recent_candle_volume=value.recent_candle_volume,
        recent_trade_count=value.recent_trade_count,
        recent_trade_contracts=value.recent_trade_contracts,
        last_trade_age_seconds=value.last_trade_age_seconds,
        fee_series_ticker=value.fee_series_ticker,
        fee_type=value.fee_type,
        fee_multiplier=value.fee_multiplier,
        fee_schedule_source=value.fee_schedule_source,
        fee_mode=value.fee_mode,
        fixed_fee_per_contract=value.fixed_fee_per_contract,
        fee_rate=value.fee_rate,
        slippage_per_contract=item.slippage,
    )


def _logit(value: float) -> float:
    value = min(1.0 - 1e-6, max(1e-6, float(value)))
    return math.log(value / (1.0 - value))


def nonlinear_features(opportunity: EdgeOpportunity) -> list[float]:
    day = date.fromisoformat(opportunity.date).timetuple().tm_yday
    angle = 2.0 * math.pi * day / 365.25
    values = opportunity.model_values
    mean = statistics.fmean(values)
    return [
        _logit(mean),
        _logit(opportunity.market_probability),
        _logit(mean) - _logit(opportunity.market_probability),
        opportunity.consensus_std,
        float(opportunity.bid_ask_spread or 1.0),
        opportunity.ask,
        opportunity.sigma_f,
        opportunity.model_mean_f - opportunity.baseline_f,
        math.sin(angle),
        math.cos(angle),
        float(opportunity.kind == "low"),
        float(opportunity.side == "no"),
        float(opportunity.strike_type == "less"),
        float(opportunity.strike_type == "between"),
        float(opportunity.strike_type == "greater"),
        math.log1p(float(opportunity.recent_trade_contracts or 0.0)),
        *[float(opportunity.site == site) for site in WEATHER_CLUSTERS],
    ]


class NonlinearMarketCorrector:
    """Nonlinear point-in-time market-error model trained on an earlier year."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)

    def fit(self, opportunities: Iterable[EdgeOpportunity]) -> "NonlinearMarketCorrector":
        from xgboost import XGBClassifier

        yes = [value for value in opportunities if value.side == "yes"]
        if len(yes) < 100 or len({value.outcome for value in yes}) < 2:
            raise ValueError("nonlinear correction needs at least 100 YES rows and both outcomes")
        self.model = XGBClassifier(
            objective="binary:logistic",
            n_estimators=300,
            max_depth=3,
            learning_rate=0.035,
            min_child_weight=8,
            subsample=0.80,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            reg_alpha=0.25,
            eval_metric="logloss",
            random_state=self.seed,
            n_jobs=4,
        )
        self.model.fit(
            np.asarray([nonlinear_features(value) for value in yes], dtype=np.float32),
            np.asarray([int(value.outcome) for value in yes], dtype=np.int8),
        )
        self.training_rows = len(yes)
        return self

    def predict(self, opportunities: Iterable[EdgeOpportunity]) -> list[EdgeOpportunity]:
        values = list(opportunities)
        yes = [value for value in values if value.side == "yes"]
        raw = self.model.predict_proba(
            np.asarray([nonlinear_features(value) for value in yes], dtype=np.float32),
        )[:, 1]
        by_event = defaultdict(dict)
        for value, probability in zip(yes, raw, strict=True):
            by_event[value.event_key][value.ticker] = float(probability)
        normalized = {}
        for event, probabilities in by_event.items():
            total = sum(max(1e-8, value) for value in probabilities.values())
            normalized[event] = {
                ticker: max(1e-8, probability) / total
                for ticker, probability in probabilities.items()
            }
        output = []
        for value in values:
            probability = normalized[value.event_key][value.ticker]
            if value.side == "no":
                probability = 1.0 - probability
            output.append(replace(value, nonlinear_probability=probability))
        return output


def scan_complete_set_arbitrage(
    opportunities: Iterable[EdgeOpportunity],
    *,
    slippage: float = 0.01,
) -> list[dict]:
    """Find one-contract guaranteed-payout baskets at displayed asks."""

    by_event = defaultdict(list)
    for value in opportunities:
        by_event[value.event_key].append(value)
    rows = []
    for event, values in sorted(by_event.items()):
        yes = [value for value in values if value.side == "yes"]
        for basket_type, basket in (
            ("all_yes_buckets", yes),
            *(
                (
                    "yes_no_complement",
                    [
                        value,
                        next(
                            other for other in values
                            if other.ticker == value.ticker and other.side == "no"
                        ),
                    ],
                )
                for value in yes
            ),
        ):
            cost = fees = 0.0
            valid = bool(basket)
            for value in basket:
                execution = value.ask + slippage
                if execution > 1.0:
                    valid = False
                    break
                fee = order_fee(
                    execution,
                    1,
                    value.fee_mode,
                    fixed_per_contract=value.fixed_fee_per_contract,
                    rate=value.fee_rate,
                )
                cost += execution + fee
                fees += fee
            if valid and cost < 1.0:
                rows.append({
                    "period": yes[0].period if yes else "",
                    "date": event[2],
                    "site": event[0],
                    "kind": event[1],
                    "basket_type": basket_type,
                    "legs": len(basket),
                    "tickers": "|".join(f"{value.ticker}:{value.side}" for value in basket),
                    "all_in_cost": cost,
                    "fees": fees,
                    "guaranteed_payout": 1.0,
                    "guaranteed_profit": 1.0 - cost,
                })
    return rows


def paired_daily_difference(
    first: Iterable[dict],
    second: Iterable[dict],
    *,
    samples: int = 2000,
    seed: int = 42,
) -> dict:
    """Bootstrap paired daily P&L(first minus second) across the union of dates."""

    by_first = defaultdict(float)
    by_second = defaultdict(float)
    for row in first:
        by_first[str(row["date"])] += float(row["pnl"])
    for row in second:
        by_second[str(row["date"])] += float(row["pnl"])
    dates = sorted(set(by_first) | set(by_second))
    differences = [by_first[value] - by_second[value] for value in dates]
    if not differences:
        return {"days": 0, "total_difference": 0.0, "mean_daily_difference": None, "ci": None}
    rng = random.Random(seed)
    boot = sorted(
        statistics.fmean(differences[rng.randrange(len(differences))] for _ in differences)
        for _ in range(samples)
    )
    return {
        "days": len(dates),
        "total_difference": sum(differences),
        "mean_daily_difference": statistics.fmean(differences),
        "mean_daily_difference_95pct_bootstrap_ci": [
            boot[int(0.025 * (samples - 1))],
            boot[int(0.975 * (samples - 1))],
        ],
    }


__all__ = [
    "EdgeOpportunity",
    "NonlinearMarketCorrector",
    "ScoredOpportunity",
    "liquidity_penalty",
    "paired_daily_difference",
    "regime_allowed",
    "scan_complete_set_arbitrage",
    "score_opportunity",
    "select_scored",
    "signal_probability",
    "stable_config_seed",
    "to_candidate",
]
