#!/usr/bin/env python3
"""Run chronological multi-model, ranking, regime, curve, and cost edge tests."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

from kalshiwx.edge_strategies import (
    EdgeOpportunity,
    NonlinearMarketCorrector,
    paired_daily_difference,
    scan_complete_set_arbitrage,
    score_opportunity,
    select_scored,
    stable_config_seed,
    to_candidate,
)
from kalshiwx.experiment_calibration import make_calibrator
from kalshiwx.experiment_strategy import settle_candidates, summarize_trades
from kalshiwx.kalshi_fee_schedule import load_fee_schedules, resolve_fee
from kalshiwx.locations import LOCATIONS
from kalshiwx.microstructure_profitability import (
    attach_execution_quotes,
    decision_timestamp,
    load_lane_index,
)
from kalshiwx.profitability import settled_yes

from run_experiment_matrix import (
    atomic_csv,
    atomic_json,
    build_events,
    load_predictions,
    quote_records,
)


DEFAULT_SOURCES = {
    "baseline": (Path("artifacts/walk-forward"), "xgboost_summary"),
    "absolute_snow": (
        Path("artifacts/walk-forward-absolute-hrrr-v2"),
        "xgboost_summary",
    ),
    "residual_snow": (
        Path("artifacts/walk-forward-residual-hrrr-v2"),
        "xgboost_summary",
    ),
    "pooled_weather": (Path("artifacts/pooled-weather"), "pooled_weather_xgboost"),
}


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    signal: str
    metric: str = "net_edge"
    selector: str = "best_event"
    threshold: float = 0.05
    regime: str = "all"
    top_k: int = 1
    minimum_net_edge: float | None = None
    confidence_z: float = 1.0

    @property
    def identifier(self) -> str:
        canonical = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quote-dir", type=Path, default=Path("data/kalshi/backtest"))
    parser.add_argument(
        "--microstructure-index-dir",
        type=Path,
        default=Path("data/kalshi/profitability-microstructure"),
    )
    parser.add_argument(
        "--fee-schedule",
        type=Path,
        default=Path("data/kalshi/backtest/fee-schedules.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/experiments/edge-strategies-v1"),
    )
    parser.add_argument("--max-quote-age-seconds", type=int, default=3600)
    parser.add_argument("--fee-mode", default="kalshi-taker")
    parser.add_argument("--fee-rate", type=float)
    parser.add_argument("--fixed-fee-dollars", type=float, default=0.0)
    parser.add_argument("--slippage-dollars", type=float, default=0.01)
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument("--exploratory-test-top", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def verify_years(rows, expected: set[int], label: str) -> None:
    years = {int(row.date[:4]) for row in rows}
    if years != expected:
        raise ValueError(f"{label} years {sorted(years)} != {sorted(expected)}")


def prepare_quotes(args) -> tuple[dict, dict]:
    schedules = load_fee_schedules(args.fee_schedule)
    output, coverage = {}, {}
    for site in LOCATIONS:
        for kind in ("high", "low"):
            path = args.quote_dir / f"{site}-{kind}.json"
            index = load_lane_index(args.microstructure_index_dir, site, kind)
            records, stats = attach_execution_quotes(
                quote_records(path),
                index,
                kind=kind,
                fallback="quote-cache",
            )
            for target_date, day_records in records.items():
                cutoff = decision_timestamp(target_date, kind)
                for record in day_records:
                    record["fee_schedule"] = resolve_fee(
                        market_ticker=str(record["market"]["ticker"]),
                        decision_ts=cutoff,
                        mode=args.fee_mode,
                        payload=schedules,
                        rate_override=args.fee_rate,
                    )
            output[(site, kind)] = records
            coverage[f"{site}/{kind}"] = stats
    return output, coverage


def prepare_event_bundles(args, quotes: dict) -> dict[str, list[dict]]:
    periods = {"training": [], "validation": [], "test": []}
    for site in LOCATIONS:
        for kind in ("high", "low"):
            source_events = {}
            for source, (root, column) in DEFAULT_SOURCES.items():
                calibration_rows = load_predictions(
                    root / "fold-2022" / site / kind / "validation_predictions.csv",
                    column,
                    site,
                    kind,
                )
                training_rows = load_predictions(
                    root / "fold-2023" / site / kind / "validation_predictions.csv",
                    column,
                    site,
                    kind,
                )
                validation_rows = load_predictions(
                    root / "fold-2024" / site / kind / "validation_predictions.csv",
                    column,
                    site,
                    kind,
                )
                test_rows = load_predictions(
                    root / "fold-2024" / site / kind / "test_predictions.csv",
                    column,
                    site,
                    kind,
                )
                verify_years(calibration_rows, {2022}, f"{source}/{site}/{kind}/calibration")
                verify_years(training_rows, {2023}, f"{source}/{site}/{kind}/training")
                verify_years(validation_rows, {2024}, f"{source}/{site}/{kind}/validation")
                if not test_rows or min(int(row.date[:4]) for row in test_rows) < 2025:
                    raise ValueError(f"{source}/{site}/{kind}/test is not 2025+")
                calibrator = make_calibrator("conditional_empirical", seed=args.seed)
                calibrator.fit(calibration_rows)
                source_events[source] = {
                    "training": build_events(training_rows, calibrator, quotes[(site, kind)]),
                    "validation": build_events(validation_rows, calibrator, quotes[(site, kind)]),
                    "test": build_events(test_rows, calibrator, quotes[(site, kind)]),
                }
            for period in periods:
                maps = {
                    source: {event["row"].date: event for event in values[period]}
                    for source, values in source_events.items()
                }
                common = set.intersection(*(set(values) for values in maps.values()))
                for target_date in sorted(common):
                    base = maps["absolute_snow"][target_date]
                    tickers = {record["market"]["ticker"] for record in base["records"]}
                    if any(
                        set(event["model_probabilities"]) != tickers
                        for event in (maps[source][target_date] for source in maps)
                    ):
                        continue
                    periods[period].append({
                        "period": period,
                        "base": base,
                        "source_events": {
                            source: maps[source][target_date] for source in maps
                        },
                    })
    return periods


def _number(value) -> float | None:
    return None if value in {None, ""} else float(value)


def build_opportunities(bundles: list[dict], args) -> list[EdgeOpportunity]:
    output = []
    for bundle in bundles:
        base = bundle["base"]
        row = base["row"]
        source_events = bundle["source_events"]
        means = [event["distribution_mean_f"] for event in source_events.values()]
        sigmas = [event["distribution_sigma_f"] for event in source_events.values()]
        for record in base["records"]:
            market, quote = record["market"], record["quote"]
            ticker = str(market["ticker"])
            execution = record.get("execution", {})
            quote_age = execution.get("quote_age_seconds")
            if quote_age is None or int(quote_age) > args.max_quote_age_seconds:
                continue
            fee = record["fee_schedule"]
            yes_outcome, _source = settled_yes(market, row.actual)
            if yes_outcome is None:
                continue
            yes_models = {
                source: float(event["model_probabilities"][ticker])
                for source, event in source_events.items()
            }
            yes_market = float(base["market_probabilities"][ticker])
            for side, ask, outcome, models, market_probability in (
                ("yes", float(quote["yes_ask"]), yes_outcome, yes_models, yes_market),
                (
                    "no",
                    float(quote["no_ask"]),
                    not yes_outcome,
                    {source: 1.0 - value for source, value in yes_models.items()},
                    1.0 - yes_market,
                ),
            ):
                output.append(EdgeOpportunity(
                    period=bundle["period"],
                    date=row.date,
                    site=row.site,
                    kind=row.kind,
                    ticker=ticker,
                    side=side,
                    outcome=bool(outcome),
                    ask=ask,
                    model_probabilities=models,
                    market_probability=market_probability,
                    model_mean_f=sum(means) / len(means),
                    baseline_f=float(row.baseline),
                    sigma_f=sum(sigmas) / len(sigmas),
                    snapshot_ts=int(quote["snapshot_ts"]),
                    quote_source=str(execution.get("source", "quote-cache")),
                    quote_age_seconds=int(quote_age),
                    bid_ask_spread=_number(execution.get("bid_ask_spread")),
                    open_interest=_number(execution.get("open_interest")),
                    recent_candle_volume=_number(execution.get("recent_candle_volume")),
                    recent_trade_count=(
                        int(execution["recent_trade_count"])
                        if execution.get("recent_trade_count") is not None else None
                    ),
                    recent_trade_contracts=_number(execution.get("recent_trade_contracts")),
                    last_trade_age_seconds=(
                        int(execution["last_trade_age_seconds"])
                        if execution.get("last_trade_age_seconds") is not None else None
                    ),
                    strike_type=str(market.get("strike_type", "")),
                    floor_strike=_number(market.get("floor_strike")),
                    cap_strike=_number(market.get("cap_strike")),
                    fee_series_ticker=str(fee["series_ticker"]),
                    fee_type=str(fee["fee_type"]),
                    fee_multiplier=float(fee["fee_multiplier"]),
                    fee_schedule_source=str(fee["source"]),
                    fee_mode=args.fee_mode,
                    fixed_fee_per_contract=args.fixed_fee_dollars,
                    fee_rate=float(fee["effective_rate"]),
                ))
    return output


def strategy_configs() -> list[StrategyConfig]:
    configs = []
    signals = [
        *DEFAULT_SOURCES,
        "consensus_mean",
        "consensus_median",
        "consensus_min",
        "nonlinear_market",
    ]
    for signal in signals:
        configs.extend(
            StrategyConfig(signal=signal, threshold=threshold)
            for threshold in (0.03, 0.05, 0.10, 0.15)
        )
        configs.extend(
            StrategyConfig(
                signal=signal,
                selector="top_global_day",
                threshold=0.03,
                top_k=top_k,
            )
            for top_k in (1, 3, 5)
        )
        configs.append(StrategyConfig(
            signal=signal,
            selector="top_cluster_day",
            threshold=0.03,
            top_k=5,
        ))
    for z in (0.5, 1.0):
        for threshold in (0.03, 0.05):
            configs.append(StrategyConfig(
                signal="confidence_lower",
                threshold=threshold,
                confidence_z=z,
            ))
            configs.append(StrategyConfig(
                signal="confidence_lower",
                selector="top_global_day",
                threshold=threshold,
                top_k=3,
                confidence_z=z,
            ))
    for metric, thresholds in (
        ("return_on_capital", (0.10, 0.20)),
        ("standardized_edge", (0.75, 1.50)),
        ("curve_residual", (0.05, 0.10)),
        ("liquidity_adjusted", (0.03, 0.05)),
    ):
        for threshold in thresholds:
            configs.append(StrategyConfig(
                signal="consensus_mean",
                metric=metric,
                threshold=threshold,
                minimum_net_edge=0.03 if metric == "curve_residual" else None,
            ))
            configs.append(StrategyConfig(
                signal="consensus_mean",
                metric=metric,
                selector="top_global_day",
                threshold=threshold,
                top_k=3,
                minimum_net_edge=0.03 if metric == "curve_residual" else None,
            ))
    for regime in (
        "high", "low", "tail", "central", "low_disagreement",
        "high_disagreement", "liquid",
    ):
        configs.append(StrategyConfig(
            signal="consensus_mean",
            threshold=0.05,
            regime=regime,
        ))
    unique = {config.identifier: config for config in configs}
    return list(unique.values())


def score_values(values, config: StrategyConfig, slippage: float):
    return [
        result
        for value in values
        if (result := score_opportunity(
            value,
            signal=config.signal,
            metric=config.metric,
            slippage=slippage,
            confidence_z=config.confidence_z,
        )) is not None
    ]


def run_config(values, config: StrategyConfig, slippage: float, seed: int):
    selected = select_scored(
        score_values(values, config, slippage),
        selector=config.selector,
        threshold=config.threshold,
        regime=config.regime,
        top_k=config.top_k,
        minimum_net_edge=config.minimum_net_edge,
    )
    trades = settle_candidates([to_candidate(item) for item in selected], sizing="one_contract")
    enriched = [
        {
            **trade,
            "strategy_score": item.score,
            "strategy_net_edge": item.net_edge,
            "strategy_signal": item.signal,
            "strategy_metric": item.metric,
            "consensus_std": item.opportunity.consensus_std,
            "market_probability": item.opportunity.market_probability,
        }
        for trade, item in zip(trades, selected, strict=True)
    ]
    return enriched, summarize_trades(enriched, bootstrap_samples=2000, seed=seed)


def selection_score(summary: dict, minimum_trades: int) -> float | None:
    if summary["trades"] < minimum_trades or summary["trade_days"] < 30:
        return None
    interval = summary["mean_daily_pnl_95pct_bootstrap_ci"]
    return float(interval[0]) if interval else None


def main() -> int:
    args = parse_args()
    if (
        args.slippage_dollars < 0
        or args.fixed_fee_dollars < 0
        or args.min_validation_trades < 1
        or args.exploratory_test_top < 1
    ):
        raise SystemExit("invalid costs, minimum trades, or test count")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    quotes, coverage = prepare_quotes(args)
    atomic_json(args.output_dir / "execution-coverage.json", coverage)
    bundles = prepare_event_bundles(args, quotes)
    opportunities = {
        period: build_opportunities(values, args)
        for period, values in bundles.items()
    }
    corrector = NonlinearMarketCorrector(seed=args.seed).fit(opportunities["training"])
    opportunities = {
        period: corrector.predict(values)
        for period, values in opportunities.items()
    }
    inventory = {
        "event_bundles": {period: len(values) for period, values in bundles.items()},
        "opportunities": {period: len(values) for period, values in opportunities.items()},
        "nonlinear_training_yes_rows": corrector.training_rows,
        "sources": {
            name: {"root": str(root), "column": column}
            for name, (root, column) in DEFAULT_SOURCES.items()
        },
    }
    atomic_json(args.output_dir / "inventory.json", inventory)

    rankings = []
    validation_trades = {}
    configs = strategy_configs()
    for index, config in enumerate(configs):
        trades, summary = run_config(
            opportunities["validation"],
            config,
            args.slippage_dollars,
            stable_config_seed(args.seed, config.identifier),
        )
        score = selection_score(summary, args.min_validation_trades)
        record = {
            "config_id": config.identifier,
            "config": asdict(config),
            "selection_score": score,
            "eligible": score is not None,
            "validation": summary,
        }
        rankings.append(record)
        validation_trades[config.identifier] = trades
        print(
            f"[edge-validation] {index + 1}/{len(configs)} {config.identifier} "
            f"signal={config.signal} metric={config.metric} selector={config.selector} "
            f"trades={summary['trades']} net={summary['net_pnl_dollars']:.2f} "
            f"score={score}",
            flush=True,
        )
    rankings.sort(
        key=lambda row: (
            row["eligible"],
            row["selection_score"] if row["selection_score"] is not None else -1e9,
            row["validation"]["net_pnl_dollars"],
        ),
        reverse=True,
    )
    eligible = [row for row in rankings if row["eligible"]]
    if not eligible:
        raise SystemExit("no edge strategy met validation sample requirements")
    atomic_json(args.output_dir / "validation-rankings.json", rankings)

    config_by_id = {config.identifier: config for config in configs}
    exploratory = []
    test_trades_by_id = {}
    for index, record in enumerate(eligible[: args.exploratory_test_top]):
        config = config_by_id[record["config_id"]]
        trades, summary = run_config(
            opportunities["test"],
            config,
            args.slippage_dollars,
            stable_config_seed(args.seed, config.identifier, 10_000),
        )
        test_trades_by_id[config.identifier] = trades
        exploratory.append({
            "validation_rank": index + 1,
            "config_id": config.identifier,
            "config": asdict(config),
            "validation": record["validation"],
            "exploratory_test": summary,
        })
    atomic_json(args.output_dir / "exploratory-test-top.json", exploratory)

    winner_record = eligible[0]
    winner = config_by_id[winner_record["config_id"]]
    winner_validation = validation_trades[winner.identifier]
    winner_test = test_trades_by_id[winner.identifier]
    atomic_csv(args.output_dir / "winner-validation-trades.csv", winner_validation)
    atomic_csv(args.output_dir / "winner-exploratory-test-trades.csv", winner_test)

    stress = []
    for record in eligible[:5]:
        config = config_by_id[record["config_id"]]
        for slippage in (0.01, 0.02, 0.03):
            validation_rows, validation_summary = run_config(
                opportunities["validation"],
                config,
                slippage,
                stable_config_seed(
                    args.seed,
                    config.identifier,
                    20_000 + int(slippage * 100),
                ),
            )
            test_rows, test_summary = run_config(
                opportunities["test"],
                config,
                slippage,
                stable_config_seed(
                    args.seed,
                    config.identifier,
                    30_000 + int(slippage * 100),
                ),
            )
            stress.append({
                "validation_rank": eligible.index(record) + 1,
                "config_id": config.identifier,
                "slippage": slippage,
                "validation": validation_summary,
                "exploratory_test": test_summary,
            })
    atomic_json(args.output_dir / "slippage-stress.json", stress)

    arbitrage = {}
    for period in ("validation", "test"):
        arbitrage[period] = {}
        for slippage in (0.0, 0.01, 0.02):
            rows = scan_complete_set_arbitrage(
                opportunities[period],
                slippage=slippage,
            )
            label = f"{int(slippage * 100):02d}c"
            atomic_csv(args.output_dir / f"arbitrage-{period}-{label}.csv", rows)
            arbitrage[period][label] = {
                "opportunities": len(rows),
                "guaranteed_profit": sum(row["guaranteed_profit"] for row in rows),
                "file": str(args.output_dir / f"arbitrage-{period}-{label}.csv"),
            }
    atomic_json(args.output_dir / "arbitrage-summary.json", arbitrage)

    prior_validation_path = Path(
        "artifacts/experiments/all-site-matrix-v1/winning-validation-trades.csv",
    )
    prior_test_path = Path("artifacts/experiments/all-site-matrix-v1/winning-test-trades.csv")
    import csv
    with prior_validation_path.open(newline="", encoding="utf-8") as stream:
        prior_validation = list(csv.DictReader(stream))
    with prior_test_path.open(newline="", encoding="utf-8") as stream:
        prior_test = list(csv.DictReader(stream))
    comparisons = {
        "validation_winner_vs_prior": paired_daily_difference(
            winner_validation,
            prior_validation,
            seed=args.seed,
        ),
        "exploratory_test_winner_vs_prior": paired_daily_difference(
            winner_test,
            prior_test,
            seed=args.seed + 1,
        ),
    }
    atomic_json(args.output_dir / "paired-comparisons.json", comparisons)

    prospective = {
        "status": "paper_only",
        "untouched_period_start": "2026-08-01",
        "strategy": {"config_id": winner.identifier, **asdict(winner)},
        "execution": {
            "contracts": 1,
            "fee_mode": args.fee_mode,
            "assumed_slippage": args.slippage_dollars,
            "maximum_quote_age_seconds": args.max_quote_age_seconds,
            "never_cross_if_all_in_edge_is_negative": True,
        },
        "promotion_requirements": {
            "minimum_trades": 200,
            "minimum_trade_days": 60,
            "positive_paired_daily_ci_vs_prior": True,
            "positive_at_three_cent_slippage": True,
            "full_order_book_logging_required": True,
        },
    }
    atomic_json(args.output_dir / "prospective-paper-config.json", prospective)
    summary = {
        "status": "complete",
        "test_status": "exploratory because 2025+ was previously opened",
        "chronology": {
            "probability_calibration": 2022,
            "nonlinear_market_model_training": 2023,
            "strategy_selection": 2024,
            "exploratory_test": "2025+",
            "new_untouched_prospective_period": "2026-08-01+",
        },
        "inventory": inventory,
        "strategies_evaluated_on_validation": len(rankings),
        "eligible_strategies": len(eligible),
        "winner": {
            **winner_record,
            "exploratory_test": exploratory[0]["exploratory_test"],
        },
        "paired_comparisons": comparisons,
        "arbitrage": arbitrage,
        "artifacts": {
            "validation_rankings": str(args.output_dir / "validation-rankings.json"),
            "exploratory_test": str(args.output_dir / "exploratory-test-top.json"),
            "slippage_stress": str(args.output_dir / "slippage-stress.json"),
            "prospective_config": str(args.output_dir / "prospective-paper-config.json"),
        },
    }
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
