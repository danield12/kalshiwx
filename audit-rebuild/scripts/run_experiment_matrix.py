#!/usr/bin/env python3
"""Select a calibrated all-site strategy on validation, then open test once."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

from kalshiwx.experiment_calibration import (
    DEFAULT_TEMPERATURE_GRID,
    Prediction,
    contract_probability,
    geometric_market_blend,
    make_calibrator,
    normalize_probabilities,
    normalized_market_probabilities,
    shrink_to_market,
    temperature_scores,
)
from kalshiwx.experiment_strategy import (
    Candidate,
    select_candidates,
    settle_candidates,
    summarize_trades,
    tune_threshold,
)
from kalshiwx.kalshi_backtest_data import market_date
from kalshiwx.kalshi_fee_schedule import load_fee_schedules, resolve_fee
from kalshiwx.locations import LOCATIONS
from kalshiwx.market_correction import MarketProbabilityCorrector
from kalshiwx.microstructure_profitability import (
    attach_execution_quotes,
    decision_timestamp,
    load_lane_index,
)
from kalshiwx.profitability import bucket_hit, settled_yes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--calibration-model-dir",
        type=Path,
        default=Path("artifacts/walk-forward/fold-2023"),
        help="models trained through 2022; their validation rows must be 2023",
    )
    parser.add_argument(
        "--strategy-model-dir",
        type=Path,
        default=Path("artifacts/walk-forward/fold-2024"),
        help="models trained through 2023; validation=2024 and test=2025+",
    )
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
        "--execution-source",
        choices=("microstructure", "quote-cache"),
        default="microstructure",
    )
    parser.add_argument(
        "--microstructure-fallback",
        choices=("quote-cache", "skip", "error"),
        default="error",
        help=(
            "Behavior when the prepared archive is absent or older than the "
            "decision-quote cache; strict experiments fail closed by default"
        ),
    )
    parser.add_argument(
        "--max-quote-age-seconds",
        type=int,
        default=60,
        help="Reject a displayed ask older than this at the fixed decision cutoff",
    )
    parser.add_argument("--max-bid-ask-spread", type=float)
    parser.add_argument("--min-recent-trade-contracts", type=float, default=0.0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/experiments/all-site-matrix-v1"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--model-column", action="append")
    parser.add_argument(
        "--calibrator",
        action="append",
        choices=(
            "gaussian",
            "conditional_empirical",
            "quantile_xgboost",
            "discrete_xgboost",
            "learned_sigma",
        ),
    )
    parser.add_argument("--market-weight", action="append", type=float)
    parser.add_argument(
        "--market-method",
        action="append",
        choices=("geometric", "logistic_correction"),
    )
    parser.add_argument("--shrinkage-strength", action="append", type=float)
    parser.add_argument(
        "--shrinkage-mode",
        action="append",
        choices=("fixed", "uncertainty_scaled"),
    )
    parser.add_argument(
        "--selector",
        action="append",
        choices=("every", "best_event", "best_site_day", "best_global_day"),
    )
    parser.add_argument(
        "--regime",
        action="append",
        choices=("all", "high_disagreement", "low_uncertainty", "tail_contract", "central_contract"),
    )
    parser.add_argument("--threshold", action="append", type=float)
    parser.add_argument(
        "--threshold-objective",
        choices=("net_pnl", "mean_daily_pnl", "lower_confidence"),
        default="lower_confidence",
    )
    parser.add_argument("--min-validation-trades", type=int, default=50)
    parser.add_argument(
        "--sizing",
        choices=("one_contract", "fixed_risk", "fractional_kelly"),
        default="one_contract",
    )
    parser.add_argument("--bankroll", type=float, default=1000.0)
    parser.add_argument("--fixed-risk-dollars", type=float, default=5.0)
    parser.add_argument("--kelly-fraction", type=float, default=0.10)
    parser.add_argument("--max-contracts", type=int, default=10)
    parser.add_argument("--max-bankroll-fraction", type=float, default=0.005)
    parser.add_argument("--max-trades-per-day", type=int)
    parser.add_argument("--max-trades-per-site-day", type=int, default=1)
    parser.add_argument("--max-trades-per-cluster-day", type=int, default=2)
    parser.add_argument("--max-daily-capital", type=float)
    parser.add_argument(
        "--fee-mode",
        choices=("kalshi-taker", "kalshi-maker", "fixed", "none"),
        default="kalshi-taker",
    )
    parser.add_argument("--fee-rate", type=float)
    parser.add_argument("--fee-dollars", type=float, default=0.0)
    parser.add_argument("--slippage-dollars", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    fields = list(rows[0]) if rows else [
        "period", "date", "site", "kind", "ticker", "side", "probability",
        "price", "outcome", "edge",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_predictions(path: Path, model: str, site: str, kind: str) -> list[Prediction]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or model not in rows[0]:
        raise ValueError(f"{path} has no {model!r} prediction column")
    sigma_column = "patch_fusion_sigma_f" if model == "patch_fusion_cnn" else None
    return [
        Prediction(
            date=row["date"],
            actual=float(row["actual_f"]),
            prediction=float(row[model]),
            baseline=float(row["ensemble_mean"]),
            sigma=(
                float(row[sigma_column])
                if sigma_column and row.get(sigma_column) not in {None, ""}
                else None
            ),
            site=site,
            kind=kind,
        )
        for row in rows
    ]


def verify_role(rows: list[Prediction], role: str) -> None:
    years = {int(row.date[:4]) for row in rows}
    valid = (
        role == "calibration" and years == {2023}
        or role == "validation" and years == {2024}
        or role == "test" and years and min(years) >= 2025
    )
    if not valid:
        raise ValueError(f"{role} rows have unexpected years: {sorted(years)}")


def quote_records(path: Path) -> dict[str, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else payload.get("records", ())
    output = defaultdict(list)
    for record in records:
        value = market_date(record.get("market", {}))
        if value:
            output[value].append(record)
    return output


def event_probabilities(
    row: Prediction,
    calibrator,
    records: list[dict],
) -> dict | None:
    if not records:
        return None
    pmf = calibrator.pmf(row, DEFAULT_TEMPERATURE_GRID)
    model = {}
    coverage = np.zeros(len(DEFAULT_TEMPERATURE_GRID), dtype=np.int16)
    usable = []
    for record in records:
        market = record["market"]
        probability = contract_probability(market, DEFAULT_TEMPERATURE_GRID, pmf)
        if probability is None:
            continue
        hits = np.asarray([
            bool(bucket_hit(market, float(value)))
            for value in DEFAULT_TEMPERATURE_GRID
        ])
        coverage += hits.astype(np.int16)
        model[market["ticker"]] = probability
        usable.append(record)
    if len(usable) < 2 or not np.all(coverage == 1):
        return None
    model = normalize_probabilities(model)
    market = normalized_market_probabilities(usable)
    if set(model) != set(market):
        return None
    mean = float(np.sum(DEFAULT_TEMPERATURE_GRID * pmf))
    sigma = float(np.sqrt(np.sum(np.square(DEFAULT_TEMPERATURE_GRID - mean) * pmf)))
    return {
        "row": row,
        "records": usable,
        "model_probabilities": model,
        "market_probabilities": market,
        "distribution_mean_f": mean,
        "distribution_sigma_f": sigma,
    }


def build_events(rows, calibrator, by_date) -> list[dict]:
    return [
        result
        for row in rows
        if (result := event_probabilities(row, calibrator, by_date.get(row.date, [])))
        is not None
    ]


def execution_allowed(execution: dict, args) -> bool:
    quote_age = execution.get("quote_age_seconds")
    spread = execution.get("bid_ask_spread")
    recent_contracts = execution.get("recent_trade_contracts")
    if (
        args.max_quote_age_seconds is not None
        and (quote_age is None or int(quote_age) > args.max_quote_age_seconds)
    ):
        return False
    if (
        args.max_bid_ask_spread is not None
        and (spread is None or float(spread) > args.max_bid_ask_spread)
    ):
        return False
    if (
        args.min_recent_trade_contracts > 0
        and (
            recent_contracts is None
            or float(recent_contracts) < args.min_recent_trade_contracts
        )
    ):
        return False
    return True


def events_to_candidates(
    events: list[dict],
    config: dict,
    args,
    period: str,
    market_corrector=None,
) -> list[Candidate]:
    candidates = []
    for event in events:
        if config["market_method"] == "logistic_correction":
            if market_corrector is None:
                raise ValueError("market corrector is unavailable")
            probability = market_corrector.predict_event(event)
        else:
            probability = geometric_market_blend(
                event["model_probabilities"],
                event["market_probabilities"],
                config["market_weight"],
            )
        strength = config["shrinkage_strength"]
        if config["shrinkage_mode"] == "uncertainty_scaled":
            strength *= min(1.0, 2.5 / max(0.25, event["distribution_sigma_f"]))
        probability = shrink_to_market(
            probability,
            event["market_probabilities"],
            strength,
        )
        row = event["row"]
        for record in event["records"]:
            market, quote = record["market"], record["quote"]
            execution = record.get("execution", {})
            fee = record["fee_schedule"]
            if not execution_allowed(execution, args):
                continue
            yes_probability = probability[market["ticker"]]
            yes_outcome, _source = settled_yes(market, row.actual)
            if yes_outcome is None:
                continue
            for side, side_probability, price, outcome in (
                ("yes", yes_probability, float(quote["yes_ask"]), yes_outcome),
                ("no", 1.0 - yes_probability, float(quote["no_ask"]), not yes_outcome),
            ):
                if price + args.slippage_dollars > 1.0:
                    continue
                candidates.append(Candidate(
                    period=period,
                    date=row.date,
                    site=row.site,
                    kind=row.kind,
                    ticker=market["ticker"],
                    side=side,
                    probability=side_probability,
                    price=price,
                    outcome=bool(outcome),
                    model_mean_f=event["distribution_mean_f"],
                    baseline_f=row.baseline,
                    sigma_f=event["distribution_sigma_f"],
                    snapshot_ts=int(quote["snapshot_ts"]),
                    quote_source=str(execution.get("source", "quote-cache")),
                    quote_age_seconds=(
                        int(execution["quote_age_seconds"])
                        if execution.get("quote_age_seconds") is not None
                        else None
                    ),
                    bid_ask_spread=(
                        float(execution["bid_ask_spread"])
                        if execution.get("bid_ask_spread") is not None
                        else None
                    ),
                    open_interest=(
                        float(execution["open_interest"])
                        if execution.get("open_interest") is not None
                        else None
                    ),
                    recent_candle_volume=(
                        float(execution["recent_candle_volume"])
                        if execution.get("recent_candle_volume") is not None
                        else None
                    ),
                    recent_trade_count=(
                        int(execution["recent_trade_count"])
                        if execution.get("recent_trade_count") is not None
                        else None
                    ),
                    recent_trade_contracts=(
                        float(execution["recent_trade_contracts"])
                        if execution.get("recent_trade_contracts") is not None
                        else None
                    ),
                    last_trade_age_seconds=(
                        int(execution["last_trade_age_seconds"])
                        if execution.get("last_trade_age_seconds") is not None
                        else None
                    ),
                    fee_series_ticker=fee["series_ticker"],
                    fee_type=fee["fee_type"],
                    fee_multiplier=float(fee["fee_multiplier"]),
                    fee_schedule_source=fee["source"],
                    fee_mode=args.fee_mode,
                    fixed_fee_per_contract=args.fee_dollars,
                    fee_rate=float(fee["effective_rate"]),
                    slippage_per_contract=args.slippage_dollars,
                ))
    return candidates


def matrix(args) -> list[dict]:
    models = args.model_column or ["ensemble_mean", "xgboost_summary", "patch_fusion_cnn"]
    calibrators = args.calibrator or ["gaussian", "conditional_empirical", "learned_sigma"]
    weights = args.market_weight or [0.0, 0.25, 0.50]
    market_methods = args.market_method or ["geometric", "logistic_correction"]
    shrinkage = args.shrinkage_strength or [1.0, 0.75]
    shrinkage_modes = args.shrinkage_mode or ["fixed", "uncertainty_scaled"]
    selectors = args.selector or ["best_event", "best_site_day"]
    regimes = args.regime or ["all"]
    values = []
    for model, calibrator, method, strength, shrinkage_mode, selector, regime in itertools.product(
        models,
        calibrators,
        market_methods,
        shrinkage,
        shrinkage_modes,
        selectors,
        regimes,
    ):
        if calibrator == "learned_sigma" and model != "patch_fusion_cnn":
            continue
        method_weights = weights if method == "geometric" else [None]
        for weight in method_weights:
            values.append({
                "model": model,
                "calibrator": calibrator,
                "market_method": method,
                "market_weight": weight,
                "shrinkage_strength": strength,
                "shrinkage_mode": shrinkage_mode,
                "selector": selector,
                "regime": regime,
            })
    return values


def config_id(config: dict) -> str:
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def jsonable_args(args) -> dict:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def main() -> int:
    args = parse_args()
    atomic_json(args.output_dir / "experiment-config.json", jsonable_args(args))
    if (
        args.min_validation_trades < 1
        or args.bankroll <= 0
        or args.max_contracts < 1
        or args.fee_dollars < 0
        or args.slippage_dollars < 0
        or args.max_quote_age_seconds < 0
        or args.min_recent_trade_contracts < 0
        or (
            args.max_bid_ask_spread is not None
            and not 0 <= args.max_bid_ask_spread <= 1
        )
        or (args.fee_rate is not None and args.fee_rate < 0)
    ):
        raise SystemExit("invalid experiment configuration")
    thresholds = args.threshold or [0.00, 0.02, 0.03, 0.05, 0.07, 0.10, 0.12, 0.15, 0.20]
    if any(not 0 <= value <= 1 for value in [
        *(args.market_weight or [0.0]),
        *(args.shrinkage_strength or [1.0]),
    ]):
        raise SystemExit("market weights and shrinkage strengths must be in [0, 1]")
    locations = tuple(args.location or LOCATIONS)
    kinds = ("high", "low") if args.target == "both" else (args.target,)
    lanes = [(site, kind) for site in locations for kind in kinds]
    if not args.fee_schedule.exists():
        raise SystemExit(
            f"fee schedule is missing: {args.fee_schedule}; "
            "run scripts/download_kalshi_fee_schedules.py",
        )
    try:
        fee_schedules = load_fee_schedules(args.fee_schedule)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(str(error)) from error
    quote_by_lane = {}
    execution_coverage = {}
    fee_resolution_counts = defaultdict(int)
    for site, kind in lanes:
        path = args.quote_dir / f"{site}-{kind}.json"
        if not path.exists():
            raise SystemExit(f"quote cache is missing: {path}")
        by_date = quote_records(path)
        if args.execution_source == "microstructure":
            index_path = (
                args.microstructure_index_dir / site / kind / "execution.parquet"
            )
            if not index_path.exists():
                raise SystemExit(
                    f"prepared microstructure index is missing: {index_path}; "
                    "run scripts/prepare_kalshi_profitability.py",
                )
            index = load_lane_index(args.microstructure_index_dir, site, kind)
            fallback = args.microstructure_fallback
        else:
            index = {}
            fallback = "quote-cache"
        try:
            quote_by_lane[(site, kind)], coverage = attach_execution_quotes(
                by_date,
                index,
                kind=kind,
                fallback=fallback,
            )
        except ValueError as error:
            raise SystemExit(f"{site}/{kind}: {error}") from error
        for target_date, records in quote_by_lane[(site, kind)].items():
            cutoff = decision_timestamp(target_date, kind)
            for record in records:
                try:
                    fee = resolve_fee(
                        market_ticker=str(record["market"]["ticker"]),
                        decision_ts=cutoff,
                        mode=args.fee_mode,
                        payload=fee_schedules,
                        rate_override=args.fee_rate,
                    )
                except ValueError as error:
                    raise SystemExit(f"{site}/{kind}: {error}") from error
                record["fee_schedule"] = fee
                key = (
                    fee["series_ticker"],
                    fee["fee_type"],
                    fee["fee_multiplier"],
                    fee["effective_rate"],
                    fee["source"],
                )
                fee_resolution_counts[str(key)] += 1
        execution_coverage[f"{site}/{kind}"] = coverage
    atomic_json(args.output_dir / "execution-coverage.json", execution_coverage)
    atomic_json(args.output_dir / "fee-resolution.json", {
        "fee_schedule": str(args.fee_schedule),
        "mode": args.fee_mode,
        "rate_override": args.fee_rate,
        "resolved_records": sum(fee_resolution_counts.values()),
        "resolutions": dict(sorted(fee_resolution_counts.items())),
    })

    prepared = {}
    calibration_scores = {}
    skipped_configs = []
    configs = matrix(args)
    for config in configs:
        cache_key = (config["model"], config["calibrator"])
        if cache_key in prepared:
            continue
        lane_events = {}
        failed = False
        for site, kind in lanes:
            calibration_path = (
                args.calibration_model_dir / site / kind / "validation_predictions.csv"
            )
            validation_path = (
                args.strategy_model_dir / site / kind / "validation_predictions.csv"
            )
            test_path = args.strategy_model_dir / site / kind / "test_predictions.csv"
            if not all(path.exists() for path in (calibration_path, validation_path, test_path)):
                failed = True
                skipped_configs.append({
                    "model": config["model"],
                    "calibrator": config["calibrator"],
                    "lane": f"{site}/{kind}",
                    "reason": "missing prediction files",
                })
                break
            try:
                calibration_rows = load_predictions(
                    calibration_path, config["model"], site, kind,
                )
                validation_rows = load_predictions(
                    validation_path, config["model"], site, kind,
                )
                test_rows = load_predictions(test_path, config["model"], site, kind)
                verify_role(calibration_rows, "calibration")
                verify_role(validation_rows, "validation")
                verify_role(test_rows, "test")
                calibrator = make_calibrator(config["calibrator"], seed=args.seed)
                calibrator.fit(calibration_rows)
            except (ValueError, KeyError) as error:
                failed = True
                skipped_configs.append({
                    "model": config["model"],
                    "calibrator": config["calibrator"],
                    "lane": f"{site}/{kind}",
                    "reason": str(error),
                })
                break
            lane_events[(site, kind)] = {
                "calibration": build_events(
                    calibration_rows,
                    calibrator,
                    quote_by_lane[(site, kind)],
                ),
                "validation": build_events(
                    validation_rows,
                    calibrator,
                    quote_by_lane[(site, kind)],
                ),
                "test": build_events(
                    test_rows,
                    calibrator,
                    quote_by_lane[(site, kind)],
                ),
            }
            calibration_scores[f"{config['model']}/{config['calibrator']}/{site}/{kind}"] = (
                temperature_scores(calibrator, validation_rows)
            )
        if not failed:
            prepared[cache_key] = lane_events

    market_correctors = {}
    for key, lane_events in prepared.items():
        calibration_events = [
            event
            for lane in lanes
            for event in lane_events[lane]["calibration"]
        ]
        try:
            market_correctors[key] = MarketProbabilityCorrector(seed=args.seed).fit(
                calibration_events,
            )
        except ValueError as error:
            skipped_configs.append({
                "model": key[0],
                "calibrator": key[1],
                "market_method": "logistic_correction",
                "reason": str(error),
            })

    validation_rankings = []
    config_lookup = {}
    settlement_options = {
        "bankroll": args.bankroll,
        "fixed_risk_dollars": args.fixed_risk_dollars,
        "kelly_fraction": args.kelly_fraction,
        "max_contracts": args.max_contracts,
        "max_bankroll_fraction": args.max_bankroll_fraction,
        "max_daily_capital": args.max_daily_capital,
        "max_trades_per_day": args.max_trades_per_day,
        "max_trades_per_site_day": args.max_trades_per_site_day,
        "max_trades_per_cluster_day": args.max_trades_per_cluster_day,
    }
    for config in configs:
        key = (config["model"], config["calibrator"])
        if key not in prepared:
            continue
        if (
            config["market_method"] == "logistic_correction"
            and key not in market_correctors
        ):
            continue
        candidates = []
        for lane in lanes:
            candidates.extend(events_to_candidates(
                prepared[key][lane]["validation"],
                config,
                args,
                "validation",
                market_correctors.get(key),
            ))
        try:
            threshold, trials = tune_threshold(
                candidates,
                thresholds=thresholds,
                selector=config["selector"],
                regime=config["regime"],
                min_trades=args.min_validation_trades,
                sizing=args.sizing,
                objective=args.threshold_objective,
                seed=args.seed,
                **settlement_options,
            )
        except ValueError as error:
            skipped_configs.append({**config, "reason": str(error)})
            continue
        selected_trial = next(item for item in trials if item["threshold"] == threshold)
        identifier = config_id(config)
        config_lookup[identifier] = config
        validation_rankings.append({
            "config_id": identifier,
            **config,
            "selected_threshold": threshold,
            "selection_score": selected_trial["score"],
            "validation": selected_trial["summary"],
            "threshold_trials": trials,
        })
        print(
            f"[validation] {identifier} score={selected_trial['score']:.4f} "
            f"trades={selected_trial['summary']['trades']}",
            flush=True,
        )
    if not validation_rankings:
        atomic_json(args.output_dir / "skipped-configs.json", skipped_configs)
        raise SystemExit("no experiment configuration completed validation")
    validation_rankings.sort(
        key=lambda item: (item["selection_score"], item["selected_threshold"]),
        reverse=True,
    )
    winner_record = validation_rankings[0]
    winner = config_lookup[winner_record["config_id"]]
    key = (winner["model"], winner["calibrator"])
    winning_validation_candidates = []
    for lane in lanes:
        winning_validation_candidates.extend(events_to_candidates(
            prepared[key][lane]["validation"],
            winner,
            args,
            "validation",
            market_correctors.get(key),
        ))
    winning_validation_selected = select_candidates(
        winning_validation_candidates,
        threshold=winner_record["selected_threshold"],
        selector=winner["selector"],
        regime=winner["regime"],
        max_trades_per_day=args.max_trades_per_day,
        max_trades_per_site_day=args.max_trades_per_site_day,
        max_trades_per_cluster_day=args.max_trades_per_cluster_day,
    )
    winning_validation_trades = settle_candidates(
        winning_validation_selected,
        sizing=args.sizing,
        **{
            option: value for option, value in settlement_options.items()
            if option not in {
                "max_trades_per_day",
                "max_trades_per_site_day",
                "max_trades_per_cluster_day",
            }
        },
    )
    test_candidates = []
    for lane in lanes:
        test_candidates.extend(events_to_candidates(
            prepared[key][lane]["test"],
            winner,
            args,
            "test",
            market_correctors.get(key),
        ))
    selected = select_candidates(
        test_candidates,
        threshold=winner_record["selected_threshold"],
        selector=winner["selector"],
        regime=winner["regime"],
        max_trades_per_day=args.max_trades_per_day,
        max_trades_per_site_day=args.max_trades_per_site_day,
        max_trades_per_cluster_day=args.max_trades_per_cluster_day,
    )
    test_trades = settle_candidates(
        selected,
        sizing=args.sizing,
        **{
            key: value for key, value in settlement_options.items()
            if key not in {
                "max_trades_per_day",
                "max_trades_per_site_day",
                "max_trades_per_cluster_day",
            }
        },
    )
    test_summary = summarize_trades(test_trades, seed=args.seed + 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    atomic_csv(
        args.output_dir / "winning-validation-candidates.csv",
        [
            {**asdict(item), "edge": item.edge}
            for item in winning_validation_selected
        ],
    )
    atomic_csv(
        args.output_dir / "winning-validation-trades.csv",
        winning_validation_trades,
    )
    atomic_csv(
        args.output_dir / "winning-test-candidates.csv",
        [{**asdict(item), "edge": item.edge} for item in selected],
    )
    atomic_csv(args.output_dir / "winning-test-trades.csv", test_trades)
    atomic_json(args.output_dir / "validation-rankings.json", validation_rankings)
    atomic_json(args.output_dir / "calibration-scores.json", calibration_scores)
    atomic_json(args.output_dir / "skipped-configs.json", skipped_configs)
    summary = {
        "selection_policy": {
            "calibration_year": 2023,
            "strategy_selection_year": 2024,
            "locked_test_years": "2025+",
            "test_evaluated_for": "validation winner only",
            "objective": args.threshold_objective,
            "exit_policy_training_file": str(
                args.output_dir / "winning-validation-trades.csv"
            ),
        },
        "execution_policy": {
            "source": args.execution_source,
            "microstructure_fallback": args.microstructure_fallback,
            "max_quote_age_seconds": args.max_quote_age_seconds,
            "max_bid_ask_spread": args.max_bid_ask_spread,
            "min_recent_trade_contracts": args.min_recent_trade_contracts,
            "slippage_per_contract": args.slippage_dollars,
        },
        "fee_policy": {
            "mode": args.fee_mode,
            "fee_schedule": str(args.fee_schedule),
            "rate_override": args.fee_rate,
            "fixed_fee_per_contract": args.fee_dollars,
            "formula": (
                "ceil_to_cent(rate * contracts * execution_price * "
                "(1 - execution_price))"
                if args.fee_mode in {"kalshi-taker", "kalshi-maker"}
                else args.fee_mode
            ),
            "calculated_on_post_slippage_execution_price": True,
            "resolution_file": str(args.output_dir / "fee-resolution.json"),
        },
        "winner": winner_record,
        "test": test_summary,
        "test_trade_file": str(args.output_dir / "winning-test-trades.csv"),
        "warnings": [
            "Candle asks establish historical top-of-book prices, not scalable depth.",
            "Public trades do not establish queue position or guarantee maker fills.",
            "Fee calculations use the downloaded series metadata and historical changes.",
            "Only the validation-winning configuration is evaluated on the locked test period.",
        ],
    }
    atomic_json(args.output_dir / "summary.json", summary)
    provenance = {
        "calibration_model_dir": str(args.calibration_model_dir),
        "strategy_model_dir": str(args.strategy_model_dir),
        "quote_dir": str(args.quote_dir),
        "microstructure_index_dir": str(args.microstructure_index_dir),
        "fee_schedule": str(args.fee_schedule),
        "execution_source": args.execution_source,
        "execution_coverage_file": str(args.output_dir / "execution-coverage.json"),
        "fee_resolution_file": str(args.output_dir / "fee-resolution.json"),
        "locations": list(locations),
        "kinds": list(kinds),
        "matrix_configurations": len(configs),
        "completed_validation_configurations": len(validation_rankings),
        "command": sys.argv,
    }
    atomic_json(args.output_dir / "provenance.json", provenance)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
