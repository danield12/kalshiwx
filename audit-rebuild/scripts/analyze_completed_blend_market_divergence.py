#!/usr/bin/env python3
"""Measure model disagreement with Kalshi and ensemble confidence at purchase time."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from kalshiwx.experiment_calibration import make_calibrator  # noqa: E402
from kalshiwx.locations import LOCATIONS  # noqa: E402
from kalshiwx.microstructure_profitability import (  # noqa: E402
    attach_execution_quotes,
    load_lane_index,
)
from run_experiment_matrix import (  # noqa: E402
    build_events,
    load_predictions,
    quote_records,
)


COMPONENTS = ("absolute_cnn", "residual_cnn", "selected_xgb")
MODELS = (*COMPONENTS, "equal_blend", "current_blend")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prediction-dir",
        type=Path,
        default=Path("artifacts/completed-pooled-blend-v1/hybrid-xgb"),
    )
    parser.add_argument(
        "--trade-csv",
        type=Path,
        default=Path(
            "artifacts/experiments/completed-pooled-blend-v1/"
            "current-blend/all-fresh-quotes-trades.csv"
        ),
    )
    parser.add_argument(
        "--quote-dir", type=Path, default=Path("data/kalshi/backtest"),
    )
    parser.add_argument(
        "--microstructure-index-dir",
        type=Path,
        default=Path("data/kalshi/profitability-microstructure"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "artifacts/experiments/completed-pooled-blend-v1/"
            "market-divergence"
        ),
    )
    parser.add_argument("--calibrator", default="conditional_empirical")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def bucket_representatives(records: list[dict]) -> dict[str, float]:
    """Assign comparable centers to ordered buckets, including open tails."""

    finite = []
    for record in records:
        market = record["market"]
        if market.get("strike_type") == "between":
            finite.append(
                (float(market["floor_strike"]) + float(market["cap_strike"])) / 2
            )
    finite.sort()
    steps = np.diff(finite)
    step = float(np.median(steps)) if len(steps) else 1.0
    output = {}
    for record in records:
        market = record["market"]
        ticker = str(market["ticker"])
        strike_type = market.get("strike_type")
        if strike_type == "between":
            value = (
                float(market["floor_strike"]) + float(market["cap_strike"])
            ) / 2
        elif strike_type == "less":
            value = min(finite) - step
        elif strike_type == "greater":
            value = max(finite) + step
        else:
            raise ValueError(f"unsupported strike type: {strike_type}")
        output[ticker] = value
    return output


def probability_mean(probabilities: dict[str, float], centers: dict[str, float]) -> float:
    return sum(float(probabilities[ticker]) * centers[ticker] for ticker in centers)


def describe(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None}
    array = np.asarray(values, dtype=float)
    return {
        "count": len(array),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p10": float(np.quantile(array, 0.10)),
        "p25": float(np.quantile(array, 0.25)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
    }


def model_summary(rows: list[dict], model: str) -> dict:
    market_diff = [float(row[f"{model}_market_diff"]) for row in rows]
    proxy_diff = [float(row[f"{model}_market_temp_proxy_diff_f"]) for row in rows]
    baseline_diff = [float(row[f"{model}_weather_baseline_diff_f"]) for row in rows]
    proxy_summary = describe(proxy_diff)
    proxy_summary.update({
        "mean_absolute_f": float(np.mean(np.abs(proxy_diff))),
        "fraction_hotter_than_market": float(np.mean(np.asarray(proxy_diff) > 0)),
        "fraction_cooler_than_market": float(np.mean(np.asarray(proxy_diff) < 0)),
    })
    return {
        "purchase_bucket_probability_difference": {
            **describe(market_diff),
            "mean_percentage_points": 100 * float(np.mean(market_diff)),
            "mean_absolute_percentage_points": 100 * float(np.mean(np.abs(market_diff))),
            "fraction_above_market": float(np.mean(np.asarray(market_diff) > 0)),
            "fraction_below_market": float(np.mean(np.asarray(market_diff) < 0)),
        },
        "ordered_bucket_temperature_proxy_difference_f": proxy_summary,
        "point_forecast_minus_weather_ensemble_f": describe(baseline_diff),
        "point_forecast_error_f": {
            "rmse": float(np.sqrt(np.mean([
                float(row[f"{model}_point_error_f"]) ** 2 for row in rows
            ]))),
            "mae": float(np.mean([
                abs(float(row[f"{model}_point_error_f"])) for row in rows
            ])),
        },
        "purchased_contract_probability_score": probability_score(rows, model),
    }


def probability_score(rows: list[dict], model: str) -> dict:
    probabilities = np.asarray([
        float(row[f"{model}_probability"]) for row in rows
    ])
    outcomes = np.asarray([
        str(row["outcome"]).lower() == "true" for row in rows
    ], dtype=float)
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return {
        "mean_probability": float(probabilities.mean()),
        "observed_frequency": float(outcomes.mean()),
        "mean_calibration_bias": float(probabilities.mean() - outcomes.mean()),
        "brier": float(np.mean(np.square(probabilities - outcomes))),
        "log_loss": float(np.mean(
            -outcomes * np.log(clipped) - (1 - outcomes) * np.log(1 - clipped)
        )),
    }


def market_probability_score(rows: list[dict]) -> dict:
    probabilities = np.asarray([float(row["market_probability"]) for row in rows])
    outcomes = np.asarray([
        str(row["outcome"]).lower() == "true" for row in rows
    ], dtype=float)
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    return {
        "mean_probability": float(probabilities.mean()),
        "observed_frequency": float(outcomes.mean()),
        "mean_calibration_bias": float(probabilities.mean() - outcomes.mean()),
        "brier": float(np.mean(np.square(probabilities - outcomes))),
        "log_loss": float(np.mean(
            -outcomes * np.log(clipped) - (1 - outcomes) * np.log(1 - clipped)
        )),
    }


def trade_summary(rows: list[dict]) -> dict:
    capital = sum(float(row["capital_deployed"]) for row in rows)
    pnl = sum(float(row["pnl"]) for row in rows)
    return {
        "trades": len(rows),
        "wins": sum(str(row["outcome"]).lower() == "true" for row in rows),
        "win_rate": (
            sum(str(row["outcome"]).lower() == "true" for row in rows) / len(rows)
            if rows else None
        ),
        "capital_deployed_dollars": capital,
        "net_pnl_dollars": pnl,
        "roi_on_deployed_capital": pnl / capital if capital else None,
        "current_blend_point_rmse_f": (
            float(np.sqrt(np.mean([
                float(row["current_blend_point_error_f"]) ** 2 for row in rows
            ]))) if rows else None
        ),
        "mean_component_probability_spread": (
            float(np.mean([float(row["component_probability_std"]) for row in rows]))
            if rows else None
        ),
    }


def grouped_spread_summary(rows: list[dict], column: str) -> dict:
    spreads = np.asarray([float(row[column]) for row in rows])
    edges = np.quantile(spreads, [0.25, 0.50, 0.75])
    groups = defaultdict(list)
    for row, spread in zip(rows, spreads, strict=True):
        index = int(np.searchsorted(edges, spread, side="right")) + 1
        groups[f"Q{index}"].append(row)
    return {
        "quartile_boundaries": [float(value) for value in edges],
        "groups": {
            name: trade_summary(group) for name, group in sorted(groups.items())
        },
    }


def confidence_filters(rows: list[dict]) -> dict:
    output = {}
    for z in (0.0, 0.5, 1.0, 1.5):
        selected = [
            row for row in rows
            if (
                float(row["component_probability_mean"])
                - z * float(row["component_probability_std"])
                - float(row["capital_deployed"])
            ) > 0
        ]
        output[f"z_{z:g}"] = {
            **trade_summary(selected),
            "selection": "component mean probability - z*component std > all-in cost",
        }
    return output


def main() -> int:
    args = parse_args()
    trades = {
        (row["site"], row["kind"], row["date"]): row
        for row in read_csv(args.trade_csv)
    }
    output_rows = []
    coverage = {}

    for site in LOCATIONS:
        for kind in ("high", "low"):
            records, lane_coverage = attach_execution_quotes(
                quote_records(args.quote_dir / f"{site}-{kind}.json"),
                load_lane_index(args.microstructure_index_dir, site, kind),
                kind=kind,
                fallback="quote-cache",
            )
            model_events = {}
            for model in MODELS:
                validation = load_predictions(
                    args.prediction_dir / site / kind / "validation_predictions.csv",
                    model,
                    site,
                    kind,
                )
                test = load_predictions(
                    args.prediction_dir / site / kind / "test_predictions.csv",
                    model,
                    site,
                    kind,
                )
                calibrator = make_calibrator(args.calibrator, seed=args.seed)
                calibrator.fit(validation)
                model_events[model] = {
                    event["row"].date: event
                    for event in build_events(test, calibrator, records)
                }

            lane_trades = 0
            for (trade_site, trade_kind, date), trade in trades.items():
                if (trade_site, trade_kind) != (site, kind):
                    continue
                if any(date not in model_events[model] for model in MODELS):
                    continue
                events = {model: model_events[model][date] for model in MODELS}
                ticker = trade["ticker"]
                reference = events["current_blend"]
                if ticker not in reference["market_probabilities"]:
                    continue
                centers = bucket_representatives(reference["records"])
                market_probability = float(reference["market_probabilities"][ticker])
                market_temp_proxy = probability_mean(
                    reference["market_probabilities"], centers,
                )
                component_probabilities = np.asarray([
                    events[model]["model_probabilities"][ticker]
                    for model in COMPONENTS
                ], dtype=float)
                component_distribution_means = np.asarray([
                    events[model]["distribution_mean_f"] for model in COMPONENTS
                ], dtype=float)
                component_distribution_sigmas = np.asarray([
                    events[model]["distribution_sigma_f"] for model in COMPONENTS
                ], dtype=float)
                mixture_mean = float(component_distribution_means.mean())
                mixture_variance = float(np.mean(
                    np.square(component_distribution_sigmas)
                    + np.square(component_distribution_means)
                ) - mixture_mean ** 2)
                row = {
                    "date": date,
                    "site": site,
                    "kind": kind,
                    "ticker": ticker,
                    "market_probability": market_probability,
                    "market_temp_proxy_f": market_temp_proxy,
                    "component_probability_mean": float(component_probabilities.mean()),
                    "component_probability_std": float(component_probabilities.std()),
                    "component_probability_range": float(np.ptp(component_probabilities)),
                    "component_distribution_mean_std_f": float(
                        component_distribution_means.std()
                    ),
                    "component_mixture_predictive_sigma_f": float(
                        np.sqrt(max(0.0, mixture_variance))
                    ),
                    "component_consensus_market_diff": (
                        float(component_probabilities.mean()) - market_probability
                    ),
                    "actual_f": float(reference["row"].actual),
                    "weather_ensemble_f": float(reference["row"].baseline),
                    "price": float(trade["price"]),
                    "execution_price": float(trade["execution_price"]),
                    "fee": float(trade["fee"]),
                    "capital_deployed": float(trade["capital_deployed"]),
                    "outcome": trade["outcome"],
                    "pnl": float(trade["pnl"]),
                    "quote_source": trade["quote_source"],
                    "quote_age_seconds": int(trade["quote_age_seconds"]),
                }
                for model, event in events.items():
                    probability = float(event["model_probabilities"][ticker])
                    model_temp_proxy = probability_mean(
                        event["model_probabilities"], centers,
                    )
                    point = float(event["row"].prediction)
                    row.update({
                        f"{model}_probability": probability,
                        f"{model}_market_diff": probability - market_probability,
                        f"{model}_temp_proxy_f": model_temp_proxy,
                        f"{model}_market_temp_proxy_diff_f": (
                            model_temp_proxy - market_temp_proxy
                        ),
                        f"{model}_point_forecast_f": point,
                        f"{model}_weather_baseline_diff_f": (
                            point - float(event["row"].baseline)
                        ),
                        f"{model}_point_error_f": point - float(event["row"].actual),
                    })
                output_rows.append(row)
                lane_trades += 1
            coverage[f"{site}/{kind}"] = {
                **lane_coverage,
                "purchases_aligned_across_all_models": lane_trades,
            }

    output_rows.sort(key=lambda row: (row["date"], row["site"], row["kind"]))
    if not output_rows:
        raise ValueError("no purchases aligned across models")
    atomic_csv(args.output_dir / "purchase_comparison.csv", output_rows)

    summary = {
        "methodology": {
            "period": "2026 test purchases",
            "purchase_selection": "current_blend highest-probability YES bucket",
            "probability_calibration": (
                f"{args.calibrator} fitted separately per model/site/kind on 2025"
            ),
            "market_probability": (
                "normalized midpoint of YES bid and YES ask across the complete "
                "mutually exclusive market curve at the execution quote snapshot"
            ),
            "temperature_proxy": (
                "expected ordered bucket center; open tails are assigned one median "
                "bucket step beyond the nearest finite bucket"
            ),
            "confidence_warning": (
                "confidence filters are descriptive post-hoc 2026 diagnostics, not "
                "a deployable threshold selection"
            ),
        },
        "purchases": len(output_rows),
        "models": {
            model: {
                "overall": model_summary(output_rows, model),
                "by_kind": {
                    kind: model_summary(
                        [row for row in output_rows if row["kind"] == kind], model,
                    )
                    for kind in ("high", "low")
                },
            }
            for model in MODELS
        },
        "ensemble_spread": {
            "purchased_contract_probability_std": grouped_spread_summary(
                output_rows, "component_probability_std",
            ),
            "component_distribution_mean_std_f": grouped_spread_summary(
                output_rows, "component_distribution_mean_std_f",
            ),
            "mixture_predictive_sigma_f": grouped_spread_summary(
                output_rows, "component_mixture_predictive_sigma_f",
            ),
        },
        "purchased_contract_market_probability_score": market_probability_score(
            output_rows
        ),
        "confidence_lower_bound_filters": confidence_filters(output_rows),
        "all_purchases_trade_performance": trade_summary(output_rows),
        "coverage": coverage,
    }
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
