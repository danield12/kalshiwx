#!/usr/bin/env python3
"""Select early-exit rules on 2024, then evaluate the winner on locked 2025+."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import pyarrow.parquet as pq

from kalshiwx.dynamic_exit import (
    default_policy_grid,
    load_asos_observations,
    simulate_exit,
    summarize_exits,
    weather_states,
)
from kalshiwx.kalshi_backtest_data import parse_time


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path("artifacts/experiments/all-site-matrix-v1"),
    )
    parser.add_argument("--validation-trades", type=Path)
    parser.add_argument("--test-trades", type=Path)
    parser.add_argument(
        "--full-market-dir",
        type=Path,
        default=Path("data/kalshi/microstructure-full"),
    )
    parser.add_argument(
        "--asos-dir",
        type=Path,
        default=Path("data/features/nearby_asos"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/experiments/dynamic-exit-v1"),
    )
    parser.add_argument("--exit-slippage-dollars", type=float, default=0.01)
    parser.add_argument("--asos-latency-minutes", type=int, default=10)
    parser.add_argument("--temperature-trend-minutes", type=int, default=60)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Evaluate available cases; default refuses biased partial archives",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def atomic_json(path: Path, payload: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    fields = list(rows[0]) if rows else ["date", "site", "kind", "ticker"]
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def load_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def parquet_path(root: Path, record: dict) -> Path:
    path = Path(str(record["path"]))
    return path if path.is_absolute() else root / path


def prepare_cases(
    trades: list[dict],
    *,
    full_market_dir: Path,
    asos_dir: Path,
    asos_latency_minutes: int,
    trend_minutes: int,
) -> tuple[list[tuple[dict, list[dict], dict]], list[dict]]:
    cases = []
    missing = []
    manifest_cache = {}
    observation_cache = {}
    for trade in trades:
        site, kind, value = trade["site"], trade["kind"], trade["date"]
        key = (site, kind)
        manifest_path = full_market_dir / site / kind / "manifest.json"
        if key not in manifest_cache:
            try:
                manifest_cache[key] = json.loads(manifest_path.read_text())
            except (OSError, json.JSONDecodeError) as error:
                manifest_cache[key] = None
                missing.append({
                    "date": value,
                    "site": site,
                    "kind": kind,
                    "ticker": trade["ticker"],
                    "reason": f"missing or invalid manifest: {error}",
                })
                continue
        manifest = manifest_cache[key]
        if manifest is None:
            missing.append({
                "date": value,
                "site": site,
                "kind": kind,
                "ticker": trade["ticker"],
                "reason": "lane manifest unavailable",
            })
            continue
        partition = manifest.get("dates", {}).get(value)
        window = (partition or {}).get("market_windows", {}).get(trade["ticker"])
        if partition is None or window is None:
            missing.append({
                "date": value,
                "site": site,
                "kind": kind,
                "ticker": trade["ticker"],
                "reason": "full market partition/window not downloaded",
            })
            continue
        path = parquet_path(full_market_dir, partition["candles"])
        try:
            table = pq.read_table(
                path,
                filters=[("ticker", "=", trade["ticker"])],
                columns=[
                    "ticker",
                    "end_period_ts",
                    "yes_bid_close",
                    "yes_ask_close",
                    "strike_type",
                    "floor_strike",
                    "cap_strike",
                ],
            )
            candles = table.to_pylist()
        except (OSError, ValueError) as error:
            missing.append({
                "date": value,
                "site": site,
                "kind": kind,
                "ticker": trade["ticker"],
                "reason": f"cannot read candle partition: {error}",
            })
            continue
        entry_ts = int(trade["snapshot_ts"])
        end_ts = int(parse_time(window["window_end"]).timestamp())
        observation_key = (site, value, entry_ts, end_ts)
        if observation_key not in observation_cache:
            observation_cache[observation_key] = load_asos_observations(
                asos_dir,
                site=site,
                target_date=value,
                start_ts=entry_ts,
                end_ts=end_ts,
            )
        observations = observation_cache[observation_key]
        if not observations:
            missing.append({
                "date": value,
                "site": site,
                "kind": kind,
                "ticker": trade["ticker"],
                "reason": "no settlement-station ASOS temperatures",
            })
            continue
        timestamps = [entry_ts, *(int(row["end_period_ts"]) for row in candles)]
        states = weather_states(
            observations,
            timestamps,
            site=site,
            target_date=value,
            kind=kind,
            latency_minutes=asos_latency_minutes,
            trend_minutes=trend_minutes,
        )
        cases.append((trade, candles, states))
    return cases, missing


def replay(cases, policy, args, seed: int) -> tuple[list[dict], dict]:
    rows = [
        simulate_exit(
            trade,
            candles,
            policy,
            weather_by_ts=states,
            exit_slippage_per_contract=args.exit_slippage_dollars,
        )
        for trade, candles, states in cases
    ]
    return rows, summarize_exits(rows, seed=seed)


def main() -> int:
    args = parse_args()
    validation_path = args.validation_trades or (
        args.experiment_dir / "winning-validation-trades.csv"
    )
    test_path = args.test_trades or args.experiment_dir / "winning-test-trades.csv"
    if args.exit_slippage_dollars < 0 or args.asos_latency_minutes < 0:
        raise SystemExit("slippage and ASOS latency must be non-negative")
    if args.temperature_trend_minutes < 1:
        raise SystemExit("temperature trend window must be positive")
    if not validation_path.is_file():
        raise SystemExit(
            f"missing {validation_path}; rerun scripts/run_experiment_matrix.py "
            "with the updated pipeline to write validation entry trades",
        )
    if not test_path.is_file():
        raise SystemExit(f"missing locked test trades: {test_path}")
    validation = load_csv(validation_path)
    test = load_csv(test_path)
    if not validation or not test:
        raise SystemExit("validation and locked test trade files must both be non-empty")
    if any(str(row["date"])[:4] != "2024" for row in validation):
        raise SystemExit("exit-policy validation input must contain only 2024 trades")
    if any(int(str(row["date"])[:4]) < 2025 for row in test):
        raise SystemExit("locked exit-policy test input must contain only 2025+ trades")

    validation_cases, validation_missing = prepare_cases(
        validation,
        full_market_dir=args.full_market_dir,
        asos_dir=args.asos_dir,
        asos_latency_minutes=args.asos_latency_minutes,
        trend_minutes=args.temperature_trend_minutes,
    )
    test_cases, test_missing = prepare_cases(
        test,
        full_market_dir=args.full_market_dir,
        asos_dir=args.asos_dir,
        asos_latency_minutes=args.asos_latency_minutes,
        trend_minutes=args.temperature_trend_minutes,
    )
    readiness = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ready": not validation_missing and not test_missing,
        "validation_trades": len(validation),
        "validation_cases": len(validation_cases),
        "test_trades": len(test),
        "test_cases": len(test_cases),
        "validation_missing": validation_missing,
        "test_missing": test_missing,
    }
    atomic_json(args.output_dir / "readiness.json", readiness)
    if not readiness["ready"] and not args.allow_incomplete:
        print(json.dumps(readiness, indent=2))
        print(
            "Full-market archive is not ready; downloads are resumable and no biased "
            "partial backtest was run.",
        )
        return 2

    rankings = []
    validation_rows_by_name = {}
    for index, policy in enumerate(default_policy_grid()):
        rows, summary = replay(validation_cases, policy, args, args.seed + index)
        validation_rows_by_name[policy.name] = rows
        rankings.append({"policy": policy.to_dict(), "validation": summary})
        print(
            f"[exit-validation] {index + 1} {policy.name} "
            f"net={summary['net_pnl_dollars']:.2f} "
            f"incremental={summary['incremental_pnl_dollars']:.2f} "
            f"exits={summary['early_exits']}",
            flush=True,
        )
    rankings.sort(
        key=lambda row: (
            row["validation"]["net_pnl_dollars"],
            -row["validation"]["early_exits"],
        ),
        reverse=True,
    )
    winner_record = rankings[0]
    winner = next(
        policy
        for policy in default_policy_grid()
        if policy.name == winner_record["policy"]["name"]
    )
    validation_rows = validation_rows_by_name[winner.name]
    test_rows, test_summary = replay(test_cases, winner, args, args.seed + 10_000)
    atomic_json(args.output_dir / "validation-policy-rankings.json", rankings)
    atomic_csv(args.output_dir / "winning-validation-exits.csv", validation_rows)
    atomic_csv(args.output_dir / "winning-test-exits.csv", test_rows)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "selection_policy": {
            "validation_year": 2024,
            "locked_test_years": "2025+",
            "test_evaluated_for": "validation-winning exit policy only",
            "objective": "validation net P&L after entry and exit fees/slippage",
        },
        "execution_assumptions": {
            "exit_price": "one-minute displayed candle close bid",
            "exit_slippage_per_contract": args.exit_slippage_dollars,
            "fees": "entry fee from experiment trade plus a separately rounded exit order fee",
            "depth": "one displayed price; historical full order-book depth is unavailable",
            "asos_report_latency_minutes": args.asos_latency_minutes,
            "temperature_trend_minutes": args.temperature_trend_minutes,
        },
        "winner": winner_record,
        "locked_test": test_summary,
        "readiness_file": str(args.output_dir / "readiness.json"),
        "test_trade_file": str(args.output_dir / "winning-test-exits.csv"),
        "warnings": [
            "Candle bids do not prove scalable depth or a fill for more than a small order.",
            "ASOS valid time is delayed before use to approximate live report availability.",
            "The weather probability is a transparent extreme constraint update, not a full intraday model rerun.",
        ],
    }
    atomic_json(args.output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
