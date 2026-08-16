#!/usr/bin/env python3
"""Download current and historical fee metadata for cached Kalshi series."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from kalshiwx.kalshi_backtest_data import (
    add_public_request_arguments,
    configure_public_requests_from_args,
    public_request_telemetry,
    request_json,
)
from kalshiwx.kalshi_fee_schedule import SCHEMA_VERSION, atomic_json


MAX_WORKERS = 12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quote-dir",
        type=Path,
        default=Path("data/kalshi/backtest"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/kalshi/backtest/fee-schedules.json"),
    )
    parser.add_argument("--workers", type=int, default=6)
    add_public_request_arguments(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        raise SystemExit(f"--workers must be in [1, {MAX_WORKERS}]")
    if args.request_telemetry_path is None:
        args.request_telemetry_path = args.output.with_name(
            "fee-request-telemetry.json",
        )
    try:
        configure_public_requests_from_args(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    tickers = set()
    for path in sorted(args.quote_dir.glob("*-high.json")) + sorted(
        args.quote_dir.glob("*-low.json"),
    ):
        payload = json.loads(path.read_text(encoding="utf-8"))
        tickers.update(map(str, payload.get("series_tickers", ())))
    if not tickers:
        raise SystemExit(f"no cached series tickers found under {args.quote_dir}")

    def fetch(ticker):
        current = request_json(f"/series/{ticker}").get("series", {})
        changes = request_json(
            "/series/fee_changes",
            {"series_ticker": ticker, "show_historical": "true"},
        ).get("series_fee_change_arr", ())
        if str(current.get("ticker", ticker)) != ticker:
            raise ValueError(f"series identity mismatch for {ticker}")
        return ticker, {
            "current": {
                "fee_type": current.get("fee_type"),
                "fee_multiplier": current.get("fee_multiplier"),
                "last_updated_ts": current.get("last_updated_ts"),
            },
            "changes": sorted(
                changes,
                key=lambda value: (
                    str(value.get("scheduled_ts", "")),
                    str(value.get("id", "")),
                ),
            ),
        }

    with ThreadPoolExecutor(max_workers=min(args.workers, len(tickers))) as pool:
        values = list(pool.map(fetch, sorted(tickers)))
    payload = {
        "schema_version": SCHEMA_VERSION,
        "series": dict(values),
    }
    from datetime import datetime, timezone
    payload["generated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_json(args.output, payload)
    types = {}
    changes = 0
    for _ticker, value in values:
        key = (
            value["current"]["fee_type"],
            value["current"]["fee_multiplier"],
        )
        types[str(key)] = types.get(str(key), 0) + 1
        changes += len(value["changes"])
    print(json.dumps({
        "output": str(args.output),
        "series": len(values),
        "historical_changes": changes,
        "current_fee_types": types,
        "request_telemetry": public_request_telemetry(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
