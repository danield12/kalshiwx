#!/usr/bin/env python3
"""Download resumable Kalshi one-minute candles and public trades."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path

from kalshiwx.kalshi_backtest_data import (
    add_public_request_arguments,
    configure_public_requests_from_args,
    public_request_telemetry,
)
from kalshiwx.kalshi_microstructure import (
    WINDOW_FIXED,
    WINDOW_MARKET_LIFETIME,
    download_lane,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.storage_budget import StorageBudget


MAX_MARKET_WORKERS = 12
MAX_DATE_WORKERS = 4
MAX_TOTAL_INFLIGHT = 48


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quote-dir",
        type=Path,
        default=Path("data/kalshi/backtest"),
        help="Existing decision-quote caches used for series identities",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/kalshi/microstructure"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--hours-before", type=int, default=6)
    parser.add_argument("--hours-after", type=int, default=2)
    parser.add_argument(
        "--window-mode",
        choices=(WINDOW_FIXED, WINDOW_MARKET_LIFETIME),
        default=WINDOW_FIXED,
        help="Use the legacy decision slice or each market's complete tradable lifetime",
    )
    parser.add_argument("--max-storage-gb", type=float, default=900.0)
    parser.add_argument("--reserve-free-gb", type=float, default=50.0)
    parser.add_argument("--market-workers", type=int, default=6)
    parser.add_argument(
        "--date-workers",
        type=int,
        default=1,
        help="Concurrent target dates; each may use --market-workers requests",
    )
    parser.add_argument("--checkpoint-dates", type=int, default=1)
    parser.add_argument(
        "--max-dates",
        type=int,
        help="Maximum new dates per selected location/target in this run",
    )
    parser.add_argument(
        "--newest-first",
        action="store_true",
        help="Fill recent missing dates first (resume remains manifest-driven)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rewrite selected dates even if their manifest entries are complete",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate selections and quote-cache identities without network requests",
    )
    add_public_request_arguments(parser)
    return parser.parse_args()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def quote_series(path: Path, location: str, kind: str) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual = (payload.get("location"), payload.get("kind"))
    if actual != (location, kind):
        raise ValueError(
            f"{path} identity is {actual}, expected {(location, kind)}",
        )
    tickers = sorted(set(payload.get("series_tickers", ())))
    if not tickers:
        raise ValueError(f"{path} contains no series tickers")
    return tickers


def main() -> int:
    args = parse_args()
    if args.start_date and args.end_date and args.start_date > args.end_date:
        raise SystemExit("--start-date must not be after --end-date")
    positive = (
        args.market_workers,
        args.date_workers,
        args.checkpoint_dates,
        args.max_dates if args.max_dates is not None else 1,
    )
    if min(positive) < 1 or min(args.hours_before, args.hours_after) < 0:
        raise SystemExit("worker/checkpoint/date counts must be positive; hours non-negative")
    if (
        args.market_workers > MAX_MARKET_WORKERS
        or args.date_workers > MAX_DATE_WORKERS
        or args.market_workers * args.date_workers > MAX_TOTAL_INFLIGHT
    ):
        raise SystemExit(
            f"worker caps are markets<={MAX_MARKET_WORKERS}, "
            f"dates<={MAX_DATE_WORKERS}, product<={MAX_TOTAL_INFLIGHT}",
        )
    if args.request_telemetry_path is None:
        args.request_telemetry_path = (
            args.output_dir / "microstructure-request-telemetry.json"
        )
    try:
        configure_public_requests_from_args(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    locations = set(args.location or LOCATIONS)
    kinds = {"high", "low"} if args.target == "both" else {args.target}
    lanes = []
    for location in LOCATIONS:
        for kind in ("high", "low"):
            if location not in locations or kind not in kinds:
                continue
            quote_path = args.quote_dir / f"{location}-{kind}.json"
            if not quote_path.is_file():
                raise SystemExit(f"missing quote cache: {quote_path}")
            try:
                tickers = quote_series(quote_path, location, kind)
            except (OSError, json.JSONDecodeError, ValueError) as error:
                raise SystemExit(str(error)) from error
            lanes.append((location, kind, tickers))

    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "output_dir": str(args.output_dir),
            "window_mode": args.window_mode,
            "lanes": [
                {
                    "location": location,
                    "kind": kind,
                    "series_tickers": tickers,
                }
                for location, kind, tickers in lanes
            ],
        }, indent=2))
        return 0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    budget = StorageBudget(
        args.output_dir,
        max_storage_gb=args.max_storage_gb,
        reserve_free_gb=args.reserve_free_gb,
    )
    summary_path = args.output_dir / "summary.json"
    summaries = []
    for location, kind, tickers in lanes:
        summary = download_lane(
            location=location,
            kind=kind,
            series_tickers=tickers,
            root=args.output_dir,
            start_date=args.start_date,
            end_date=args.end_date,
            hours_before=args.hours_before,
            hours_after=args.hours_after,
            window_mode=args.window_mode,
            market_workers=args.market_workers,
            date_workers=args.date_workers,
            checkpoint_dates=args.checkpoint_dates,
            max_dates=args.max_dates,
            newest_first=args.newest_first,
            force=args.force,
            progress=lambda message: print(message, flush=True),
            storage_budget=budget,
        )
        summary["request_telemetry"] = public_request_telemetry()
        summaries.append(summary)
        atomic_json(summary_path, {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "complete": len(summaries) == len(lanes),
            "selected_lanes": len(lanes),
            "lanes": summaries,
        })
        print(json.dumps({
            "event": "kalshi_public_get_telemetry",
            "stage": "microstructure",
            "location": location,
            "kind": kind,
            "metrics": summary["request_telemetry"],
        }, sort_keys=True), flush=True)
        print(json.dumps(summary, sort_keys=True), flush=True)
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
