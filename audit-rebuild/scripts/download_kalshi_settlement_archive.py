#!/usr/bin/env python3
"""Archive raw public Kalshi market pages and exact weather settlements."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

from kalshiwx.finalized_market_archive import (
    build_finalized_market_archive,
    temperature_series_registry,
    verify_finalized_market_archive,
)
from kalshiwx.kalshi_backtest_data import (
    add_public_request_arguments,
    configure_public_requests_from_args,
    public_request_telemetry,
)


def parse_args() -> argparse.Namespace:
    registry = temperature_series_registry()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("data/kalshi/finalized-market-archive"),
    )
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--series", action="append", choices=tuple(registry),
        help="Bounded diagnostic subset; omit to archive every registered alias",
    )
    parser.add_argument(
        "--verify-only", action="store_true",
        help="Verify an existing complete manifest without any network request",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the frozen public-only acquisition identity without fetching",
    )
    add_public_request_arguments(parser)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.end_date < args.start_date:
        raise SystemExit("--end-date must not precede --start-date")
    registry = temperature_series_registry()
    if args.series:
        registry = {series: registry[series] for series in sorted(set(args.series))}
    manifest_path = args.output_dir / "manifest.json"
    if args.verify_only:
        payload = verify_finalized_market_archive(
            manifest_path, require_full=not bool(args.series),
        )
        print(json.dumps({
            "verified": True,
            "manifest": str(manifest_path),
            "series_count": payload["series_count"],
            "event_count": payload["event_count"],
            "exact_lane_date_count": payload["exact_lane_date_count"],
        }, indent=2, sort_keys=True))
        return 0
    if args.dry_run:
        print(json.dumps({
            "dry_run": True,
            "public_get_only": True,
            "live_orders": False,
            "output_dir": str(args.output_dir),
            "start_date": args.start_date.isoformat(),
            "end_date": args.end_date.isoformat(),
            "series_registry": {
                series: {"location": lane[0], "kind": lane[1]}
                for series, lane in registry.items()
            },
        }, indent=2, sort_keys=True))
        return 0
    if args.request_telemetry_path is None:
        args.request_telemetry_path = args.output_dir / "request-telemetry.json"
    try:
        configure_public_requests_from_args(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    payload = build_finalized_market_archive(
        output_root=args.output_dir,
        start_date=args.start_date,
        end_date=args.end_date,
        registry=registry,
        progress=lambda message: print(message, flush=True),
    )
    verify_finalized_market_archive(
        manifest_path, require_full=not bool(args.series),
    )
    print(json.dumps({
        "manifest": str(manifest_path),
        "series_count": payload["series_count"],
        "event_count": payload["event_count"],
        "exact_event_count": payload["exact_event_count"],
        "exact_lane_date_count": payload["exact_lane_date_count"],
        "partial_exact_lane_date_count": payload["partial_exact_lane_date_count"],
        "unavailable_lane_date_count": payload["unavailable_lane_date_count"],
        "request_telemetry": public_request_telemetry(),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
