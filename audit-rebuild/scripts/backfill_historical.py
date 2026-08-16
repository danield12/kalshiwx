#!/usr/bin/env python3
"""Backfill compact weather features for all 20 Kalshi sites."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

from kalshiwx.historical_backfill import (
    HistoricalBackfillConfig, SUPPORTED_SOURCES, run_historical_backfill,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--state-path", type=Path)
    parser.add_argument(
        "--source", action="append", choices=SUPPORTED_SOURCES,
        help="Repeat to select sources; default: all (unavailable dates/limitations are recorded)",
    )
    parser.add_argument("--max-storage-gb", type=float, default=900.0)
    parser.add_argument("--reserve-free-gb", type=float, default=50.0)
    parser.add_argument("--goes-every-minutes", type=int, default=15)
    parser.add_argument("--stations-per-site", type=int, default=8)
    parser.add_argument("--station-radius-km", type=float, default=300.0)
    parser.add_argument("--refresh-station-catalog", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--download-workers", type=int, default=6,
        help="Concurrent NBM forecast-hour downloads (default: 6)",
    )
    parser.add_argument(
        "--nbm-task-workers", type=int, default=1,
        help="Concurrent independent NBM core/aux tasks per day (default: 1)",
    )
    parser.add_argument(
        "--guidance-download-workers", type=int, default=4,
        help="Concurrent NBM station-guidance downloads (default: 4)",
    )
    parser.add_argument(
        "--goes-download-workers", type=int, default=3,
        help="Concurrent GOES granule downloads per window (default: 3)",
    )
    parser.add_argument(
        "--ndfd-download-workers", type=int, default=2,
        help="Concurrent NDFD high/low lanes (default: 2)",
    )
    parser.add_argument("--max-days", type=int, help="Process only the first N days this run")
    parser.add_argument(
        "--resume-from-date", type=date.fromisoformat,
        help="Skip dates before YYYY-MM-DD in this invocation without changing checkpoint identity",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = HistoricalBackfillConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        data_root=args.data_root,
        state_path=args.state_path,
        sources=tuple(args.source or SUPPORTED_SOURCES),
        max_storage_gb=args.max_storage_gb,
        reserve_free_gb=args.reserve_free_gb,
        goes_every_minutes=args.goes_every_minutes,
        stations_per_site=args.stations_per_site,
        station_radius_km=args.station_radius_km,
        refresh_station_catalog=args.refresh_station_catalog,
        stop_on_error=args.stop_on_error,
        download_workers=args.download_workers,
        nbm_task_workers=args.nbm_task_workers,
        guidance_download_workers=args.guidance_download_workers,
        goes_download_workers=args.goes_download_workers,
        ndfd_download_workers=args.ndfd_download_workers,
        max_days=args.max_days,
        resume_from_date=args.resume_from_date,
        dry_run=args.dry_run,
    )
    state = run_historical_backfill(
        config, progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    tasks = state.get("tasks", {})
    counts: dict[str, int] = {}
    for task in tasks.values():
        status = str(task.get("status", "unknown"))
        counts[status] = counts.get(status, 0) + 1
    print(json.dumps({
        "status": state["status"],
        "state_path": str(config.state_path),
        "task_counts": counts,
        "estimated_compact_upper_bytes": state["estimated_compact_upper_bytes"],
        "storage_current": state.get("storage_current"),
        "storage_high_watermark_used_bytes": state["storage_high_watermark_used_bytes"],
    }, indent=2))
    return 1 if state["status"] == "complete_with_errors" else 0


if __name__ == "__main__":
    raise SystemExit(main())
