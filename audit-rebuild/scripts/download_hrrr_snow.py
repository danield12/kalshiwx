#!/usr/bin/env python3
"""Backfill compact, point-in-time HRRR snow-depth patches."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import sys

from kalshiwx.hrrr_snow import (
    HRRR_SNOW_PATCH_SPECS,
    HrrrSnowBackfillConfig,
    estimated_compact_bytes,
    run_hrrr_snow_backfill,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.supplemental import parse_integer_ranges


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--state-path", type=Path)
    parser.add_argument(
        "--lane",
        action="append",
        choices=("high", "low"),
        help="Repeat to select lanes; default: high and low",
    )
    parser.add_argument(
        "--site",
        action="append",
        choices=tuple(LOCATIONS),
        help="Repeat to select sites; default: all 20 sites",
    )
    parser.add_argument(
        "--forecast-hours",
        action="append",
        help="Repeat or use ranges, for example --forecast-hours 0-18; default: 0-18",
    )
    parser.add_argument(
        "--patch",
        choices=("fine", "context", "both"),
        default="both",
        help="Spatial snow grids to retain (default: both)",
    )
    parser.add_argument(
        "--availability-lag-minutes",
        type=int,
        default=105,
        help=(
            "Conservative archive-replay publication latency after HRRR "
            "initialization (default: 105)"
        ),
    )
    parser.add_argument(
        "--download-workers",
        type=int,
        default=6,
        help="Concurrent index/message downloads within a cycle (default: 6)",
    )
    parser.add_argument("--max-storage-gb", type=float, default=900.0)
    parser.add_argument("--reserve-free-gb", type=float, default=50.0)
    parser.add_argument(
        "--keep-transient-gribs",
        action="store_true",
        help="Retain selected GRIB messages and indexes after verified extraction",
    )
    parser.add_argument("--refresh-downloads", action="store_true")
    parser.add_argument("--stop-on-error", action="store_true")
    parser.add_argument(
        "--max-days",
        type=int,
        help="Process only the first N dates in this invocation",
    )
    parser.add_argument(
        "--resume-from-date",
        type=date.fromisoformat,
        help=(
            "Skip earlier dates in this invocation without changing checkpoint "
            "identity"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and write a plan/checkpoint without downloading",
    )
    return parser.parse_args(argv)


def _patch_specs(choice: str):
    if choice == "both":
        return HRRR_SNOW_PATCH_SPECS
    name = f"snow-{choice}"
    return tuple(
        spec for spec in HRRR_SNOW_PATCH_SPECS
        if spec.name == name
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hours = tuple(
        parse_integer_ranges(args.forecast_hours or ("0-18",))
    )
    config = HrrrSnowBackfillConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        data_root=args.data_root,
        state_path=args.state_path,
        lanes=tuple(args.lane or ("low", "high")),
        locations=tuple(
            LOCATIONS[slug] for slug in (args.site or tuple(LOCATIONS))
        ),
        forecast_hours=hours,
        patch_specs=_patch_specs(args.patch),
        availability_lag_minutes=args.availability_lag_minutes,
        download_workers=args.download_workers,
        max_storage_gb=args.max_storage_gb,
        reserve_free_gb=args.reserve_free_gb,
        delete_transient_gribs=not args.keep_transient_gribs,
        refresh_downloads=args.refresh_downloads,
        stop_on_error=args.stop_on_error,
        max_days=args.max_days,
        resume_from_date=args.resume_from_date,
        dry_run=args.dry_run,
    )
    estimate = estimated_compact_bytes(config)
    print(
        f"[plan] dates={args.start_date}..{args.end_date} "
        f"lanes={','.join(config.lanes)} sites={len(config.locations)} "
        f"hours={len(config.forecast_hours)} patches={len(config.patch_specs)} "
        f"compact_estimate={estimate / 1_000_000_000:.2f} GB",
        file=sys.stderr,
        flush=True,
    )
    state = run_hrrr_snow_backfill(
        config,
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    counts = Counter(
        str(task.get("status", "unknown"))
        for task in state.get("tasks", {}).values()
    )
    print(json.dumps({
        "status": state["status"],
        "state_path": str(config.state_path),
        "task_counts": dict(sorted(counts.items())),
        "estimated_compact_bytes": estimate,
        "storage": state.get("storage"),
    }, indent=2))
    return 1 if state["status"] == "complete_with_errors" else 0


if __name__ == "__main__":
    raise SystemExit(main())
