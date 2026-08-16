#!/usr/bin/env python3
"""Compile the BUFKIT/ASOS/CLI backbone in bounded, resumable chunks."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

from kalshiwx.locations import LOCATIONS
from kalshiwx.streaming_core import (
    StreamingCoreConfig, build_streaming_core, empirical_storage_plan,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, type=date.fromisoformat)
    parser.add_argument("--end-date", required=True, type=date.fromisoformat)
    parser.add_argument("--output-root", type=Path, default=Path("data/streaming-core-v1"))
    parser.add_argument(
        "--transient-root", type=Path,
        default=Path("data/transient/streaming-core-v1"),
    )
    parser.add_argument("--site", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--chunk-days", type=int, default=7)
    parser.add_argument("--download-workers", type=int, default=4)
    parser.add_argument("--archive-workers", type=int, default=12)
    parser.add_argument("--max-storage-gb", type=float, default=900.0)
    parser.add_argument("--reserve-free-gb", type=float, default=50.0)
    parser.add_argument(
        "--retry-incomplete-attempts", type=int, default=3,
        help="Targeted attempts for transient/indeterminate incomplete site-dates (default: 3)",
    )
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    parser.add_argument("--retry-download-workers", type=int, default=1)
    parser.add_argument("--retry-archive-workers", type=int, default=4)
    parser.add_argument(
        "--upgrade-legacy-v1", action="store_true",
        help=(
            "Reject with guidance: direct compact V1-to-V3 promotion cannot prove "
            "temperature-decoder provenance"
        ),
    )
    parser.add_argument(
        "--upgrade-legacy-v2", action="store_true",
        help=(
            "Atomically preserve V2 outputs, mark all V2 compact chunks for "
            "reacquisition, and adopt only checksum-valid retained raw/SQLite"
        ),
    )
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument(
        "--allow-missing", action="store_true",
        help="Compact complete samples while recording every missing site/date; strict by default",
    )
    parser.add_argument(
        "--keep-transient", action="store_true",
        help="Keep verified raw/SQLite chunks for debugging instead of deleting them",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the chunk/storage plan without downloading anything",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = StreamingCoreConfig(
        start_date=args.start_date,
        end_date=args.end_date,
        output_root=args.output_root,
        transient_root=args.transient_root,
        locations=tuple(LOCATIONS[value] for value in (args.site or LOCATIONS)),
        chunk_days=args.chunk_days,
        download_workers=args.download_workers,
        archive_workers=args.archive_workers,
        allow_missing=args.allow_missing,
        keep_transient=args.keep_transient,
        max_chunks=args.max_chunks,
        max_storage_gb=args.max_storage_gb,
        reserve_free_gb=args.reserve_free_gb,
        retry_incomplete_attempts=args.retry_incomplete_attempts,
        retry_backoff_seconds=args.retry_backoff_seconds,
        retry_download_workers=args.retry_download_workers,
        retry_archive_workers=args.retry_archive_workers,
        upgrade_legacy_v1=args.upgrade_legacy_v1,
        upgrade_legacy_v2=args.upgrade_legacy_v2,
    )
    plan = {
        "identity_hash": config.identity_hash,
        "start_date": config.start_date.isoformat(),
        "end_date": config.end_date.isoformat(),
        "sites": [item.slug for item in config.locations],
        "chunk_days": config.chunk_days,
        "max_storage_gb": config.max_storage_gb,
        "reserve_free_gb": config.reserve_free_gb,
        "retry_incomplete_attempts": config.retry_incomplete_attempts,
        "retry_backoff_seconds": config.retry_backoff_seconds,
        "retry_download_workers": config.retry_download_workers,
        "retry_archive_workers": config.retry_archive_workers,
        "schema_version": config.identity()["schema_version"],
        "observation_missingness_policy": config.identity()[
            "observation_missingness_policy"
        ],
        "observation_temperature_source_policy": config.identity()[
            "observation_temperature_source_policy"
        ],
        "planned_chunks": [
            {"chunk_id": item.chunk_id, "start": item.start.isoformat(), "end": item.end.isoformat()}
            for item in config.chunks()
        ],
        "storage": empirical_storage_plan(config),
        "historical_archive_replay": True,
        "live_orders": False,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0
    print(json.dumps(plan, indent=2), flush=True)
    result = build_streaming_core(
        config,
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    print(json.dumps({
        "status": result["status"],
        "manifest": str(config.manifest_path),
        "completed_chunks": result["completed_chunks"],
        "planned_chunks": result["planned_chunks"],
    }, indent=2))
    return 0 if result["status"] in {"complete", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
