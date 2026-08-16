#!/usr/bin/env python3
"""Compile the BUFKIT+CLI-only primary corpus in resumable chunks."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path
import sys

from kalshiwx.locations import LOCATIONS
from kalshiwx.streaming_primary import (
    PRIMARY_POLICY,
    StreamingPrimaryConfig,
    build_streaming_primary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, type=date.fromisoformat)
    parser.add_argument("--end-date", required=True, type=date.fromisoformat)
    parser.add_argument(
        "--output-root", type=Path, default=Path("data/streaming-primary-v2"),
    )
    parser.add_argument(
        "--transient-root", type=Path,
        default=Path("data/transient/streaming-primary-v2"),
    )
    parser.add_argument("--site", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--chunk-days", type=int, default=7)
    parser.add_argument("--download-workers", type=int, default=2)
    parser.add_argument("--archive-workers", type=int, default=4)
    parser.add_argument("--compact-workers", type=int, default=1)
    parser.add_argument("--max-storage-gb", type=float, default=900.0)
    parser.add_argument("--reserve-free-gb", type=float, default=50.0)
    parser.add_argument("--max-chunks", type=int)
    parser.add_argument("--keep-transient", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = StreamingPrimaryConfig(
        args.start_date,
        args.end_date,
        output_root=args.output_root,
        transient_root=args.transient_root,
        locations=tuple(LOCATIONS[name] for name in (args.site or LOCATIONS)),
        chunk_days=args.chunk_days,
        download_workers=args.download_workers,
        archive_workers=args.archive_workers,
        compact_workers=args.compact_workers,
        keep_transient=args.keep_transient,
        max_chunks=args.max_chunks,
        max_storage_gb=args.max_storage_gb,
        reserve_free_gb=args.reserve_free_gb,
    )
    plan = {
        "schema_version": config.identity()["schema_version"],
        "identity_hash": config.identity_hash,
        "primary_policy": PRIMARY_POLICY,
        "sites": [location.slug for location in config.locations],
        "start_date": config.start_date.isoformat(),
        "end_date": config.end_date.isoformat(),
        "chunk_days": config.chunk_days,
        "download_workers": config.download_workers,
        "archive_workers": config.archive_workers,
        "reserve_free_gb": config.reserve_free_gb,
        "planned_chunks": len(config.chunks()),
        "live_orders": False,
    }
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return 0
    result = build_streaming_primary(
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
