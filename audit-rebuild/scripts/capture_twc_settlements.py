#!/usr/bin/env python3
"""Archive one The Weather Company Kalshi daily climate response."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

from kalshiwx.twc_settlements import capture_twc_primary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("data/twc-settlements"),
        help="append-only raw captures, manifest, and first-official labels",
    )
    parser.add_argument(
        "--capture-only",
        action="store_true",
        help="archive and parse without appending derived official labels",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = capture_twc_primary(
        args.date,
        args.archive_dir,
        write_labels=not args.capture_only,
    )
    print(json.dumps({
        "target_date": result.target_date,
        "captured_at": result.captured_at,
        "checksum_sha256": result.checksum_sha256,
        "raw_path": str(result.raw_path),
        "record_count": len(result.records),
        "official_record_count": sum(row.is_official for row in result.records),
        "new_first_official_labels": len(result.labels.accepted),
        "existing_first_official_labels": len(result.labels.already_recorded),
        "conflicting_later_official_values": len(result.labels.conflicts),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
