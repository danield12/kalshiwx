#!/usr/bin/env python3
"""Repair failed ASOS dates in an existing historical-backfill checkpoint."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

from kalshiwx.asos_retry import retry_failed_asos


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state-path",
        type=Path,
        default=Path("data/backfill/2019-08-24-2026-07-12.json"),
    )
    parser.add_argument(
        "--date",
        action="append",
        type=date.fromisoformat,
        help="Restrict repairs to a failed YYYY-MM-DD/asos task; repeat as needed",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = retry_failed_asos(
        args.state_path,
        requested_dates=args.date or (),
        progress=lambda message: print(message, flush=True),
    )
    print(json.dumps(result, indent=2))
    return 1 if result["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
