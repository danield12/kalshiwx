#!/usr/bin/env python3
"""Download raw NOAA National Blend of Models GRIB2 products."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshiwx.supplemental import download_nbm, parse_integer_ranges, parse_utc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, help="NBM cycle, for example 2026-07-15T12:00Z")
    parser.add_argument(
        "--forecast-hours", action="append", default=["1"],
        help="repeat or use ranges, for example --forecast-hours 1-18",
    )
    parser.add_argument("--domain", default="co", help="NBM domain code (default: co, CONUS)")
    parser.add_argument("--group", default="core", help="NBM product group (default: core)")
    parser.add_argument("--indexes-only", action="store_true", help="download small GRIB index files only")
    parser.add_argument("--output-dir", type=Path, default=Path("data/supplemental/nbm"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assets = download_nbm(
        parse_utc(args.init), parse_integer_ranges(args.forecast_hours), args.output_dir,
        domain=args.domain, group=args.group, indexes_only=args.indexes_only, refresh=args.refresh,
    )
    print(json.dumps([asdict(asset) for asset in assets], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
