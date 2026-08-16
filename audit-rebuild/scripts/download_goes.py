#!/usr/bin/env python3
"""Download timestamped GOES ABI products from NOAA's public S3 archive."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshiwx.supplemental import download_goes, parse_utc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="inclusive UTC start")
    parser.add_argument("--end", required=True, help="exclusive UTC end")
    parser.add_argument("--product", default="ABI-L2-ACMC", help="GOES product prefix")
    parser.add_argument("--satellite", type=int, choices=(16, 18, 19), default=19)
    parser.add_argument("--every-minutes", type=int, default=15, help="minimum spacing between scans")
    parser.add_argument("--output-dir", type=Path, default=Path("data/supplemental/goes"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assets = download_goes(
        args.product, parse_utc(args.start), parse_utc(args.end), args.output_dir,
        satellite=args.satellite, every_minutes=args.every_minutes, refresh=args.refresh,
    )
    print(json.dumps([asdict(asset) for asset in assets], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
