#!/usr/bin/env python3
"""Capture current operational CONUS NDFD GRIB2 files with receipt metadata."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshiwx.supplemental import download_ndfd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--element", action="append", dest="elements",
        help="NDFD element such as maxt, mint, temp, td, sky, wdir, wspd, qpf, or pop12",
    )
    parser.add_argument(
        "--period", action="append", dest="periods",
        help="valid-period group such as VP.001-003 (repeat as needed)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/supplemental/ndfd"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assets = download_ndfd(
        args.elements or ["maxt", "mint", "temp"], args.output_dir,
        periods=args.periods or ["VP.001-003"], refresh=args.refresh,
    )
    print(json.dumps([asdict(asset) for asset in assets], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
