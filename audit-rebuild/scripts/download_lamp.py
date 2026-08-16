#!/usr/bin/env python3
"""Download raw NOAA GLMP/LAMP CONUS forecast-element GRIB2 files."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshiwx.supplemental import download_lamp, parse_utc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, help="GLMP cycle, for example 2026-07-15T13:30Z")
    parser.add_argument(
        "--element", action="append", dest="elements",
        help="GLMP element such as t, td, sky, wdir, wspd, or wgst; repeat as needed",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/supplemental/lamp"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    assets = download_lamp(
        parse_utc(args.init), args.elements or ["t"], args.output_dir, refresh=args.refresh,
    )
    print(json.dumps([asdict(asset) for asset in assets], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
