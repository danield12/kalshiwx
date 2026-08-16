#!/usr/bin/env python3
"""Download selected NBM GRIB messages without retaining complete CONUS files."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshiwx.nbm_patch_cycle import NBM_PATCH_INDEX_PATTERNS
from kalshiwx.supplemental import (
    download_indexed_grib, download_nbm, parse_integer_ranges, parse_utc,
)


DEFAULT_MATCHES = NBM_PATCH_INDEX_PATTERNS


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True)
    parser.add_argument("--forecast-hours", action="append", default=["1"])
    parser.add_argument("--match", action="append", help="regex matched against index descriptions")
    parser.add_argument("--domain", default="co")
    parser.add_argument("--group", default="core")
    parser.add_argument("--output-dir", type=Path, default=Path("data/supplemental/nbm-selected"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/supplemental/nbm-index"))
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    initialized = parse_utc(args.init)
    hours = parse_integer_ranges(args.forecast_hours)
    indexes = download_nbm(
        initialized, hours, args.index_dir, domain=args.domain, group=args.group,
        indexes_only=True, refresh=args.refresh,
    )
    assets = []
    for hour, index in zip(hours, indexes, strict=True):
        name = f"blend.t{initialized:%H}z.{args.group}.f{hour:03d}.{args.domain}.selected.grib2"
        destination = args.output_dir / f"blend.{initialized:%Y%m%d}" / f"{initialized:%H}" / args.group / name
        assets.append(download_indexed_grib(index, destination, args.match or DEFAULT_MATCHES,
                                            refresh=args.refresh))
    print(json.dumps([asdict(asset) for asset in assets], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
