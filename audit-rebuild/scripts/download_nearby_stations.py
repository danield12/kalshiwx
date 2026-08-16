#!/usr/bin/env python3
"""Download Chicago-area ASOS observations used for spatial innovations."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from kalshiwx.supplemental import CHICAGO_NEARBY_STATIONS, download_nearby_stations, parse_utc


def station(value: str) -> tuple[str, str]:
    try:
        station_id, network = value.upper().split("=", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use STATION=NETWORK, for example ORD=IL_ASOS") from error
    if not station_id or not network:
        raise argparse.ArgumentTypeError("station and network must be non-empty")
    return station_id, network


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="inclusive UTC start")
    parser.add_argument("--end", required=True, help="exclusive UTC end")
    parser.add_argument("--station", action="append", type=station, dest="stations")
    parser.add_argument("--output", type=Path, required=True, help="destination CSV")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    stations = dict(args.stations) if args.stations else CHICAGO_NEARBY_STATIONS
    asset = download_nearby_stations(
        parse_utc(args.start), parse_utc(args.end), args.output,
        stations=stations, refresh=args.refresh,
    )
    print(json.dumps(asdict(asset), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
