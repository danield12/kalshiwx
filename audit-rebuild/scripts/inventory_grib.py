#!/usr/bin/env python3
"""Print the field inventory of a GRIB2 file as JSON."""

import argparse
import json
from pathlib import Path

from kalshiwx.grib import inventory_grib


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps([item.as_dict() for item in inventory_grib(args.path)], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

