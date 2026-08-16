#!/usr/bin/env python3
"""Extract selected GRIB fields into fine/context patches for Kalshi sites."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from kalshiwx.locations import LOCATIONS, get_location
from kalshiwx.patch_pipeline import (
    asset_provenance, combined_checksum, extract_grib_sequence, parse_patch_field,
)
from kalshiwx.patches import CONTEXT_PATCH_SPEC, FINE_PATCH_SPEC
from kalshiwx.supplemental import parse_utc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True,
                        help="GRIB file; repeat in increasing valid-time order")
    parser.add_argument("--field", action="append", required=True,
                        help="NAME=SHORT,LEVEL_TYPE,LEVEL,SCALE,OFFSET")
    parser.add_argument("--source", required=True, help="source identifier, for example nbm")
    parser.add_argument("--feature-block", default="surface")
    parser.add_argument("--issued-at", required=True)
    parser.add_argument("--available-at", help="override public availability for all inputs")
    parser.add_argument("--ingested-at", help="override local receipt time for all inputs")
    parser.add_argument("--site", action="append", help="repeat; defaults to all 20 sites")
    parser.add_argument("--patch", choices=("fine", "context", "both"), default="both")
    parser.add_argument("--method", choices=("nearest", "idw"), default="nearest")
    parser.add_argument("--max-distance-km", type=float, default=50)
    parser.add_argument("--extractor-version", default="grib-patches-v1")
    parser.add_argument("--output-root", type=Path, default=Path("data/features/patches"))
    parser.add_argument("--delete-input-after-success", action="store_true")
    args = parser.parse_args()

    fields = [parse_patch_field(value) for value in args.field]
    locations = ([get_location(value) for value in args.site]
                 if args.site else list(LOCATIONS.values()))
    specs = ((FINE_PATCH_SPEC, CONTEXT_PATCH_SPEC) if args.patch == "both" else
             (FINE_PATCH_SPEC,) if args.patch == "fine" else (CONTEXT_PATCH_SPEC,))
    provenance = [asset_provenance(path) for path in args.input]
    available = parse_utc(args.available_at) if args.available_at else max(item[0] for item in provenance)
    ingested = parse_utc(args.ingested_at) if args.ingested_at else max(item[1] for item in provenance)
    results = extract_grib_sequence(
        args.input, fields, locations, specs,
        source=args.source, feature_block=args.feature_block,
        issued_at=parse_utc(args.issued_at), available_at=available, ingested_at=ingested,
        source_checksum=combined_checksum(item[2] for item in provenance),
        output_root=args.output_root, extractor_version=args.extractor_version,
        method=args.method, max_distance_km=args.max_distance_km,
    )
    if args.delete_input_after_success:
        for path in args.input:
            path.unlink()
            path.with_suffix(path.suffix + ".metadata.json").unlink(missing_ok=True)
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

