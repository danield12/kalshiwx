#!/usr/bin/env python3
"""Build one fixed NBM fine/context patch sequence from byte-range messages."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from kalshiwx.locations import LOCATIONS, get_location
from kalshiwx.nbm_patch_cycle import NbmPatchCycleConfig, run_nbm_patch_cycle
from kalshiwx.patches import CONTEXT_PATCH_SPEC, FINE_PATCH_SPEC
from kalshiwx.supplemental import parse_integer_ranges, parse_utc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, help="NBM initialization, e.g. 2026-07-15T12:00Z")
    parser.add_argument(
        "--forecast-hours", action="append",
        help="Contiguous hour/range; repeat if needed (default: 1-18)",
    )
    parser.add_argument("--site", action="append", help="Kalshi site/station; default is all sites")
    parser.add_argument("--patch", choices=("fine", "context", "both"), default="both")
    parser.add_argument("--domain", default="co")
    parser.add_argument("--group", default="core")
    parser.add_argument("--feature-block", help="Default includes group/domain/hour range")
    parser.add_argument("--decision-cutoff", help="Reject fields publicly available after this UTC time")
    parser.add_argument(
        "--require-ingested-by-cutoff", action="store_true",
        help="Also require this machine to have received every field by --decision-cutoff",
    )
    parser.add_argument("--selected-root", type=Path, default=Path("data/supplemental/nbm-selected"))
    parser.add_argument("--index-root", type=Path, default=Path("data/supplemental/nbm-index"))
    parser.add_argument("--output-root", type=Path, default=Path("data/features/patches"))
    parser.add_argument(
        "--manifest-root", type=Path,
        default=Path("data/features/patches/manifests/nbm"),
    )
    parser.add_argument("--method", choices=("nearest", "idw"), default="nearest")
    parser.add_argument("--max-distance-km", type=float, default=50.0)
    parser.add_argument("--extractor-version", default="grib-patches-v1")
    parser.add_argument("--refresh-downloads", action="store_true")
    parser.add_argument("--delete-transient-gribs", action="store_true")
    parser.add_argument(
        "--download-workers", type=int, default=6,
        help="Concurrent forecast-hour downloads (default: 6)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hours = parse_integer_ranges(args.forecast_hours or ["1-18"])
    locations = (
        tuple(get_location(value) for value in args.site)
        if args.site else tuple(LOCATIONS.values())
    )
    specs = (
        (FINE_PATCH_SPEC, CONTEXT_PATCH_SPEC) if args.patch == "both"
        else (FINE_PATCH_SPEC,) if args.patch == "fine"
        else (CONTEXT_PATCH_SPEC,)
    )
    config = NbmPatchCycleConfig(
        initialized_at=parse_utc(args.init), forecast_hours=tuple(hours),
        locations=locations, patch_specs=specs, group=args.group, domain=args.domain,
        feature_block=args.feature_block, selected_root=args.selected_root,
        index_root=args.index_root, output_root=args.output_root,
        manifest_root=args.manifest_root,
        decision_cutoff=(parse_utc(args.decision_cutoff) if args.decision_cutoff else None),
        require_ingested_by_cutoff=args.require_ingested_by_cutoff,
        delete_transient_gribs=args.delete_transient_gribs,
        refresh_downloads=args.refresh_downloads,
        extractor_version=args.extractor_version, method=args.method,
        max_distance_km=args.max_distance_km, download_workers=args.download_workers,
    )

    previous: tuple[str, int, int] | None = None

    def progress(stage: str, completed: int, total: int) -> None:
        nonlocal previous
        current = (stage, completed, total)
        if current != previous:
            percent = 100.0 if not total else 100.0 * completed / total
            print(f"[{stage}] {completed}/{total} ({percent:.1f}%)", file=sys.stderr, flush=True)
            previous = current

    manifest = run_nbm_patch_cycle(config, progress=progress)
    print(json.dumps({
        "manifest_path": manifest["manifest_path"],
        "source_checksum": manifest["source_checksum"],
        "available_at": manifest["available_at"],
        "ingested_at": manifest["ingested_at"],
        "rows": manifest["verification"]["rows"],
        "transient_gribs_deleted_at": manifest["transient_gribs_deleted_at"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
