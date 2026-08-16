#!/usr/bin/env python3
"""Merge verified streaming-core shards into canonical trainer input files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.locations import LOCATIONS
from kalshiwx.streaming_core import materialize_streaming_core


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("data/streaming-core-v1/manifest.json"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/all-sites-base-v2"),
    )
    parser.add_argument("--site", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument(
        "--allow-partial", action="store_true",
        help="Materialize currently verified chunks even if the full archive is unfinished",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    kinds = ("high", "low") if args.target == "both" else (args.target,)
    result = materialize_streaming_core(
        args.manifest,
        args.output_dir,
        sites=args.site,
        kinds=kinds,
        require_complete=not args.allow_partial,
    )
    print(json.dumps({
        "manifest_path": result["manifest_path"],
        "manifest_sha256": result["manifest_sha256"],
        "datasets": result["datasets"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
