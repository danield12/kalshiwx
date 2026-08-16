#!/usr/bin/env python3
"""Materialize verified BUFKIT+CLI primary chunks into canonical lane files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.streaming_primary import materialize_streaming_primary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--streaming-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--site", action="append")
    parser.add_argument("--kind", action="append", choices=("high", "low"))
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    result = materialize_streaming_primary(
        args.streaming_manifest,
        args.output_dir,
        sites=args.site,
        kinds=args.kind or ("high", "low"),
        require_complete=not args.allow_partial,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
