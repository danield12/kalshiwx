#!/usr/bin/env python3
"""Exercise the frozen temporal path on real verified shards without fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.streaming_temporal import atomic_json, smoke_streaming_temporal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--materialization-manifest", type=Path,
        default=Path(
            "artifacts/streaming-primary-v2-partial/"
            "streaming-primary-materialization-manifest.json"
        ),
    )
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path("artifacts/streaming-primary-v2-smoke/cache"),
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/streaming-primary-v2-smoke/smoke.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = smoke_streaming_temporal(args.materialization_manifest, args.cache_dir)
    atomic_json(args.output, report)
    print(json.dumps({"output": str(args.output), **report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
