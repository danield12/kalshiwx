#!/usr/bin/env python3
"""Train the frozen 40-lane weather-only compact temporal ensemble."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.streaming_temporal import train_streaming_temporal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--materialization-manifest", type=Path,
        default=Path(
            "artifacts/streaming-primary-v2/"
            "streaming-primary-materialization-manifest.json"
        ),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/streaming-primary-temporal-v5"),
    )
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--xgboost-threads", type=int, default=10)
    parser.add_argument("--torch-threads", type=int, default=8)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = train_streaming_temporal(
        args.materialization_manifest,
        args.output_dir,
        cache_dir=args.cache_dir,
        xgboost_threads=args.xgboost_threads,
        torch_threads=args.torch_threads,
    )
    print(json.dumps({
        "output": str(args.output_dir / "manifest.json"),
        "protocol_sha256": manifest["protocol_sha256"],
        "lane_count": manifest["lane_count"],
        "point_predictions": manifest["point_predictions"],
        "pmf_predictions": manifest["pmf_predictions"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
