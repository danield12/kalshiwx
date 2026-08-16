#!/usr/bin/env python3
"""Verify that the complete 40-lane streaming temporal corpus can train."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.streaming_temporal import atomic_json, check_streaming_temporal_readiness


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
        "--output", type=Path,
        default=Path("artifacts/streaming-primary-v2/readiness.json"),
    )
    parser.add_argument(
        "--partial-smoke", action="store_true",
        help="check structural compatibility of currently verified shards without declaring training ready",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = check_streaming_temporal_readiness(
        args.materialization_manifest,
        require_complete_source=not args.partial_smoke,
        require_fold_counts=not args.partial_smoke,
        allow_partial_archive_non_evaluative=args.partial_smoke,
    )
    if args.partial_smoke:
        report["ready"] = False
        report["partial_smoke_only"] = True
    atomic_json(args.output, report)
    print(json.dumps({
        "output": str(args.output),
        "ready": report["ready"],
        "training_ready": report.get("training_ready", False),
        "partial_archive_non_evaluative": report.get(
            "partial_archive_non_evaluative", False,
        ),
        "waived_aggregate_gates": report.get("waived_aggregate_gates", []),
        "masked_observation_gaps": report.get("masked_observation_gaps", []),
        "smoke_compatible": report.get("smoke_compatible", False),
        "lanes_checked": len(report.get("lanes", {})),
        "errors": report.get("errors", [])[:20],
    }, indent=2))
    return 0 if report["ready"] or (args.partial_smoke and report.get("smoke_compatible")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
