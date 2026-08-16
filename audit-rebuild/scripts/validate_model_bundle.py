#!/usr/bin/env python3
"""Verify a frozen prospective paper-model bundle without deserializing it."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.locations import LOCATIONS
from kalshiwx.model_bundle import load_model_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--feature-schema-id")
    parser.add_argument(
        "--require-all-lanes",
        action="store_true",
        help="require both high and low for all 20 supported locations",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected_lanes = (
        tuple(f"{site}/{kind}" for site in LOCATIONS for kind in ("high", "low"))
        if args.require_all_lanes
        else None
    )
    bundle = load_model_bundle(
        args.manifest,
        expected_feature_schema_id=args.feature_schema_id,
        expected_lanes=expected_lanes,
    )
    print(json.dumps({
        "verified": True,
        "manifest": str(bundle.manifest_path),
        "bundle_id": bundle.bundle_id,
        "feature_schema_id": bundle.feature_schema_id,
        "lanes": len(bundle.lanes),
        "artifacts": len(bundle.artifacts),
        "artifact_fit_end": bundle.chronology["artifact_fit_end"],
        "prospective_start": bundle.chronology["prospective_start"],
        "deserialized_models": 0,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
