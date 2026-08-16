#!/usr/bin/env python3
"""Audit the legacy bot's typed data and untrusted model inventory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.legacy_feature_store import atomic_json, audit_legacy_feature_store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--legacy-root", type=Path,
        default=Path("/Users/cameronmyers/weather_kalshi_bot"),
    )
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/legacy_chronological/audit.json"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset = args.dataset or args.legacy_root / "data/research_feature_store.parquet"
    result = audit_legacy_feature_store(
        dataset, legacy_root=args.legacy_root,
        model_dir=args.model_dir or args.legacy_root / "models",
    )
    atomic_json(args.output, result)
    print(json.dumps({
        "output": str(args.output),
        "rows": result["dataset"]["rows"],
        "target_dates": result["dataset"]["target_date_count"],
        "joblib_files_not_loaded": result["legacy_models"]["joblib_count"],
        "findings": result["findings"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
