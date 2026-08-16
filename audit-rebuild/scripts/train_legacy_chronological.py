#!/usr/bin/env python3
"""Create strictly chronological row-level predictions from the legacy store."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from kalshiwx.legacy_feature_store import (
    ChronologicalTrainingConfig,
    train_legacy_chronological,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("/Users/cameronmyers/weather_kalshi_bot/data/research_feature_store.parquet"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/legacy_chronological"),
    )
    parser.add_argument("--min-train-dates", type=int, default=14)
    parser.add_argument("--calibration-dates", type=int, default=3)
    parser.add_argument("--outcome-embargo-dates", type=int, default=1)
    parser.add_argument("--n-estimators", type=int, default=600)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() or 1))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-gefs-sigma-floor-f", type=float, default=2.5)
    parser.add_argument("--max-folds", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ChronologicalTrainingConfig(
        min_train_dates=args.min_train_dates,
        calibration_dates=args.calibration_dates,
        outcome_embargo_dates=args.outcome_embargo_dates,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        n_jobs=args.jobs,
        seed=args.seed,
        raw_gefs_sigma_floor_f=args.raw_gefs_sigma_floor_f,
    )
    manifest = train_legacy_chronological(
        args.dataset, args.output_dir, config=config, max_folds=args.max_folds,
    )
    print(json.dumps({
        "output": manifest["output"],
        "rows": manifest["output_rows"],
        "folds": manifest["fold_count"],
        "model_version": manifest["model_version"],
        "sha256": manifest["output_sha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
