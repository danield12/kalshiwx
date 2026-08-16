#!/usr/bin/env python3
"""Validate chronological prediction folds before running experiment selection."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

from kalshiwx.kalshi_fee_schedule import load_fee_schedules
from kalshiwx.locations import LOCATIONS
from kalshiwx.microstructure_profitability import (
    SCHEMA_VERSION as MICROSTRUCTURE_SCHEMA_VERSION,
)
from kalshiwx.settlement_audit import SCHEMA_VERSION as SETTLEMENT_SCHEMA_VERSION


FILES = (
    ("fold-2022", "validation_predictions.csv", {2022}),
    ("fold-2023", "validation_predictions.csv", {2023}),
    ("fold-2024", "validation_predictions.csv", {2024}),
    ("fold-2024", "test_predictions.csv", None),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("artifacts/walk-forward"),
    )
    parser.add_argument("--quote-dir", type=Path, default=Path("data/kalshi/backtest"))
    parser.add_argument(
        "--microstructure-index-dir",
        type=Path,
        default=Path("data/kalshi/profitability-microstructure"),
    )
    parser.add_argument(
        "--execution-source",
        choices=("microstructure", "quote-cache"),
        default="microstructure",
    )
    parser.add_argument(
        "--fee-schedule",
        type=Path,
        default=Path("data/kalshi/backtest/fee-schedules.json"),
    )
    parser.add_argument(
        "--settlement-audit",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument("--model-column", action="append")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/experiment-readiness.json"),
    )
    return parser.parse_args()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    args = parse_args()
    required_columns = set(args.model_column or ("xgboost_summary",))
    errors = []
    checked_files = 0
    microstructure_lanes = 0
    fee_series = set()
    if not args.fee_schedule.exists():
        errors.append(f"missing fee schedule: {args.fee_schedule}")
        fee_payload = None
    else:
        try:
            fee_payload = load_fee_schedules(args.fee_schedule)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            errors.append(f"invalid fee schedule: {error}")
            fee_payload = None
    for site in LOCATIONS:
        for kind in ("high", "low"):
            quote = args.quote_dir / f"{site}-{kind}.json"
            if not quote.exists():
                errors.append(f"missing quote cache: {quote}")
            elif fee_payload is not None:
                try:
                    quote_payload = json.loads(quote.read_text(encoding="utf-8"))
                    for series in quote_payload.get("series_tickers", ()):
                        if series not in fee_payload["series"]:
                            errors.append(f"fee schedule is missing series {series}")
                        else:
                            fee_series.add(series)
                except (OSError, json.JSONDecodeError) as error:
                    errors.append(f"invalid quote cache {quote}: {error}")
            for fold, filename, expected_years in FILES:
                path = args.model_dir / fold / site / kind / filename
                if not path.exists():
                    errors.append(f"missing predictions: {path}")
                    continue
                try:
                    with path.open(newline="", encoding="utf-8") as stream:
                        rows = list(csv.DictReader(stream))
                    columns = set(rows[0]) if rows else set()
                    missing = required_columns - columns
                    if missing:
                        errors.append(f"{path} is missing columns {sorted(missing)}")
                        continue
                    years = {int(row["date"][:4]) for row in rows}
                    if expected_years is not None and years != expected_years:
                        errors.append(f"{path} has unexpected years {sorted(years)}")
                    if expected_years is None and (not years or min(years) < 2025):
                        errors.append(f"{path} test rows are not locked to 2025+")
                    checked_files += 1
                except (OSError, ValueError, KeyError) as error:
                    errors.append(f"invalid predictions {path}: {error}")
            if args.execution_source == "microstructure":
                sidecar = args.microstructure_index_dir / site / kind / "manifest.json"
                if not sidecar.exists():
                    errors.append(f"missing microstructure index manifest: {sidecar}")
                    continue
                try:
                    micro = json.loads(sidecar.read_text(encoding="utf-8"))
                    if (
                        micro.get("schema_version"),
                        micro.get("location"),
                        micro.get("kind"),
                    ) != (MICROSTRUCTURE_SCHEMA_VERSION, site, kind):
                        errors.append(f"microstructure identity mismatch: {sidecar}")
                        continue
                    output = micro["output"]
                    index_path = Path(output["path"])
                    if not index_path.is_file():
                        errors.append(f"missing microstructure index: {index_path}")
                    elif index_path.stat().st_size != int(output["bytes"]):
                        errors.append(f"microstructure size mismatch: {index_path}")
                    elif sha256(index_path) != output["sha256"]:
                        errors.append(f"microstructure checksum mismatch: {index_path}")
                    elif int(micro["coverage"]["missing_records"]) != 0:
                        errors.append(f"microstructure coverage is incomplete: {sidecar}")
                    else:
                        microstructure_lanes += 1
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                    errors.append(f"invalid microstructure manifest {sidecar}: {error}")
    if not args.settlement_audit.exists():
        errors.append(f"missing settlement audit: {args.settlement_audit}")
    else:
        try:
            audit = json.loads(args.settlement_audit.read_text(encoding="utf-8"))
            if audit.get("schema_version") != SETTLEMENT_SCHEMA_VERSION:
                errors.append("settlement audit schema is unsupported")
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"invalid settlement audit: {error}")
    result = {
        "ready": not errors,
        "model_dir": str(args.model_dir),
        "required_model_columns": sorted(required_columns),
        "prediction_files_checked": checked_files,
        "expected_prediction_files": len(LOCATIONS) * 2 * len(FILES),
        "execution_source": args.execution_source,
        "microstructure_lanes_checked": microstructure_lanes,
        "fee_schedule": str(args.fee_schedule),
        "fee_series_checked": len(fee_series),
        "errors": errors,
        "next_command": (
            "PYTHONPATH=src .venv/bin/python scripts/run_experiment_matrix.py"
            if not errors else None
        ),
    }
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
