#!/usr/bin/env python3
"""Check Kalshi candle/trade manifests and Parquet partition integrity."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from kalshiwx.kalshi_microstructure import (
    SCHEMA_VERSION,
    WINDOW_FIXED,
    WINDOW_MARKET_LIFETIME,
    validate_manifest_partitions,
)
from kalshiwx.locations import LOCATIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--microstructure-dir",
        type=Path,
        default=Path("data/kalshi/microstructure"),
    )
    parser.add_argument(
        "--quote-dir",
        type=Path,
        default=Path("data/kalshi/backtest"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/kalshi-microstructure-readiness.json"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--verify-checksums", action="store_true")
    parser.add_argument(
        "--require-window-mode",
        choices=(WINDOW_FIXED, WINDOW_MARKET_LIFETIME),
        help="Require the legacy decision slice or complete market lifetimes",
    )
    parser.add_argument(
        "--require-all-quote-dates",
        action="store_true",
        help="Fail if a quote-cache completed date lacks a microstructure partition",
    )
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    locations = set(args.location or LOCATIONS)
    kinds = {"high", "low"} if args.target == "both" else {args.target}
    errors = []
    lanes = []
    totals = {"dates": 0, "candle_rows": 0, "trade_rows": 0, "bytes": 0}
    for location in LOCATIONS:
        for kind in ("high", "low"):
            if location not in locations or kind not in kinds:
                continue
            manifest_path = args.microstructure_dir / location / kind / "manifest.json"
            if not manifest_path.is_file():
                errors.append(f"missing manifest: {manifest_path}")
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                expected = (SCHEMA_VERSION, location, kind)
                actual = (
                    manifest.get("schema_version"),
                    manifest.get("location"),
                    manifest.get("kind"),
                )
                if actual != expected:
                    errors.append(
                        f"manifest identity mismatch: {manifest_path}: {actual}",
                    )
                    continue
                actual_window_mode = manifest.get("window_mode", WINDOW_FIXED)
                if (
                    args.require_window_mode is not None
                    and actual_window_mode != args.require_window_mode
                ):
                    errors.append(
                        f"window mode mismatch: {manifest_path}: "
                        f"{actual_window_mode} != {args.require_window_mode}",
                    )
                    continue
                validation = validate_manifest_partitions(
                    manifest_path,
                    verify_checksums=args.verify_checksums,
                )
                quote_dates = set()
                quote_path = args.quote_dir / f"{location}-{kind}.json"
                if quote_path.is_file():
                    quote = json.loads(quote_path.read_text(encoding="utf-8"))
                    quote_dates = set(quote.get("completed_dates", ()))
                missing_quote_dates = sorted(quote_dates - set(manifest.get("dates", {})))
                lane = {
                    "location": location,
                    "kind": kind,
                    "window_mode": actual_window_mode,
                    **validation,
                    "quote_cache_dates": len(quote_dates),
                    "missing_quote_dates": len(missing_quote_dates),
                    "missing_quote_date_examples": missing_quote_dates[:10],
                }
                lanes.append(lane)
                errors.extend(
                    f"{location}/{kind}: {error}" for error in validation["errors"]
                )
                if args.require_all_quote_dates and missing_quote_dates:
                    errors.append(
                        f"{location}/{kind}: {len(missing_quote_dates)} quote dates "
                        "lack microstructure partitions",
                    )
                for key in totals:
                    totals[key] += int(validation[key])
            except (OSError, json.JSONDecodeError, KeyError, ValueError) as error:
                errors.append(f"invalid manifest {manifest_path}: {error}")

    partial_files = (
        sorted(str(path) for path in args.microstructure_dir.rglob("*.part"))
        if args.microstructure_dir.exists()
        else []
    )
    if partial_files:
        errors.append(f"{len(partial_files)} partial files remain")
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "ready": not errors,
        "schema_version": SCHEMA_VERSION,
        "selected_lanes": len(locations) * len(kinds),
        "validated_lanes": len(lanes),
        "verify_checksums": args.verify_checksums,
        "required_window_mode": args.require_window_mode,
        "totals": totals,
        "partial_files": partial_files,
        "lanes": lanes,
        "errors": errors,
    }
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
