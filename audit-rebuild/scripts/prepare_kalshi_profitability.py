#!/usr/bin/env python3
"""Prepare point-in-time Kalshi microstructure inputs for profitability tests."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from kalshiwx.locations import LOCATIONS
from kalshiwx.microstructure_profitability import SCHEMA_VERSION, prepare_lane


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
        "--output-dir",
        type=Path,
        default=Path("data/kalshi/profitability-microstructure"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    locations = tuple(args.location or LOCATIONS)
    kinds = ("high", "low") if args.target == "both" else (args.target,)
    summaries = []
    for location in locations:
        for kind in kinds:
            raw = args.microstructure_dir / location / kind / "manifest.json"
            quote = args.quote_dir / f"{location}-{kind}.json"
            if not raw.is_file():
                raise SystemExit(f"missing raw microstructure manifest: {raw}")
            if not quote.is_file():
                raise SystemExit(f"missing quote cache: {quote}")
            summary = prepare_lane(
                source_root=args.microstructure_dir,
                quote_path=quote,
                output_root=args.output_dir,
                location=location,
                kind=kind,
                force=args.force,
                progress=lambda message: print(message, flush=True),
            )
            summaries.append(summary)
            atomic_json(args.output_dir / "manifest.json", {
                "schema_version": SCHEMA_VERSION,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "complete": len(summaries) == len(locations) * len(kinds),
                "selected_lanes": len(locations) * len(kinds),
                "lanes": summaries,
            })
            coverage = summary["coverage"]
            print(
                f"[ready] {location}/{kind}: rows={summary['output']['rows']} "
                f"matched={coverage['matched_records']} "
                f"missing={coverage['missing_records']} "
                f"skipped={summary['skipped']}",
                flush=True,
            )
    print(f"Wrote {args.output_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
