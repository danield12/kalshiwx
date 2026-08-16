#!/usr/bin/env python3
"""Compare downloaded finalized Kalshi outcomes with local CLI labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from kalshiwx.settlement_audit import build_audit, write_audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/kalshiwx.sqlite3"))
    parser.add_argument("--quote-dir", type=Path, default=Path("data/kalshi/backtest"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument(
        "--twc-first-official",
        type=Path,
        help="append-only TWC first_official.jsonl for labels on/after 2026-08-14",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.database.exists():
        raise SystemExit(f"database does not exist: {args.database}")
    paths = [
        path for path in args.quote_dir.glob("*.json")
        if path.name not in {"summary.json", args.output.name}
    ]
    if not paths:
        raise SystemExit(f"no quote caches found in {args.quote_dir}")
    result = build_audit(
        args.database,
        paths,
        twc_first_official=args.twc_first_official,
    )
    write_audit(args.output, result)
    print(json.dumps(result["totals"], indent=2))
    print(f"Wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
