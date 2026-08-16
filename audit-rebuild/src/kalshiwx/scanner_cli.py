"""CLI for the read-only public paper scanner."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Sequence

from .paper_engine import PaperLedger
from .public_scanner import atomic_write_scan, scan_public_markets


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalshiwx-scan",
        description="Read-only NOAA/Kalshi paper scanner; no credentials or order endpoints.",
    )
    parser.add_argument("--output", required=True, help="path for the immutable raw scan JSON")
    parser.add_argument("--location", action="append", help="site slug; repeat to restrict")
    parser.add_argument("--kind", action="append", choices=("high", "low"), help="repeat to restrict")
    parser.add_argument("--nbm-cycle", help="explicit timezone-aware cycle for replay")
    parser.add_argument("--spread-inflation", type=float, default=1.25)
    parser.add_argument("--max-quote-spread", type=float, default=0.10)
    parser.add_argument(
        "--paper-ledger",
        help="optional existing ledger; candidate evaluation remains paper-only",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cycle = None if args.nbm_cycle is None else datetime.fromisoformat(
            args.nbm_cycle.replace("Z", "+00:00")
        )
        result = scan_public_markets(
            nbm_cycle=cycle,
            locations=args.location,
            kinds=args.kind or ("high", "low"),
            spread_inflation=args.spread_inflation,
            max_quote_spread=args.max_quote_spread,
        )
        atomic_write_scan(args.output, result)
        decisions = []
        if args.paper_ledger:
            ledger = PaperLedger(args.paper_ledger)
            decisions = [ledger.evaluate(candidate).to_dict() for candidate in result.candidates]
        summary = {
            "scan_id": result.scan_id,
            "observed_at": result.observed_at,
            "nbm_cycles": list(result.nbm_cycles),
            "series_count": result.series_count,
            "market_count": result.market_count,
            "candidate_count": len(result.candidates),
            "errors": list(result.errors),
            "paper_decisions": decisions,
            "output": str(Path(args.output)),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if not result.errors else 1
    except Exception as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
