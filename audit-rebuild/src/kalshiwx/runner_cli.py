"""Command-line entry point for the continuous paper-only runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .paper_engine import PaperLedger
from .paper_runner import append_runner_log, run_forever, run_iteration


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalshiwx-paper-bot",
        description="Continuous public-data paper bot; no credentials or live orders.",
    )
    parser.add_argument("--ledger", default="data/paper/prospective-robust-kelly.sqlite")
    parser.add_argument("--data-dir", default="data/paper")
    parser.add_argument("--daemon", action="store_true", help="poll continuously")
    parser.add_argument("--interval", type=int, default=60, help="daemon poll seconds (15-60)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        ledger = PaperLedger(args.ledger)
        data_dir = Path(args.data_dir)
        if args.daemon:
            run_forever(ledger=ledger, data_dir=data_dir, interval_seconds=args.interval)
            return 0
        summary = run_iteration(ledger=ledger, data_dir=data_dir)
        append_runner_log(data_dir / "runner.jsonl", summary)
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        print(f"error: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
