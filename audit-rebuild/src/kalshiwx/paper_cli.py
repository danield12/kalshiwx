"""Command-line interface for the paper-only event ledger."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .paper_engine import (
    CandidateError,
    LedgerError,
    PaperEngineError,
    PaperLedger,
    RiskLimits,
    load_candidate_records,
)


def _json_print(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))


def _load_risk_limits(path: str | None) -> RiskLimits:
    if path is None:
        return RiskLimits()
    with Path(path).open("r", encoding="utf-8") as stream:
        document = json.load(stream)
    if not isinstance(document, dict):
        raise PaperEngineError("risk config must be a JSON object")
    return RiskLimits.from_mapping(document)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kalshiwx-paper",
        description="Immutable paper-only ledger; this command has no order submission code.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    initialize = commands.add_parser("init", help="create an immutable paper ledger")
    initialize.add_argument("--ledger", required=True, help="SQLite ledger path")
    initialize.add_argument("--capital", default="20.00", help="starting paper cash in dollars")
    initialize.add_argument(
        "--risk-config",
        help="explicit JSON RiskLimits overrides (default capital ceiling is $20)",
    )

    ingest = commands.add_parser("ingest", help="snapshot and evaluate candidate records")
    ingest.add_argument("--ledger", required=True, help="SQLite ledger path")
    ingest.add_argument("--input", required=True, help="JSON, JSONL, CSV path, or '-' for stdin")
    ingest.add_argument(
        "--format",
        choices=("auto", "json", "jsonl", "csv"),
        default="auto",
        help="input encoding; stdin defaults to JSONL",
    )

    settle = commands.add_parser("settle", help="manually settle one open paper position")
    settle.add_argument("--ledger", required=True, help="SQLite ledger path")
    settle.add_argument("--ticker", required=True, help="market ticker")
    settle.add_argument("--outcome", required=True, choices=("yes", "no"))
    settle.add_argument("--at", help="timezone-aware ISO-8601 settlement timestamp")

    status = commands.add_parser("status", help="show balances, risk state, and open positions")
    status.add_argument("--ledger", required=True, help="SQLite ledger path")

    report = commands.add_parser("report", help="show realized paper performance and decisions")
    report.add_argument("--ledger", required=True, help="SQLite ledger path")

    events = commands.add_parser("events", help="show the immutable audit trail")
    events.add_argument("--ledger", required=True, help="SQLite ledger path")
    events.add_argument("--limit", type=int, help="return only the latest N events")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            ledger = PaperLedger.create(
                args.ledger,
                starting_capital=args.capital,
                limits=_load_risk_limits(args.risk_config),
            )
            _json_print(ledger.status())
            return 0

        ledger = PaperLedger(args.ledger)
        if args.command == "ingest":
            if args.input == "-":
                records = load_candidate_records(sys.stdin, input_format=args.format)
            else:
                records = load_candidate_records(args.input, input_format=args.format)
            results = [ledger.evaluate(record).to_dict() for record in records]
            _json_print(
                {
                    "processed": len(results),
                    "accepted": sum(bool(result["accepted"]) for result in results),
                    "decisions": results,
                }
            )
            return 0
        if args.command == "settle":
            _json_print(ledger.settle(args.ticker, args.outcome, effective_at=args.at))
            return 0
        if args.command == "status":
            _json_print(ledger.status())
            return 0
        if args.command == "report":
            _json_print(ledger.report())
            return 0
        if args.command == "events":
            _json_print(ledger.events(limit=args.limit))
            return 0
    except (CandidateError, LedgerError, PaperEngineError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
