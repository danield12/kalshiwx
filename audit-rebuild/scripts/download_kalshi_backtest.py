#!/usr/bin/env python3
"""Download resumable decision-time Kalshi quotes for every temperature site."""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path

from kalshiwx.kalshi_backtest_data import (
    add_public_request_arguments,
    configure_public_requests_from_args,
    download_group,
    public_request_telemetry,
    temperature_series_by_group,
)
from kalshiwx.locations import LOCATIONS


MAX_DOWNLOAD_WORKERS = 24
MAX_DATE_WORKERS = 4


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/kalshi/backtest"))
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--start-date", type=date.fromisoformat)
    parser.add_argument("--end-date", type=date.fromisoformat)
    parser.add_argument("--download-workers", type=int, default=6)
    parser.add_argument(
        "--date-workers",
        type=int,
        default=1,
        help=(
            "Deprecated compatibility flag; quote requests now share one "
            "--download-workers pool and dates always commit in order"
        ),
    )
    parser.add_argument("--checkpoint-dates", type=int, default=25)
    parser.add_argument(
        "--import-json",
        action="append",
        type=Path,
        default=[],
        help="Import an existing bare-list or envelope quote cache into its matching group",
    )
    add_public_request_arguments(parser)
    return parser.parse_args()


def _cache_identity(path: Path) -> tuple[str, str] | None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else payload.get("records", [])
    if not records:
        return None
    market = records[0].get("market", {})
    title = " ".join(
        str(market.get(key, "")) for key in ("title", "rules_primary", "event_ticker")
    ).lower()
    kind = "low" if " low" in title or "lowest" in title or "minimum" in title else "high"
    ticker = str(market.get("event_ticker", ""))
    groups = temperature_series_by_group()
    for (location, candidate_kind), series in groups.items():
        if candidate_kind != kind:
            continue
        if any(ticker.startswith(value + "-") for value in series):
            return location, kind
    # Legacy event tickers are sometimes returned by a replacement series. Match
    # the known Chicago cache explicitly; other ambiguous imports are ignored.
    if "chicago" in title or ticker.startswith("HIGHCHI-"):
        return "chicago", kind
    return None


def main() -> int:
    args = parse_args()
    if args.start_date and args.end_date and args.start_date > args.end_date:
        raise SystemExit("--start-date must not be after --end-date")
    if args.download_workers < 1 or args.date_workers < 1 or args.checkpoint_dates < 1:
        raise SystemExit("worker and checkpoint counts must be positive")
    if (
        args.download_workers > MAX_DOWNLOAD_WORKERS
        or args.date_workers > MAX_DATE_WORKERS
    ):
        raise SystemExit(
            f"worker caps are download<={MAX_DOWNLOAD_WORKERS}, "
            f"compatibility date flag<={MAX_DATE_WORKERS}; the download cap is "
            "the total in-flight quote-request cap",
        )
    if args.request_telemetry_path is None:
        args.request_telemetry_path = args.output_dir / "request-telemetry.json"
    try:
        configure_public_requests_from_args(args)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    groups = temperature_series_by_group()
    selected_locations = set(args.location or LOCATIONS)
    selected_kinds = {"high", "low"} if args.target == "both" else {args.target}
    imports: dict[tuple[str, str], list[Path]] = {}
    for path in args.import_json:
        identity = _cache_identity(path)
        if identity is None:
            raise SystemExit(f"cannot infer location/target from import cache: {path}")
        imports.setdefault(identity, []).append(path)

    summaries = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "summary.json"
    for location in LOCATIONS:
        for kind in ("high", "low"):
            if location not in selected_locations or kind not in selected_kinds:
                continue
            tickers = groups.get((location, kind), [])
            if not tickers:
                print(f"[skip] {location}/{kind}: no discovered series", flush=True)
                continue
            output = args.output_dir / f"{location}-{kind}.json"
            summary = download_group(
                location=location,
                kind=kind,
                series_tickers=tickers,
                output=output,
                start_date=args.start_date,
                end_date=args.end_date,
                workers=args.download_workers,
                date_workers=args.date_workers,
                checkpoint_dates=args.checkpoint_dates,
                import_paths=imports.get((location, kind), ()),
                progress=lambda message: print(message, flush=True),
            )
            summary["request_telemetry"] = public_request_telemetry()
            summaries.append(summary)
            atomic_json(summary_path, summaries)
            print(json.dumps({
                "event": "kalshi_public_get_telemetry",
                "stage": "decision_quotes",
                "location": location,
                "kind": kind,
                "metrics": summary["request_telemetry"],
            }, sort_keys=True), flush=True)
            print(json.dumps(summaries[-1], sort_keys=True), flush=True)
    atomic_json(summary_path, summaries)
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
