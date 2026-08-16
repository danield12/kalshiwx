#!/usr/bin/env python3
"""Validate and freeze the public Kalshi weather replay corpus manifest."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path

from kalshiwx.kalshi_backtest_data import (
    DEFAULT_DECISION_HOURS,
    SCHEMA_VERSION as QUOTE_SCHEMA_VERSION,
    market_date,
)
from kalshiwx.kalshi_fee_schedule import load_fee_schedules
from kalshiwx.finalized_market_archive import (
    EVENT_SCHEMA_VERSION,
    verify_finalized_market_archive,
)
from kalshiwx.kalshi_microstructure import (
    DEFAULT_HOURS_AFTER,
    DEFAULT_HOURS_BEFORE,
    SCHEMA_VERSION as RAW_SCHEMA_VERSION,
    validate_manifest_partitions,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.microstructure_profitability import (
    SCHEMA_VERSION as EXECUTION_SCHEMA_VERSION,
)


SCHEMA_VERSION = "kalshiwx_market_replay_corpus_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quote-dir", type=Path, default=Path("data/kalshi/backtest"))
    parser.add_argument(
        "--microstructure-dir",
        type=Path,
        default=Path("data/kalshi/microstructure"),
    )
    parser.add_argument(
        "--execution-dir",
        type=Path,
        default=Path("data/kalshi/profitability-microstructure"),
    )
    parser.add_argument(
        "--fee-schedule",
        type=Path,
        default=Path("data/kalshi/backtest/fee-schedules.json"),
    )
    parser.add_argument(
        "--settlement-archive",
        type=Path,
        default=Path("data/kalshi/finalized-market-archive/manifest.json"),
        help="Complete raw public market-definition and settlement archive",
    )
    parser.add_argument("--start-date", type=date.fromisoformat, required=True)
    parser.add_argument("--end-date", type=date.fromisoformat, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/kalshi/replay-corpus-manifest.json"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def decision_timestamp(target_date: str, kind: str) -> int:
    return int(datetime.fromisoformat(
        f"{target_date}T{DEFAULT_DECISION_HOURS[kind]:02d}:00:00+00:00",
    ).timestamp())


def load_settlement_tickers(manifest: dict) -> dict[str, dict]:
    """Load the authenticated per-ticker results frozen by the raw archive."""

    events_path = Path(str(manifest["events"]["path"]))
    result = {}
    with events_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("schema_version") != EVENT_SCHEMA_VERSION:
                raise ValueError(
                    f"settlement event line {line_number} has an invalid schema"
                )
            tickers = event.get("market_tickers")
            results = event.get("result_by_ticker")
            settlements = event.get("settlement_ts_by_ticker")
            hashes = event.get("market_sha256")
            if not all(isinstance(value, dict) for value in (
                results, settlements, hashes,
            )) or not isinstance(tickers, list) or not (
                set(tickers) == set(results) == set(settlements) == set(hashes)
            ):
                raise ValueError(
                    f"settlement event line {line_number} has incomplete ticker maps"
                )
            for ticker in tickers:
                record = {
                    "ticker": ticker,
                    "event_ticker": event["event_ticker"],
                    "location": event["location"],
                    "kind": event["kind"],
                    "target_date": event["target_date"],
                    "result": results[ticker],
                    "settlement_ts": settlements[ticker],
                    "market_sha256": hashes[ticker],
                }
                prior = result.get(ticker)
                if prior is not None and prior != record:
                    raise ValueError(f"settlement ticker is conflicting: {ticker}")
                result[ticker] = record
    if len(result) != int(manifest.get("raw_market_count", -1)) - int(
        manifest.get("out_of_range_market_count", -1)
    ) - int(manifest.get("monthly_legacy_market_count", -1)) - int(
        manifest.get("unsettled_market_count", -1)
    ):
        raise ValueError("settlement ticker count differs from archived in-range markets")
    return result


def _parsed_ts(value: str) -> object:
    """Parse an ISO-Z timestamp for comparison; unparseable text compares as itself."""

    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value


def validate_quote_cache(
    path: Path,
    *,
    location: str,
    kind: str,
    start_date: date,
    end_date: date,
    settlements: dict[str, dict],
) -> tuple[dict, list[str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    errors = []
    identity = (
        payload.get("schema_version"),
        payload.get("location"),
        payload.get("kind"),
        payload.get("decision_hour_utc"),
    )
    expected = (
        QUOTE_SCHEMA_VERSION,
        location,
        kind,
        DEFAULT_DECISION_HOURS[kind],
    )
    if identity != expected:
        errors.append(f"quote identity {identity!r} != {expected!r}")
    completed = [str(value) for value in payload.get("completed_dates", ())]
    if len(completed) != len(set(completed)) or completed != sorted(completed):
        errors.append("completed quote dates are duplicated or unsorted")
    completed_set = set(completed)
    for value in completed:
        try:
            parsed = date.fromisoformat(value)
            if not start_date <= parsed <= end_date:
                errors.append(f"completed date outside frozen bounds: {value}")
        except ValueError:
            errors.append(f"invalid completed date: {value}")
    tickers = set()
    observed_dates = set()
    settlement_matches = 0
    crossed_quote_tickers: list[str] = []
    for record in payload.get("records", ()):
        market = record.get("market", {})
        ticker = str(market.get("ticker", ""))
        value = market_date(market)
        if not ticker or ticker in tickers:
            errors.append(f"missing or duplicate quote ticker: {ticker!r}")
            continue
        tickers.add(ticker)
        if value is None or value not in completed_set:
            errors.append(f"quote ticker has no completed target date: {ticker}")
            continue
        observed_dates.add(value)
        quote = record.get("quote", {})
        try:
            timestamp = int(quote["snapshot_ts"])
            cutoff = decision_timestamp(value, kind)
            age = cutoff - timestamp
            if not 0 <= age <= 3600:
                errors.append(f"quote outside fixed pre-decision hour: {ticker} age={age}")
            yes_ask = float(quote["yes_ask"])
            no_ask = float(quote["no_ask"])
            if not (0 <= yes_ask <= 1 and 0 <= no_ask <= 1):
                errors.append(f"quote outside [0, 1]: {ticker}")
            if yes_ask + no_ask < 1 - 1e-12:
                # A genuinely crossed decision-minute book is authentic
                # market data (observed KXHIGHPHIL-26MAY13-B78.5 at 0.95);
                # the event becomes inadmissible for replay and is
                # enumerated rather than invalidating the corpus.
                crossed_quote_tickers.append(ticker)
        except (KeyError, TypeError, ValueError):
            errors.append(f"invalid quote payload: {ticker}")
        if market.get("status") != "finalized" or market.get("result") not in {"yes", "no"}:
            errors.append(f"quote market is not finalized: {ticker}")
        settlement = settlements.get(ticker)
        if settlement is None:
            errors.append(f"quote ticker is absent from raw settlement archive: {ticker}")
        else:
            # Kalshi's JSON drops trailing microsecond zeros while the archive
            # canonicalizes through datetime.isoformat, so settlement times are
            # compared as parsed instants, never as raw strings.
            expected_settlement = (
                location, kind, value, str(market.get("event_ticker", "")),
                str(market.get("result", "")).lower(),
                _parsed_ts(str(market.get("settlement_ts", ""))),
            )
            actual_settlement = (
                settlement.get("location"), settlement.get("kind"),
                settlement.get("target_date"), settlement.get("event_ticker"),
                settlement.get("result"),
                _parsed_ts(str(settlement.get("settlement_ts", ""))),
            )
            if actual_settlement != expected_settlement:
                errors.append(
                    f"quote/settlement identity or result differs: {ticker}"
                )
            else:
                settlement_matches += 1
    return ({
        **file_record(path),
        "series_tickers": sorted(map(str, payload.get("series_tickers", ()))),
        "completed_dates": len(completed),
        "quoted_markets": len(tickers),
        "quoted_dates": len(observed_dates),
        "oldest_date": min(completed, default=None),
        "newest_date": max(completed, default=None),
        "no_quote_dates": len(payload.get("no_quote_dates", ())),
        "settlement_archive_matches": settlement_matches,
        "crossed_quote_tickers": sorted(crossed_quote_tickers),
    }, errors)


def main() -> int:
    args = parse_args()
    if args.start_date > args.end_date:
        raise SystemExit("--start-date must not be after --end-date")
    errors = []
    try:
        settlements = verify_finalized_market_archive(args.settlement_archive)
        if (
            settlements.get("start_date") != args.start_date.isoformat()
            or settlements.get("end_date") != args.end_date.isoformat()
        ):
            raise ValueError("settlement archive date bounds differ")
        settlement_record = {
            **file_record(args.settlement_archive),
            "series_count": settlements["series_count"],
            "event_count": settlements["event_count"],
            "exact_event_count": settlements["exact_event_count"],
            "lane_date_count": settlements["lane_date_count"],
            "exact_lane_date_count": settlements["exact_lane_date_count"],
            "labels": settlements["labels"],
            "events": settlements["events"],
        }
        settlement_tickers = load_settlement_tickers(settlements)
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as error:
        raise SystemExit(f"invalid finalized settlement archive: {error}") from error
    try:
        fees = load_fee_schedules(args.fee_schedule)
        fee_record = file_record(args.fee_schedule)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        raise SystemExit(f"invalid fee schedule: {error}") from error

    lanes = []
    for location in LOCATIONS:
        for kind in ("high", "low"):
            lane = f"{location}/{kind}"
            quote_path = args.quote_dir / f"{location}-{kind}.json"
            raw_manifest_path = args.microstructure_dir / location / kind / "manifest.json"
            execution_manifest_path = args.execution_dir / location / kind / "manifest.json"
            if not all(path.is_file() for path in (
                quote_path,
                raw_manifest_path,
                execution_manifest_path,
            )):
                errors.append(f"{lane}: one or more corpus files are missing")
                continue
            try:
                quote, quote_errors = validate_quote_cache(
                    quote_path,
                    location=location,
                    kind=kind,
                    start_date=args.start_date,
                    end_date=args.end_date,
                    settlements=settlement_tickers,
                )
                errors.extend(f"{lane}: {value}" for value in quote_errors)
                raw = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
                expected_raw = (
                    RAW_SCHEMA_VERSION,
                    location,
                    kind,
                    DEFAULT_DECISION_HOURS[kind],
                    DEFAULT_HOURS_BEFORE,
                    DEFAULT_HOURS_AFTER,
                )
                actual_raw = (
                    raw.get("schema_version"),
                    raw.get("location"),
                    raw.get("kind"),
                    raw.get("decision_hour_utc"),
                    raw.get("hours_before"),
                    raw.get("hours_after"),
                )
                if actual_raw != expected_raw:
                    errors.append(f"{lane}: raw identity {actual_raw!r} != {expected_raw!r}")
                raw_dates = set(map(str, raw.get("dates", {})))
                quote_payload = json.loads(quote_path.read_text(encoding="utf-8"))
                quote_dates = set(map(str, quote_payload.get("completed_dates", ())))
                if raw_dates != quote_dates:
                    errors.append(
                        f"{lane}: raw/quote date sets differ "
                        f"({len(raw_dates)} != {len(quote_dates)})",
                    )
                raw_validation = validate_manifest_partitions(
                    raw_manifest_path,
                    verify_checksums=True,
                )
                if not raw_validation["valid"]:
                    errors.extend(
                        f"{lane}: raw {value}" for value in raw_validation["errors"]
                    )

                execution = json.loads(execution_manifest_path.read_text(encoding="utf-8"))
                if (
                    execution.get("schema_version"),
                    execution.get("location"),
                    execution.get("kind"),
                ) != (EXECUTION_SCHEMA_VERSION, location, kind):
                    errors.append(f"{lane}: execution identity mismatch")
                coverage = execution.get("coverage", {})
                quoted = int(coverage.get("quote_cache_records", -1))
                # Crossed decision quotes are enumerated inadmissible rows;
                # the execution index may resolve them differently, so exact
                # agreement is required for every other record.
                tolerated = len(quote.get("crossed_quote_tickers", ()))
                if int(coverage.get("missing_records", -1)) != 0:
                    errors.append(f"{lane}: execution coverage is missing quote rows")
                if int(coverage.get("exact_price_matches", -1)) < quoted - tolerated:
                    errors.append(f"{lane}: execution prices do not exactly match quotes")
                if int(coverage.get("exact_timestamp_matches", -1)) < quoted - tolerated:
                    errors.append(f"{lane}: execution timestamps do not exactly match quotes")
                execution_output = Path(str(execution["output"]["path"]))
                if not execution_output.is_file():
                    errors.append(f"{lane}: execution index is missing")
                elif (
                    execution_output.stat().st_size != int(execution["output"]["bytes"])
                    or sha256(execution_output) != execution["output"]["sha256"]
                ):
                    errors.append(f"{lane}: execution index checksum mismatch")
                missing_fees = sorted(
                    set(quote["series_tickers"]) - set(fees["series"]),
                )
                if missing_fees:
                    errors.append(f"{lane}: fee metadata missing {missing_fees}")
                lanes.append({
                    "location": location,
                    "kind": kind,
                    "decision_hour_utc": DEFAULT_DECISION_HOURS[kind],
                    "quote_cache": quote,
                    "raw_manifest": file_record(raw_manifest_path),
                    "raw_partitions": raw_validation,
                    "execution_manifest": file_record(execution_manifest_path),
                    "execution_index": execution.get("output"),
                    "execution_coverage": coverage,
                })
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
                errors.append(f"{lane}: {error}")

    frozen = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": f"weather-replay-through-{args.end_date.isoformat()}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "valid": not errors and len(lanes) == len(LOCATIONS) * 2,
        "date_bounds": {
            "requested_start": args.start_date.isoformat(),
            "requested_end": args.end_date.isoformat(),
            "policy": "include every finalized supported market actually available in bounds",
        },
        "decision_policy": {
            "low": "02:00:00Z on target date",
            "high": "14:00:00Z on target date",
            "snapshot": "last complete one-minute two-sided ask/bid candle at or before cutoff",
            "maximum_snapshot_age_seconds": 3600,
            "raw_window_hours_before": DEFAULT_HOURS_BEFORE,
            "raw_window_hours_after": DEFAULT_HOURS_AFTER,
            "best_snapshot_selection": False,
        },
        "execution_limits": {
            "historical_depth_available": False,
            "primary_capacity": "one taker contract at displayed ask plus declared slippage",
            "maker_queue_reconstructable": False,
        },
        "source": {
            "api": "https://external-api.kalshi.com/trade-api/v2",
            "authentication": "none; public GET endpoints only",
            "historical_partition_routing": "recorded in each raw download manifest",
        },
        "fee_schedule": fee_record,
        "settlement_archive": settlement_record,
        "lanes": lanes,
        "errors": errors,
    }
    identity = json.dumps(
        {key: value for key, value in frozen.items() if key != "created_at"},
        sort_keys=True,
        separators=(",", ":"),
    )
    frozen["corpus_identity_sha256"] = hashlib.sha256(identity.encode()).hexdigest()
    atomic_json(args.output, frozen)
    print(json.dumps({
        "output": str(args.output),
        "valid": frozen["valid"],
        "lanes": len(lanes),
        "errors": errors,
        "corpus_identity_sha256": frozen["corpus_identity_sha256"],
    }, indent=2))
    return 0 if frozen["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
