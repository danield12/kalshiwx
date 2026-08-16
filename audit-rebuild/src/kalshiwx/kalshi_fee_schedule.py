"""Versioned Kalshi series-fee metadata and point-in-time fee resolution."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Callable, Iterable

from .kalshi_backtest_data import parse_time, request_json
from .profitability import FEE_RATES


SCHEMA_VERSION = "kalshi_series_fee_schedules_v1"


def download_fee_schedules(
    series_tickers: Iterable[str],
    *,
    requester: Callable = request_json,
) -> dict:
    series = {}
    for ticker in sorted(set(series_tickers)):
        current = requester(f"/series/{ticker}").get("series", {})
        changes = requester(
            "/series/fee_changes",
            {"series_ticker": ticker, "show_historical": "true"},
        ).get("series_fee_change_arr", ())
        if str(current.get("ticker", ticker)) != ticker:
            raise ValueError(f"series identity mismatch for {ticker}")
        series[ticker] = {
            "current": {
                "fee_type": current.get("fee_type"),
                "fee_multiplier": current.get("fee_multiplier"),
                "last_updated_ts": current.get("last_updated_ts"),
            },
            "changes": sorted(
                changes,
                key=lambda value: (
                    str(value.get("scheduled_ts", "")),
                    str(value.get("id", "")),
                ),
            ),
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "series": series,
    }


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_fee_schedules(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported fee schedule: {path}")
    if not isinstance(payload.get("series"), dict):
        raise ValueError(f"fee schedule has no series map: {path}")
    return payload


def series_for_market(market_ticker: str, payload: dict) -> str:
    matches = [
        series
        for series in payload["series"]
        if market_ticker == series or market_ticker.startswith(series + "-")
    ]
    if not matches:
        raise ValueError(f"no fee schedule matches market {market_ticker}")
    return max(matches, key=len)


def resolve_fee(
    *,
    market_ticker: str,
    decision_ts: int,
    mode: str,
    payload: dict,
    rate_override: float | None = None,
) -> dict:
    series = series_for_market(market_ticker, payload)
    metadata = payload["series"][series]
    current = metadata["current"]
    effective = None
    for change in metadata.get("changes", ()):
        scheduled = change.get("scheduled_ts")
        if scheduled and int(parse_time(str(scheduled)).timestamp()) <= decision_ts:
            effective = change
    source = "historical_change" if effective is not None else "current_series"
    effective = effective or current
    fee_type = str(effective.get("fee_type") or "")
    multiplier = float(effective.get("fee_multiplier", 1))
    if multiplier < 0:
        raise ValueError(f"negative fee multiplier for {series}")
    if rate_override is not None:
        rate = float(rate_override)
        source = "cli_override"
    elif mode == "none":
        rate = 0.0
    elif mode == "kalshi-taker":
        if fee_type not in {"quadratic", "quadratic_with_maker_fees"}:
            raise ValueError(f"unsupported taker fee type for {series}: {fee_type}")
        rate = FEE_RATES["kalshi-taker"] * multiplier
    elif mode == "kalshi-maker":
        if fee_type == "quadratic":
            rate = 0.0
        elif fee_type == "quadratic_with_maker_fees":
            rate = FEE_RATES["kalshi-maker"] * multiplier
        else:
            raise ValueError(f"unsupported maker fee type for {series}: {fee_type}")
    elif mode == "fixed":
        rate = 0.0
    else:
        raise ValueError(f"unknown fee mode: {mode}")
    if rate < 0:
        raise ValueError("fee rate must be non-negative")
    return {
        "series_ticker": series,
        "fee_type": fee_type,
        "fee_multiplier": multiplier,
        "effective_rate": rate,
        "source": source,
        "decision_ts": decision_ts,
    }


def resolve_fee_strict_historical(
    *,
    market_ticker: str,
    decision_ts: int,
    mode: str,
    payload: dict,
    rate_override: float | None = None,
) -> dict:
    """Resolve a fee only when metadata proves the decision-time schedule.

    A current series record does not, by itself, establish what applied before
    a known historical fee change.  Strict replay therefore rejects decisions
    earlier than the earliest recorded change.  With no recorded changes, the
    downloaded ``current`` metadata is treated as the complete API history and
    the returned source states that assumption explicitly.
    """

    series = series_for_market(market_ticker, payload)
    changes = list(payload["series"][series].get("changes", ()))
    effective_changes = sorted(
        (
            int(parse_time(str(change["scheduled_ts"])).timestamp()),
            change,
        )
        for change in changes
    )
    if len(effective_changes) != len(changes):
        raise ValueError(f"fee history has a change without scheduled_ts for {series}")
    if effective_changes and decision_ts < effective_changes[0][0]:
        raise ValueError(
            f"fee history does not prove the schedule before the earliest "
            f"recorded change for {series}"
        )
    result = resolve_fee(
        market_ticker=market_ticker,
        decision_ts=decision_ts,
        mode=mode,
        payload=payload,
        rate_override=rate_override,
    )
    if not effective_changes and result["source"] == "current_series":
        result["source"] = "current_series_no_historical_changes_reported"
    return result


__all__ = [
    "SCHEMA_VERSION",
    "atomic_json",
    "download_fee_schedules",
    "load_fee_schedules",
    "resolve_fee",
    "resolve_fee_strict_historical",
    "series_for_market",
]
