"""Audit local weather labels against finalized Kalshi market settlements."""

from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path
import sqlite3
from typing import Iterable

from .kalshi_backtest_data import market_date
from .profitability import bucket_hit
from .locations import LOCATIONS
from .twc_settlements import load_first_official


SCHEMA_VERSION = "kalshiwx_settlement_audit_v2"
TWC_TRANSITION_DATE = date(2026, 8, 14)


def load_labels(
    database: Path,
    *,
    twc_first_official: Path | None = None,
) -> dict[tuple[str, str], dict]:
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            "SELECT g.name AS location, c.valid_date, c.high_f, c.low_f, "
            "c.product_id, c.raw_link "
            "FROM climate_labels c JOIN grids g ON g.id = c.grid_id"
        )
        cli = {
            (str(row["location"]), str(row["valid_date"])): dict(row)
            for row in rows
        }
    finally:
        connection.close()
    # Provider selection is target-date versioned.  Do not silently use a CLI
    # reconstruction after the exchange's TWC transition date.
    labels = {
        key: {
            **value,
            "provider": "nws_cli",
            "status": "official",
        }
        for key, value in cli.items()
        if date.fromisoformat(key[1]) < TWC_TRANSITION_DATE
    }
    if twc_first_official is None:
        return labels

    by_station = {
        source.station_id.upper(): location.slug
        for location in LOCATIONS.values()
        for source in location.cli_history
    }
    for (target_date, station_id), row in load_first_official(twc_first_official).items():
        target = date.fromisoformat(target_date)
        if target < TWC_TRANSITION_DATE:
            continue
        location = by_station.get(station_id.upper())
        if location is None:
            continue
        labels[(location, target_date)] = {
            "location": location,
            "valid_date": target_date,
            "high_f": row.get("max_temp_f"),
            "low_f": row.get("min_temp_f"),
            "product_id": "TWC_FIRST_OFFICIAL",
            "raw_link": row.get("raw_capture"),
            "provider": row.get("provider"),
            "status": row.get("status"),
            "captured_at": row.get("captured_at"),
            "checksum_sha256": row.get("checksum_sha256"),
        }
    return labels


def _expiration_value(market: dict) -> float | None:
    value = market.get("expiration_value")
    if value in {None, ""}:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def audit_records(
    *,
    location: str,
    kind: str,
    records: Iterable[dict],
    labels: dict[tuple[str, str], dict],
) -> dict:
    checked = missing = unsupported = exact_checked = exact_mismatches = 0
    conflicts = []
    label_key = f"{kind}_f"
    for record in records:
        market = record.get("market", {})
        result = str(market.get("result", "")).lower()
        value = market_date(market)
        if result not in {"yes", "no"} or value is None:
            continue
        checked += 1
        label = labels.get((location, value))
        actual = None if label is None else label.get(label_key)
        if actual is None:
            missing += 1
            continue
        local_result = bucket_hit(market, float(actual))
        if local_result is None:
            unsupported += 1
            continue
        kalshi_result = result == "yes"
        settled_value = _expiration_value(market)
        exact_conflict = settled_value is not None and settled_value != float(actual)
        if settled_value is not None:
            exact_checked += 1
            exact_mismatches += int(exact_conflict)
        bucket_conflict = local_result != kalshi_result
        if bucket_conflict or exact_conflict:
            conflicts.append({
                "location": location,
                "kind": kind,
                "date": value,
                "ticker": market.get("ticker"),
                "local_label_f": float(actual),
                "kalshi_result": result,
                "local_bucket_result": "yes" if local_result else "no",
                "bucket_conflict": bucket_conflict,
                "kalshi_expiration_value_f": settled_value,
                "exact_label_conflict": exact_conflict,
                "strike_type": market.get("strike_type"),
                "floor_strike": market.get("floor_strike"),
                "cap_strike": market.get("cap_strike"),
                "product_id": label.get("product_id"),
                "raw_link": label.get("raw_link"),
                "label_provider": label.get("provider"),
                "label_status": label.get("status"),
                "label_captured_at": label.get("captured_at"),
                "label_checksum_sha256": label.get("checksum_sha256"),
            })
    return {
        "location": location,
        "kind": kind,
        "records_checked": checked,
        "records_missing_local_label": missing,
        "records_with_unsupported_strike": unsupported,
        "records_with_exact_expiration_value": exact_checked,
        "records_with_exact_label_mismatch": exact_mismatches,
        "conflicts": conflicts,
    }


def build_audit(
    database: Path,
    cache_paths: Iterable[Path],
    *,
    twc_first_official: Path | None = None,
) -> dict:
    labels = load_labels(database, twc_first_official=twc_first_official)
    lanes = []
    all_conflicts = []
    for path in sorted(cache_paths):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            raise ValueError(f"{path} is a legacy cache without location/kind identity")
        location, kind = payload.get("location"), payload.get("kind")
        if not location or kind not in {"high", "low"}:
            raise ValueError(f"{path} has invalid location/kind identity")
        result = audit_records(
            location=str(location),
            kind=str(kind),
            records=payload.get("records", ()),
            labels=labels,
        )
        lanes.append({key: value for key, value in result.items() if key != "conflicts"})
        all_conflicts.extend(result["conflicts"])
    all_conflicts.sort(key=lambda item: (item["location"], item["kind"], item["date"], item["ticker"]))
    conflict_dates: dict[str, dict[str, list[str]]] = {}
    for item in all_conflicts:
        values = conflict_dates.setdefault(item["location"], {}).setdefault(item["kind"], [])
        if item["date"] not in values:
            values.append(item["date"])
    return {
        "schema_version": SCHEMA_VERSION,
        "database": str(database),
        "cache_files": len(lanes),
        "totals": {
            "records_checked": sum(item["records_checked"] for item in lanes),
            "records_missing_local_label": sum(item["records_missing_local_label"] for item in lanes),
            "records_with_unsupported_strike": sum(item["records_with_unsupported_strike"] for item in lanes),
            "records_with_exact_expiration_value": sum(
                item["records_with_exact_expiration_value"] for item in lanes
            ),
            "records_with_exact_label_mismatch": sum(
                item["records_with_exact_label_mismatch"] for item in lanes
            ),
            "conflicting_contracts": len(all_conflicts),
            "conflicting_site_kind_dates": sum(
                len(dates)
                for kinds in conflict_dates.values()
                for dates in kinds.values()
            ),
        },
        "conflict_dates": conflict_dates,
        "conflicts": all_conflicts,
        "lanes": lanes,
        "policy": {
            "label_provider": (
                "NWS CLI before 2026-08-14; immutable first-observed official "
                "TWC report on/after 2026-08-14"
            ),
            "training": "exclude conflict_dates from all chronological splits",
            "backtest": "use the finalized Kalshi market result as the contract outcome",
        },
    }


def write_audit(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def conflict_dates_for(path: Path, location: str, kind: str) -> tuple[str, ...]:
    """Load the audited label-conflict dates for one training lane."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path} is not a supported settlement audit")
    return tuple(
        str(value)
        for value in payload.get("conflict_dates", {}).get(location, {}).get(kind, ())
    )
