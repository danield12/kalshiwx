"""Shared utilities for compact, auditable station-guidance archives."""

from __future__ import annotations

from datetime import date, datetime, timezone
import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .locations import LOCATIONS, Location


GUIDANCE_MISSING_TOKENS = frozenset({"", "X", "999", "-99"})


def require_all_kalshi_sites(locations: Sequence[Location]) -> tuple[Location, ...]:
    """Reject partial production archives that could masquerade as all-site data."""

    locations = tuple(locations)
    slugs = [item.slug for item in locations]
    if len(slugs) != 20 or len(set(slugs)) != 20 or set(slugs) != set(LOCATIONS):
        raise ValueError("station-guidance production backfill requires all 20 Kalshi sites")
    return locations


def station_site_map(locations: Sequence[Location], on_date: date) -> dict[str, str]:
    """Map the settlement station valid on one date to its Kalshi site slug."""

    result: dict[str, str] = {}
    for location in locations:
        matches = []
        for source in location.cli_history:
            starts = source.start_date is None or date.fromisoformat(source.start_date) <= on_date
            ends = source.end_date is None or on_date <= date.fromisoformat(source.end_date)
            if starts and ends:
                matches.append(source.station_id.upper())
        if len(matches) != 1:
            raise ValueError(
                f"expected one settlement station for {location.slug} on {on_date}; "
                f"found {matches}"
            )
        station_id = matches[0]
        if station_id in result:
            raise ValueError(f"settlement station {station_id} maps to multiple sites")
        result[station_id] = location.slug
    return result


def all_historical_station_ids(locations: Sequence[Location]) -> frozenset[str]:
    return frozenset(
        source.station_id.upper()
        for location in locations
        for source in location.cli_history
    )


def parse_guidance_value(raw_value: str) -> tuple[float | None, bool]:
    """Retain categorical values while exposing numeric values when possible."""

    normalized = raw_value.strip()
    if normalized in GUIDANCE_MISSING_TOKENS:
        return None, True
    try:
        return float(normalized), False
    except ValueError:
        return None, False


def parse_http_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    from email.utils import parsedate_to_datetime

    try:
        parsed = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def atomic_json(path: Path, value: Mapping[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_guidance_parquet(
    rows: Iterable[Mapping[str, object]],
    path: Path,
    *,
    schema_version: str,
    source_sha256: str,
) -> tuple[int, int]:
    """Atomically write and verify a Zstd Parquet station-guidance table."""

    import pyarrow as pa
    import pyarrow.parquet as pq

    materialized = list(rows)
    if not materialized:
        raise ValueError("station guidance contained no usable rows")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    table = pa.Table.from_pylist(materialized)
    metadata = {
        **(table.schema.metadata or {}),
        b"kalshiwx_schema": schema_version.encode(),
        b"source_sha256": source_sha256.encode(),
    }
    table = table.replace_schema_metadata(metadata)
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        compression_level=9,
        use_dictionary=True,
    )
    verified = pq.read_table(temporary)
    if verified.num_rows != len(materialized):
        temporary.unlink(missing_ok=True)
        raise RuntimeError("station-guidance Parquet row-count verification failed")
    file_metadata = pq.read_metadata(temporary).metadata or {}
    if file_metadata.get(b"source_sha256") != source_sha256.encode():
        temporary.unlink(missing_ok=True)
        raise RuntimeError("station-guidance Parquet provenance verification failed")
    temporary.replace(path)
    return len(materialized), path.stat().st_size


def delete_download(path: Path) -> None:
    path = Path(path)
    path.unlink(missing_ok=True)
    path.with_suffix(path.suffix + ".metadata.json").unlink(missing_ok=True)


__all__ = [
    "GUIDANCE_MISSING_TOKENS", "all_historical_station_ids", "atomic_json",
    "delete_download", "parse_guidance_value", "parse_http_datetime",
    "require_all_kalshi_sites", "station_site_map", "write_guidance_parquet",
]
