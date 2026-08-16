"""Historical all-element station LMP extraction from NOAA's bulletin archive."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import Sequence

from .locations import LOCATIONS, Location
from .station_guidance import (
    all_historical_station_ids,
    atomic_json,
    delete_download,
    parse_guidance_value,
    require_all_kalshi_sites,
    station_site_map,
    write_guidance_parquet,
)
from .storage_budget import StorageBudget
from .supplemental import download_url


LMP_STATION_SCHEMA_VERSION = "lmp_station_guidance_v1"
LMP_ARCHIVE_ROOT = "https://lamp.mdl.nws.noaa.gov/lamp/Data/archives"
LMP_DEFAULT_CYCLES = ("0130", "1230", "1330")
_HEADER = re.compile(
    r"(?m)^\s*([A-Z0-9]{4})\s+GFS\s+LAMP\s+GUIDANCE\s+"
    r"(\d{1,2}/\d{1,2}/\d{2,4})\s+(\d{4})\s+UTC\s*$"
)


def lmp_archive_url(year: int, month: int, cycle_hhmm: str) -> str:
    return f"{LMP_ARCHIVE_ROOT}/lmp_lavtxt.{year:04d}{month:02d}.{cycle_hhmm}z.gz"


def _month_bounds(year: int, month: int) -> tuple[date, date]:
    start = date(year, month, 1)
    following = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    return start, following - timedelta(days=1)


def _parse_bulletin_date(value: str) -> date:
    for pattern in ("%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(value, pattern).date()
        except ValueError:
            pass
    raise ValueError(f"invalid LMP bulletin date {value!r}")


def _fixed_slots(line: str, count: int) -> list[str]:
    padded = line.ljust(5 + 3 * count)
    return [padded[5 + index * 3:8 + index * 3].strip() for index in range(count)]


def _valid_times(issued_at: datetime, utc_hours: Sequence[int]) -> list[datetime]:
    result: list[datetime] = []
    previous = issued_at
    for hour in utc_hours:
        candidate = datetime.combine(previous.date(), time(hour), timezone.utc)
        while candidate <= previous:
            candidate += timedelta(days=1)
        result.append(candidate)
        previous = candidate
    return result


def parse_lmp_station_bulletins(
    text: str,
    *,
    year: int,
    month: int,
    cycle_hhmm: str,
    locations: Sequence[Location] = tuple(LOCATIONS.values()),
    source_sha256: str = "",
    availability_delay_minutes: int = 15,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Parse every element line for each date-valid settlement station."""

    locations = require_all_kalshi_sites(locations)
    target_station_ids = all_historical_station_ids(locations)
    headers = list(_HEADER.finditer(text))
    rows: list[dict[str, object]] = []
    sites_by_date: dict[date, set[str]] = {}
    elements: set[str] = set()
    bulletin_count = 0

    for index, header in enumerate(headers):
        station_id, date_text, issued_hhmm = header.groups()
        if station_id not in target_station_ids:
            continue
        issued_date = _parse_bulletin_date(date_text)
        if (issued_date.year, issued_date.month) != (year, month):
            continue
        site = station_site_map(locations, issued_date).get(station_id)
        if site is None:
            continue
        issued_at = datetime.strptime(
            f"{issued_date.isoformat()} {issued_hhmm}", "%Y-%m-%d %H%M",
        ).replace(tzinfo=timezone.utc)
        archive_cycle_at = datetime.strptime(
            f"{issued_date.isoformat()} {cycle_hhmm}", "%Y-%m-%d %H%M",
        ).replace(tzinfo=timezone.utc)
        available_at_proxy = archive_cycle_at + timedelta(minutes=availability_delay_minutes)
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        block_lines = text[header.end():end].splitlines()
        utc_line = next(
            (line for line in block_lines if line[:5].strip().upper() == "UTC"), None,
        )
        if utc_line is None:
            raise ValueError(f"LMP bulletin {station_id} {issued_at} has no UTC axis")
        utc_tokens = [item for item in _fixed_slots(utc_line, (len(utc_line) - 5) // 3 + 1) if item]
        try:
            utc_hours = [int(item) for item in utc_tokens]
        except ValueError as error:
            raise ValueError(f"invalid LMP UTC axis for {station_id} {issued_at}") from error
        if not utc_hours or any(item not in range(24) for item in utc_hours):
            raise ValueError(f"invalid LMP UTC hours for {station_id} {issued_at}")
        valid_times = _valid_times(issued_at, utc_hours)

        element_lines = 0
        for line in block_lines:
            code = line[:5].strip().upper()
            if code == "UTC" or not re.fullmatch(r"[A-Z0-9]{3}", code):
                continue
            values = _fixed_slots(line, len(valid_times))
            elements.add(code)
            element_lines += 1
            for valid_at, raw_value in zip(valid_times, values):
                numeric_value, is_missing = parse_guidance_value(raw_value)
                rows.append({
                    "source": "lmp",
                    "product": "LAV",
                    "site": site,
                    "station_id": station_id,
                    "archive_cycle_at": archive_cycle_at,
                    "bulletin_issued_at": issued_at,
                    "available_at_proxy": available_at_proxy,
                    "valid_at": valid_at,
                    "forecast_hour": int((valid_at - issued_at).total_seconds() // 3600),
                    "element": code,
                    "raw_value": raw_value,
                    "numeric_value": numeric_value,
                    "is_missing": is_missing,
                    "cycle_hhmm": cycle_hhmm,
                    "source_sha256": source_sha256,
                })
        if not element_lines:
            raise ValueError(f"LMP bulletin {station_id} {issued_at} has no element rows")
        sites_by_date.setdefault(issued_date, set()).add(site)
        bulletin_count += 1

    if not rows:
        raise ValueError("LMP archive contained no target-station guidance")
    expected_sites = {item.slug for item in locations}
    partial = {
        value.isoformat(): sorted(expected_sites - sites)
        for value, sites in sites_by_date.items()
        if sites != expected_sites
    }
    if partial:
        first_date, missing = next(iter(sorted(partial.items())))
        raise ValueError(
            f"LMP {cycle_hhmm} archive is missing settlement sites on {first_date}: "
            + ", ".join(missing)
        )
    month_start, month_end = _month_bounds(year, month)
    present_dates = set(sites_by_date)
    missing_dates = [
        (month_start + timedelta(days=index)).isoformat()
        for index in range((month_end - month_start).days + 1)
        if month_start + timedelta(days=index) not in present_dates
    ]
    diagnostics: dict[str, object] = {
        "bulletin_count": bulletin_count,
        "station_count": len({row["station_id"] for row in rows}),
        "site_count": len({row["site"] for row in rows}),
        "issue_date_count": len(present_dates),
        "first_issue_date": min(present_dates).isoformat(),
        "last_issue_date": max(present_dates).isoformat(),
        "missing_archive_dates": missing_dates,
        "element_count": len(elements),
        "elements": sorted(elements),
    }
    return rows, diagnostics


@dataclass(frozen=True, slots=True)
class LmpMonthlyBackfillConfig:
    year: int
    month: int
    cycle_hhmm: str
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    transient_root: Path = Path("data/transient/lmp")
    output_root: Path = Path("data/features/station_guidance/lmp")
    manifest_root: Path = Path("data/features/station_guidance/manifests/lmp")
    budget: StorageBudget | None = None
    refresh: bool = False
    availability_delay_minutes: int = 15

    def __post_init__(self) -> None:
        if not 2010 <= self.year <= 2100 or not 1 <= self.month <= 12:
            raise ValueError("invalid LMP archive year/month")
        if not re.fullmatch(r"(?:[01]\d|2[0-3])30", self.cycle_hhmm):
            raise ValueError("LMP full station-guidance cycles must be hourly HH30 products")
        object.__setattr__(self, "locations", require_all_kalshi_sites(self.locations))
        for field in ("transient_root", "output_root", "manifest_root"):
            object.__setattr__(self, field, Path(getattr(self, field)))
        if self.availability_delay_minutes < 0:
            raise ValueError("availability_delay_minutes cannot be negative")

    @property
    def stem(self) -> str:
        return f"lmp_lavtxt.{self.year:04d}{self.month:02d}.{self.cycle_hhmm}z"

    @property
    def raw_path(self) -> Path:
        return self.transient_root / f"{self.year:04d}" / f"{self.month:02d}" / f"{self.stem}.gz"

    @property
    def parquet_path(self) -> Path:
        return self.output_root / f"year={self.year:04d}" / f"month={self.month:02d}" / f"{self.stem}.parquet"

    @property
    def manifest_path(self) -> Path:
        return self.manifest_root / f"{self.year:04d}" / f"{self.month:02d}" / f"{self.stem}.json"


def run_lmp_monthly_backfill(config: LmpMonthlyBackfillConfig) -> dict[str, object]:
    """Download one monthly/cycle archive, retain all elements, then delete gzip."""

    if config.manifest_path.exists() and config.parquet_path.exists() and not config.refresh:
        result = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        result["manifest_path"] = str(config.manifest_path)
        return result
    if config.budget is not None:
        config.budget.require(60_000_000, f"LMP {config.year:04d}-{config.month:02d} {config.cycle_hhmm}")
    url = lmp_archive_url(config.year, config.month, config.cycle_hhmm)
    asset = download_url(
        url,
        config.raw_path,
        source="NOAA MDL station LMP archive",
        metadata={
            "year": config.year,
            "month": config.month,
            "cycle_hhmm": config.cycle_hhmm,
            "product": "LAV",
            "station_scope": "all_20_kalshi_settlement_sites",
        },
        refresh=config.refresh,
    )
    compressed = config.raw_path.read_bytes()
    if hashlib.sha256(compressed).hexdigest() != asset.sha256:
        raise RuntimeError("downloaded LMP gzip checksum differs from metadata")
    try:
        text = gzip.decompress(compressed).decode("ascii", "replace")
    except (gzip.BadGzipFile, EOFError) as error:
        raise ValueError(f"invalid LMP archive gzip: {config.raw_path}") from error
    rows, diagnostics = parse_lmp_station_bulletins(
        text,
        year=config.year,
        month=config.month,
        cycle_hhmm=config.cycle_hhmm,
        locations=config.locations,
        source_sha256=asset.sha256,
        availability_delay_minutes=config.availability_delay_minutes,
    )
    row_count, parquet_bytes = write_guidance_parquet(
        rows,
        config.parquet_path,
        schema_version=LMP_STATION_SCHEMA_VERSION,
        source_sha256=asset.sha256,
    )
    delete_download(config.raw_path)
    manifest: dict[str, object] = {
        "schema_version": LMP_STATION_SCHEMA_VERSION,
        "status": "verified",
        "url": url,
        "year": config.year,
        "month": config.month,
        "cycle_hhmm": config.cycle_hhmm,
        "availability_delay_minutes": config.availability_delay_minutes,
        "source_byte_count": asset.byte_count,
        "source_sha256": asset.sha256,
        "fetched_at": asset.fetched_at,
        "upstream_last_modified": asset.upstream_last_modified,
        "parquet_path": str(config.parquet_path),
        "parquet_byte_count": parquet_bytes,
        "row_count": row_count,
        "transient_asset_deleted": True,
        **diagnostics,
    }
    atomic_json(config.manifest_path, manifest)
    manifest["manifest_path"] = str(config.manifest_path)
    return manifest


__all__ = [
    "LMP_ARCHIVE_ROOT", "LMP_DEFAULT_CYCLES", "LMP_STATION_SCHEMA_VERSION",
    "LmpMonthlyBackfillConfig", "lmp_archive_url", "parse_lmp_station_bulletins",
    "run_lmp_monthly_backfill",
]
