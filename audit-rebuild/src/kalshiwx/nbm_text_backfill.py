"""All-element extraction of NBM station text products for Kalshi sites."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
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
    parse_http_datetime,
    require_all_kalshi_sites,
    station_site_map,
    write_guidance_parquet,
)
from .storage_budget import StorageBudget
from .supplemental import NBM_BUCKET, download_url


NBM_TEXT_SCHEMA_VERSION = "nbm_station_text_v1"
NBM_TEXT_PRODUCTS = ("nbh", "nbs", "nbe", "nbx", "nbp")
NBM_TEXT_DECISION_CYCLES = (0, 1, 12, 13)
_HEADER = re.compile(
    r"(?m)^\s*([A-Z0-9]{4,6})\s+NBM\s+V([0-9.]+)\s+([A-Z]{3})\s+GUIDANCE\s+"
    r"(\d{1,2}/\d{1,2}/\d{2,4})\s+(\d{4})\s+UTC\s*$"
)
_ROW_CODE = re.compile(r"^\s*([A-Z][A-Z0-9]{2,5})(?:\s+|$)")


def nbm_text_availability_delay(cycle_hour: int) -> int:
    """Conservative NOAA schedule proxy; 01Z/13Z are special early products."""
    return 0 if cycle_hour in {1, 13} else 45


def nbm_text_url(initialized_at: datetime, product: str) -> str:
    initialized_at = initialized_at.astimezone(timezone.utc)
    product = product.lower()
    if product not in NBM_TEXT_PRODUCTS:
        raise ValueError(f"unknown NBM text product {product!r}")
    key = (
        f"blend.{initialized_at:%Y%m%d}/{initialized_at:%H}/text/"
        f"blend_{product}tx.t{initialized_at:%H}z"
    )
    return f"https://{NBM_BUCKET}.s3.amazonaws.com/{key}"


def _parse_date(value: str) -> datetime:
    for pattern in ("%m/%d/%Y %H%M", "%m/%d/%y %H%M"):
        try:
            return datetime.strptime(value, pattern).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    raise ValueError(f"invalid NBM bulletin timestamp {value!r}")


def _axis(line: str, code: str) -> tuple[list[int], list[int]]:
    prefix = _ROW_CODE.match(line)
    if prefix is None or prefix.group(1) != code:
        raise ValueError(f"invalid NBM {code} axis")
    matches = list(re.finditer(r"-?\d+", line[prefix.end():]))
    values = [int(item.group()) for item in matches]
    field_starts = [
        prefix.end() + item.end() - 3
        for item in matches
    ]
    return values, field_starts


def _aligned_values(line: str, field_starts: Sequence[int]) -> dict[int, str]:
    """Read fixed three-character fields, including adjacent and sparse values."""

    values = {
        index: line[start:start + 3].replace("|", "").strip()
        for index, start in enumerate(field_starts)
    }
    return values if any(values.values()) else {}


def parse_nbm_station_text(
    text: str,
    *,
    initialized_at: datetime,
    product: str,
    locations: Sequence[Location] = tuple(LOCATIONS.values()),
    source_sha256: str = "",
    upstream_available_at: datetime | None = None,
    availability_delay_minutes: int | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Retain every station element, including sparse probability rows."""

    initialized_at = initialized_at.astimezone(timezone.utc)
    locations = require_all_kalshi_sites(locations)
    product = product.lower()
    if product not in NBM_TEXT_PRODUCTS:
        raise ValueError(f"unknown NBM text product {product!r}")
    target_station_ids = all_historical_station_ids(locations)
    site_map = station_site_map(locations, initialized_at.date())
    headers = list(_HEADER.finditer(text))
    rows: list[dict[str, object]] = []
    sites: set[str] = set()
    stations: set[str] = set()
    elements: set[str] = set()
    versions: set[str] = set()
    if availability_delay_minutes is None:
        availability_delay_minutes = nbm_text_availability_delay(initialized_at.hour)
    if availability_delay_minutes < 0:
        raise ValueError("availability_delay_minutes cannot be negative")
    available_at_proxy = initialized_at + timedelta(minutes=availability_delay_minutes)

    for index, header in enumerate(headers):
        station_id, version, header_product, date_text, hhmm = header.groups()
        if station_id not in target_station_ids:
            continue
        if header_product.lower() != product:
            continue
        site = site_map.get(station_id)
        if site is None:
            continue
        bulletin_issued_at = _parse_date(f"{date_text} {hhmm}")
        if bulletin_issued_at != initialized_at:
            raise ValueError(
                f"NBM {product.upper()} header cycle {bulletin_issued_at} differs from "
                f"requested cycle {initialized_at}"
            )
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        block_lines = text[header.end():end].splitlines()
        fhr_line = next(
            (line for line in block_lines if _ROW_CODE.match(line) and _ROW_CODE.match(line).group(1) == "FHR"),
            None,
        )
        if fhr_line is not None:
            forecast_hours, centers = _axis(fhr_line, "FHR")
        else:
            utc_line = next(
                (line for line in block_lines if _ROW_CODE.match(line) and _ROW_CODE.match(line).group(1) == "UTC"),
                None,
            )
            if utc_line is None:
                raise ValueError(f"NBM {product.upper()} {station_id} has no FHR or UTC axis")
            utc_hours, centers = _axis(utc_line, "UTC")
            if not utc_hours or any(value not in range(24) for value in utc_hours):
                raise ValueError(f"invalid NBM UTC axis for {station_id}")
            forecast_hours = list(range(1, len(utc_hours) + 1))
        if not forecast_hours or any(value < 0 for value in forecast_hours):
            raise ValueError(f"invalid NBM forecast-hour axis for {station_id}")

        station_element_count = 0
        for line in block_lines:
            match = _ROW_CODE.match(line)
            if match is None:
                continue
            code = match.group(1)
            if code in {"UTC", "FHR", "DATE", "SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT"}:
                continue
            values = _aligned_values(line, centers)
            if not values:
                continue
            elements.add(code)
            station_element_count += 1
            for axis_index, forecast_hour in enumerate(forecast_hours):
                raw_value = values.get(axis_index, "")
                numeric_value, is_missing = parse_guidance_value(raw_value)
                rows.append({
                    "source": "nbm",
                    "product": product.upper(),
                    "site": site,
                    "station_id": station_id,
                    "initialized_at": initialized_at,
                    "bulletin_issued_at": bulletin_issued_at,
                    "available_at_proxy": available_at_proxy,
                    "upstream_available_at": upstream_available_at,
                    "valid_at": initialized_at + timedelta(hours=forecast_hour),
                    "forecast_hour": forecast_hour,
                    "element": code,
                    "raw_value": raw_value,
                    "numeric_value": numeric_value,
                    "is_missing": is_missing,
                    "nbm_version": version,
                    "source_sha256": source_sha256,
                })
        if station_element_count == 0:
            raise ValueError(f"NBM {product.upper()} {station_id} has no element rows")
        sites.add(site)
        stations.add(station_id)
        versions.add(version)

    expected_sites = {item.slug for item in locations}
    if sites != expected_sites:
        raise ValueError(
            f"NBM {product.upper()} is missing settlement sites: "
            + ", ".join(sorted(expected_sites - sites))
        )
    diagnostics: dict[str, object] = {
        "site_count": len(sites),
        "station_count": len(stations),
        "element_count": len(elements),
        "elements": sorted(elements),
        "nbm_versions": sorted(versions),
        "first_forecast_hour": min(row["forecast_hour"] for row in rows),
        "last_forecast_hour": max(row["forecast_hour"] for row in rows),
    }
    return rows, diagnostics


@dataclass(frozen=True, slots=True)
class NbmTextBackfillConfig:
    initialized_at: datetime
    product: str
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    transient_root: Path = Path("data/transient/nbm-text")
    output_root: Path = Path("data/features/station_guidance/nbm")
    manifest_root: Path = Path("data/features/station_guidance/manifests/nbm")
    budget: StorageBudget | None = None
    refresh: bool = False
    availability_delay_minutes: int | None = None

    def __post_init__(self) -> None:
        initialized = self.initialized_at.astimezone(timezone.utc)
        if initialized.minute or initialized.second or initialized.microsecond:
            raise ValueError("NBM text cycle must be on an exact UTC hour")
        object.__setattr__(self, "initialized_at", initialized)
        product = self.product.lower()
        if product not in NBM_TEXT_PRODUCTS:
            raise ValueError(f"unknown NBM text product {product!r}")
        object.__setattr__(self, "product", product)
        object.__setattr__(self, "locations", require_all_kalshi_sites(self.locations))
        for field in ("transient_root", "output_root", "manifest_root"):
            object.__setattr__(self, field, Path(getattr(self, field)))
        if self.availability_delay_minutes is None:
            object.__setattr__(
                self, "availability_delay_minutes",
                nbm_text_availability_delay(initialized.hour),
            )
        if self.availability_delay_minutes is not None and self.availability_delay_minutes < 0:
            raise ValueError("availability_delay_minutes cannot be negative")

    @property
    def stem(self) -> str:
        return f"blend_{self.product}tx.t{self.initialized_at:%H}z"

    @property
    def raw_path(self) -> Path:
        return self.transient_root / f"blend.{self.initialized_at:%Y%m%d}" / f"{self.initialized_at:%H}" / self.stem

    @property
    def parquet_path(self) -> Path:
        return (
            self.output_root / f"product={self.product}" / f"year={self.initialized_at:%Y}"
            / f"month={self.initialized_at:%m}" / f"day={self.initialized_at:%d}"
            / f"{self.stem}.parquet"
        )

    @property
    def manifest_path(self) -> Path:
        return (
            self.manifest_root / f"{self.initialized_at:%Y}" / f"{self.initialized_at:%m}"
            / f"{self.initialized_at:%d}" / f"{self.stem}.json"
        )


def run_nbm_text_backfill(config: NbmTextBackfillConfig) -> dict[str, object]:
    """Download, filter, verify, and clean one NBM station-text product."""

    if config.manifest_path.exists() and config.parquet_path.exists() and not config.refresh:
        result = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        result["manifest_path"] = str(config.manifest_path)
        return result
    if config.budget is not None:
        config.budget.require(
            80_000_000,
            f"NBM {config.product.upper()} {config.initialized_at:%Y-%m-%d %H}Z",
        )
    url = nbm_text_url(config.initialized_at, config.product)
    asset = download_url(
        url,
        config.raw_path,
        source="NOAA NBM NODD station text",
        metadata={
            "initialized_at": config.initialized_at.isoformat(),
            "product": config.product.upper(),
            "station_scope": "all_20_kalshi_settlement_sites",
        },
        refresh=config.refresh,
    )
    raw = config.raw_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != asset.sha256:
        raise RuntimeError("downloaded NBM text checksum differs from metadata")
    upstream_available_at = parse_http_datetime(asset.upstream_last_modified)
    rows, diagnostics = parse_nbm_station_text(
        raw.decode("ascii", "replace"),
        initialized_at=config.initialized_at,
        product=config.product,
        locations=config.locations,
        source_sha256=asset.sha256,
        upstream_available_at=upstream_available_at,
        availability_delay_minutes=config.availability_delay_minutes,
    )
    row_count, parquet_bytes = write_guidance_parquet(
        rows,
        config.parquet_path,
        schema_version=NBM_TEXT_SCHEMA_VERSION,
        source_sha256=asset.sha256,
    )
    delete_download(config.raw_path)
    manifest: dict[str, object] = {
        "schema_version": NBM_TEXT_SCHEMA_VERSION,
        "status": "verified",
        "url": url,
        "initialized_at": config.initialized_at.isoformat(),
        "product": config.product.upper(),
        "availability_delay_minutes": config.availability_delay_minutes,
        "source_byte_count": asset.byte_count,
        "source_sha256": asset.sha256,
        "fetched_at": asset.fetched_at,
        "upstream_last_modified": asset.upstream_last_modified,
        "upstream_available_at": upstream_available_at.isoformat() if upstream_available_at else None,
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
    "NBM_TEXT_DECISION_CYCLES", "NBM_TEXT_PRODUCTS", "NBM_TEXT_SCHEMA_VERSION",
    "NbmTextBackfillConfig", "nbm_text_availability_delay", "nbm_text_url",
    "parse_nbm_station_text", "run_nbm_text_backfill",
]
