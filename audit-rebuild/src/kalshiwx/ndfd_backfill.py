"""Historical NDFD max/min station-patch backfill from NOAA's WMO archive."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, time as wall_time, timedelta, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Callable, Sequence
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np

from .feature_store import PatchRecord, PatchStore, PatchStoreSchema
from .grib import CurvilinearSamplingPlan, GribSelector, read_grib_messages
from .locations import Location
from .nbm_patch_cycle import verify_patch_results
from .patch_pipeline import asset_provenance
from .patches import CONTEXT_PATCH_SPEC, FINE_PATCH_SPEC, Int16Packing, PatchSpec, grid_for_location
from .storage_budget import StorageBudget
from .supplemental import (
    NDFD_BUCKET, USER_AGENT, DownloadedAsset, S3Object, download_url,
    list_s3_objects,
)


NDFD_AWS_ARCHIVE_START = date(2020, 4, 16)
NCEI_TDS = "https://www.ncei.noaa.gov/thredds"
_WMO_TIME = re.compile(r"_(?P<stamp>\d{12})$")
LANES = {
    "high": {
        "parameter": "maxt",
        "designator": "YGUZ88",
        "ncei_designator": "YGUZ98",
        "short_name": "tmax",
        "channel": "maximum_temperature",
        "cutoff_hour": 14,
    },
    "low": {
        "parameter": "mint",
        "designator": "YHUZ88",
        "ncei_designator": "YHUZ98",
        "short_name": "tmin",
        "channel": "minimum_temperature",
        "cutoff_hour": 2,
    },
}


@dataclass(frozen=True, slots=True)
class NdfdProduct:
    provider: str
    key: str
    url: str
    size: int
    last_modified: str | None = None
    etag: str | None = None


def wmo_product_time(key: str) -> datetime:
    match = _WMO_TIME.search(Path(key).name)
    if not match:
        raise ValueError(f"NDFD WMO key has no product timestamp: {key}")
    return datetime.strptime(match["stamp"], "%Y%m%d%H%M").replace(tzinfo=timezone.utc)


def target_valid_time(target_date: date, lane: str) -> datetime:
    if lane == "high":
        return datetime.combine(target_date + timedelta(days=1), wall_time(0), timezone.utc)
    if lane == "low":
        return datetime.combine(target_date, wall_time(12), timezone.utc)
    raise ValueError(f"unsupported NDFD lane: {lane}")


def ndfd_cutoff(target_date: date, lane: str) -> datetime:
    try:
        hour = int(LANES[lane]["cutoff_hour"])
    except KeyError as error:
        raise ValueError(f"unsupported NDFD lane: {lane}") from error
    return datetime.combine(target_date, wall_time(hour), timezone.utc)


def select_wmo_object(target_date: date, lane: str) -> S3Object:
    """Select the most recent full-CONUS WMO product no later than the lane cutoff."""

    try:
        definition = LANES[lane]
    except KeyError as error:
        raise ValueError(f"unsupported NDFD lane: {lane}") from error
    cutoff = ndfd_cutoff(target_date, lane)
    items: list[S3Object] = []
    for day in (cutoff.date() - timedelta(days=1), cutoff.date()):
        prefix = (
            f"wmo/{definition['parameter']}/{day:%Y/%m/%d}/"
        )
        items.extend(list_s3_objects(NDFD_BUCKET, prefix))
    candidates = [
        item for item in items
        if Path(item.key).name.startswith(f"{definition['designator']}_")
        and wmo_product_time(item.key) <= cutoff
    ]
    if not candidates:
        raise FileNotFoundError(
            f"no full-CONUS NDFD {definition['parameter']} WMO product at or before {cutoff}"
        )
    return max(candidates, key=lambda item: wmo_product_time(item.key))


def _read_url(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 7:
                raise
            retry_after = error.headers.get("Retry-After")
            delay = (
                int(retry_after)
                if retry_after and retry_after.isdigit()
                else min(30, 2**attempt)
            )
        except urllib.error.URLError:
            if attempt == 7:
                raise
            delay = min(30, 2**attempt)
        time.sleep(max(1, delay))
    raise RuntimeError(f"failed to read {url}")


def _data_size(element: ET.Element) -> int:
    text = (element.text or "0").strip()
    units = element.attrib.get("units", "bytes").lower()
    factor = {
        "bytes": 1,
        "kbytes": 1_000,
        "mbytes": 1_000_000,
        "gbytes": 1_000_000_000,
    }.get(units)
    if factor is None:
        raise ValueError(f"unsupported NCEI THREDDS data-size unit: {units}")
    return max(1, int(float(text) * factor))


@lru_cache(maxsize=2)
def _ncei_catalog_products(day: date) -> tuple[NdfdProduct, ...]:
    """Read one NCEI day catalog and retain only the two full-CONUS lanes."""

    catalog_url = (
        f"{NCEI_TDS}/catalog/model-ndfd-file_kwbn-old/"
        f"{day:%Y%m}/{day:%Y%m%d}/catalog.xml"
    )
    root = ET.fromstring(_read_url(catalog_url))
    namespace = {
        "t": "http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0"
    }
    wanted = {str(value["ncei_designator"]) for value in LANES.values()}
    products: list[NdfdProduct] = []
    for dataset in root.findall(".//t:dataset[@urlPath]", namespace):
        key = dataset.attrib["urlPath"]
        if not any(
            Path(key).name.startswith(f"{designator}_KWBN_")
            for designator in wanted
        ):
            continue
        size_element = dataset.find("t:dataSize", namespace)
        modified_element = dataset.find("t:date[@type='modified']", namespace)
        products.append(NdfdProduct(
            provider="ncei_thredds",
            key=key,
            url=f"{NCEI_TDS}/fileServer/{key}",
            size=_data_size(size_element) if size_element is not None else 1,
            last_modified=(
                (modified_element.text or "").strip()
                if modified_element is not None
                else None
            ),
        ))
    return tuple(products)


def select_ncei_wmo_product(target_date: date, lane: str) -> NdfdProduct:
    """Select the pre-AWS full-CONUS WMO product from NCEI's dated archive."""

    try:
        designator = str(LANES[lane]["ncei_designator"])
    except KeyError as error:
        raise ValueError(f"unsupported NDFD lane: {lane}") from error
    cutoff = ndfd_cutoff(target_date, lane)
    for day in (cutoff.date(), cutoff.date() - timedelta(days=1)):
        candidates = [
            item
            for item in _ncei_catalog_products(day)
            if Path(item.key).name.startswith(f"{designator}_KWBN_")
            and wmo_product_time(item.key) <= cutoff
        ]
        if candidates:
            return max(candidates, key=lambda item: wmo_product_time(item.key))
    raise FileNotFoundError(
        f"no full-CONUS NCEI NDFD product {designator} at or before {cutoff}"
    )


def select_ndfd_product(target_date: date, lane: str) -> NdfdProduct:
    if target_date < NDFD_AWS_ARCHIVE_START:
        return select_ncei_wmo_product(target_date, lane)
    item = select_wmo_object(target_date, lane)
    return NdfdProduct(
        provider="aws_open_data",
        key=item.key,
        url=item.url,
        size=item.size,
        last_modified=item.last_modified or None,
        etag=item.etag or None,
    )


@dataclass(frozen=True, slots=True)
class NdfdBackfillConfig:
    target_date: date
    lane: str
    locations: tuple[Location, ...]
    output_root: Path
    transient_root: Path
    manifest_root: Path
    budget: StorageBudget
    patch_specs: tuple[PatchSpec, ...] = (FINE_PATCH_SPEC, CONTEXT_PATCH_SPEC)
    max_distance_km: float = 20.0
    refresh: bool = False

    def __post_init__(self) -> None:
        if self.lane not in LANES:
            raise ValueError(f"unsupported NDFD lane: {self.lane}")
        if len(self.locations) != 20 or len({item.slug for item in self.locations}) != 20:
            raise ValueError("NDFD production backfill requires all 20 sites")
        if self.max_distance_km <= 0:
            raise ValueError("max_distance_km must be positive")

    @property
    def manifest_path(self) -> Path:
        return (
            Path(self.manifest_root) / f"{self.target_date:%Y/%m}"
            / f"{self.target_date.isoformat()}-{self.lane}.json"
        )


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _delete_asset(asset: DownloadedAsset | dict[str, object]) -> None:
    path = Path(asset.local_path if isinstance(asset, DownloadedAsset) else str(asset["local_path"]))
    path.unlink(missing_ok=True)
    path.with_suffix(path.suffix + ".metadata.json").unlink(missing_ok=True)


def _extract(
    path: Path,
    config: NdfdBackfillConfig,
    *,
    issued_at: datetime,
    available_at: datetime,
    ingested_at: datetime,
    source_checksum: str,
) -> list[dict[str, object]]:
    definition = LANES[config.lane]
    selector = GribSelector(
        str(definition["short_name"]), "heightAboveGround", 2,
        str(definition["channel"]),
    )
    desired_valid = target_valid_time(config.target_date, config.lane)
    matches = [
        message for _selector, message in read_grib_messages(path, [selector])
        if message.inventory.valid_at
        and datetime.fromisoformat(message.inventory.valid_at).astimezone(timezone.utc)
        == desired_valid
    ]
    if len(matches) != 1:
        raise ValueError(
            f"{path}: expected one {definition['short_name']} message valid "
            f"{desired_valid.isoformat()}, found {len(matches)}"
        )
    message = matches[0]

    targets: list[tuple[Location, PatchSpec, int, int]] = []
    latitude_parts, longitude_parts = [], []
    cursor = 0
    for location in config.locations:
        for spec in config.patch_specs:
            grid = grid_for_location(location, spec)
            size = spec.rows * spec.columns
            targets.append((location, spec, cursor, cursor + size))
            latitude_parts.append(grid.latitude.ravel())
            longitude_parts.append(grid.longitude.ravel())
            cursor += size
    plan = CurvilinearSamplingPlan.build(
        message.latitudes, message.longitudes,
        np.concatenate(latitude_parts), np.concatenate(longitude_parts),
        method="nearest", max_distance_km=config.max_distance_km,
    )
    sampled, available = plan.sample(message.values)

    results: list[dict[str, object]] = []
    feature_block = f"{config.lane}-{definition['parameter']}-v1"
    for spec in config.patch_specs:
        schema = PatchStoreSchema(
            source="ndfd", feature_block=feature_block, patch=spec,
            channels=(str(definition["channel"]),), time_count=1,
            packing=Int16Packing((0.01,), (273.15,)),
            extractor_version="ndfd-wmo-patches-v1",
        )
        store = PatchStore(config.output_root, schema)
        for location, target_spec, start, end in targets:
            if target_spec != spec:
                continue
            values = sampled[start:end].reshape(1, 1, *spec.shape)
            mask = available[start:end].reshape(1, 1, *spec.shape)
            shard, row, record_id = store.append(PatchRecord(
                site=location.slug, issued_at=issued_at,
                available_at=available_at, ingested_at=ingested_at,
                valid_times=(desired_valid,), values=values, available=mask,
                source_checksum=source_checksum,
            ))
            results.append({
                "site": location.slug, "patch": spec.identifier,
                "shard": str(shard), "row": row, "record_id": record_id,
            })
    return results


def run_ndfd_backfill(
    config: NdfdBackfillConfig,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Download one small WMO GRIB, extract all sites, verify, and delete it."""

    if config.manifest_path.exists() and not config.refresh:
        manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "verified":
            raise RuntimeError(f"incomplete NDFD manifest: {config.manifest_path}")
        _delete_asset(manifest["asset"])
        manifest["manifest_path"] = str(config.manifest_path)
        return manifest

    item = select_ndfd_product(config.target_date, config.lane)
    config.budget.require(item.size, f"NDFD {config.target_date} {config.lane}")
    destination = (
        Path(config.transient_root) / config.lane
        / f"{config.target_date:%Y/%m/%d}" / Path(item.key).name
    )
    asset = download_url(
        item.url,
        destination,
        source="NOAA NDFD historical WMO archive",
        metadata={
            "target_date": config.target_date.isoformat(),
            "lane": config.lane,
            "wmo_product_time": wmo_product_time(item.key).isoformat(),
            "decision_cutoff": ndfd_cutoff(config.target_date, config.lane).isoformat(),
            "provider": item.provider,
            "availability": (
                "s3_last_modified"
                if item.provider == "aws_open_data"
                else (
                    "wmo_product_time_proxy; operational dissemination "
                    "latency unavailable"
                )
            ),
        },
        refresh=config.refresh,
        upstream_last_modified=item.last_modified,
        upstream_etag=item.etag,
    )
    if progress:
        progress(f"downloaded {asset.byte_count} bytes")
    available_at, ingested_at, checksum = asset_provenance(Path(asset.local_path))
    issued_at = wmo_product_time(item.key)
    if item.provider == "ncei_thredds":
        available_at = issued_at
    elif available_at < issued_at:
        available_at = issued_at
    results = _extract(
        Path(asset.local_path), config, issued_at=issued_at,
        available_at=available_at, ingested_at=ingested_at,
        source_checksum=checksum,
    )
    verification = verify_patch_results(
        results, expected=len(config.locations) * len(config.patch_specs),
    )
    manifest: dict[str, object] = {
        "schema_version": "ndfd_wmo_backfill_v1",
        "status": "verified",
        "target_date": config.target_date.isoformat(),
        "lane": config.lane,
        "provider": item.provider,
        "decision_cutoff": ndfd_cutoff(config.target_date, config.lane).isoformat(),
        "issued_at": issued_at.isoformat(),
        "available_at": available_at.isoformat(),
        "ingested_at": ingested_at.isoformat(),
        "valid_at": target_valid_time(config.target_date, config.lane).isoformat(),
        "asset": asdict(asset),
        "source_checksum": checksum,
        "extraction_results": results,
        "verification": verification,
        "transient_asset_deleted": False,
        "storage": config.budget.snapshot().to_dict(),
    }
    _atomic_json(config.manifest_path, manifest)
    _delete_asset(asset)
    manifest["transient_asset_deleted"] = True
    manifest["transient_asset_deleted_at"] = datetime.now(timezone.utc).isoformat()
    _atomic_json(config.manifest_path, manifest)
    manifest["manifest_path"] = str(config.manifest_path)
    return manifest


__all__ = [
    "LANES", "NDFD_AWS_ARCHIVE_START", "NdfdBackfillConfig", "NdfdProduct",
    "ndfd_cutoff", "run_ndfd_backfill", "select_ndfd_product",
    "select_ncei_wmo_product", "select_wmo_object", "target_valid_time",
    "wmo_product_time",
]
