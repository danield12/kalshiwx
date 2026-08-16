"""Stream GOES cloud-mask granules into fixed station-centred patch shards."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from .feature_store import PatchRecord, PatchStore, PatchStoreSchema
from .locations import Location
from .patches import CONTEXT_PATCH_SPEC, FINE_PATCH_SPEC, Int16Packing, PatchSpec, grid_for_location
from .storage_budget import StorageBudget
from .supplemental import (
    DownloadedAsset, download_s3_object, list_goes_scans, parse_utc,
)


GOES_EAST_19_OPERATIONAL = datetime(2025, 4, 7, 15, 0, tzinfo=timezone.utc)
GOES_WEST_18_OPERATIONAL = datetime(2023, 1, 4, 18, 0, tzinfo=timezone.utc)
GOES_LONGITUDES = {16: -75.2, 17: -137.2, 18: -137.0, 19: -75.2}
EAST_WEST_BOUNDARY = (GOES_LONGITUDES[16] + GOES_LONGITUDES[17]) / 2
GOES_CHANNELS = ("binary_cloud_mask", "cloud_mask", "cloud_probability")
GOES_PACKING = Int16Packing((1.0, 1.0, 1 / 32767), (0.0, 0.0, 0.0))


def operational_goes_pair(at: datetime) -> tuple[int, int]:
    """Return the operational east/west satellite numbers at a UTC instant."""

    at = at.astimezone(timezone.utc)
    east = 19 if at >= GOES_EAST_19_OPERATIONAL else 16
    west = 18 if at >= GOES_WEST_18_OPERATIONAL else 17
    return east, west


def route_locations(
    locations: Sequence[Location], at: datetime,
) -> dict[int, tuple[Location, ...]]:
    east, west = operational_goes_pair(at)
    result = {
        east: tuple(item for item in locations if item.longitude >= EAST_WEST_BOUNDARY),
        west: tuple(item for item in locations if item.longitude < EAST_WEST_BOUNDARY),
    }
    return {satellite: values for satellite, values in result.items() if values}


def fixed_slots(start: datetime, end: datetime, every_minutes: int) -> tuple[datetime, ...]:
    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if end <= start or every_minutes < 1:
        raise ValueError("GOES interval and cadence must be positive")
    result = []
    cursor = start
    while cursor < end:
        result.append(cursor)
        cursor += timedelta(minutes=every_minutes)
    return tuple(result)


def assign_scans_to_slots(
    slots: Sequence[datetime],
    scans: Sequence[tuple[datetime, object]],
    *,
    tolerance_minutes: float = 10.0,
) -> tuple[tuple[datetime, object] | None, ...]:
    """Assign each scan at most once to its nearest fixed model-time slot."""

    result: list[tuple[datetime, object] | None] = [None] * len(slots)
    candidates: list[tuple[float, int, datetime, object]] = []
    for scan_time, item in scans:
        for index, slot in enumerate(slots):
            delta = abs((scan_time - slot).total_seconds())
            if delta <= tolerance_minutes * 60:
                candidates.append((delta, index, scan_time, item))
    used_items: set[str] = set()
    for _delta, index, scan_time, item in sorted(candidates, key=lambda value: value[0]):
        identity = str(getattr(item, "key", id(item)))
        if result[index] is None and identity not in used_items:
            result[index] = (scan_time, item)
            used_items.add(identity)
    return tuple(result)


@dataclass(frozen=True, slots=True)
class _SamplingPlan:
    y_indices: np.ndarray
    x_indices: np.ndarray
    inside: np.ndarray


def _nearest_indices(axis: np.ndarray, targets: np.ndarray) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    reversed_axis = axis[0] > axis[-1]
    ordered = axis[::-1] if reversed_axis else axis
    right = np.clip(np.searchsorted(ordered, targets), 0, len(ordered) - 1)
    left = np.clip(right - 1, 0, len(ordered) - 1)
    choose_right = np.abs(ordered[right] - targets) < np.abs(targets - ordered[left])
    indices = np.where(choose_right, right, left)
    return (len(axis) - 1 - indices if reversed_axis else indices).astype(np.int64)


def _sampling_plan(dataset, latitude: np.ndarray, longitude: np.ndarray) -> _SamplingPlan:
    from pyproj import CRS, Transformer

    projection = dataset["goes_imager_projection"].attrs
    height = float(projection["perspective_point_height"])
    crs = CRS.from_proj4(
        f"+proj=geos +h={height} "
        f"+lon_0={float(projection['longitude_of_projection_origin'])} "
        f"+a={float(projection['semi_major_axis'])} "
        f"+b={float(projection['semi_minor_axis'])} "
        f"+sweep={projection.get('sweep_angle_axis', 'x')} +units=m +no_defs"
    )
    transformer = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    x_m, y_m = transformer.transform(longitude, latitude)
    x_target, y_target = np.asarray(x_m) / height, np.asarray(y_m) / height
    x_axis = np.asarray(dataset["x"].values, dtype=np.float64)
    y_axis = np.asarray(dataset["y"].values, dtype=np.float64)
    inside = (
        np.isfinite(x_target) & np.isfinite(y_target)
        & (x_target >= min(x_axis[0], x_axis[-1]))
        & (x_target <= max(x_axis[0], x_axis[-1]))
        & (y_target >= min(y_axis[0], y_axis[-1]))
        & (y_target <= max(y_axis[0], y_axis[-1]))
    )
    safe_x = np.where(inside, x_target, x_axis[0])
    safe_y = np.where(inside, y_target, y_axis[0])
    return _SamplingPlan(
        y_indices=_nearest_indices(y_axis, safe_y),
        x_indices=_nearest_indices(x_axis, safe_x),
        inside=inside,
    )


def extract_cloud_mask(
    path: Path,
    targets: Sequence[tuple[Location, PatchSpec]],
    plans: dict[tuple[str, str], _SamplingPlan],
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Decode one ACMC NetCDF and sample its three useful cloud channels."""

    import xarray as xr

    output: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    with xr.open_dataset(path, engine="netcdf4", decode_cf=True, mask_and_scale=True) as dataset:
        required = {"BCM", "DQF", "x", "y", "goes_imager_projection"}
        missing = required - set(dataset.variables)
        if missing:
            raise ValueError(f"{path} is missing GOES variables: {sorted(missing)}")
        binary = np.asarray(dataset["BCM"].values, dtype=np.float32)
        unavailable = np.full(binary.shape, np.nan, dtype=np.float32)
        fields = [
            binary,
            (
                np.asarray(dataset["ACM"].values, dtype=np.float32)
                if "ACM" in dataset.variables else unavailable
            ),
            (
                np.asarray(dataset["Cloud_Probabilities"].values, dtype=np.float32)
                if "Cloud_Probabilities" in dataset.variables else unavailable
            ),
        ]
        quality = np.asarray(dataset["DQF"].values)
        for location, spec in targets:
            key = (location.slug, spec.identifier)
            if key not in plans:
                grid = grid_for_location(location, spec)
                plans[key] = _sampling_plan(dataset, grid.latitude, grid.longitude)
            plan = plans[key]
            values = np.stack([
                field[plan.y_indices, plan.x_indices] for field in fields
            ])
            available = (
                plan.inside[None, ...]
                & np.isfinite(values)
                & (quality[plan.y_indices, plan.x_indices][None, ...] == 0)
            )
            output[key] = (
                np.where(available, values, np.nan).astype(np.float32),
                available,
            )
    return output


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _delete_asset(asset: DownloadedAsset) -> None:
    path = Path(asset.local_path)
    path.unlink(missing_ok=True)
    path.with_suffix(path.suffix + ".metadata.json").unlink(missing_ok=True)


def run_goes_backfill_window(
    start: datetime,
    end: datetime,
    locations: Sequence[Location],
    *,
    output_root: Path,
    transient_root: Path,
    manifest_root: Path,
    budget: StorageBudget,
    product: str = "ABI-L2-ACMC",
    every_minutes: int = 15,
    download_workers: int = 1,
    patch_specs: Sequence[PatchSpec] = (FINE_PATCH_SPEC, CONTEXT_PATCH_SPEC),
    refresh: bool = False,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    """Download bounded granule batches, extract them, and delete transient files."""

    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if download_workers < 1:
        raise ValueError("download_workers must be at least 1")
    slots = fixed_slots(start, end, every_minutes)
    routes = route_locations(locations, start)
    manifest_path = (
        Path(manifest_root)
        / f"{start:%Y/%m}"
        / f"{start:%Y%m%dT%H%MZ}-{end:%Y%m%dT%H%MZ}.json"
    )
    if manifest_path.exists() and not refresh:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("status") != "verified":
            raise RuntimeError(f"incomplete GOES manifest: {manifest_path}")
        manifest["manifest_path"] = str(manifest_path)
        return manifest

    cells = sum(
        len(site_group) * sum(spec.rows * spec.columns for spec in patch_specs)
        for site_group in routes.values()
    )
    budget.require(
        cells * len(slots) * len(GOES_CHANNELS) * 3,
        f"GOES compact output {start:%Y-%m-%d}",
    )
    satellite_results: dict[str, object] = {}
    total_slots = len(slots) * len(routes)
    completed_slots = 0
    for satellite, site_group in routes.items():
        targets = [(location, spec) for location in site_group for spec in patch_specs]
        tensors = {
            (location.slug, spec.identifier): np.full(
                (len(slots), len(GOES_CHANNELS), *spec.shape), np.nan, dtype=np.float32,
            )
            for location, spec in targets
        }
        masks = {key: np.zeros(value.shape, dtype=bool) for key, value in tensors.items()}
        scans = list_goes_scans(
            product, start, end, satellite=satellite, every_minutes=1,
        )
        assigned = assign_scans_to_slots(slots, scans)
        slot_manifest: list[dict[str, object] | None] = [None] * len(slots)
        jobs = []
        for index, assignment in enumerate(assigned):
            if assignment is None:
                slot_manifest[index] = {"slot": slots[index].isoformat(), "status": "missing"}
                completed_slots += 1
                if progress:
                    progress("goes", completed_slots, total_slots)
                continue
            jobs.append((index, assignment))

        def download_slot(index, assignment):
            scan_time, item = assignment
            budget.require(int(getattr(item, "size", 0)), f"GOES-{satellite} {scan_time.isoformat()}")
            path = (
                Path(transient_root) / f"goes{satellite}" / product
                / scan_time.strftime("%Y/%j/%H") / Path(item.key).name
            )
            asset = download_s3_object(
                item, path, source=f"NOAA GOES-{satellite} NODD",
                metadata={
                    "satellite": satellite, "product": product,
                    "scan_start": scan_time.isoformat(),
                    "availability": "s3_last_modified",
                },
                refresh=refresh,
            )
            entry = {
                "slot": slots[index].isoformat(), "status": "available",
                "scan_start": scan_time.isoformat(), "asset": asdict(asset),
            }
            return index, asset, entry

        if jobs:
            plans: dict[tuple[str, str], _SamplingPlan] = {}
            with ThreadPoolExecutor(max_workers=min(download_workers, len(jobs))) as pool:
                for offset in range(0, len(jobs), download_workers):
                    batch = jobs[offset:offset + download_workers]
                    futures = [
                        pool.submit(download_slot, index, assignment)
                        for index, assignment in batch
                    ]
                    downloaded = []
                    errors = []
                    for future in futures:
                        try:
                            downloaded.append(future.result())
                        except Exception as error:
                            errors.append(error)
                    if errors:
                        for _index, asset, _entry in downloaded:
                            _delete_asset(asset)
                        raise errors[0]
                    try:
                        for index, asset, entry in sorted(downloaded):
                            sampled = extract_cloud_mask(
                                Path(asset.local_path), targets, plans,
                            )
                            slot_manifest[index] = entry
                            for key, (values, available) in sampled.items():
                                tensors[key][index] = values
                                masks[key][index] = available
                            completed_slots += 1
                            if progress:
                                progress("goes", completed_slots, total_slots)
                    finally:
                        for _index, asset, _entry in downloaded:
                            _delete_asset(asset)

        if any(entry is None for entry in slot_manifest):
            raise RuntimeError("GOES slot processing completed without a manifest entry")
        completed_manifest = [entry for entry in slot_manifest if entry is not None]

        checksums = [
            entry["asset"]["sha256"] if entry["status"] == "available"
            else f"missing:{entry['slot']}"
            for entry in completed_manifest
        ]
        source_checksum = hashlib.sha256("\n".join(checksums).encode()).hexdigest()
        available_times = [
            parse_utc(str(entry["asset"]["upstream_last_modified"]))
            for entry in completed_manifest
            if entry["status"] == "available"
            and entry["asset"].get("upstream_last_modified")
        ]
        fetched_times = [
            parse_utc(str(entry["asset"]["fetched_at"]))
            for entry in completed_manifest if entry["status"] == "available"
        ]
        if not fetched_times:
            raise FileNotFoundError(
                f"no {product} granules found for GOES-{satellite} in {start} to {end}"
            )
        available_at = max(available_times or fetched_times)
        ingested_at = max(fetched_times)
        feature_block = (
            f"{product.lower()}-{every_minutes}min-"
            f"{start:%H%M}-{end:%H%M}-v1"
        )
        rows = []
        for spec in patch_specs:
            schema = PatchStoreSchema(
                source=f"goes{satellite}", feature_block=feature_block, patch=spec,
                channels=GOES_CHANNELS, time_count=len(slots), packing=GOES_PACKING,
                extractor_version="goes-acmc-patches-v1",
            )
            store = PatchStore(output_root, schema)
            for location in site_group:
                key = (location.slug, spec.identifier)
                shard, row, record_id = store.append(PatchRecord(
                    site=location.slug, issued_at=start,
                    available_at=available_at, ingested_at=ingested_at,
                    valid_times=slots, values=tensors[key], available=masks[key],
                    source_checksum=source_checksum,
                ))
                rows.append({
                    "site": location.slug, "patch": spec.identifier,
                    "shard": str(shard), "row": row, "record_id": record_id,
                })
        satellite_results[str(satellite)] = {
            "sites": [item.slug for item in site_group],
            "slots": completed_manifest,
            "source_checksum": source_checksum,
            "available_at": available_at.isoformat(),
            "ingested_at": ingested_at.isoformat(),
            "rows": rows,
            "missing_slots": sum(entry["status"] == "missing" for entry in completed_manifest),
        }

    result: dict[str, object] = {
        "schema_version": "goes_backfill_v1",
        "status": "verified",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "product": product,
        "every_minutes": every_minutes,
        "sites": [item.slug for item in locations],
        "satellites": satellite_results,
        "transient_assets_deleted": True,
        "storage": budget.snapshot().to_dict(),
    }
    _atomic_json(manifest_path, result)
    result["manifest_path"] = str(manifest_path)
    return result


__all__ = [
    "assign_scans_to_slots", "extract_cloud_mask", "fixed_slots",
    "operational_goes_pair", "route_locations", "run_goes_backfill_window",
]
