"""Operational NBM byte-range download and patch-extraction cycle.

The selected GRIB files produced here are intentionally transient.  Their
complete download metadata is copied into an immutable run manifest before
they may be deleted, so the compact patch rows remain traceable to every
upstream index and message checksum.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from .locations import LOCATIONS, Location
from .patch_pipeline import (
    PatchField,
    asset_provenance,
    combined_checksum,
    extract_grib_sequence,
)
from .patches import CONTEXT_PATCH_SPEC, FINE_PATCH_SPEC, PatchSpec
from .supplemental import DownloadedAsset, download_indexed_grib, download_nbm


NBM_PATCH_CYCLE_SCHEMA_VERSION = "nbm_patch_cycle_v1"

# Require the deterministic message at the end of each index description;
# ensemble spread/statistic messages share the same variable and level.
NBM_PATCH_INDEX_PATTERNS = (
    r":TMP:2 m above ground:[^:]+:$",
    r":DPT:2 m above ground:[^:]+:$",
    r":RH:2 m above ground:[^:]+:$",
    r":TCDC:surface:[^:]+:$",
    r":WDIR:10 m above ground:[^:]+:$",
    r":WIND:10 m above ground:[^:]+:$",
    r":GUST:10 m above ground:[^:]+:$",
)

# Packing ranges are deliberately centred where useful.  At 0.01 native
# units, all physically plausible values fit comfortably outside int16's
# reserved missing sentinel.


def _field(
    name: str, short_name: str, type_of_level: str, level: float,
    scale: float, offset: float,
    *, type_of_first_fixed_surface: str | None = None,
) -> PatchField:
    from .grib import GribSelector

    return PatchField(
        name=name,
        selector=GribSelector(
            short_name, type_of_level, level, name,
            type_of_first_fixed_surface,
        ),
        scale=scale,
        offset=offset,
    )


NBM_PATCH_FIELDS = (
    _field("dewpoint", "2d", "heightAboveGround", 2, 0.01, 273.15),
    _field("relative_humidity", "2r", "heightAboveGround", 2, 0.01, 50.0),
    _field("total_cloud_cover", "tcc", "surface", 0, 0.01, 50.0),
    _field("temperature", "2t", "heightAboveGround", 2, 0.01, 273.15),
    _field("wind_direction", "10wdir", "heightAboveGround", 10, 0.01, 180.0),
    _field("wind_gust", "i10fg", "heightAboveGround", 10, 0.01, 0.0),
    _field("wind_speed", "10si", "heightAboveGround", 10, 0.01, 0.0),
)

# Requested secondary NBM grids are stored on compact station-centred grids.
# They retain the core patch extents at roughly one seventh of the cell count.
NBM_AUX_PATCH_SPECS = (
    PatchSpec("nbm-aux-fine", rows=24, columns=24, spacing_km=8.0),
    PatchSpec("nbm-aux-context", rows=24, columns=24, spacing_km=32.0),
)

NBM_AUX_BASE_INDEX_PATTERNS = (
    r":APTMP:2 m above ground:[^:]+:$",
    r":APCP:surface:{previous_hour}-{hour} hour acc fcst:prob >0\.254(?::|$)",
    r":DSWRF:surface:[^:]+:$",
    r":MIXHT:entire atmosphere \(considered as a single layer\):[^:]+:$",
)
NBM_AUX_BASE_FIELDS = (
    _field("apparent_temperature", "aptmp", "heightAboveGround", 2, 0.01, 273.15),
    _field("probability_of_precipitation_1h", "tp", "surface", 0, 0.01, 50.0),
    _field("downward_shortwave_radiation", "sdswrf", "surface", 0, 0.1, 500.0),
    _field("mixing_height", "mld", "atmosphereSingleLayer", 0, 0.5, 5_000.0),
)

NBM_AUX_CLOUD_INDEX_PATTERNS = (
    r":TCDC:reserved:",
    r":TCDC:high cloud layer:",
)
NBM_AUX_CLOUD_FIELDS = (
    _field("primary_cloud_cover", "tcc", "unknown", 0, 0.01, 50.0,
           type_of_first_fixed_surface="195"),
    _field("secondary_cloud_cover", "tcc", "unknown", 0, 0.01, 50.0,
           type_of_first_fixed_surface="196"),
    _field("tertiary_cloud_cover", "tcc", "unknown", 0, 0.01, 50.0,
           type_of_first_fixed_surface="197"),
    _field("cirrus_cloud_cover", "tcc", "highCloudLayer", 0, 0.01, 50.0,
           type_of_first_fixed_surface="234"),
)

NBM_AUX_HYDRO_INDEX_PATTERNS = (
    r":PWAT:entire atmosphere \(considered as a single layer\):[^:]+:$",
    r":SNOD:surface:[^:]+:$",
)
NBM_AUX_HYDRO_FIELDS = (
    _field("precipitable_water", "pwat", "atmosphereSingleLayer", 0, 0.01, 25.0),
    _field("snow_depth", "sde", "surface", 0, 0.001, 0.0),
)


ProgressCallback = Callable[[str, int, int], None]


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def fixed_forecast_hours(values: Iterable[int]) -> tuple[int, ...]:
    """Return one sorted, gap-free NBM forecast-hour sequence."""

    hours = tuple(sorted(set(values)))
    if not hours:
        raise ValueError("at least one forecast hour is required")
    if hours[0] < 0:
        raise ValueError("forecast hours cannot be negative")
    expected = tuple(range(hours[0], hours[-1] + 1))
    if hours != expected:
        raise ValueError("forecast hours must form one contiguous sequence")
    return hours


def render_index_patterns(
    patterns: Sequence[str], forecast_hour: int,
) -> tuple[str, ...]:
    """Fill forecast-hour placeholders without interpreting regex braces."""
    if forecast_hour < 0:
        raise ValueError("forecast_hour cannot be negative")
    return tuple(pattern.replace("{previous_hour}", str(max(0, forecast_hour - 1))).replace(
        "{hour}", str(forecast_hour)) for pattern in patterns)


def default_feature_block(group: str, domain: str, hours: Sequence[int]) -> str:
    normalized = fixed_forecast_hours(hours)
    return (
        f"{group}-{domain}-surface-f{normalized[0]:03d}-"
        f"f{normalized[-1]:03d}-v1"
    )


def selected_grib_path(
    root: Path, initialized_at: datetime, forecast_hour: int,
    *, group: str = "core", domain: str = "co",
) -> Path:
    initialized = _utc(initialized_at, "initialized_at")
    name = f"blend.t{initialized:%H}z.{group}.f{forecast_hour:03d}.{domain}.selected.grib2"
    return root / f"blend.{initialized:%Y%m%d}" / f"{initialized:%H}" / group / name


@dataclass(frozen=True, slots=True)
class NbmPatchCycleConfig:
    initialized_at: datetime
    forecast_hours: tuple[int, ...]
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    patch_specs: tuple[PatchSpec, ...] = (FINE_PATCH_SPEC, CONTEXT_PATCH_SPEC)
    fields: tuple[PatchField, ...] = NBM_PATCH_FIELDS
    index_patterns: tuple[str, ...] = NBM_PATCH_INDEX_PATTERNS
    group: str = "core"
    domain: str = "co"
    source: str = "nbm"
    feature_block: str | None = None
    selected_root: Path = Path("data/supplemental/nbm-selected")
    index_root: Path = Path("data/supplemental/nbm-index")
    output_root: Path = Path("data/features/patches")
    manifest_root: Path = Path("data/features/patches/manifests/nbm")
    decision_cutoff: datetime | None = None
    require_ingested_by_cutoff: bool = False
    delete_transient_gribs: bool = False
    refresh_downloads: bool = False
    extractor_version: str = "grib-patches-v1"
    method: str = "nearest"
    max_distance_km: float = 50.0
    download_workers: int = 1

    def __post_init__(self) -> None:
        initialized = _utc(self.initialized_at, "initialized_at")
        if initialized.minute or initialized.second or initialized.microsecond:
            raise ValueError("NBM initialized_at must be on an exact UTC hour")
        object.__setattr__(self, "initialized_at", initialized)
        object.__setattr__(self, "forecast_hours", fixed_forecast_hours(self.forecast_hours))
        if not self.locations or len({item.slug for item in self.locations}) != len(self.locations):
            raise ValueError("locations must be non-empty and unique")
        if not self.patch_specs or len({item.identifier for item in self.patch_specs}) != len(self.patch_specs):
            raise ValueError("patch_specs must be non-empty and unique")
        if not self.fields or len({item.name for item in self.fields}) != len(self.fields):
            raise ValueError("fields must be non-empty and unique")
        if not self.index_patterns:
            raise ValueError("index_patterns must be non-empty")
        for field, value in (("group", self.group), ("domain", self.domain),
                             ("source", self.source), ("extractor_version", self.extractor_version)):
            if not value or not value.strip():
                raise ValueError(f"{field} must be non-empty")
        if self.method not in {"nearest", "idw"}:
            raise ValueError("method must be nearest or idw")
        if self.max_distance_km <= 0:
            raise ValueError("max_distance_km must be positive")
        if self.download_workers < 1:
            raise ValueError("download_workers must be at least 1")
        if self.decision_cutoff is not None:
            object.__setattr__(
                self, "decision_cutoff", _utc(self.decision_cutoff, "decision_cutoff"),
            )
        elif self.require_ingested_by_cutoff:
            raise ValueError("require_ingested_by_cutoff needs decision_cutoff")
        if self.feature_block is None:
            object.__setattr__(
                self, "feature_block",
                default_feature_block(self.group, self.domain, self.forecast_hours),
            )
        elif not self.feature_block.strip():
            raise ValueError("feature_block must be non-empty")

    def identity(self) -> dict[str, object]:
        identity = {
            "initialized_at": self.initialized_at.isoformat(),
            "forecast_hours": list(self.forecast_hours),
            "sites": [item.slug for item in self.locations],
            "patches": [item.identifier for item in self.patch_specs],
            "group": self.group,
            "domain": self.domain,
            "source": self.source,
            "feature_block": self.feature_block,
            "output_root": str(self.output_root),
            "decision_cutoff": (
                self.decision_cutoff.isoformat() if self.decision_cutoff else None
            ),
            "require_ingested_by_cutoff": self.require_ingested_by_cutoff,
            "extractor_version": self.extractor_version,
            "method": self.method,
            "max_distance_km": self.max_distance_km,
            "fields": [
                {
                    "name": item.name,
                    "short_name": item.selector.short_name,
                    "type_of_level": item.selector.type_of_level,
                    "level": item.selector.level,
                    **({"type_of_first_fixed_surface": item.selector.type_of_first_fixed_surface}
                       if item.selector.type_of_first_fixed_surface is not None
                       else {}),
                    "scale": item.scale,
                    "offset": item.offset,
                }
                for item in self.fields
            ],
        }
        if self.index_patterns != NBM_PATCH_INDEX_PATTERNS:
            identity["index_patterns"] = list(self.index_patterns)
        return identity

    @property
    def identity_hash(self) -> str:
        encoded = json.dumps(self.identity(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()

    @property
    def manifest_path(self) -> Path:
        stamp = self.initialized_at.strftime("%Y%m%dT%H%MZ")
        return self.manifest_root / f"{stamp}-{self.identity_hash[:16]}.json"


@dataclass(frozen=True, slots=True)
class CycleProvenance:
    available_at: datetime
    ingested_at: datetime
    source_checksum: str
    per_asset: tuple[tuple[datetime, datetime, str], ...]


def cycle_provenance(
    assets: Sequence[DownloadedAsset], *, decision_cutoff: datetime | None = None,
    require_ingested_by_cutoff: bool = False,
) -> CycleProvenance:
    if not assets:
        raise ValueError("at least one selected asset is required")
    for asset in assets:
        path = Path(asset.local_path)
        if path.stat().st_size != asset.byte_count:
            raise ValueError(f"selected NBM asset size differs from its sidecar: {path}")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != asset.sha256:
            raise ValueError(f"selected NBM asset checksum differs from its sidecar: {path}")
    provenance = tuple(asset_provenance(Path(asset.local_path)) for asset in assets)
    available = max(item[0] for item in provenance)
    ingested = max(item[1] for item in provenance)
    if decision_cutoff is not None:
        cutoff = _utc(decision_cutoff, "decision_cutoff")
        late_public = [index for index, item in enumerate(provenance) if item[0] > cutoff]
        if late_public:
            raise ValueError(
                "selected NBM assets were publicly available after decision_cutoff: "
                + ", ".join(str(index) for index in late_public)
            )
        if require_ingested_by_cutoff:
            late_local = [index for index, item in enumerate(provenance) if item[1] > cutoff]
            if late_local:
                raise ValueError(
                    "selected NBM assets were ingested after decision_cutoff: "
                    + ", ".join(str(index) for index in late_local)
                )
    return CycleProvenance(
        available, ingested, combined_checksum(item[2] for item in provenance), provenance,
    )


def verify_patch_results(
    results: Sequence[Mapping[str, object]], *, expected: int,
) -> dict[str, object]:
    """Verify every reported row exists in both the Zarr tensor and index."""

    if len(results) != expected:
        raise RuntimeError(f"extraction returned {len(results)} rows; expected {expected}")
    import pyarrow.parquet as parquet
    import zarr

    opened: dict[Path, tuple[object, list[dict[str, object]]]] = {}
    seen: set[tuple[Path, int, str]] = set()
    for result in results:
        shard = Path(str(result["shard"]))
        row = int(result["row"])
        record_id = str(result["record_id"])
        key = (shard, row, record_id)
        if key in seen:
            raise RuntimeError(f"duplicate extraction result: {key}")
        seen.add(key)
        if shard not in opened:
            index = shard.with_suffix(".parquet")
            if not shard.exists() or not index.exists():
                raise RuntimeError(f"missing patch shard or index for {shard}")
            group = zarr.open_group(shard, mode="r")
            if "values" not in group:
                raise RuntimeError(f"missing values tensor in {shard}")
            opened[shard] = (group["values"], parquet.read_table(index).to_pylist())
        values, rows = opened[shard]
        if not 0 <= row < values.shape[0] or row >= len(rows):
            raise RuntimeError(f"row {row} is outside persisted shard {shard}")
        indexed = rows[row]
        if int(indexed["row_index"]) != row or str(indexed["record_id"]) != record_id:
            raise RuntimeError(f"Zarr/Parquet result mismatch at {shard} row {row}")
    return {
        "rows": len(results),
        "shards": len(opened),
        "verified_at": datetime.now(timezone.utc).isoformat(),
    }


def _atomic_manifest(path: Path, manifest: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def _asset_dict(asset: DownloadedAsset) -> dict[str, object]:
    return asdict(asset)


def _delete_selected_assets(manifest: dict[str, object]) -> None:
    for value in [*manifest["selected_assets"], *manifest.get("indexes", [])]:
        path = Path(str(value["local_path"]))
        path.unlink(missing_ok=True)
        path.with_suffix(path.suffix + ".metadata.json").unlink(missing_ok=True)
    manifest["transient_gribs_delete_requested"] = True
    manifest["transient_gribs_deleted_at"] = datetime.now(timezone.utc).isoformat()
    manifest["transient_indexes_deleted_at"] = manifest["transient_gribs_deleted_at"]


def _parallel_downloads(
    hours: Sequence[int],
    worker: Callable[[int], DownloadedAsset],
    *,
    max_workers: int,
    progress: Callable[[int, int], None],
) -> list[DownloadedAsset]:
    """Run independent downloads concurrently while retaining forecast-hour order."""

    if max_workers == 1:
        assets = []
        for completed, hour in enumerate(hours, 1):
            assets.append(worker(hour))
            progress(completed, len(hours))
        return assets

    results: dict[int, DownloadedAsset] = {}
    with ThreadPoolExecutor(max_workers=min(max_workers, len(hours))) as pool:
        futures = {pool.submit(worker, hour): index for index, hour in enumerate(hours)}
        for completed, future in enumerate(as_completed(futures), 1):
            results[futures[future]] = future.result()
            progress(completed, len(hours))
    return [results[index] for index in range(len(hours))]


def run_nbm_patch_cycle(
    config: NbmPatchCycleConfig, *, progress: ProgressCallback | None = None,
) -> dict[str, object]:
    """Download, extract, verify, manifest, and optionally clean one NBM run."""

    def report(stage: str, completed: int, total: int) -> None:
        if progress is not None:
            progress(stage, completed, total)

    if config.manifest_path.exists():
        manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("identity_hash") != config.identity_hash or manifest.get("status") != "verified":
            raise RuntimeError(f"incompatible or incomplete cycle manifest: {config.manifest_path}")
        if config.refresh_downloads:
            raise RuntimeError(
                "a verified cycle already exists; refreshing it could create duplicate issuance rows; "
                "use a new feature block or extractor version"
            )
        verification = verify_patch_results(
            manifest["extraction_results"],
            expected=len(config.locations) * len(config.patch_specs),
        )
        manifest["verification"] = verification
        report("verify", verification["rows"], verification["rows"])
        if config.delete_transient_gribs and (
            not manifest.get("transient_gribs_deleted_at")
            or not manifest.get("transient_indexes_deleted_at")
        ):
            _delete_selected_assets(manifest)
            _atomic_manifest(config.manifest_path, manifest)
            report("cleanup", len(manifest["selected_assets"]), len(manifest["selected_assets"]))
        manifest["manifest_path"] = str(config.manifest_path)
        return manifest

    hours = config.forecast_hours
    report("indexes", 0, len(hours))

    def download_index(hour: int) -> DownloadedAsset:
        [asset] = download_nbm(
            config.initialized_at, [hour], config.index_root,
            domain=config.domain, group=config.group, indexes_only=True,
            refresh=config.refresh_downloads,
        )
        return asset

    indexes = _parallel_downloads(
        hours, download_index, max_workers=config.download_workers,
        progress=lambda completed, total: report("indexes", completed, total),
    )

    report("selected_messages", 0, len(hours))

    def download_selected(hour: int) -> DownloadedAsset:
        index = indexes[hours.index(hour)]
        destination = selected_grib_path(
            config.selected_root, config.initialized_at, hour,
            group=config.group, domain=config.domain,
        )
        return download_indexed_grib(
            index, destination, render_index_patterns(config.index_patterns, hour),
            refresh=config.refresh_downloads,
        )

    selected = _parallel_downloads(
        hours, download_selected, max_workers=config.download_workers,
        progress=lambda completed, total: report("selected_messages", completed, total),
    )

    provenance = cycle_provenance(
        selected, decision_cutoff=config.decision_cutoff,
        require_ingested_by_cutoff=config.require_ingested_by_cutoff,
    )
    results = extract_grib_sequence(
        [Path(asset.local_path) for asset in selected],
        config.fields, config.locations, config.patch_specs,
        source=config.source, feature_block=str(config.feature_block),
        issued_at=config.initialized_at, available_at=provenance.available_at,
        ingested_at=provenance.ingested_at,
        source_checksum=provenance.source_checksum,
        output_root=config.output_root, extractor_version=config.extractor_version,
        method=config.method, max_distance_km=config.max_distance_km,
        progress=report,
    )
    verification = verify_patch_results(
        results, expected=len(config.locations) * len(config.patch_specs),
    )
    report("verify", verification["rows"], verification["rows"])

    manifest: dict[str, object] = {
        "schema_version": NBM_PATCH_CYCLE_SCHEMA_VERSION,
        "status": "verified",
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "initialized_at": config.initialized_at.isoformat(),
        "issued_at": config.initialized_at.isoformat(),
        "decision_cutoff": (
            config.decision_cutoff.isoformat() if config.decision_cutoff else None
        ),
        "available_at": provenance.available_at.isoformat(),
        "ingested_at": provenance.ingested_at.isoformat(),
        "source_checksum": provenance.source_checksum,
        "indexes": [_asset_dict(asset) for asset in indexes],
        "selected_assets": [_asset_dict(asset) for asset in selected],
        "extraction_results": list(results),
        "verification": verification,
        "transient_gribs_delete_requested": config.delete_transient_gribs,
        "transient_gribs_deleted_at": None,
        "transient_indexes_deleted_at": None,
    }
    _atomic_manifest(config.manifest_path, manifest)

    if config.delete_transient_gribs:
        _delete_selected_assets(manifest)
        _atomic_manifest(config.manifest_path, manifest)
        report("cleanup", len(selected), len(selected))
    manifest["manifest_path"] = str(config.manifest_path)
    return manifest


__all__ = [
    "CycleProvenance", "NBM_AUX_BASE_FIELDS", "NBM_AUX_BASE_INDEX_PATTERNS",
    "NBM_AUX_CLOUD_FIELDS", "NBM_AUX_CLOUD_INDEX_PATTERNS",
    "NBM_AUX_HYDRO_FIELDS", "NBM_AUX_HYDRO_INDEX_PATTERNS",
    "NBM_AUX_PATCH_SPECS", "NBM_PATCH_CYCLE_SCHEMA_VERSION",
    "NBM_PATCH_FIELDS", "NBM_PATCH_INDEX_PATTERNS", "NbmPatchCycleConfig",
    "cycle_provenance",
    "default_feature_block", "fixed_forecast_hours", "run_nbm_patch_cycle",
    "render_index_patterns", "selected_grib_path", "verify_patch_results",
]
