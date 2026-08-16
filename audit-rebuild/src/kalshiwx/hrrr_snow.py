"""Resumable, point-in-time HRRR snow-depth patch backfill."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import urllib.error
from typing import Callable, Iterable, Mapping, Sequence

from .locations import LOCATIONS, Location
from .nbm_patch_cycle import fixed_forecast_hours, verify_patch_results
from .patch_pipeline import PatchField, combined_checksum, extract_grib_sequence
from .patches import PatchSpec
from .storage_budget import StorageBudget
from .supplemental import (
    DownloadedAsset,
    download_hrrr,
    download_indexed_grib,
    parse_utc,
)


UTC = timezone.utc
HRRR_ARCHIVE_START = date(2014, 7, 30)
HRRR_SNOW_CYCLE_SCHEMA_VERSION = "hrrr_snow_cycle_v2"
HRRR_SNOW_BACKFILL_SCHEMA_VERSION = "hrrr_snow_backfill_v2"
HRRR_SNOW_PACKING_OFFSET_M = 32.0
HRRR_SNOW_INDEX_PATTERNS = (r":SNOD:surface:[^:]+:$",)
HRRR_SNOW_PATCH_SPECS = (
    PatchSpec("snow-fine", rows=24, columns=24, spacing_km=4.0),
    PatchSpec("snow-context", rows=24, columns=24, spacing_km=16.0),
)
LANE_CYCLES = {"low": 0, "high": 12}


def _snow_field() -> PatchField:
    from .grib import GribSelector

    return PatchField(
        "snow_depth",
        GribSelector("sde", "surface", 0, "snow_depth"),
        scale=0.001,
        offset=HRRR_SNOW_PACKING_OFFSET_M,
    )


HRRR_SNOW_FIELDS = (_snow_field(),)


def _utc_hour(day: date, hour: int) -> datetime:
    return datetime.combine(day, time(hour), UTC)


def _atomic_json(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    temporary.replace(path)


def _identity_hash(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def hrrr_snow_feature_block(hours: Sequence[int]) -> str:
    values = fixed_forecast_hours(hours)
    return f"snow-depth-conus-f{values[0]:03d}-f{values[-1]:03d}-v2"


def selected_grib_path(
    root: Path,
    initialized_at: datetime,
    forecast_hour: int,
) -> Path:
    initialized = initialized_at.astimezone(UTC)
    name = (
        f"hrrr.t{initialized:%H}z.wrfsfc"
        f"f{forecast_hour:02d}.snow-depth.selected.grib2"
    )
    return root / f"hrrr.{initialized:%Y%m%d}" / "conus" / name


def _parallel_assets(
    hours: Sequence[int],
    worker: Callable[[int], DownloadedAsset],
    *,
    workers: int,
    progress: Callable[[int, int], None],
) -> list[DownloadedAsset]:
    if workers == 1:
        output = []
        for completed, hour in enumerate(hours, 1):
            output.append(worker(hour))
            progress(completed, len(hours))
        return output
    indexed: dict[int, DownloadedAsset] = {}
    with ThreadPoolExecutor(max_workers=min(workers, len(hours))) as pool:
        futures = {
            pool.submit(worker, hour): index
            for index, hour in enumerate(hours)
        }
        for completed, future in enumerate(as_completed(futures), 1):
            indexed[futures[future]] = future.result()
            progress(completed, len(hours))
    return [indexed[index] for index in range(len(hours))]


def _verify_assets(assets: Sequence[DownloadedAsset]) -> None:
    for asset in assets:
        path = Path(asset.local_path)
        if not path.exists() or path.stat().st_size != asset.byte_count:
            raise ValueError(f"HRRR asset size differs from its sidecar: {path}")
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if checksum != asset.sha256:
            raise ValueError(f"HRRR asset checksum differs from its sidecar: {path}")


def _delete_assets(manifest: dict[str, object]) -> None:
    for item in [
        *manifest.get("selected_assets", []),
        *manifest.get("indexes", []),
    ]:
        path = Path(str(item["local_path"]))
        path.unlink(missing_ok=True)
        path.with_suffix(path.suffix + ".metadata.json").unlink(missing_ok=True)
    now = datetime.now(UTC).isoformat()
    manifest["transient_gribs_deleted_at"] = now
    manifest["transient_indexes_deleted_at"] = now


@dataclass(frozen=True, slots=True)
class HrrrSnowCycleConfig:
    initialized_at: datetime
    forecast_hours: tuple[int, ...] = tuple(range(19))
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    patch_specs: tuple[PatchSpec, ...] = HRRR_SNOW_PATCH_SPECS
    feature_block: str | None = None
    selected_root: Path = Path("data/transient/hrrr-snow-selected")
    index_root: Path = Path("data/transient/hrrr-snow-index")
    output_root: Path = Path("data/features/patches")
    manifest_root: Path = Path("data/features/patches/manifests/hrrr-snow-v2")
    decision_cutoff: datetime | None = None
    availability_lag_minutes: int = 105
    delete_transient_gribs: bool = True
    refresh_downloads: bool = False
    download_workers: int = 6
    extractor_version: str = "hrrr-snow-patches-v2-offset32m"
    max_distance_km: float = 20.0

    def __post_init__(self) -> None:
        initialized = self.initialized_at.astimezone(UTC)
        if initialized.minute or initialized.second or initialized.microsecond:
            raise ValueError("HRRR initialized_at must be on an exact UTC hour")
        object.__setattr__(self, "initialized_at", initialized)
        hours = fixed_forecast_hours(self.forecast_hours)
        if hours[0] < 0 or hours[-1] > 48:
            raise ValueError("HRRR forecast hours must be in [0, 48]")
        object.__setattr__(self, "forecast_hours", hours)
        if not self.locations or len({item.slug for item in self.locations}) != len(
            self.locations
        ):
            raise ValueError("locations must be non-empty and unique")
        if not self.patch_specs or len(
            {item.identifier for item in self.patch_specs}
        ) != len(self.patch_specs):
            raise ValueError("patch_specs must be non-empty and unique")
        if (
            isinstance(self.availability_lag_minutes, bool)
            or not isinstance(self.availability_lag_minutes, int)
            or not 0 <= self.availability_lag_minutes <= 360
        ):
            raise ValueError("availability_lag_minutes must be in [0, 360]")
        if self.download_workers < 1:
            raise ValueError("download_workers must be at least 1")
        if self.max_distance_km <= 0:
            raise ValueError("max_distance_km must be positive")
        if self.decision_cutoff is not None:
            cutoff = self.decision_cutoff.astimezone(UTC)
            object.__setattr__(self, "decision_cutoff", cutoff)
            if self.assumed_available_at > cutoff:
                raise ValueError(
                    "assumed HRRR availability is after decision_cutoff"
                )
        if self.feature_block is None:
            object.__setattr__(
                self,
                "feature_block",
                hrrr_snow_feature_block(hours),
            )
        elif not self.feature_block.strip():
            raise ValueError("feature_block must be non-empty")
        for name in (
            "selected_root",
            "index_root",
            "output_root",
            "manifest_root",
        ):
            object.__setattr__(self, name, Path(getattr(self, name)))

    @property
    def assumed_available_at(self) -> datetime:
        return self.initialized_at + timedelta(
            minutes=self.availability_lag_minutes,
        )

    def identity(self) -> dict[str, object]:
        return {
            "initialized_at": self.initialized_at.isoformat(),
            "forecast_hours": list(self.forecast_hours),
            "sites": [item.slug for item in self.locations],
            "patches": [item.identifier for item in self.patch_specs],
            "source": "hrrr",
            "domain": "conus",
            "product": "wrfsfc",
            "feature_block": self.feature_block,
            "output_root": str(self.output_root),
            "decision_cutoff": (
                self.decision_cutoff.isoformat()
                if self.decision_cutoff
                else None
            ),
            "availability_policy": {
                "kind": "initialized_at_plus_fixed_latency",
                "minutes": self.availability_lag_minutes,
                "reason": (
                    "historical S3 Last-Modified values can reflect archive "
                    "migration rather than original operational publication"
                ),
            },
            "extractor_version": self.extractor_version,
            "max_distance_km": self.max_distance_km,
            "fields": [{
                "name": field.name,
                "short_name": field.selector.short_name,
                "type_of_level": field.selector.type_of_level,
                "level": field.selector.level,
                "scale": field.scale,
                "offset": field.offset,
            } for field in HRRR_SNOW_FIELDS],
        }

    @property
    def identity_hash(self) -> str:
        return _identity_hash(self.identity())

    @property
    def manifest_path(self) -> Path:
        stamp = self.initialized_at.strftime("%Y%m%dT%H%MZ")
        return self.manifest_root / f"{stamp}-{self.identity_hash[:16]}.json"


def run_hrrr_snow_cycle(
    config: HrrrSnowCycleConfig,
    *,
    progress: Callable[[str, int, int], None] | None = None,
) -> dict[str, object]:
    """Download, extract, verify, and checkpoint one HRRR cycle."""

    def report(stage: str, completed: int, total: int) -> None:
        if progress:
            progress(stage, completed, total)

    expected_rows = len(config.locations) * len(config.patch_specs)
    if config.manifest_path.exists():
        manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("status") != "verified"
            or manifest.get("identity_hash") != config.identity_hash
        ):
            raise RuntimeError(
                f"incompatible or incomplete HRRR manifest: "
                f"{config.manifest_path}"
            )
        verification = verify_patch_results(
            manifest["extraction_results"],
            expected=expected_rows,
        )
        manifest["verification"] = verification
        if config.delete_transient_gribs and (
            not manifest.get("transient_gribs_deleted_at")
            or not manifest.get("transient_indexes_deleted_at")
        ):
            _delete_assets(manifest)
            _atomic_json(config.manifest_path, manifest)
        manifest["manifest_path"] = str(config.manifest_path)
        report("verify", expected_rows, expected_rows)
        return manifest

    hours = config.forecast_hours
    report("indexes", 0, len(hours))

    def fetch_index(hour: int) -> DownloadedAsset:
        return download_hrrr(
            config.initialized_at,
            (hour,),
            config.index_root,
            indexes_only=True,
            refresh=config.refresh_downloads,
        )[0]

    indexes = _parallel_assets(
        hours,
        fetch_index,
        workers=config.download_workers,
        progress=lambda completed, total: report(
            "indexes",
            completed,
            total,
        ),
    )
    by_hour = dict(zip(hours, indexes, strict=True))
    report("selected_messages", 0, len(hours))

    def fetch_selected(hour: int) -> DownloadedAsset:
        return download_indexed_grib(
            by_hour[hour],
            selected_grib_path(
                config.selected_root,
                config.initialized_at,
                hour,
            ),
            HRRR_SNOW_INDEX_PATTERNS,
            refresh=config.refresh_downloads,
        )

    selected = _parallel_assets(
        hours,
        fetch_selected,
        workers=config.download_workers,
        progress=lambda completed, total: report(
            "selected_messages",
            completed,
            total,
        ),
    )
    _verify_assets(selected)
    ingested_at = max(parse_utc(asset.fetched_at) for asset in selected)
    available_at = config.assumed_available_at
    if config.decision_cutoff and available_at > config.decision_cutoff:
        raise ValueError("assumed HRRR availability is after decision_cutoff")
    source_checksum = combined_checksum(asset.sha256 for asset in selected)
    extraction = extract_grib_sequence(
        [Path(asset.local_path) for asset in selected],
        HRRR_SNOW_FIELDS,
        config.locations,
        config.patch_specs,
        source="hrrr",
        feature_block=str(config.feature_block),
        issued_at=config.initialized_at,
        available_at=available_at,
        ingested_at=ingested_at,
        source_checksum=source_checksum,
        output_root=config.output_root,
        extractor_version=config.extractor_version,
        max_distance_km=config.max_distance_km,
        progress=report,
    )
    verification = verify_patch_results(extraction, expected=expected_rows)
    report("verify", expected_rows, expected_rows)
    manifest: dict[str, object] = {
        "schema_version": HRRR_SNOW_CYCLE_SCHEMA_VERSION,
        "status": "verified",
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "initialized_at": config.initialized_at.isoformat(),
        "issued_at": config.initialized_at.isoformat(),
        "assumed_available_at": available_at.isoformat(),
        "ingested_at": ingested_at.isoformat(),
        "decision_cutoff": (
            config.decision_cutoff.isoformat()
            if config.decision_cutoff
            else None
        ),
        "source_checksum": source_checksum,
        "indexes": [asdict(asset) for asset in indexes],
        "selected_assets": [asdict(asset) for asset in selected],
        "extraction_results": extraction,
        "verification": verification,
        "transient_gribs_deleted_at": None,
        "transient_indexes_deleted_at": None,
    }
    _atomic_json(config.manifest_path, manifest)
    if config.delete_transient_gribs:
        _delete_assets(manifest)
        _atomic_json(config.manifest_path, manifest)
        report("cleanup", len(selected), len(selected))
    manifest["manifest_path"] = str(config.manifest_path)
    return manifest


@dataclass(frozen=True, slots=True)
class HrrrSnowBackfillConfig:
    start_date: date
    end_date: date
    data_root: Path = Path("data")
    state_path: Path | None = None
    lanes: tuple[str, ...] = ("low", "high")
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    forecast_hours: tuple[int, ...] = tuple(range(19))
    patch_specs: tuple[PatchSpec, ...] = HRRR_SNOW_PATCH_SPECS
    availability_lag_minutes: int = 105
    download_workers: int = 6
    max_storage_gb: float = 900.0
    reserve_free_gb: float = 50.0
    delete_transient_gribs: bool = True
    refresh_downloads: bool = False
    stop_on_error: bool = False
    max_days: int | None = None
    resume_from_date: date | None = None
    dry_run: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_root", Path(self.data_root))
        if self.end_date < self.start_date:
            raise ValueError("end_date cannot precede start_date")
        if self.start_date < HRRR_ARCHIVE_START:
            raise ValueError(
                f"HRRR archive begins {HRRR_ARCHIVE_START.isoformat()}"
            )
        lanes = tuple(dict.fromkeys(self.lanes))
        if not lanes or set(lanes) - set(LANE_CYCLES):
            raise ValueError("lanes must contain low and/or high")
        object.__setattr__(self, "lanes", lanes)
        if not self.locations or len({item.slug for item in self.locations}) != len(
            self.locations
        ):
            raise ValueError("locations must be non-empty and unique")
        object.__setattr__(
            self,
            "forecast_hours",
            fixed_forecast_hours(self.forecast_hours),
        )
        if self.forecast_hours[-1] > 48:
            raise ValueError("HRRR forecast hours must be in [0, 48]")
        if self.download_workers < 1:
            raise ValueError("download_workers must be at least 1")
        if self.max_days is not None and self.max_days < 1:
            raise ValueError("max_days must be positive")
        if (
            self.resume_from_date is not None
            and not self.start_date <= self.resume_from_date <= self.end_date
        ):
            raise ValueError("resume_from_date must lie within the backfill range")
        if self.state_path is None:
            name = (
                f"hrrr-snow-v2-{self.start_date.isoformat()}-"
                f"{self.end_date.isoformat()}.json"
            )
            object.__setattr__(
                self,
                "state_path",
                self.data_root / "backfill" / name,
            )
        else:
            object.__setattr__(self, "state_path", Path(self.state_path))
        # Reuse cycle validation for latency, geometry, and forecast-hour bounds.
        HrrrSnowCycleConfig(
            initialized_at=_utc_hour(self.start_date, LANE_CYCLES[lanes[0]]),
            forecast_hours=self.forecast_hours,
            locations=self.locations,
            patch_specs=self.patch_specs,
            availability_lag_minutes=self.availability_lag_minutes,
            download_workers=self.download_workers,
        )

    def identity(self) -> dict[str, object]:
        return {
            "schema_version": HRRR_SNOW_BACKFILL_SCHEMA_VERSION,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "data_root": str(self.data_root),
            "lanes": list(self.lanes),
            "sites": [item.slug for item in self.locations],
            "forecast_hours": list(self.forecast_hours),
            "patches": [item.identifier for item in self.patch_specs],
            "availability_lag_minutes": self.availability_lag_minutes,
            "feature_block": hrrr_snow_feature_block(self.forecast_hours),
        }

    @property
    def identity_hash(self) -> str:
        return _identity_hash(self.identity())


def estimated_compact_bytes(config: HrrrSnowBackfillConfig) -> int:
    days = (config.end_date - config.start_date).days + 1
    elements = sum(
        days
        * len(config.lanes)
        * len(config.locations)
        * len(config.forecast_hours)
        * spec.rows
        * spec.columns
        for spec in config.patch_specs
    )
    # Packed int16 payload plus conservative Zarr/Parquet/manifest overhead.
    return int(elements * 2 * 1.25)


def _new_state(config: HrrrSnowBackfillConfig) -> dict[str, object]:
    return {
        "schema_version": HRRR_SNOW_BACKFILL_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "status": "not_started",
        "tasks": {},
        "estimated_compact_bytes": estimated_compact_bytes(config),
        "updated_at": datetime.now(UTC).isoformat(),
    }


def _load_state(config: HrrrSnowBackfillConfig) -> dict[str, object]:
    assert config.state_path is not None
    if not config.state_path.exists():
        return _new_state(config)
    state = json.loads(config.state_path.read_text(encoding="utf-8"))
    if (
        state.get("schema_version") != HRRR_SNOW_BACKFILL_SCHEMA_VERSION
        or state.get("identity_hash") != config.identity_hash
    ):
        raise ValueError(
            f"HRRR snow state is incompatible with this run: "
            f"{config.state_path}"
        )
    return state


def _save_state(
    config: HrrrSnowBackfillConfig,
    state: dict[str, object],
    budget: StorageBudget,
) -> None:
    assert config.state_path is not None
    snapshot = budget.snapshot()
    state["storage"] = snapshot.to_dict()
    state["updated_at"] = datetime.now(UTC).isoformat()
    _atomic_json(config.state_path, state)


def run_hrrr_snow_backfill(
    config: HrrrSnowBackfillConfig,
    *,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Run or resume every requested HRRR snow cycle."""

    budget = StorageBudget(
        config.data_root,
        config.max_storage_gb,
        config.reserve_free_gb,
    )
    state = _load_state(config)
    tasks: dict[str, dict[str, object]] = state["tasks"]
    all_dates = [
        config.start_date + timedelta(days=index)
        for index in range((config.end_date - config.start_date).days + 1)
    ]
    dates = [
        day for day in all_dates
        if config.resume_from_date is None or day >= config.resume_from_date
    ]
    if config.max_days is not None:
        dates = dates[:config.max_days]
    if config.dry_run:
        state["status"] = "dry_run"
        state["planned_dates_this_run"] = len(dates)
        state["planned_cycles_this_run"] = len(dates) * len(config.lanes)
        _save_state(config, state, budget)
        return state

    state["status"] = "running"
    failures = 0
    _save_state(config, state, budget)
    for day_index, day in enumerate(dates, 1):
        if progress:
            progress(f"[day] {day} ({day_index}/{len(dates)})")
        for lane in config.lanes:
            cycle_hour = LANE_CYCLES[lane]
            key = f"{day.isoformat()}/hrrr-snow-{lane}-{cycle_hour:02d}z"
            existing = tasks.get(key, {})
            if existing.get("status") == "verified":
                if progress:
                    progress(f"[skip] {key}: verified")
                continue
            initialized = _utc_hour(day, cycle_hour)
            decision_cutoff = initialized + timedelta(hours=2)
            cycle = HrrrSnowCycleConfig(
                initialized_at=initialized,
                forecast_hours=config.forecast_hours,
                locations=config.locations,
                patch_specs=config.patch_specs,
                selected_root=(
                    config.data_root / "transient" / "hrrr-snow-selected"
                ),
                index_root=config.data_root / "transient" / "hrrr-snow-index",
                output_root=config.data_root / "features" / "patches",
                manifest_root=(
                    config.data_root / "features" / "patches"
                    / "manifests" / "hrrr-snow-v2"
                ),
                decision_cutoff=decision_cutoff,
                availability_lag_minutes=config.availability_lag_minutes,
                delete_transient_gribs=config.delete_transient_gribs,
                refresh_downloads=config.refresh_downloads,
                download_workers=config.download_workers,
            )
            tasks[key] = {
                "status": "running",
                "started_at": datetime.now(UTC).isoformat(),
            }
            _save_state(config, state, budget)
            if progress:
                progress(f"[run] {key}")
            try:
                budget.require(
                    500_000_000,
                    f"HRRR snow {day} {lane}",
                )
                manifest = run_hrrr_snow_cycle(
                    cycle,
                    progress=(
                        lambda stage, completed, total, key=key: progress(
                            f"[{key}/{stage}] {completed}/{total}"
                        )
                        if progress
                        else None
                    ),
                )
            except urllib.error.HTTPError as error:
                status = "unavailable" if error.code == 404 else "failed"
                tasks[key] = {
                    "status": status,
                    "http_status": error.code,
                    "error": str(error),
                    "finished_at": datetime.now(UTC).isoformat(),
                }
                failures += status == "failed"
                _save_state(config, state, budget)
                if config.stop_on_error and status == "failed":
                    raise
            except Exception as error:
                tasks[key] = {
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "finished_at": datetime.now(UTC).isoformat(),
                }
                failures += 1
                _save_state(config, state, budget)
                if config.stop_on_error:
                    raise
            else:
                tasks[key] = {
                    "status": "verified",
                    "manifest_path": manifest["manifest_path"],
                    "rows": manifest["verification"]["rows"],
                    "available_at": manifest["assumed_available_at"],
                    "finished_at": datetime.now(UTC).isoformat(),
                }
                _save_state(config, state, budget)
    expected_keys = {
        (
            f"{day.isoformat()}/hrrr-snow-{lane}-"
            f"{LANE_CYCLES[lane]:02d}z"
        )
        for day in all_dates
        for lane in config.lanes
    }
    failed_tasks = sum(
        task.get("status") == "failed"
        for task in tasks.values()
    )
    unavailable_tasks = sum(
        task.get("status") == "unavailable"
        for task in tasks.values()
    )
    missing_tasks = sum(key not in tasks for key in expected_keys)
    if failed_tasks or unavailable_tasks:
        state["status"] = "complete_with_errors"
    elif missing_tasks:
        state["status"] = "partial"
    else:
        state["status"] = "complete"
    state["failed_tasks"] = failed_tasks
    state["unavailable_tasks"] = unavailable_tasks
    state["missing_tasks"] = missing_tasks
    state["failures_this_run"] = failures
    state["processed_dates_this_run"] = len(dates)
    _save_state(config, state, budget)
    return state


__all__ = [
    "HRRR_ARCHIVE_START",
    "HRRR_SNOW_BACKFILL_SCHEMA_VERSION",
    "HRRR_SNOW_CYCLE_SCHEMA_VERSION",
    "HRRR_SNOW_FIELDS",
    "HRRR_SNOW_INDEX_PATTERNS",
    "HRRR_SNOW_PACKING_OFFSET_M",
    "HRRR_SNOW_PATCH_SPECS",
    "HrrrSnowBackfillConfig",
    "HrrrSnowCycleConfig",
    "estimated_compact_bytes",
    "hrrr_snow_feature_block",
    "run_hrrr_snow_backfill",
    "run_hrrr_snow_cycle",
    "selected_grib_path",
]
