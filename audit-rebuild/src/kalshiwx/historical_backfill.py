"""Resumable, storage-bounded orchestrator for all-site historical backfills."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, time as wall_time, timedelta, timezone
from functools import partial
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Callable, Sequence
import urllib.error

from .asos_backfill import AsosStation, load_station_catalog, run_asos_backfill_window
from .goes_backfill import run_goes_backfill_window
from .lmp_backfill import (
    LMP_DEFAULT_CYCLES, LmpMonthlyBackfillConfig, run_lmp_monthly_backfill,
)
from .locations import LOCATIONS, Location
from .nbm_patch_cycle import (
    NBM_AUX_BASE_FIELDS, NBM_AUX_BASE_INDEX_PATTERNS,
    NBM_AUX_CLOUD_FIELDS, NBM_AUX_CLOUD_INDEX_PATTERNS,
    NBM_AUX_HYDRO_FIELDS, NBM_AUX_HYDRO_INDEX_PATTERNS,
    NBM_AUX_PATCH_SPECS, NbmPatchCycleConfig, run_nbm_patch_cycle,
)
from .nbm_text_backfill import (
    NBM_TEXT_DECISION_CYCLES, NBM_TEXT_PRODUCTS, NbmTextBackfillConfig, run_nbm_text_backfill,
)
from .ndfd_backfill import NdfdBackfillConfig, run_ndfd_backfill
from .storage_budget import StorageBudget


NBM_ARCHIVE_START = date(2020, 9, 29)
NBM_TEXT_ARCHIVE_START = date(2020, 5, 18)
NBM_AUX_FEATURE_SETS = (
    ("base", NBM_ARCHIVE_START, NBM_AUX_BASE_FIELDS, NBM_AUX_BASE_INDEX_PATTERNS),
    ("cloud", date(2023, 1, 17), NBM_AUX_CLOUD_FIELDS, NBM_AUX_CLOUD_INDEX_PATTERNS),
    ("hydro", date(2026, 5, 4), NBM_AUX_HYDRO_FIELDS, NBM_AUX_HYDRO_INDEX_PATTERNS),
)
NBM_AUX_FIRST_CYCLE = {
    "base": datetime(2020, 9, 29, 12, tzinfo=timezone.utc),
    "cloud": datetime(2023, 1, 17, 0, tzinfo=timezone.utc),
    "hydro": datetime(2026, 5, 4, 12, tzinfo=timezone.utc),
}
NBM_MSLP_LIMITATION = {
    "status": "not_published_for_conus_grid",
    "details": (
        "NBM publishes mean-sea-level-pressure percentiles for the oceanic domain, "
        "not the CONUS core grid used by Kalshi sites"
    ),
    "available_alternative": (
        "NBP station guidance SLP percentiles are already retained; use NWP MSLP "
        "patches when a spatial pressure field is required"
    ),
}


def _run_nbm_patch_cycle_job(
    cycle_config: NbmPatchCycleConfig,
    budget: StorageBudget,
    transient_bytes: int,
    stage: str,
) -> dict[str, object]:
    """Run one picklable NBM task in an isolated worker process."""

    budget.require(transient_bytes, stage)
    return run_nbm_patch_cycle(cycle_config)


SUPPORTED_SOURCES = ("nbm", "goes", "asos", "lamp", "ndfd")
SOURCE_DOCUMENTATION = {
    "nbm": "https://registry.opendata.aws/noaa-nbm/",
    "goes": "https://registry.opendata.aws/noaa-goes/",
    "asos": "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?help=",
    "lamp": "https://vlab.noaa.gov/web/mdl/lamp-archived-bulletins-year",
    "ndfd": (
        "https://www.ncei.noaa.gov/products/weather-climate-models/"
        "national-digital-forecast-database"
    ),
}


def _utc(day: date, hour: int) -> datetime:
    return datetime.combine(day, wall_time(hour), timezone.utc)


def _date_range(start: date, end: date) -> tuple[date, ...]:
    if end < start:
        raise ValueError("end_date cannot precede start_date")
    return tuple(start + timedelta(days=index) for index in range((end - start).days + 1))


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True, slots=True)
class HistoricalBackfillConfig:
    start_date: date
    end_date: date
    data_root: Path = Path("data")
    state_path: Path | None = None
    sources: tuple[str, ...] = SUPPORTED_SOURCES
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    max_storage_gb: float = 900.0
    reserve_free_gb: float = 50.0
    nbm_cycle_hours: tuple[int, ...] = (0, 12)
    nbm_forecast_hours: tuple[int, ...] = tuple(range(1, 19))
    nbm_text_products: tuple[str, ...] = NBM_TEXT_PRODUCTS
    nbm_text_cycle_hours: tuple[int, ...] = NBM_TEXT_DECISION_CYCLES
    lamp_cycle_hhmms: tuple[str, ...] = LMP_DEFAULT_CYCLES
    goes_every_minutes: int = 15
    stations_per_site: int = 8
    station_radius_km: float = 300.0
    refresh_station_catalog: bool = False
    stop_on_error: bool = False
    download_workers: int = 6
    nbm_task_workers: int = 1
    guidance_download_workers: int = 4
    goes_download_workers: int = 3
    ndfd_download_workers: int = 2
    dry_run: bool = False
    max_days: int | None = None
    resume_from_date: date | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "data_root", Path(self.data_root))
        if self.state_path is None:
            name = f"{self.start_date.isoformat()}-{self.end_date.isoformat()}.json"
            object.__setattr__(self, "state_path", self.data_root / "backfill" / name)
        else:
            object.__setattr__(self, "state_path", Path(self.state_path))
        _date_range(self.start_date, self.end_date)
        invalid = set(self.sources) - set(SUPPORTED_SOURCES)
        if invalid:
            raise ValueError(f"unsupported sources: {sorted(invalid)}")
        object.__setattr__(self, "sources", tuple(dict.fromkeys(self.sources)))
        if set(item.slug for item in self.locations) != set(LOCATIONS):
            raise ValueError("historical production backfill must include all 20 Kalshi sites")
        if len(self.locations) != 20:
            raise ValueError("historical production backfill requires exactly 20 unique sites")
        if any(hour not in range(24) for hour in self.nbm_cycle_hours):
            raise ValueError("NBM cycle hours must be in 0..23")
        if not self.nbm_text_cycle_hours or any(
            hour not in range(24) for hour in self.nbm_text_cycle_hours
        ):
            raise ValueError("NBM text cycle hours must be in 0..23")
        object.__setattr__(
            self, "nbm_text_cycle_hours", tuple(dict.fromkeys(self.nbm_text_cycle_hours)),
        )
        if not self.nbm_forecast_hours or self.nbm_forecast_hours != tuple(
            range(self.nbm_forecast_hours[0], self.nbm_forecast_hours[-1] + 1)
        ):
            raise ValueError("NBM forecast hours must be contiguous")
        if set(self.nbm_text_products) != set(NBM_TEXT_PRODUCTS):
            raise ValueError(
                "NBM production backfill must include NBH, NBS, NBE, NBX, and NBP"
            )
        object.__setattr__(self, "nbm_text_products", tuple(dict.fromkeys(self.nbm_text_products)))
        if not self.lamp_cycle_hhmms or any(
            len(value) != 4 or not value.isdigit() or not value.endswith("30")
            or int(value[:2]) not in range(24)
            for value in self.lamp_cycle_hhmms
        ):
            raise ValueError("LMP cycles must be hourly HH30 station-guidance products")
        object.__setattr__(
            self, "lamp_cycle_hhmms", tuple(dict.fromkeys(self.lamp_cycle_hhmms)),
        )
        if self.goes_every_minutes < 1 or self.stations_per_site < 1:
            raise ValueError("GOES cadence and station count must be positive")
        if self.download_workers < 1:
            raise ValueError("download_workers must be at least 1")
        if self.nbm_task_workers < 1:
            raise ValueError("nbm_task_workers must be at least 1")
        if self.guidance_download_workers < 1:
            raise ValueError("guidance_download_workers must be at least 1")
        if self.goes_download_workers < 1 or self.ndfd_download_workers < 1:
            raise ValueError("GOES and NDFD download workers must be at least 1")
        if self.max_days is not None and self.max_days < 1:
            raise ValueError("max_days must be positive")
        if self.resume_from_date is not None and not (
            self.start_date <= self.resume_from_date <= self.end_date
        ):
            raise ValueError("resume_from_date must be within the configured date range")

    def identity(self) -> dict[str, object]:
        return {
            "schema_version": "historical_backfill_v3",
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "data_root": str(self.data_root),
            "sources": list(self.sources),
            "sites": [item.slug for item in self.locations],
            "max_storage_gb": self.max_storage_gb,
            "reserve_free_gb": self.reserve_free_gb,
            "nbm_cycle_hours": list(self.nbm_cycle_hours),
            "nbm_forecast_hours": list(self.nbm_forecast_hours),
            "nbm_text_products": list(self.nbm_text_products),
            "nbm_text_cycle_hours": list(self.nbm_text_cycle_hours),
            "lamp_cycle_hhmms": list(self.lamp_cycle_hhmms),
            "goes_every_minutes": self.goes_every_minutes,
            "stations_per_site": self.stations_per_site,
            "station_radius_km": self.station_radius_km,
        }

    @property
    def identity_hash(self) -> str:
        encoded = json.dumps(self.identity(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(encoded).hexdigest()


def estimated_compact_upper_bytes(config: HistoricalBackfillConfig) -> int:
    """Conservative compact-storage plan including all station guidance."""

    days = len(_date_range(config.start_date, config.end_date))
    cells = 20 * 2 * 64 * 64
    aux_cells = 20 * 2 * 24 * 24
    total = 0
    if "nbm" in config.sources:
        archive_days = max(
            0,
            (config.end_date - max(config.start_date, NBM_ARCHIVE_START)).days + 1,
        )
        total += (
            archive_days * len(config.nbm_cycle_hours)
            * cells * len(config.nbm_forecast_hours) * 7 * 2
        )
        for _name, available_from, fields, _patterns in NBM_AUX_FEATURE_SETS:
            feature_days = max(
                0,
                (config.end_date - max(config.start_date, available_from)).days + 1,
            )
            total += (
                feature_days * len(config.nbm_cycle_hours) * aux_cells
                * len(config.nbm_forecast_hours) * len(fields) * 2
            )
        # All five text products are filtered from >9,000 stations to 20
        # before dictionary/Zstd compression. This allowance excludes the
        # source file because each one is deleted before the next download.
        text_archive_days = max(
            0,
            (config.end_date - max(config.start_date, NBM_TEXT_ARCHIVE_START)).days + 1,
        )
        total += text_archive_days * len(config.nbm_text_cycle_hours) * 3_000_000

    if "goes" in config.sources:
        slots = (8 * 60 + config.goes_every_minutes - 1) // config.goes_every_minutes
        total += days * 2 * cells * slots * 3 * 2
    if "asos" in config.sources:
        total += days * 10_000_000
    if "ndfd" in config.sources:
        total += days * 2 * cells * 2
    if "lamp" in config.sources:
        total += days * len(config.lamp_cycle_hhmms) * 700_000
    return total


def _initial_state(config: HistoricalBackfillConfig, budget: StorageBudget) -> dict[str, object]:
    return {
        "schema_version": "historical_backfill_v3",
        "status": "planned",
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "documentation": SOURCE_DOCUMENTATION,
        "source_limitations": {"nbm_mslp_conus_grid": NBM_MSLP_LIMITATION},
        "tasks": {},
        "estimated_compact_upper_bytes": estimated_compact_upper_bytes(config),
        "storage_initial": budget.snapshot().to_dict(),
        "storage_high_watermark_used_bytes": budget.snapshot().used_bytes,
    }


def _load_state(config: HistoricalBackfillConfig, budget: StorageBudget) -> dict[str, object]:
    path = Path(config.state_path)
    if not path.exists():
        return _initial_state(config, budget)
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("identity_hash") != config.identity_hash:
        legacy_identity = config.identity()
        legacy_identity["schema_version"] = "historical_backfill_v2"
        legacy_identity.pop("nbm_text_cycle_hours")
        legacy_identity.pop("nbm_text_products")
        legacy_identity.pop("lamp_cycle_hhmms")
        legacy_encoded = json.dumps(
            legacy_identity, sort_keys=True, separators=(",", ":"),
        ).encode()
        legacy_hash = hashlib.sha256(legacy_encoded).hexdigest()
        if state.get("identity_hash") != legacy_hash:
            raise RuntimeError(
                f"backfill state belongs to a different configuration: {path}"
            )
        state["identity_hash"] = config.identity_hash
        state["config"] = config.identity()
        state["schema_version"] = "historical_backfill_v3"
    state["documentation"] = SOURCE_DOCUMENTATION
    state.setdefault("source_limitations", {}).pop("lamp", None)
    state["source_limitations"]["nbm_mslp_conus_grid"] = NBM_MSLP_LIMITATION
    state["estimated_compact_upper_bytes"] = estimated_compact_upper_bytes(config)
    tasks = state.setdefault("tasks", {})
    for key, task in list(tasks.items()):
        if (
            "/ndfd-" in key
            and task.get("status") == "unavailable"
            and "AWS WMO history begins" in str(task.get("reason", ""))
        ):
            del tasks[key]
    return state


def _save_state(
    config: HistoricalBackfillConfig,
    state: dict[str, object],
    budget: StorageBudget,
) -> None:
    snapshot = budget.snapshot()
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    state["storage_current"] = snapshot.to_dict()
    state["storage_high_watermark_used_bytes"] = max(
        int(state.get("storage_high_watermark_used_bytes", 0)),
        snapshot.used_bytes,
    )
    _atomic_json(Path(config.state_path), state)


def run_historical_backfill(
    config: HistoricalBackfillConfig,
    *,
    progress: Callable[[str], None] | None = None,
    station_catalog: Sequence[AsosStation] | None = None,
) -> dict[str, object]:
    """Run every selected source serially, resuming completed per-day tasks."""

    budget = StorageBudget(
        config.data_root,
        max_storage_gb=config.max_storage_gb,
        reserve_free_gb=config.reserve_free_gb,
    )
    state = _load_state(config, budget)
    state["status"] = "dry_run" if config.dry_run else "running"
    _save_state(config, state, budget)
    if config.dry_run:
        state["dates_planned"] = len(_date_range(config.start_date, config.end_date))
        state["storage"] = budget.snapshot().to_dict()
        _save_state(config, state, budget)
        return state

    if "asos" in config.sources and station_catalog is None:
        if progress:
            progress("Loading date-aware IEM ASOS station catalogs")
        station_catalog = load_station_catalog(
            config.data_root / "metadata" / "iem-asos",
            refresh=config.refresh_station_catalog,
        )

    dates = _date_range(config.start_date, config.end_date)
    if config.resume_from_date is not None:
        dates = [value for value in dates if value >= config.resume_from_date]
    if config.max_days is not None:
        dates = dates[:config.max_days]
    tasks: dict[str, object] = state["tasks"]
    failures = 0

    def execute(key: str, runner: Callable[[], dict[str, object]]) -> None:
        nonlocal failures
        existing = tasks.get(key, {})
        if existing.get("status") == "verified":
            if progress:
                progress(f"[skip] {key}: {existing['status']}")
            return
        tasks[key] = {
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_state(config, state, budget)
        if progress:
            progress(f"[run] {key}")
        try:
            result = runner()
        except urllib.error.HTTPError as error:
            status = "unavailable" if error.code == 404 else "failed"
            tasks[key] = {
                "status": status,
                "http_status": error.code,
                "error": str(error),
                "finished_at": datetime.now(timezone.utc).isoformat(),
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
                "finished_at": datetime.now(timezone.utc).isoformat(),
            }
            failures += 1
            _save_state(config, state, budget)
            if config.stop_on_error:
                raise
        else:
            tasks[key] = {
                "status": "verified",
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "manifest_path": result.get("manifest_path"),
                "summary": {
                    name: result[name] for name in (
                        "row_count", "station_count", "site_count", "element_count",
                        "product", "transient_assets_deleted",
                        "transient_gribs_deleted_at", "transient_asset_deleted",
                    ) if name in result
                },
            }
            _save_state(config, state, budget)

    def execute_batch(
        jobs: Sequence[tuple[str, Callable[[], dict[str, object]]]],
        *,
        max_workers: int,
        process_workers: bool = False,
    ) -> None:
        """Run independent source tasks concurrently; checkpoint only on this thread."""

        nonlocal failures
        pending = []
        for key, runner in jobs:
            existing = tasks.get(key, {})
            if existing.get("status") == "verified":
                if progress:
                    progress(f"[skip] {key}: {existing['status']}")
                continue
            tasks[key] = {
                "status": "running",
                "started_at": datetime.now(timezone.utc).isoformat(),
            }
            pending.append((key, runner))
            if progress:
                progress(f"[run] {key}")
        if not pending:
            return
        _save_state(config, state, budget)
        worker_count = min(max_workers, len(pending))
        executor = (
            ProcessPoolExecutor(
                max_workers=worker_count,
                mp_context=multiprocessing.get_context("spawn"),
            )
            if process_workers
            else ThreadPoolExecutor(max_workers=worker_count)
        )
        with executor as pool:
            futures = {pool.submit(runner): key for key, runner in pending}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    result = future.result()
                except urllib.error.HTTPError as error:
                    status = "unavailable" if error.code == 404 else "failed"
                    tasks[key] = {
                        "status": status,
                        "http_status": error.code,
                        "error": str(error),
                        "finished_at": datetime.now(timezone.utc).isoformat(),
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
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                    }
                    failures += 1
                    _save_state(config, state, budget)
                    if config.stop_on_error:
                        raise
                else:
                    tasks[key] = {
                        "status": "verified",
                        "finished_at": datetime.now(timezone.utc).isoformat(),
                        "manifest_path": result.get("manifest_path"),
                        "summary": {
                            name: result[name] for name in (
                                "row_count", "station_count", "site_count", "element_count",
                                "product", "transient_assets_deleted",
                                "transient_gribs_deleted_at", "transient_asset_deleted",
                            ) if name in result
                        },
                    }
                    _save_state(config, state, budget)

    if "lamp" in config.sources:
        months = sorted({(value.year, value.month) for value in dates})
        for year, month in months:
            for cycle_hhmm in config.lamp_cycle_hhmms:
                key = f"{year:04d}-{month:02d}/lamp-{cycle_hhmm}z"

                def lmp_runner(year=year, month=month, cycle_hhmm=cycle_hhmm):
                    lmp_config = LmpMonthlyBackfillConfig(
                        year=year,
                        month=month,
                        cycle_hhmm=cycle_hhmm,
                        locations=config.locations,
                        transient_root=config.data_root / "transient" / "lmp",
                        output_root=config.data_root / "features" / "station_guidance" / "lmp",
                        manifest_root=(
                            config.data_root / "features" / "station_guidance"
                            / "manifests" / "lmp"
                        ),
                        budget=budget,
                    )
                    return run_lmp_monthly_backfill(lmp_config)

                execute(key, lmp_runner)


    for day_index, day in enumerate(dates, 1):
        if progress:
            progress(f"[day] {day} ({day_index}/{len(dates)})")
        if "nbm" in config.sources:
            nbm_core_jobs: list[tuple[str, Callable[[], dict[str, object]]]] = []
            nbm_aux_jobs: list[tuple[str, Callable[[], dict[str, object]]]] = []
            for cycle_hour in config.nbm_cycle_hours:
                key = f"{day.isoformat()}/nbm-{cycle_hour:02d}z"
                if day < NBM_ARCHIVE_START:
                    tasks.setdefault(key, {
                        "status": "unavailable",
                        "reason": "indexed NBM CONUS core archive begins 2020-09-29",
                    })
                    continue

                initialized = _utc(day, cycle_hour)
                nbm_config = NbmPatchCycleConfig(
                    initialized_at=initialized,
                    forecast_hours=config.nbm_forecast_hours,
                    locations=config.locations,
                    selected_root=config.data_root / "transient" / "nbm-selected",
                    index_root=config.data_root / "transient" / "nbm-index",
                    output_root=config.data_root / "features" / "patches",
                    manifest_root=(
                        config.data_root / "features" / "patches"
                        / "manifests" / "nbm"
                    ),
                    delete_transient_gribs=True,
                    download_workers=config.download_workers,
                )

                nbm_core_jobs.append((key, partial(
                    _run_nbm_patch_cycle_job,
                    nbm_config, budget, 2_000_000_000,
                    f"NBM {day} {cycle_hour:02d}Z",
                )))
                for family, _available_from, fields, patterns in NBM_AUX_FEATURE_SETS:
                    if _utc(day, cycle_hour) < NBM_AUX_FIRST_CYCLE[family]:
                        continue
                    aux_key = f"{day.isoformat()}/nbm-aux-{family}-{cycle_hour:02d}z"

                    block = (
                        f"core-co-aux-{family}-f{config.nbm_forecast_hours[0]:03d}-"
                        f"f{config.nbm_forecast_hours[-1]:03d}-v1"
                    )
                    aux_config = NbmPatchCycleConfig(
                        initialized_at=initialized,
                        forecast_hours=config.nbm_forecast_hours,
                        locations=config.locations,
                        patch_specs=NBM_AUX_PATCH_SPECS,
                        fields=fields,
                        index_patterns=patterns,
                        feature_block=block,
                        selected_root=(
                            config.data_root / "transient" / f"nbm-aux-{family}-selected"
                        ),
                        index_root=(config.data_root / "transient" / f"nbm-aux-{family}-index"),
                        output_root=config.data_root / "features" / "patches",
                        manifest_root=(
                            config.data_root / "features" / "patches"
                            / "manifests" / "nbm-aux" / family
                        ),
                        delete_transient_gribs=True,
                        download_workers=config.download_workers,
                    )

                    nbm_aux_jobs.append((aux_key, partial(
                        _run_nbm_patch_cycle_job,
                        aux_config, budget, 1_000_000_000,
                        f"NBM {family} {day} {cycle_hour:02d}Z",
                    )))
            execute_batch(
                [*nbm_core_jobs, *nbm_aux_jobs],
                max_workers=config.nbm_task_workers,
                process_workers=config.nbm_task_workers > 1,
            )
            if day >= NBM_TEXT_ARCHIVE_START:
                text_jobs = []
                for text_cycle_hour in config.nbm_text_cycle_hours:
                    for product in config.nbm_text_products:
                        text_key = (
                            f"{day.isoformat()}/nbm-text-{text_cycle_hour:02d}z-{product}"
                        )

                        def nbm_text_runner(day=day, cycle_hour=text_cycle_hour, product=product):
                            text_config = NbmTextBackfillConfig(
                                initialized_at=_utc(day, cycle_hour),
                                product=product,
                                locations=config.locations,
                                transient_root=config.data_root / "transient" / "nbm-text",
                                output_root=(
                                    config.data_root / "features" / "station_guidance" / "nbm"
                                ),
                                manifest_root=(
                                    config.data_root / "features" / "station_guidance"
                                    / "manifests" / "nbm"
                                ),
                                budget=budget,
                            )
                            return run_nbm_text_backfill(text_config)

                        text_jobs.append((text_key, nbm_text_runner))
                execute_batch(
                    text_jobs,
                    max_workers=config.guidance_download_workers,
                )

        if "goes" in config.sources:
            windows = {
                "high": (_utc(day, 6), _utc(day, 14)),
                "low": (_utc(day - timedelta(days=1), 18), _utc(day, 2)),
            }
            for lane, (start, end) in windows.items():
                key = f"{day.isoformat()}/goes-{lane}"

                def goes_runner(start=start, end=end):
                    return run_goes_backfill_window(
                        start, end, config.locations,
                        output_root=config.data_root / "features" / "patches",
                        transient_root=config.data_root / "transient" / "goes",
                        manifest_root=(
                            config.data_root / "features" / "patches"
                            / "manifests" / "goes"
                        ),
                        budget=budget,
                        every_minutes=config.goes_every_minutes,
                        download_workers=config.goes_download_workers,
                        progress=(
                            lambda stage, completed, total: progress(
                                f"[goes {start:%Y-%m-%dT%H:%MZ}/{stage}] {completed}/{total}"
                            ) if progress else None
                        ),
                    )

                execute(key, goes_runner)

        if "ndfd" in config.sources:
            ndfd_jobs = []
            for lane in ("high", "low"):
                key = f"{day.isoformat()}/ndfd-{lane}"

                def ndfd_runner(day=day, lane=lane):
                    ndfd_config = NdfdBackfillConfig(
                        target_date=day,
                        lane=lane,
                        locations=config.locations,
                        output_root=config.data_root / "features" / "patches",
                        transient_root=config.data_root / "transient" / "ndfd",
                        manifest_root=(
                            config.data_root / "features" / "patches"
                            / "manifests" / "ndfd"
                        ),
                        budget=budget,
                    )
                    return run_ndfd_backfill(
                        ndfd_config,
                        progress=(
                            lambda message: progress(
                                f"[ndfd {day} {lane}] {message}"
                            ) if progress else None
                        ),
                    )

                ndfd_jobs.append((key, ndfd_runner))
            execute_batch(ndfd_jobs, max_workers=config.ndfd_download_workers)

        if "asos" in config.sources:
            key = f"{day.isoformat()}/asos"
            start, end = _utc(day, 6), _utc(day + timedelta(days=1), 6)

            def asos_runner(start=start, end=end):
                return run_asos_backfill_window(
                    start, end, config.locations, station_catalog or (),
                    output_root=config.data_root / "features" / "nearby_asos",
                    transient_root=config.data_root / "transient" / "asos",
                    budget=budget,
                    stations_per_site=config.stations_per_site,
                    radius_km=config.station_radius_km,
                )

            execute(key, asos_runner)

    failed_tasks = sum(value.get("status") == "failed" for value in tasks.values())
    state["status"] = "complete" if failed_tasks == 0 else "complete_with_errors"
    state["failed_tasks"] = failed_tasks
    state["processed_dates_this_run"] = len(dates)
    _save_state(config, state, budget)
    return state


__all__ = [
    "HistoricalBackfillConfig", "NBM_ARCHIVE_START", "NBM_TEXT_ARCHIVE_START", "SOURCE_DOCUMENTATION",
    "SUPPORTED_SOURCES", "estimated_compact_upper_bytes", "run_historical_backfill",
]
