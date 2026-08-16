"""Build common-valid-time temperature tensors for every supported site.

The package-level implementation is shared by historical training and future
live snapshot construction.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
import os
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from .bundles import bundle_for, primary_bundle_for
from .completeness import (
    OBSERVATION_MAXIMUM_MISSING_HOURS,
    OBSERVATION_MINIMUM_NUMERIC_HOURS,
    assess_observation_window,
)
from .locations import STANDARD_UTC_OFFSET_HOURS, get_location
from .timing import (
    chicago_decision_time,
    chicago_research_timeline,
    chicago_settlement_window,
    hourly_index,
)


MODELS = ("gfs", "rap", "hrrr")
SURFACE_VARIABLES = (
    "T2MS", "TD2M", "PMSL", "PRES", "Q2MS", "UWND", "VWND", "SKTC",
    "LCLD", "MCLD", "HCLD", "C01M", "P01M",
)
PROFILE_VARIABLES = ("TMPC", "DWPC", "HGHT", "OMEG", "THTE", "TMWC", "UWND", "VWND")
PROFILE_SOURCE_VARIABLES = ("TMPC", "DWPC", "HGHT", "OMEG", "THTE", "TMWC", "SKNT", "DRCT")
PRESSURE_LEVELS = (
    975, 950, 925, 900, 850, 800, 750, 700, 650, 600,
    550, 500, 450, 400, 350, 300, 250, 200, 150, 100,
)
OBS_HOURS = 8
SCHEMA_VERSION = "chicago_valid_time_pressure_v5"
LEGACY_SITE_SCHEMA_VERSION = "site_valid_time_pressure_v1"
V2_SITE_SCHEMA_VERSION = "site_valid_time_pressure_v2"
SITE_SCHEMA_VERSION = "site_valid_time_pressure_v3"
PRIMARY_SITE_SCHEMA_VERSION = "site_valid_time_pressure_primary_v2"


@dataclass
class ChicagoDataset:
    dates: object
    sequence: object
    target: object
    baseline: object
    feature_names: list[str]


def feature_names() -> list[str]:
    names = [f"{model}_surface_{variable}" for model in MODELS for variable in SURFACE_VARIABLES]
    names += [
        f"{model}_profile_{variable}_{pressure}hpa"
        for model in MODELS
        for variable in PROFILE_VARIABLES
        for pressure in PRESSURE_LEVELS
    ]
    names += [f"{model}_available" for model in MODELS]
    names += [
        "asos_tmpf", "asos_available", "day_sin", "day_cos",
        "settlement_window", "hours_from_settlement_start",
    ]
    return names


def primary_feature_names() -> list[str]:
    """Independent exact BUFKIT/calendar allowlist for the primary corpus."""

    names = [
        f"{model}_surface_{variable}"
        for model in MODELS for variable in SURFACE_VARIABLES
    ]
    names += [
        f"{model}_profile_{variable}_{pressure}hpa"
        for model in MODELS
        for variable in PROFILE_VARIABLES
        for pressure in PRESSURE_LEVELS
    ]
    names += [f"{model}_available" for model in MODELS]
    names += [
        "day_sin", "day_cos", "settlement_window",
        "hours_from_settlement_start",
    ]
    return names


def _resolve_raw_path(database: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    for candidate in (path, database.resolve().parent.parent / path):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"observation file not found: {raw_path}")


def _hourly_observations(path: Path, start_at: datetime, cutoff: datetime, np):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assessment = assess_observation_window(
        rows,
        start_at,
        start_at + timedelta(hours=OBS_HOURS - 1),
        cutoff=cutoff,
    )
    if not assessment.accepts(
        minimum_numeric_hours=OBSERVATION_MINIMUM_NUMERIC_HOURS,
        maximum_missing_hours=OBSERVATION_MAXIMUM_MISSING_HOURS,
    ):
        raise ValueError(
            f"{path} has {assessment.numeric_hours} cutoff-safe hourly bins; "
            f"requires at least {OBSERVATION_MINIMUM_NUMERIC_HOURS} of {OBS_HOURS} "
            "with at most one explicitly masked gap"
        )
    values = np.asarray([
        np.nan if value is None else value for value in assessment.values
    ], dtype=np.float32)
    available = np.asarray([
        value is not None for value in assessment.values
    ], dtype=np.float32)
    return values, available, assessment


def _channel_offsets() -> tuple[int, int, int, int]:
    surface_count = len(MODELS) * len(SURFACE_VARIABLES)
    profile_count = len(MODELS) * len(PROFILE_VARIABLES) * len(PRESSURE_LEVELS)
    availability_base = surface_count + profile_count
    observation_base = availability_base + len(MODELS)
    return surface_count, profile_count, availability_base, observation_base


def _standard_utc_offset_hours(site: str) -> float:
    location = get_location(site)
    frozen = float(STANDARD_UTC_OFFSET_HOURS[location.slug])
    # Runtime tzdata is diagnostic only and never determines corpus timestamps.
    reference = datetime(2024, 1, 15, 12, tzinfo=ZoneInfo(location.timezone))
    runtime = reference.utcoffset()
    if runtime is None or runtime.total_seconds() / 3600.0 != frozen:
        raise ValueError(
            f"runtime tzdata standard offset disagrees with frozen contract for {site}"
        )
    return frozen


def site_settlement_window(target_date: date, site: str) -> tuple[datetime, datetime]:
    """Return the NWS CLI local-standard-time calendar day in UTC."""

    location = get_location(site)
    midnight = datetime.combine(target_date, datetime.min.time(), timezone.utc)
    start = midnight - timedelta(hours=_standard_utc_offset_hours(location.slug))
    return start, start + timedelta(days=1)


def site_research_timeline(
    target_date: date, kind: str, site: str,
) -> tuple[datetime, datetime]:
    start, end = site_settlement_window(target_date, site)
    if kind == "high":
        research_start = start
    elif kind == "low":
        research_start = start - timedelta(hours=12)
    else:
        raise ValueError("kind must be 'high' or 'low'")
    # The fixed decision bundles begin at 06Z (high) and prior-day 18Z
    # (low). Mountain and Pacific local-standard-time settlement windows
    # start later, so retain the earlier bundle observations explicitly.
    observation_start = bundle_for(target_date, kind).observation_start
    return min(research_start, observation_start), end


def primary_site_research_timeline(
    target_date: date, kind: str, site: str,
) -> tuple[datetime, datetime]:
    """Primary timeline anchored to the cutoff-conservative cycle bundle."""

    start, end = site_settlement_window(target_date, site)
    if kind == "high":
        research_start = start
    elif kind == "low":
        research_start = start - timedelta(hours=12)
    else:
        raise ValueError("kind must be 'high' or 'low'")
    return min(
        research_start, primary_bundle_for(target_date, kind).observation_start,
    ), end - timedelta(hours=1)


def extract_site_dataset(database: Path, site: str, kind: str, np) -> ChicagoDataset:
    if kind not in {"high", "low"}:
        raise ValueError("kind must be 'high' or 'low'")
    location = get_location(site)
    site = location.slug
    db = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    grid = db.execute("SELECT id FROM grids WHERE name=?", (site,)).fetchone()
    if grid is None:
        raise ValueError(f"{site} is not present in the database")
    grid_id = grid["id"]
    label_column = "high_f" if kind == "high" else "low_f"
    rows = db.execute(
        f"SELECT s.target_date, c.{label_column} AS target "
        "FROM dataset_samples s JOIN climate_labels c "
        "ON c.grid_id=s.grid_id AND c.valid_date=s.target_date "
        "WHERE s.grid_id=? AND s.status='complete' AND s.data_flag='OK' "
        f"AND c.{label_column} IS NOT NULL ORDER BY s.target_date",
        (grid_id,),
    ).fetchall()
    names = feature_names()
    surface_count, _profile_count, availability_base, observation_base = _channel_offsets()
    sequences, targets, dates, baselines = [], [], [], []
    skipped: list[str] = []
    print(
        f"{site}/{kind}: extracting {len(rows)} samples on a common valid-time axis",
        flush=True,
    )
    for row_number, item in enumerate(rows, start=1):
        if row_number == 1 or row_number % 25 == 0 or row_number == len(rows):
            print(
                f"{site}/{kind}: extraction progress {row_number}/{len(rows)} "
                f"({row_number / len(rows):.1%})",
                flush=True,
            )
        target_day = date.fromisoformat(item["target_date"])
        timeline_start, timeline_end = site_research_timeline(
            target_day, kind, site,
        )
        settlement_start, settlement_end = site_settlement_window(target_day, site)
        timeline_length = int((timeline_end - timeline_start).total_seconds() // 3600) + 1
        sequence = np.full((timeline_length, len(names)), np.nan, dtype=np.float32)
        sequence[:, availability_base:observation_base] = 0.0
        sequence[:, observation_base + 1] = 0.0
        angle = 2.0 * math.pi * target_day.timetuple().tm_yday / 365.25
        for index in range(timeline_length):
            valid_at = timeline_start + timedelta(hours=index)
            sequence[index, observation_base + 2] = math.sin(angle)
            sequence[index, observation_base + 3] = math.cos(angle)
            sequence[index, observation_base + 4] = float(settlement_start <= valid_at < settlement_end)
            sequence[index, observation_base + 5] = (valid_at - settlement_start).total_seconds() / 3600.0
        model_extremes = []
        try:
            bundle = bundle_for(target_day, kind)
            for model_index, cycle in enumerate(bundle.cycles):
                model, initialized = cycle.model, cycle.initialized_at
                run_grid = db.execute(
                    "SELECT rg.id FROM runs r JOIN run_grids rg ON rg.run_id=r.id "
                    "WHERE r.model=? AND r.initialized_at=? AND rg.grid_id=?",
                    (model, initialized.isoformat(), grid_id),
                ).fetchone()
                if run_grid is None:
                    raise ValueError(f"missing {model} {initialized.isoformat()}")
                values = db.execute(
                    "SELECT sf.valid_at, sv.variable, sv.value FROM surface_forecasts sf "
                    "JOIN surface_values sv ON sv.surface_forecast_id=sf.id "
                    "WHERE sf.run_grid_id=? AND sv.variable IN (%s)" % ",".join("?" * len(SURFACE_VARIABLES)),
                    (run_grid["id"], *SURFACE_VARIABLES),
                ).fetchall()
                t2m = []
                for value in values:
                    try:
                        valid_at = datetime.fromisoformat(value["valid_at"])
                        variable_index = SURFACE_VARIABLES.index(value["variable"])
                        number = float(value["value"])
                    except (TypeError, ValueError):
                        continue
                    index = hourly_index(valid_at, timeline_start, timeline_length)
                    if index is None:
                        continue
                    sequence[index, model_index * len(SURFACE_VARIABLES) + variable_index] = number
                    sequence[index, availability_base + model_index] = 1.0
                    if value["variable"] == "T2MS" and settlement_start <= valid_at < settlement_end:
                        t2m.append(number * 9.0 / 5.0 + 32.0)
                if not t2m:
                    raise ValueError(f"{model} has no T2MS values within the settlement day")
                model_extremes.append(max(t2m) if kind == "high" else min(t2m))

                profile_rows = db.execute(
                    "SELECT p.valid_at, l.pressure_hpa, lv.variable, lv.value "
                    "FROM profiles p CROSS JOIN levels l CROSS JOIN level_values lv "
                    "WHERE p.run_grid_id=? AND l.profile_id=p.id AND lv.level_id=l.id "
                    "AND l.pressure_hpa IS NOT NULL "
                    "AND lv.variable IN (%s)" % ",".join("?" * len(PROFILE_SOURCE_VARIABLES)),
                    (run_grid["id"], *PROFILE_SOURCE_VARIABLES),
                ).fetchall()
                by_profile: dict[tuple[int, str], list[tuple[float, float]]] = {}
                for profile_value in profile_rows:
                    try:
                        valid_at = datetime.fromisoformat(profile_value["valid_at"])
                        pressure = float(profile_value["pressure_hpa"])
                        number = float(profile_value["value"])
                    except (TypeError, ValueError):
                        continue
                    index = hourly_index(valid_at, timeline_start, timeline_length)
                    if index is not None:
                        by_profile.setdefault((index, profile_value["variable"]), []).append((pressure, number))
                profile_base = surface_count + model_index * len(PROFILE_VARIABLES) * len(PRESSURE_LEVELS)
                for index in range(timeline_length):
                    speed = dict(by_profile.get((index, "SKNT"), ()))
                    direction = dict(by_profile.get((index, "DRCT"), ()))
                    wind_pressures = sorted(speed.keys() & direction.keys())
                    for variable_index, variable in enumerate(PROFILE_VARIABLES):
                        if variable == "UWND":
                            points = [
                                (pressure, -speed[pressure] * math.sin(math.radians(direction[pressure])))
                                for pressure in wind_pressures
                            ]
                        elif variable == "VWND":
                            points = [
                                (pressure, -speed[pressure] * math.cos(math.radians(direction[pressure])))
                                for pressure in wind_pressures
                            ]
                        else:
                            points = sorted(set(by_profile.get((index, variable), ())))
                        if len(points) < 2:
                            continue
                        pressures = np.asarray([point[0] for point in points], dtype=np.float32)
                        numbers = np.asarray([point[1] for point in points], dtype=np.float32)
                        for pressure_index, pressure in enumerate(PRESSURE_LEVELS):
                            if pressures[0] <= pressure <= pressures[-1]:
                                channel = profile_base + variable_index * len(PRESSURE_LEVELS) + pressure_index
                                sequence[index, channel] = np.interp(
                                    math.log(pressure), np.log(pressures), numbers
                                )

            obs_file = db.execute(
                "SELECT raw_file FROM observation_files WHERE grid_id=? AND window_kind=? "
                "AND start_at=? AND end_at=?",
                (
                    grid_id, kind, bundle.observation_start.isoformat(),
                    bundle.observation_end.isoformat(),
                ),
            ).fetchone()
            if obs_file is None:
                raise ValueError("missing observation file record")
            observations, observation_available, _observation_assessment = _hourly_observations(
                _resolve_raw_path(database, obs_file["raw_file"]),
                bundle.observation_start,
                chicago_decision_time(target_day, kind),
                np,
            )
            observation_index = hourly_index(bundle.observation_start, timeline_start, timeline_length)
            if observation_index is None or observation_index + OBS_HOURS > timeline_length:
                raise ValueError("observation window does not fit the common valid-time axis")
            sequence[observation_index:observation_index + OBS_HOURS, observation_base] = observations
            sequence[
                observation_index:observation_index + OBS_HOURS,
                observation_base + 1,
            ] = observation_available
        except (FileNotFoundError, ValueError) as error:
            skipped.append(f"{target_day}: {error}")
            continue
        dates.append(target_day.isoformat())
        sequences.append(sequence)
        targets.append(float(item["target"]))
        baselines.append(float(np.mean(model_extremes)))
    db.close()
    if skipped:
        print(f"{kind}: skipped {len(skipped)} samples during extraction", flush=True)
        for message in skipped[:10]:
            print(f"  {message}", flush=True)
    if not sequences:
        raise ValueError(f"no usable {site} {kind} samples")
    return ChicagoDataset(
        np.asarray(dates), np.stack(sequences), np.asarray(targets, dtype=np.float32),
        np.asarray(baselines, dtype=np.float32), names,
    )


def extract_primary_site_dataset(
    database: Path, site: str, kind: str, np,
) -> ChicagoDataset:
    """Extract primary BUFKIT+CLI tensors without reading observation tables/files."""

    if kind not in {"high", "low"}:
        raise ValueError("kind must be 'high' or 'low'")
    location = get_location(site)
    site = location.slug
    db = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    grid = db.execute("SELECT id FROM grids WHERE name=?", (site,)).fetchone()
    if grid is None:
        raise ValueError(f"{site} is not present in the database")
    grid_id = grid["id"]
    label_column = "high_f" if kind == "high" else "low_f"
    rows = db.execute(
        f"SELECT s.target_date, c.{label_column} AS target "
        "FROM dataset_samples s JOIN climate_labels c "
        "ON c.grid_id=s.grid_id AND c.valid_date=s.target_date "
        "WHERE s.grid_id=? AND s.status='complete' AND s.data_flag='OK' "
        f"AND c.{label_column} IS NOT NULL ORDER BY s.target_date",
        (grid_id,),
    ).fetchall()
    names = primary_feature_names()
    surface_count = len(MODELS) * len(SURFACE_VARIABLES)
    profile_count = len(MODELS) * len(PROFILE_VARIABLES) * len(PRESSURE_LEVELS)
    availability_base = surface_count + profile_count
    context_base = availability_base + len(MODELS)
    sequences, targets, dates, baselines = [], [], [], []
    skipped: list[str] = []
    print(
        f"{site}/{kind}: extracting {len(rows)} primary BUFKIT+CLI samples",
        flush=True,
    )
    for row_number, item in enumerate(rows, start=1):
        if row_number == 1 or row_number % 25 == 0 or row_number == len(rows):
            print(
                f"{site}/{kind}: primary extraction {row_number}/{len(rows)} "
                f"({row_number / len(rows):.1%})",
                flush=True,
            )
        target_day = date.fromisoformat(item["target_date"])
        timeline_start, timeline_end = primary_site_research_timeline(
            target_day, kind, site,
        )
        settlement_start, settlement_end = site_settlement_window(target_day, site)
        timeline_length = int(
            (timeline_end - timeline_start).total_seconds() // 3600
        ) + 1
        sequence = np.full((timeline_length, len(names)), np.nan, dtype=np.float32)
        sequence[:, availability_base:context_base] = 0.0
        angle = 2.0 * math.pi * target_day.timetuple().tm_yday / 365.25
        for index in range(timeline_length):
            valid_at = timeline_start + timedelta(hours=index)
            sequence[index, context_base] = math.sin(angle)
            sequence[index, context_base + 1] = math.cos(angle)
            sequence[index, context_base + 2] = float(
                settlement_start <= valid_at < settlement_end
            )
            sequence[index, context_base + 3] = (
                valid_at - settlement_start
            ).total_seconds() / 3600.0
        model_extremes = []
        try:
            for model_index, cycle in enumerate(
                primary_bundle_for(target_day, kind).cycles
            ):
                model, initialized = cycle.model, cycle.initialized_at
                run_grid = db.execute(
                    "SELECT rg.id FROM runs r JOIN run_grids rg ON rg.run_id=r.id "
                    "WHERE r.model=? AND r.initialized_at=? AND rg.grid_id=?",
                    (model, initialized.isoformat(), grid_id),
                ).fetchone()
                if run_grid is None:
                    raise ValueError(f"missing {model} {initialized.isoformat()}")
                values = db.execute(
                    "SELECT sf.valid_at, sv.variable, sv.value FROM surface_forecasts sf "
                    "JOIN surface_values sv ON sv.surface_forecast_id=sf.id "
                    "WHERE sf.run_grid_id=? AND sv.variable IN (%s)"
                    % ",".join("?" * len(SURFACE_VARIABLES)),
                    (run_grid["id"], *SURFACE_VARIABLES),
                ).fetchall()
                t2m = []
                for value in values:
                    try:
                        valid_at = datetime.fromisoformat(value["valid_at"])
                        variable_index = SURFACE_VARIABLES.index(value["variable"])
                        number = float(value["value"])
                    except (TypeError, ValueError):
                        continue
                    index = hourly_index(valid_at, timeline_start, timeline_length)
                    if index is None:
                        continue
                    sequence[
                        index, model_index * len(SURFACE_VARIABLES) + variable_index
                    ] = number
                    sequence[index, availability_base + model_index] = 1.0
                    if (
                        value["variable"] == "T2MS"
                        and settlement_start <= valid_at < settlement_end
                    ):
                        t2m.append(number * 9.0 / 5.0 + 32.0)
                if not t2m:
                    raise ValueError(
                        f"{model} has no T2MS values within the settlement day"
                    )
                model_extremes.append(max(t2m) if kind == "high" else min(t2m))

                profile_rows = db.execute(
                    "SELECT p.valid_at, l.pressure_hpa, lv.variable, lv.value "
                    "FROM profiles p CROSS JOIN levels l CROSS JOIN level_values lv "
                    "WHERE p.run_grid_id=? AND l.profile_id=p.id AND lv.level_id=l.id "
                    "AND l.pressure_hpa IS NOT NULL AND lv.variable IN (%s)"
                    % ",".join("?" * len(PROFILE_SOURCE_VARIABLES)),
                    (run_grid["id"], *PROFILE_SOURCE_VARIABLES),
                ).fetchall()
                by_profile: dict[tuple[int, str], list[tuple[float, float]]] = {}
                for profile_value in profile_rows:
                    try:
                        valid_at = datetime.fromisoformat(profile_value["valid_at"])
                        pressure = float(profile_value["pressure_hpa"])
                        number = float(profile_value["value"])
                    except (TypeError, ValueError):
                        continue
                    index = hourly_index(valid_at, timeline_start, timeline_length)
                    if index is not None:
                        by_profile.setdefault(
                            (index, profile_value["variable"]), []
                        ).append((pressure, number))
                profile_base = (
                    surface_count
                    + model_index * len(PROFILE_VARIABLES) * len(PRESSURE_LEVELS)
                )
                for index in range(timeline_length):
                    speed = dict(by_profile.get((index, "SKNT"), ()))
                    direction = dict(by_profile.get((index, "DRCT"), ()))
                    wind_pressures = sorted(speed.keys() & direction.keys())
                    for variable_index, variable in enumerate(PROFILE_VARIABLES):
                        if variable == "UWND":
                            points = [
                                (
                                    pressure,
                                    -speed[pressure]
                                    * math.sin(math.radians(direction[pressure])),
                                )
                                for pressure in wind_pressures
                            ]
                        elif variable == "VWND":
                            points = [
                                (
                                    pressure,
                                    -speed[pressure]
                                    * math.cos(math.radians(direction[pressure])),
                                )
                                for pressure in wind_pressures
                            ]
                        else:
                            points = sorted(set(
                                by_profile.get((index, variable), ())
                            ))
                        if len(points) < 2:
                            continue
                        pressures = np.asarray(
                            [point[0] for point in points], dtype=np.float32,
                        )
                        numbers = np.asarray(
                            [point[1] for point in points], dtype=np.float32,
                        )
                        for pressure_index, pressure in enumerate(PRESSURE_LEVELS):
                            if pressures[0] <= pressure <= pressures[-1]:
                                channel = (
                                    profile_base
                                    + variable_index * len(PRESSURE_LEVELS)
                                    + pressure_index
                                )
                                sequence[index, channel] = np.interp(
                                    math.log(pressure), np.log(pressures), numbers,
                                )
        except ValueError as error:
            skipped.append(f"{target_day}: {error}")
            continue
        dates.append(target_day.isoformat())
        sequences.append(sequence)
        targets.append(float(item["target"]))
        baselines.append(float(np.mean(model_extremes)))
    db.close()
    if skipped:
        print(f"{kind}: skipped {len(skipped)} primary samples", flush=True)
        for message in skipped[:10]:
            print(f"  {message}", flush=True)
    if not sequences:
        raise ValueError(f"no usable primary {site} {kind} samples")
    return ChicagoDataset(
        np.asarray(dates), np.stack(sequences),
        np.asarray(targets, dtype=np.float32),
        np.asarray(baselines, dtype=np.float32), names,
    )


def extract_chicago_dataset(database: Path, kind: str, np) -> ChicagoDataset:
    return extract_site_dataset(database, "chicago", kind, np)


def load_or_extract_site(
    database: Path,
    output: Path,
    site: str,
    kind: str,
    rebuild: bool,
    np,
) -> ChicagoDataset:
    location = get_location(site)
    site = location.slug
    cache = output / f"{site}_{kind}_surface_profile_site_v3_dataset.npz"
    if cache.exists() and not rebuild:
        data = np.load(cache, allow_pickle=False)
        if str(data["schema_version"]) != SITE_SCHEMA_VERSION:
            raise ValueError(f"unexpected cached feature schema in {cache}")
        if str(data["site"]) != site:
            raise ValueError(f"cached site identity differs in {cache}")
        return ChicagoDataset(
            data["dates"], data["sequence"], data["target"], data["baseline"],
            data["feature_names"].tolist(),
        )
    dataset = extract_site_dataset(database, site, kind, np)
    temporary = cache.with_name(cache.stem + ".part.npz")
    np.savez_compressed(
        temporary,
        dates=dataset.dates,
        sequence=dataset.sequence,
        target=dataset.target,
        baseline=dataset.baseline,
        feature_names=np.asarray(dataset.feature_names),
        schema_version=np.asarray(SITE_SCHEMA_VERSION),
        site=np.asarray(site),
    )
    os.replace(temporary, cache)
    return dataset


def load_or_extract_chicago(database: Path, output: Path, kind: str, rebuild: bool, np) -> ChicagoDataset:
    cache = output / f"chicago_{kind}_surface_profile_v5_dataset.npz"
    if cache.exists() and not rebuild:
        data = np.load(cache, allow_pickle=False)
        if str(data["schema_version"]) != SCHEMA_VERSION:
            raise ValueError(f"unexpected cached feature schema in {cache}")
        return ChicagoDataset(
            data["dates"], data["sequence"], data["target"], data["baseline"],
            data["feature_names"].tolist(),
        )
    dataset = extract_chicago_dataset(database, kind, np)
    np.savez_compressed(
        cache,
        dates=dataset.dates,
        sequence=dataset.sequence,
        target=dataset.target,
        baseline=dataset.baseline,
        feature_names=np.asarray(dataset.feature_names),
        schema_version=np.asarray(SCHEMA_VERSION),
    )
    return dataset
