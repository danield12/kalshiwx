"""SQLite persistence for BUFKIT profiles."""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from .bufkit import Profile, SurfaceForecast

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS runs (
  id INTEGER PRIMARY KEY, model TEXT NOT NULL, initialized_at TEXT NOT NULL,
  source_url TEXT NOT NULL, UNIQUE(model, initialized_at)
);
CREATE TABLE IF NOT EXISTS grids (
  id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE,
  requested_lat REAL NOT NULL, requested_lon REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS run_grids (
  id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  station_id TEXT NOT NULL, station_number TEXT, actual_lat REAL NOT NULL,
  actual_lon REAL NOT NULL, elevation_m REAL, distance_km REAL NOT NULL,
  raw_file TEXT NOT NULL, UNIQUE(run_id, grid_id)
);
CREATE TABLE IF NOT EXISTS profiles (
  id INTEGER PRIMARY KEY, run_grid_id INTEGER NOT NULL REFERENCES run_grids(id) ON DELETE CASCADE,
  valid_at TEXT NOT NULL, lead_hours REAL NOT NULL, UNIQUE(run_grid_id, valid_at)
);
CREATE TABLE IF NOT EXISTS levels (
  id INTEGER PRIMARY KEY, profile_id INTEGER NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
  level_index INTEGER NOT NULL, pressure_hpa REAL, height_m REAL,
  UNIQUE(profile_id, level_index)
);
CREATE TABLE IF NOT EXISTS level_values (
  level_id INTEGER NOT NULL REFERENCES levels(id) ON DELETE CASCADE,
  variable TEXT NOT NULL, value REAL, PRIMARY KEY(level_id, variable)
);
CREATE TABLE IF NOT EXISTS surface_forecasts (
  id INTEGER PRIMARY KEY, run_grid_id INTEGER NOT NULL REFERENCES run_grids(id) ON DELETE CASCADE,
  valid_at TEXT NOT NULL, UNIQUE(run_grid_id, valid_at)
);
CREATE TABLE IF NOT EXISTS surface_values (
  surface_forecast_id INTEGER NOT NULL REFERENCES surface_forecasts(id) ON DELETE CASCADE,
  variable TEXT NOT NULL, value, PRIMARY KEY(surface_forecast_id, variable)
);
CREATE TABLE IF NOT EXISTS observation_files (
  id INTEGER PRIMARY KEY, grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  window_kind TEXT NOT NULL, start_at TEXT NOT NULL, end_at TEXT NOT NULL,
  raw_file TEXT NOT NULL, row_count INTEGER NOT NULL,
  UNIQUE(grid_id, window_kind, start_at, end_at)
);
CREATE TABLE IF NOT EXISTS climate_labels (
  grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  valid_date TEXT NOT NULL, high_f REAL, low_f REAL, high_time TEXT, low_time TEXT,
  product_id TEXT, raw_link TEXT, PRIMARY KEY(grid_id, valid_date)
);
CREATE TABLE IF NOT EXISTS dataset_samples (
  grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  target_date TEXT NOT NULL, status TEXT NOT NULL CHECK(status IN ('complete', 'incomplete')),
  data_flag TEXT NOT NULL DEFAULT 'MISSING_DATA'
    CHECK(data_flag IN ('OK', 'MISSING_DATA')),
  model_component_count INTEGER NOT NULL DEFAULT 0,
  high_observation_hours INTEGER NOT NULL DEFAULT 0,
  low_observation_hours INTEGER NOT NULL DEFAULT 0,
  failure_reason TEXT, checked_at TEXT NOT NULL,
  PRIMARY KEY(grid_id, target_date)
);
CREATE TABLE IF NOT EXISTS observation_window_quality (
  grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  target_date TEXT NOT NULL,
  window_kind TEXT NOT NULL CHECK(window_kind IN ('high', 'low')),
  policy_version TEXT NOT NULL,
  required_hour_count INTEGER NOT NULL,
  numeric_hour_count INTEGER NOT NULL,
  missing_bins_json TEXT NOT NULL,
  temperature_source_policy_version TEXT,
  temperature_sources_json TEXT,
  report_valid_times_json TEXT,
  temperature_provenance_json TEXT,
  accepted INTEGER NOT NULL CHECK(accepted IN (0, 1)),
  checked_at TEXT NOT NULL,
  PRIMARY KEY(grid_id, target_date, window_kind)
);
CREATE INDEX IF NOT EXISTS profiles_valid_at_idx ON profiles(valid_at);
CREATE INDEX IF NOT EXISTS levels_pressure_idx ON levels(pressure_hpa);
CREATE INDEX IF NOT EXISTS level_values_variable_idx ON level_values(variable);
"""


@contextmanager
def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode = WAL")
    connection.execute("PRAGMA synchronous = NORMAL")
    connection.execute("PRAGMA temp_store = MEMORY")
    connection.execute("PRAGMA cache_size = -131072")
    connection.executescript(SCHEMA)
    columns = {
        row[1] for row in connection.execute("PRAGMA table_info(dataset_samples)")
    }
    if "data_flag" not in columns:
        connection.execute(
            "ALTER TABLE dataset_samples ADD COLUMN data_flag TEXT NOT NULL "
            "DEFAULT 'MISSING_DATA' CHECK(data_flag IN ('OK', 'MISSING_DATA'))"
        )
        connection.execute(
            "UPDATE dataset_samples SET data_flag='OK' WHERE status='complete'"
        )
    quality_columns = {
        row[1]
        for row in connection.execute(
            "PRAGMA table_info(observation_window_quality)"
        )
    }
    for name in (
        "temperature_source_policy_version",
        "temperature_sources_json",
        "report_valid_times_json",
        "temperature_provenance_json",
    ):
        if name not in quality_columns:
            connection.execute(
                f"ALTER TABLE observation_window_quality ADD COLUMN {name} TEXT"
            )
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def upsert_run(db: sqlite3.Connection, model: str, initialized: str, source_url: str) -> int:
    db.execute("INSERT OR IGNORE INTO runs(model, initialized_at, source_url) VALUES (?, ?, ?)", (model, initialized, source_url))
    return db.execute("SELECT id FROM runs WHERE model=? AND initialized_at=?", (model, initialized)).fetchone()[0]


def upsert_grid(db: sqlite3.Connection, name: str, lat: float, lon: float) -> int:
    db.execute(
        "INSERT INTO grids(name, requested_lat, requested_lon) VALUES (?, ?, ?) "
        "ON CONFLICT(name) DO UPDATE SET requested_lat=excluded.requested_lat, requested_lon=excluded.requested_lon",
        (name, lat, lon),
    )
    return db.execute("SELECT id FROM grids WHERE name=?", (name,)).fetchone()[0]


def replace_profiles(db: sqlite3.Connection, run_id: int, grid_id: int, profile_list: list[Profile], distance: float, raw_file: str) -> int:
    station = profile_list[0].station
    db.execute("DELETE FROM run_grids WHERE run_id=? AND grid_id=?", (run_id, grid_id))
    cursor = db.execute(
        "INSERT INTO run_grids(run_id, grid_id, station_id, station_number, actual_lat, actual_lon, elevation_m, distance_km, raw_file) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, grid_id, station.station_id, station.station_number, station.latitude, station.longitude, station.elevation_m, distance, raw_file),
    )
    run_grid_id = cursor.lastrowid
    count = 0
    for profile in profile_list:
        profile_id = db.execute(
            "INSERT INTO profiles(run_grid_id, valid_at, lead_hours) VALUES (?, ?, ?)",
            (run_grid_id, profile.valid_at.isoformat(), profile.lead_hours),
        ).lastrowid
        db.executemany(
            "INSERT INTO levels(profile_id, level_index, pressure_hpa, height_m) VALUES (?, ?, ?, ?)",
            (
                (profile_id, index, values.get("PRES"), values.get("HGHT"))
                for index, values in enumerate(profile.levels)
            ),
        )
        level_ids = dict(
            db.execute(
                "SELECT level_index, id FROM levels WHERE profile_id=?",
                (profile_id,),
            )
        )
        db.executemany(
            "INSERT INTO level_values(level_id, variable, value) VALUES (?, ?, ?)",
            (
                (level_ids[index], variable, value)
                for index, values in enumerate(profile.levels)
                for variable, value in values.items()
            ),
        )
        count += len(profile.levels)
    return count


def replace_surface_forecasts(db: sqlite3.Connection, run_id: int, grid_id: int, forecasts: list[SurfaceForecast]) -> int:
    row = db.execute("SELECT id FROM run_grids WHERE run_id=? AND grid_id=?", (run_id, grid_id)).fetchone()
    if not row:
        raise ValueError("profiles must be stored before surface forecasts")
    run_grid_id = row[0]
    db.execute("DELETE FROM surface_forecasts WHERE run_grid_id=?", (run_grid_id,))
    db.executemany(
        "INSERT INTO surface_forecasts(run_grid_id, valid_at) VALUES (?, ?)",
        ((run_grid_id, forecast.valid_at.isoformat()) for forecast in forecasts),
    )
    forecast_ids = dict(
        db.execute(
            "SELECT valid_at, id FROM surface_forecasts WHERE run_grid_id=?",
            (run_grid_id,),
        )
    )
    db.executemany(
        "INSERT INTO surface_values(surface_forecast_id, variable, value) VALUES (?, ?, ?)",
        (
            (forecast_ids[forecast.valid_at.isoformat()], variable, value)
            for forecast in forecasts
            for variable, value in forecast.values.items()
        ),
    )
    return len(forecasts)


def record_observation_file(db: sqlite3.Connection, grid_id: int, kind: str, start: str, end: str, path: str, count: int) -> None:
    db.execute(
        "INSERT INTO observation_files(grid_id, window_kind, start_at, end_at, raw_file, row_count) VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(grid_id, window_kind, start_at, end_at) DO UPDATE SET raw_file=excluded.raw_file, row_count=excluded.row_count",
        (grid_id, kind, start, end, path, count),
    )


def upsert_labels(db: sqlite3.Connection, grid_id: int, rows: list[dict]) -> int:
    values = [
        (grid_id, row["valid"], row.get("high"), row.get("low"), row.get("high_time"), row.get("low_time"), row.get("product"), row.get("link"))
        for row in rows
    ]
    db.executemany(
        "INSERT INTO climate_labels(grid_id, valid_date, high_f, low_f, high_time, low_time, product_id, raw_link) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(grid_id, valid_date) DO UPDATE SET "
        "high_f=excluded.high_f, low_f=excluded.low_f, high_time=excluded.high_time, low_time=excluded.low_time, "
        "product_id=excluded.product_id, raw_link=excluded.raw_link",
        values,
    )
    return len(values)


def record_sample_status(
    db: sqlite3.Connection,
    grid_id: int,
    target_date: str,
    complete: bool,
    model_components: int = 0,
    high_observation_hours: int = 0,
    low_observation_hours: int = 0,
    failure_reason: str | None = None,
) -> None:
    db.execute(
        "INSERT INTO dataset_samples("
        "grid_id, target_date, status, data_flag, model_component_count, high_observation_hours, "
        "low_observation_hours, failure_reason, checked_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now')) "
        "ON CONFLICT(grid_id, target_date) DO UPDATE SET "
        "status=excluded.status, data_flag=excluded.data_flag, "
        "model_component_count=excluded.model_component_count, "
        "high_observation_hours=excluded.high_observation_hours, "
        "low_observation_hours=excluded.low_observation_hours, "
        "failure_reason=excluded.failure_reason, checked_at=excluded.checked_at",
        (
            grid_id,
            target_date,
            "complete" if complete else "incomplete",
            "OK" if complete else "MISSING_DATA",
            model_components,
            high_observation_hours,
            low_observation_hours,
            failure_reason,
        ),
    )


def record_observation_quality(
    db: sqlite3.Connection,
    grid_id: int,
    target_date: str,
    window_kind: str,
    *,
    policy_version: str,
    required_hours: int,
    numeric_hours: int,
    missing_bins: list[str] | tuple[str, ...],
    temperature_source_policy_version: str,
    temperature_sources: list[str | None] | tuple[str | None, ...],
    report_valid_times: list[str | None] | tuple[str | None, ...],
    temperature_provenance: (
        list[dict[str, object] | None] | tuple[dict[str, object] | None, ...]
    ),
    accepted: bool,
) -> None:
    if window_kind not in {"high", "low"}:
        raise ValueError("observation window kind must be high or low")
    if not 0 <= numeric_hours <= required_hours:
        raise ValueError("numeric observation hours must be within required hours")
    if (
        len(temperature_sources) != required_hours
        or len(report_valid_times) != required_hours
        or len(temperature_provenance) != required_hours
    ):
        raise ValueError("observation source audit must align with required hours")
    db.execute(
        "INSERT INTO observation_window_quality("
        "grid_id,target_date,window_kind,policy_version,required_hour_count,"
        "numeric_hour_count,missing_bins_json,temperature_source_policy_version,"
        "temperature_sources_json,report_valid_times_json,"
        "temperature_provenance_json,accepted,checked_at"
        ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,datetime('now')) "
        "ON CONFLICT(grid_id,target_date,window_kind) DO UPDATE SET "
        "policy_version=excluded.policy_version,"
        "required_hour_count=excluded.required_hour_count,"
        "numeric_hour_count=excluded.numeric_hour_count,"
        "missing_bins_json=excluded.missing_bins_json,"
        "temperature_source_policy_version="
        "excluded.temperature_source_policy_version,"
        "temperature_sources_json=excluded.temperature_sources_json,"
        "report_valid_times_json=excluded.report_valid_times_json,"
        "temperature_provenance_json=excluded.temperature_provenance_json,"
        "accepted=excluded.accepted,"
        "checked_at=excluded.checked_at",
        (
            grid_id, target_date, window_kind, policy_version, required_hours,
            numeric_hours, json.dumps(list(missing_bins), separators=(",", ":")),
            temperature_source_policy_version,
            json.dumps(list(temperature_sources), separators=(",", ":")),
            json.dumps(list(report_valid_times), separators=(",", ":")),
            json.dumps(
                list(temperature_provenance),
                sort_keys=True, separators=(",", ":"),
            ),
            int(accepted),
        ),
    )


def sample_is_complete(db: sqlite3.Connection, grid_id: int, target_date: str) -> bool:
    row = db.execute(
        "SELECT status, data_flag FROM dataset_samples WHERE grid_id=? AND target_date=?",
        (grid_id, target_date),
    ).fetchone()
    return bool(row and row[0] == "complete" and row[1] == "OK")
