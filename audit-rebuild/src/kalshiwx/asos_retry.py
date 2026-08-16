"""Targeted repair of failed ASOS tasks in an existing backfill state."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
from typing import Callable, Sequence

from .asos_backfill import AsosStation, load_station_catalog, run_asos_backfill_window
from .locations import LOCATIONS, Location
from .storage_budget import StorageBudget


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def failed_asos_dates(state: dict, requested: Sequence[date] = ()) -> list[date]:
    """List non-verified ASOS dates, optionally restricted to explicit dates."""

    allowed = set(requested)
    result = []
    for key, task in state.get("tasks", {}).items():
        if not key.endswith("/asos") or task.get("status") == "verified":
            continue
        try:
            value = date.fromisoformat(key.split("/", 1)[0])
        except ValueError:
            continue
        if not allowed or value in allowed:
            result.append(value)
    missing = allowed - set(result)
    if missing:
        raise ValueError(
            "requested dates are not failed ASOS tasks: "
            + ", ".join(value.isoformat() for value in sorted(missing)),
        )
    return sorted(set(result))


def retry_failed_asos(
    state_path: Path,
    *,
    requested_dates: Sequence[date] = (),
    progress: Callable[[str], None] | None = None,
    catalog: Sequence[AsosStation] | None = None,
    locations: Sequence[Location] = tuple(LOCATIONS.values()),
    runner: Callable = run_asos_backfill_window,
) -> dict:
    """Repair only failed ASOS dates and checkpoint after every attempt."""

    state_path = Path(state_path)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    config = state.get("config", {})
    if config.get("schema_version") != "historical_backfill_v3":
        raise ValueError(f"unsupported historical state: {state_path}")
    if list(config.get("sites", ())) != [item.slug for item in locations]:
        raise ValueError("state site identity does not match the configured locations")
    data_root = Path(str(config.get("data_root", "data")))
    budget = StorageBudget(
        data_root,
        max_storage_gb=float(config.get("max_storage_gb", 900.0)),
        reserve_free_gb=float(config.get("reserve_free_gb", 50.0)),
    )
    dates = failed_asos_dates(state, requested_dates)
    if catalog is None and dates:
        catalog = load_station_catalog(data_root / "metadata" / "iem-asos")
    tasks = state.setdefault("tasks", {})
    repaired = failed = 0
    for value in dates:
        key = f"{value.isoformat()}/asos"
        tasks[key] = {
            "status": "running",
            "started_at": datetime.now(timezone.utc).isoformat(),
            "repair_pipeline": "targeted_asos_retry_v1",
        }
        state["status"] = "running"
        _atomic_json(state_path, state)
        if progress:
            progress(f"[asos-retry] {value}: downloading 06Z-06Z window")
        start = datetime(value.year, value.month, value.day, 6, tzinfo=timezone.utc)
        try:
            result = runner(
                start,
                start + timedelta(days=1),
                locations,
                catalog or (),
                output_root=data_root / "features" / "nearby_asos",
                transient_root=data_root / "transient" / "asos",
                budget=budget,
                stations_per_site=int(config.get("stations_per_site", 8)),
                radius_km=float(config.get("station_radius_km", 300.0)),
            )
        except Exception as error:
            failed += 1
            tasks[key] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "repair_pipeline": "targeted_asos_retry_v1",
            }
            if progress:
                progress(f"[asos-retry] {value}: failed: {error}")
        else:
            repaired += 1
            tasks[key] = {
                "status": "verified",
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "manifest_path": result.get("manifest_path"),
                "summary": {
                    name: result[name]
                    for name in ("row_count", "station_count")
                    if name in result
                },
                "repair_pipeline": "targeted_asos_retry_v1",
            }
            if progress:
                progress(
                    f"[asos-retry] {value}: verified rows={result.get('row_count')}",
                )
        state["updated_at"] = datetime.now(timezone.utc).isoformat()
        state["failed_tasks"] = sum(
            task.get("status") == "failed" for task in tasks.values()
        )
        state["status"] = (
            "complete" if state["failed_tasks"] == 0 else "complete_with_errors"
        )
        state["storage_current"] = budget.snapshot().to_dict()
        _atomic_json(state_path, state)
    return {
        "state_path": str(state_path),
        "selected_dates": [value.isoformat() for value in dates],
        "repaired": repaired,
        "failed": failed,
        "remaining_failed_asos_dates": [
            value.isoformat() for value in failed_asos_dates(state)
        ],
    }


__all__ = ["failed_asos_dates", "retry_failed_asos"]
