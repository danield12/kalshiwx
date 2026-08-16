"""Join downloaded station guidance and nearby observations to the base timeline."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import json
import math
import zlib
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .chicago_features import site_research_timeline
from .timing import chicago_decision_time, hourly_index


NBM_PRODUCTS = ("nbh", "nbs", "nbe", "nbx", "nbp")
ASOS_NUMERIC_FIELDS = (
    "lon", "lat", "elevation", "tmpf", "dwpf", "relh", "sknt", "p01i",
    "alti", "mslp", "vsby", "gust", "skyl1", "skyl2", "skyl3", "skyl4",
    "ice_accretion_1hr", "ice_accretion_3hr", "ice_accretion_6hr",
    "peak_wind_gust", "feel", "snowdepth",
)
ASOS_DIRECTION_FIELDS = ("drct", "peak_wind_drct")
ASOS_SKY_FIELDS = ("skyc1", "skyc2", "skyc3", "skyc4")
ASOS_WEATHER_FLAGS = ("weather", "rain", "snow", "fog", "thunder", "freezing")
SKY_ORDINAL = {"CLR": 0.0, "SKC": 0.0, "FEW": 1.0, "SCT": 2.0, "BKN": 3.0, "OVC": 4.0, "VV": 5.0}


@lru_cache(maxsize=8)
def _manifest_elements(root: Path) -> tuple[str, ...]:
    elements: set[str] = set()
    if not root.exists():
        return ()
    for path in root.rglob("*.json"):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        elements.update(str(item) for item in value.get("elements", ()))
    return tuple(sorted(elements))


def _guidance_layout(feature_root: Path, kind: str):
    nbm_elements = _manifest_elements(feature_root / "station_guidance" / "manifests" / "nbm")
    lmp_elements = _manifest_elements(feature_root / "station_guidance" / "manifests" / "lmp")
    nbm_cycles = (12, 13) if kind == "high" else (0, 1)
    lmp_cycles = ("1230", "1330") if kind == "high" else ("0130",)
    names = [
        f"nbm_text_{cycle:02d}z_{product}_{element}"
        for cycle in nbm_cycles for product in NBM_PRODUCTS for element in nbm_elements
    ]
    names += [
        f"lmp_{cycle}z_{element}" for cycle in lmp_cycles for element in lmp_elements
    ]
    return tuple(names), nbm_elements, lmp_elements, nbm_cycles, lmp_cycles


def _asos_names(station_count: int) -> tuple[str, ...]:
    fields = list(ASOS_NUMERIC_FIELDS)
    fields += [f"{name}_{component}" for name in ASOS_DIRECTION_FIELDS for component in ("sin", "cos")]
    fields += list(ASOS_SKY_FIELDS)
    fields += list(ASOS_WEATHER_FLAGS)
    return tuple(
        f"nearby_asos_station_{station:02d}_{field}"
        for station in range(station_count) for field in fields
    )


def _effective_available(row: Mapping[str, object]) -> datetime:
    values = [row.get("available_at_proxy"), row.get("upstream_available_at")]
    parsed = [value.astimezone(timezone.utc) for value in values if isinstance(value, datetime)]
    return max(parsed)


def _read_guidance_rows(path: Path, site: str) -> list[dict[str, object]]:
    if not path.exists():
        return []
    import pyarrow.parquet as pq

    return pq.read_table(path, filters=[("site", "=", site)]).to_pylist()


def _guidance_value(row: Mapping[str, object]) -> float | None:
    if row.get("is_missing"):
        return None
    numeric = row.get("numeric_value")
    if numeric is not None:
        return float(numeric)
    raw = str(row.get("raw_value") or "").strip().upper()
    categorical = {
        "NG": -1.0, "N": 0.0, "Y": 1.0,
        "CL": 0.0, "FW": 1.0, "SC": 2.0, "BK": 3.0, "OV": 4.0,
        "L": 1.0, "M": 2.0, "H": 3.0,
        "BR": 1.0, "HZ": 2.0, "FG": 3.0, "BL": 4.0,
        "R": 1.0, "S": 2.0, "Z": 3.0,
    }
    if raw in categorical:
        return categorical[raw]
    if not raw:
        return None
    return zlib.crc32(raw.encode("ascii", "replace")) / 0xFFFFFFFF


def _fill_guidance(
    output: np.ndarray, names: Mapping[str, int], rows: Sequence[Mapping[str, object]],
    prefix: str, timeline_start: datetime, decision: datetime,
) -> None:
    for row in rows:
        value = _guidance_value(row)
        if value is None:
            continue
        if _effective_available(row) > decision:
            continue
        valid = row["valid_at"].astimezone(timezone.utc)
        index = hourly_index(valid, timeline_start, len(output))
        if index is None:
            continue
        feature = f"{prefix}_{str(row['element'])}"
        channel = names.get(feature)
        if channel is not None:
            output[index, channel] = value


def _number(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _weather_flags(value: object) -> dict[str, float]:
    text = str(value or "").upper()
    missing = text in {"", "M", "NAN"}
    return {
        "weather": float(not missing),
        "rain": float(any(code in text for code in ("RA", "DZ"))),
        "snow": float(any(code in text for code in ("SN", "SG", "PL"))),
        "fog": float(any(code in text for code in ("FG", "BR", "HZ"))),
        "thunder": float("TS" in text),
        "freezing": float(any(code in text for code in ("FZRA", "FZDZ"))),
    }


def _fill_asos(
    output: np.ndarray, names: Mapping[str, int], parquet_path: Path, manifest_path: Path,
    site: str, timeline_start: datetime, decision: datetime,
) -> None:
    if not parquet_path.exists() or not manifest_path.exists():
        return
    import pyarrow.parquet as pq

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    station_keys = manifest.get("stations_by_site", {}).get(site, ())
    selected = manifest.get("selected_stations", {})
    station_ids = [str(selected[key]["sid"]) for key in station_keys if key in selected]
    rank = {station_id: index for index, station_id in enumerate(station_ids)}
    latest: dict[tuple[int, int], tuple[datetime, Mapping[str, object]]] = {}
    if not station_ids:
        return
    for row in pq.read_table(
        parquet_path, filters=[("station", "in", station_ids)],
    ).to_pylist():
        station = str(row.get("station", ""))
        if station not in rank:
            continue
        try:
            valid = datetime.fromisoformat(str(row["valid"])).astimezone(timezone.utc)
        except (KeyError, ValueError):
            continue
        if valid >= decision:
            continue
        index = hourly_index(valid.replace(minute=0, second=0, microsecond=0), timeline_start, len(output))
        if index is None:
            continue
        key = (rank[station], index)
        if key not in latest or valid > latest[key][0]:
            latest[key] = (valid, row)
    for (station_rank, index), (_valid, row) in latest.items():
        prefix = f"nearby_asos_station_{station_rank:02d}_"
        for field in ASOS_NUMERIC_FIELDS:
            value = _number(row.get(field))
            if value is not None:
                output[index, names[prefix + field]] = value
        for field in ASOS_DIRECTION_FIELDS:
            value = _number(row.get(field))
            if value is not None:
                radians = math.radians(value)
                output[index, names[prefix + field + "_sin"]] = math.sin(radians)
                output[index, names[prefix + field + "_cos"]] = math.cos(radians)
        for field in ASOS_SKY_FIELDS:
            value = SKY_ORDINAL.get(str(row.get(field, "")).upper())
            if value is not None:
                output[index, names[prefix + field]] = value
        for field, value in _weather_flags(row.get("wxcodes")).items():
            output[index, names[prefix + field]] = value


def append_downloaded_tabular_features(
    base: Mapping[str, np.ndarray], feature_root: Path, *, site: str,
    target_kind: str, stations_per_site: int = 8,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, np.ndarray]:
    """Append all modeled NBM text, LMP, and nearby-ASOS signals to base sequence."""

    sequence = np.asarray(base["sequence"], dtype=np.float32)
    dates = [date.fromisoformat(str(value)) for value in base["dates"]]
    guidance_names, nbm_elements, lmp_elements, nbm_cycles, lmp_cycles = _guidance_layout(
        Path(feature_root), target_kind,
    )
    names = guidance_names + _asos_names(stations_per_site)
    if not names:
        return dict(base)
    name_index = {name: index for index, name in enumerate(names)}
    supplemental = np.full((len(dates), sequence.shape[1], len(names)), np.nan, dtype=np.float32)
    lmp_cache: dict[Path, list[dict[str, object]]] = {}
    for sample, target_date in enumerate(dates):
        timeline_start, _timeline_end = site_research_timeline(
            target_date, target_kind, site,
        )
        decision = chicago_decision_time(target_date, target_kind)
        for cycle in nbm_cycles:
            initialized = datetime.combine(target_date, datetime.min.time(), timezone.utc) + timedelta(hours=cycle)
            for product in NBM_PRODUCTS:
                path = (
                    Path(feature_root) / "station_guidance" / "nbm" / f"product={product}"
                    / f"year={initialized:%Y}" / f"month={initialized:%m}" / f"day={initialized:%d}"
                    / f"blend_{product}tx.t{cycle:02d}z.parquet"
                )
                _fill_guidance(
                    supplemental[sample], name_index, _read_guidance_rows(path, site),
                    f"nbm_text_{cycle:02d}z_{product}", timeline_start, decision,
                )
        for cycle in lmp_cycles:
            path = (
                Path(feature_root) / "station_guidance" / "lmp" / f"year={target_date:%Y}"
                / f"month={target_date:%m}" / f"lmp_lavtxt.{target_date:%Y%m}.{cycle}z.parquet"
            )
            if path not in lmp_cache:
                lmp_cache[path] = _read_guidance_rows(path, site)
            rows = [
                row for row in lmp_cache[path]
                if row.get("archive_cycle_at") == datetime.combine(
                    target_date, datetime.min.time(), timezone.utc,
                ) + timedelta(hours=int(cycle[:2]), minutes=30)
            ]
            _fill_guidance(
                supplemental[sample], name_index, rows, f"lmp_{cycle}z",
                timeline_start, decision,
            )
        asos_day = target_date if target_kind == "high" else target_date - timedelta(days=1)
        start = datetime.combine(asos_day, datetime.min.time(), timezone.utc) + timedelta(hours=6)
        end = start + timedelta(days=1)
        stamp = f"{start:%Y%m%dT%H%MZ}-{end:%Y%m%dT%H%MZ}"
        path = Path(feature_root) / "nearby_asos" / f"{start:%Y/%m}" / f"{stamp}.parquet"
        _fill_asos(
            supplemental[sample], name_index, path, path.with_suffix(".manifest.json"),
            site, timeline_start, decision,
        )
        if progress:
            progress(sample + 1, len(dates))
    result = dict(base)
    result["sequence"] = np.concatenate((sequence, supplemental), axis=2)
    result["feature_names"] = np.concatenate((
        np.asarray(base["feature_names"]), np.asarray(names),
    ))
    result["supplemental_feature_names"] = np.asarray(names)
    return result


__all__ = ["append_downloaded_tabular_features"]
