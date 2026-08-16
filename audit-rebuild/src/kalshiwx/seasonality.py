"""Calendar and solar-geometry encoders for temperature models."""

from __future__ import annotations

from datetime import date, datetime, time, timezone
import calendar
import math
from typing import Sequence

import numpy as np


SEASONALITY_MODES = ("none", "ordinal", "cyclical", "solar", "combined")


def _date(value: object) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def _datetime(value: object, fallback: date) -> datetime:
    if value is None or str(value) == "":
        return datetime.combine(fallback, time(12), timezone.utc)
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("seasonality timestamps must be timezone-aware")
    return parsed.astimezone(timezone.utc)


def _solar_terms(day: date, instant: datetime, latitude: float, longitude: float) -> tuple[float, ...]:
    days = 366 if calendar.isleap(day.year) else 365
    day_index = day.timetuple().tm_yday - 1
    utc_hour = instant.hour + instant.minute / 60.0 + instant.second / 3600.0
    gamma = 2.0 * math.pi / days * (day_index + (utc_hour - 12.0) / 24.0)
    declination = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.001480 * math.sin(3.0 * gamma)
    )
    equation_of_time = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )
    latitude_radians = math.radians(latitude)
    sunrise_argument = float(np.clip(
        -math.tan(latitude_radians) * math.tan(declination), -1.0, 1.0,
    ))
    sunset_hour_angle = math.acos(sunrise_argument)
    daylight_fraction = sunset_hour_angle / math.pi
    noon_elevation_sine = math.sin(
        max(-math.pi / 2.0, math.pi / 2.0 - abs(latitude_radians - declination))
    )
    minutes_utc = utc_hour * 60.0
    true_solar_minutes = (minutes_utc + equation_of_time + 4.0 * longitude) % 1440.0
    hour_angle_degrees = true_solar_minutes / 4.0 - 180.0
    hour_angle = math.radians(hour_angle_degrees)
    decision_elevation_sine = (
        math.sin(latitude_radians) * math.sin(declination)
        + math.cos(latitude_radians) * math.cos(declination) * math.cos(hour_angle)
    )
    return (
        math.sin(declination),
        daylight_fraction,
        noon_elevation_sine,
        decision_elevation_sine,
        float(decision_elevation_sine > 0.0),
    )


def encode_seasonality(
    dates: Sequence[object],
    *,
    latitude: float,
    longitude: float,
    mode: str = "solar",
    timestamps: Sequence[object] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Encode one row per target date using a configurable feature family.

    ``solar`` adds physical features at the forecast decision time.  When a
    timestamp is unavailable, 12Z is used explicitly as a deterministic
    fallback.  ``combined`` contains ordinal, cyclical, and solar features.
    """

    if mode not in SEASONALITY_MODES:
        raise ValueError(f"unknown seasonality mode {mode!r}; choose from {SEASONALITY_MODES}")
    if not math.isfinite(latitude) or not -90.0 < latitude < 90.0:
        raise ValueError("latitude must be finite and strictly between -90 and 90")
    if not math.isfinite(longitude):
        raise ValueError("longitude must be finite")
    parsed_dates = tuple(_date(value) for value in dates)
    if timestamps is not None and len(timestamps) != len(parsed_dates):
        raise ValueError("timestamps must match dates")
    if mode == "none":
        return np.empty((len(parsed_dates), 0), dtype=np.float32), ()

    include_ordinal = mode in {"ordinal", "combined"}
    include_cyclical = mode in {"cyclical", "combined"}
    include_solar = mode in {"solar", "combined"}
    names: list[str] = []
    if include_ordinal:
        names.append("ordinal_day_fraction")
    if include_cyclical:
        names.extend(("annual_cycle_sin", "annual_cycle_cos"))
    if include_solar:
        names.extend((
            "solar_declination_sin",
            "theoretical_daylight_fraction",
            "solar_noon_elevation_sin",
            "decision_solar_elevation_sin",
            "decision_is_daylight",
        ))

    result = np.empty((len(parsed_dates), len(names)), dtype=np.float32)
    for index, day in enumerate(parsed_dates):
        days = 366 if calendar.isleap(day.year) else 365
        day_index = day.timetuple().tm_yday - 1
        phase = 2.0 * math.pi * day_index / days
        row: list[float] = []
        if include_ordinal:
            row.append(day_index / (days - 1))
        if include_cyclical:
            row.extend((math.sin(phase), math.cos(phase)))
        if include_solar:
            instant = _datetime(None if timestamps is None else timestamps[index], day)
            row.extend(_solar_terms(day, instant, latitude, longitude))
        result[index] = row
    return result, tuple(names)


def append_seasonality(
    sequence: np.ndarray,
    dates: Sequence[object],
    *,
    latitude: float,
    longitude: float,
    mode: str = "solar",
    timestamps: Sequence[object] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Append date-level seasonality features to every temporal row."""

    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 3 or sequence.shape[0] != len(dates):
        raise ValueError("sequence must have shape [sample,time,feature] matching dates")
    features, names = encode_seasonality(
        dates, latitude=latitude, longitude=longitude, mode=mode, timestamps=timestamps,
    )
    if not names:
        return sequence, names
    broadcast = np.broadcast_to(features[:, None, :], (len(features), sequence.shape[1], len(names)))
    return np.concatenate((sequence, broadcast), axis=2), names


__all__ = ["SEASONALITY_MODES", "append_seasonality", "encode_seasonality"]
