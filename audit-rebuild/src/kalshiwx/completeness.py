"""Strict validation for fixed-shape, synchronized training samples."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import re

from .bufkit import Profile, SurfaceForecast

REQUIRED_LEADS = tuple(range(25))
OBSERVATION_REQUIRED_HOURS = 8
OBSERVATION_MINIMUM_NUMERIC_HOURS = 7
OBSERVATION_MAXIMUM_MISSING_HOURS = 1
OBSERVATION_MISSINGNESS_POLICY_VERSION = "asos_hourly_causal_mask_v2"
OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION = "asos_temperature_decode_v2"
OBSERVATION_TEMPERATURE_SOURCES = (
    "tmpf", "metar_t_group_tenths_c", "madishf_metar_t_whole_c",
    "provider_tmpf_from_body_whole_c", "metar_temperature_token_whole_c",
)

_METAR_T_GROUP = re.compile(r"^T([01])(\d{3})([01])(\d{3})$")
_METAR_TEMPERATURE_TOKEN = re.compile(r"^(M?\d{2})/(?:M?\d{2})?$")
_METAR_VALID_TIME = re.compile(r"^\d{6}Z$")


@dataclass(frozen=True, slots=True)
class ObservationWindowAssessment:
    expected_bins: tuple[datetime, ...]
    values: tuple[float | None, ...]
    numeric_bins: tuple[datetime, ...]
    missing_bins: tuple[datetime, ...]
    temperature_sources: tuple[str | None, ...]
    report_valid_times: tuple[datetime | None, ...]
    temperature_provenance: tuple[dict[str, object] | None, ...]

    @property
    def required_hours(self) -> int:
        return len(self.expected_bins)

    @property
    def numeric_hours(self) -> int:
        return len(self.numeric_bins)

    def accepts(self, *, minimum_numeric_hours: int, maximum_missing_hours: int) -> bool:
        return (
            self.numeric_hours >= minimum_numeric_hours
            and len(self.missing_bins) <= maximum_missing_hours
        )

    def audit(self) -> dict[str, object]:
        return {
            "required_hours": self.required_hours,
            "numeric_hours": self.numeric_hours,
            "missing_bins": [item.isoformat() for item in self.missing_bins],
            "temperature_source_policy_version": (
                OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION
            ),
            "temperature_sources": list(self.temperature_sources),
            "report_valid_times": [
                item.isoformat() if item is not None else None
                for item in self.report_valid_times
            ],
            "temperature_provenance": list(self.temperature_provenance),
        }


def _celsius_to_fahrenheit(value: float) -> float | None:
    if not math.isfinite(value):
        return None
    fahrenheit = value * 9.0 / 5.0 + 32.0
    return fahrenheit if -80.0 <= fahrenheit <= 130.0 else None


def _metar_tokens(
    row: dict[str, str], valid: datetime,
) -> tuple[list[str], list[str]] | None:
    """Validate METAR station/time identity and split pre/post-RMK tokens."""

    tokens = str(row.get("metar") or "").split()
    if tokens and tokens[0] in {"METAR", "SPECI"}:
        tokens = tokens[1:]
    if len(tokens) < 2:
        return None
    expected_station = str(row.get("station") or "").strip().upper()
    actual_station = tokens[0].upper()
    if len(expected_station) == 3:
        expected_icao = "K" + expected_station
    elif len(expected_station) == 4:
        expected_icao = expected_station
    else:
        return None
    if actual_station != expected_icao:
        return None
    if not _METAR_VALID_TIME.fullmatch(tokens[1]):
        return None
    if tokens[1] != valid.strftime("%d%H%MZ"):
        return None
    if "COR" in tokens:
        return None
    try:
        rmk = tokens.index("RMK")
    except ValueError:
        return tokens[2:], []
    return tokens[2:rmk], tokens[rmk + 1:]


def _row_sha256(row: dict[str, str]) -> str:
    canonical = json.dumps(
        {str(key): None if value is None else str(value) for key, value in row.items()},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _body_components(token: str) -> tuple[str, str | None]:
    ambient, dew = token.split("/", 1)
    return ambient, dew or None


def _whole_c_token_matches_t_group(
    body: str, sign: str, tenths: str, *, synthetic_exact: bool,
) -> bool:
    negative = sign == "1"
    magnitude = int(tenths)
    celsius = (-1.0 if negative else 1.0) * magnitude / 10.0
    if synthetic_exact:
        if magnitude % 10:
            return False
        rounded = int(celsius)
    else:
        # FMH rounding is to nearest whole Celsius with exact midpoints toward
        # positive infinity. Preserve the encoded negative-zero sign.
        rounded = math.floor(celsius + 0.5)
    body_negative = body.startswith("M")
    body_value = int(body[1:] if body_negative else body)
    expected_negative = negative if rounded == 0 else rounded < 0
    return body_value == abs(rounded) and body_negative == expected_negative


def _temperature_provenance(
    row: dict[str, str],
    valid: datetime,
    *,
    value_f: float,
    source: str,
    body_token: str | None,
    t_group_token: str | None,
    source_token: str,
    source_resolution_c: float | None,
    source_resolution_f: float | None,
    encoded_negative: bool,
    negative_zero: bool,
) -> dict[str, object]:
    raw_metar = str(row.get("metar") or "")
    return {
        "schema_version": "asos_temperature_bin_provenance_v1",
        "source": source,
        "report_valid_time": valid.isoformat(),
        "canonical_row_sha256": _row_sha256(row),
        "raw_metar_sha256": hashlib.sha256(raw_metar.encode("utf-8")).hexdigest(),
        "raw_tmpf_token": None if row.get("tmpf") is None else str(row.get("tmpf")),
        "metar_temperature_token": body_token,
        "metar_t_group_token": t_group_token,
        "source_token": source_token,
        "decoded_celsius": (value_f - 32.0) * 5.0 / 9.0,
        "decoded_fahrenheit": value_f,
        "encoded_negative": encoded_negative,
        "negative_zero": negative_zero,
        "source_resolution_celsius": source_resolution_c,
        "source_resolution_fahrenheit": source_resolution_f,
    }


def _metar_temperature(
    row: dict[str, str], valid: datetime,
) -> tuple[float | None, str | None, dict[str, object] | None, bool]:
    sections = _metar_tokens(row, valid)
    if sections is None:
        return None, None, None, False
    before_rmk, after_rmk = sections
    # T groups are remarks only. An exact group before RMK or a T0/T1-shaped
    # malformed token anywhere makes the report ambiguous and fails closed.
    if any(_METAR_T_GROUP.fullmatch(token) for token in before_rmk):
        return None, None, None, False
    if any(
        token.startswith(("T0", "T1"))
        and _METAR_T_GROUP.fullmatch(token) is None
        for token in (*before_rmk, *after_rmk)
    ):
        return None, None, None, False
    matched_tokens = [
        (token, match)
        for token in after_rmk
        if (match := _METAR_T_GROUP.fullmatch(token)) is not None
    ]
    coarse_matches = [
        (token, *_body_components(token))
        for token in before_rmk
        if _METAR_TEMPERATURE_TOKEN.fullmatch(token) is not None
    ]
    matches = [match for _token, match in matched_tokens]
    if len(matches) == 1:
        sign, tenths, _dew_sign, _dew_tenths = matches[0].groups()
        celsius = (-1.0 if sign == "1" else 1.0) * int(tenths) / 10.0
        value = _celsius_to_fahrenheit(celsius)
        if value is None:
            return None, None, None, False
        t_token = matched_tokens[0][0]
        # The ambient body field must authenticate both official and MADISHF T
        # groups. Official tenths use FMH rounding; MADISHF is exact whole C.
        if len(coarse_matches) != 1:
            return None, None, None, False
        body_token, body_ambient, body_dew = coarse_matches[0]
        if not _whole_c_token_matches_t_group(
            body_ambient, sign, tenths, synthetic_exact="MADISHF" in after_rmk,
        ):
            return None, None, None, False
        if "MADISHF" in after_rmk:
            if int(tenths) % 10:
                return None, None, None, False
            if body_dew is not None and not _whole_c_token_matches_t_group(
                body_dew, _dew_sign, _dew_tenths, synthetic_exact=True,
            ):
                return None, None, None, False
            t_negative = sign == "1"
            source = "madishf_metar_t_whole_c"
            return value, source, _temperature_provenance(
                row, valid, value_f=value, source=source,
                body_token=body_token, t_group_token=t_token,
                source_token=t_token, source_resolution_c=1.0,
                source_resolution_f=1.8, encoded_negative=t_negative,
                negative_zero=t_negative and int(tenths) == 0,
            ), True
        source = "metar_t_group_tenths_c"
        return value, source, _temperature_provenance(
            row, valid, value_f=value, source=source,
            body_token=body_token, t_group_token=t_token,
            source_token=t_token, source_resolution_c=0.1,
            source_resolution_f=0.18, encoded_negative=sign == "1",
            negative_zero=sign == "1" and int(tenths) == 0,
        ), True
    if matches:
        return None, None, None, False
    # A low-precision fallback is accepted only from the exact pre-RMK
    # temperature/dewpoint field after station/time identity validation.
    if len(coarse_matches) != 1:
        return None, None, None, True
    coarse_token, coarse, _dew = coarse_matches[0]
    celsius = (
        -float(coarse[1:]) if coarse.startswith("M") else float(coarse)
    )
    value = _celsius_to_fahrenheit(celsius)
    if value is None:
        return None, None, None, False
    source = "metar_temperature_token_whole_c"
    negative = coarse.startswith("M")
    return value, source, _temperature_provenance(
        row, valid, value_f=value, source=source,
        body_token=coarse_token, t_group_token=None,
        source_token=coarse_token, source_resolution_c=1.0,
        source_resolution_f=1.8, encoded_negative=negative,
        negative_zero=negative and float(coarse[1:]) == 0.0,
    ), True


def observation_temperature(
    row: dict[str, str], valid: datetime,
) -> tuple[float | None, str | None, dict[str, object] | None]:
    """Return an authentic same-report temperature with explicit provenance."""

    try:
        value = float(row["tmpf"])
    except (KeyError, TypeError, ValueError):
        value = math.nan
    fallback_value, fallback_source, fallback_provenance, metar_valid = (
        _metar_temperature(row, valid)
    )
    if str(row.get("metar") or "").strip() and not metar_valid:
        return None, None, None
    if math.isfinite(value) and -80.0 <= value <= 130.0:
        # IEM tmpf is normally rounded to a whole Fahrenheit degree, while an
        # official T group is tenths Celsius. Larger disagreement means the
        # supposedly same report is internally inconsistent and is rejected.
        if fallback_value is not None:
            tolerance = (
                0.11 if fallback_source == "metar_t_group_tenths_c" else 0.81
            )
            if abs(value - fallback_value) > tolerance:
                return None, None, None
        raw = str(row.get("tmpf"))
        negative = raw.lstrip().startswith("-")
        body_only = fallback_source == "metar_temperature_token_whole_c"
        native_source = (
            "provider_tmpf_from_body_whole_c" if body_only else "tmpf"
        )
        provenance = _temperature_provenance(
            row, valid, value_f=value, source=native_source,
            body_token=(fallback_provenance or {}).get("metar_temperature_token"),
            t_group_token=(fallback_provenance or {}).get("metar_t_group_token"),
            source_token=raw,
            source_resolution_c=1.0 if body_only else None,
            source_resolution_f=1.8 if body_only else 1.0,
            encoded_negative=negative,
            negative_zero=negative and value == 0.0,
        )
        return value, native_source, provenance
    return fallback_value, fallback_source, fallback_provenance


def validate_model_component(
    profiles: list[Profile], surfaces: list[SurfaceForecast], initialized_at: datetime
) -> None:
    profile_leads = tuple(sorted(round(profile.lead_hours, 6) for profile in profiles))
    if profile_leads != REQUIRED_LEADS:
        raise ValueError(f"model profiles have leads {profile_leads}; expected 0 through 24 hourly")
    if any(not profile.levels for profile in profiles):
        raise ValueError("one or more model profiles contain no vertical levels")
    initialized_at = initialized_at.astimezone(timezone.utc)
    surface_leads = tuple(
        sorted(
            round((forecast.valid_at - initialized_at).total_seconds() / 3600, 6)
            for forecast in surfaces
        )
    )
    if surface_leads != REQUIRED_LEADS:
        raise ValueError(f"model surface forecasts have leads {surface_leads}; expected 0 through 24 hourly")


def validate_primary_model_component(
    profiles: list[Profile],
    surfaces: list[SurfaceForecast],
    initialized_at: datetime,
    *,
    model: str,
    required_lead: int,
    target_kind: str,
    site_timezone: str,
) -> None:
    """Validate a primary causal horizon without changing legacy semantics."""

    if model not in {"gfs", "rap", "hrrr"}:
        raise ValueError(f"unsupported primary model: {model}")
    if required_lead < 0:
        raise ValueError("primary required lead cannot be negative")
    frozen_maximum_required_lead = {"gfs": 37, "rap": 34, "hrrr": 37}
    if required_lead > frozen_maximum_required_lead[model]:
        raise ValueError(
            f"primary {model} required lead {required_lead} exceeds its "
            f"frozen range {frozen_maximum_required_lead[model]}"
        )
    if model == "hrrr":
        structural_tail = (
            required_lead == 37
            and target_kind == "low"
            and site_timezone == "America/Los_Angeles"
        )
        if required_lead > 36 and not structural_tail:
            raise ValueError(
                "primary HRRR structural tail is allowed only for exact "
                "Pacific-low lead 37"
            )
        expected_end = 36
    else:
        expected_end = required_lead
    expected = tuple(range(expected_end + 1))
    profile_leads = tuple(
        sorted(round(profile.lead_hours, 6) for profile in profiles)
    )
    if profile_leads != expected:
        raise ValueError(
            f"primary {model} profiles have leads {profile_leads}; "
            f"expected 0 through {expected_end} hourly"
        )
    if any(not profile.levels for profile in profiles):
        raise ValueError("one or more primary model profiles contain no vertical levels")
    initialized_at = initialized_at.astimezone(timezone.utc)
    for profile in profiles:
        if (
            profile.initialized_at.astimezone(timezone.utc) != initialized_at
            or profile.valid_at.astimezone(timezone.utc)
            != initialized_at + timedelta(hours=profile.lead_hours)
        ):
            raise ValueError("primary profile cycle/valid-time identity differs")
        station = profile.station
        first = profiles[0].station
        if (
            station.station_id != first.station_id
            or station.station_id_present != first.station_id_present
            or station.station_number != first.station_number
            or station.latitude != first.latitude
            or station.longitude != first.longitude
            or station.elevation_m != first.elevation_m
        ):
            raise ValueError("primary profile station metadata changes within file")
        temperature_pressures = sorted(
            float(level["PRES"])
            for level in profile.levels
            if isinstance(level.get("PRES"), (int, float))
            and math.isfinite(float(level["PRES"]))
            and isinstance(level.get("TMPC"), (int, float))
            and math.isfinite(float(level["TMPC"]))
        )
        if len(temperature_pressures) < 2:
            raise ValueError(
                "primary profile lacks two finite PRES/TMPC core levels"
            )
    surface_leads = tuple(sorted(round(
        (forecast.valid_at - initialized_at).total_seconds() / 3600, 6
    ) for forecast in surfaces))
    if surface_leads != expected:
        raise ValueError(
            f"primary {model} surfaces have leads {surface_leads}; "
            f"expected 0 through {expected_end} hourly"
        )
    required_end = min(required_lead, expected_end)
    by_lead = {
        int(round((forecast.valid_at - initialized_at).total_seconds() / 3600)):
        forecast
        for forecast in surfaces
    }
    missing_t2ms = [
        lead for lead in range(required_end + 1)
        if lead not in by_lead
        or not isinstance(by_lead[lead].values.get("T2MS"), (int, float))
        or not math.isfinite(float(by_lead[lead].values["T2MS"]))
    ]
    if missing_t2ms:
        raise ValueError(
            f"primary {model} lacks finite T2MS at required leads {missing_t2ms}"
        )


def assess_observation_window(
    rows: list[dict[str, str]],
    start: datetime,
    end: datetime,
    *,
    cutoff: datetime | None = None,
) -> ObservationWindowAssessment:
    """Bin only numeric, cutoff-safe temperatures without interpolation."""

    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if end < start:
        raise ValueError("observation window end cannot precede start")
    if cutoff is not None:
        cutoff = cutoff.astimezone(timezone.utc)
    expected = [start.replace(minute=0, second=0, microsecond=0)]
    cursor = expected[0]
    while cursor < end:
        cursor += timedelta(hours=1)
        expected.append(cursor)
    # Prefer the provider's finite decoded tmpf anywhere in the hourly bin.
    # A same-report METAR fallback is used only when no finite tmpf exists;
    # within a source tier the latest cutoff-safe report wins deterministically.
    priority = {
        "tmpf": 4,
        "metar_t_group_tenths_c": 3,
        "madishf_metar_t_whole_c": 2,
        "provider_tmpf_from_body_whole_c": 1,
        "metar_temperature_token_whole_c": 1,
    }
    by_timestamp: dict[
        tuple[datetime, datetime],
        list[tuple[int, float, str, dict[str, object]]],
    ] = {}
    conflicted_timestamps: set[tuple[datetime, datetime]] = set()
    for row in rows:
        try:
            valid = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except (KeyError, TypeError, ValueError):
            continue
        if cutoff is not None and valid >= cutoff:
            continue
        hour = valid.replace(minute=0, second=0, microsecond=0)
        if hour not in expected:
            continue
        metar_tokens = str(row.get("metar") or "").split()
        if "COR" in metar_tokens:
            conflicted_timestamps.add((hour, valid))
            continue
        value, source, provenance = observation_temperature(row, valid)
        if value is None or source is None or provenance is None:
            continue
        by_timestamp.setdefault((hour, valid), []).append(
            (priority[source], value, source, provenance)
        )
    selected: dict[
        datetime, tuple[int, datetime, float, str, dict[str, object]]
    ] = {}
    for (hour, valid), candidates in sorted(by_timestamp.items()):
        if (hour, valid) in conflicted_timestamps:
            continue
        unique_rows = {
            str(provenance["canonical_row_sha256"])
            for _tier, _value, _source, provenance in candidates
        }
        if len(unique_rows) != 1:
            continue
        tier, value, source, provenance = max(
            candidates, key=lambda item: (item[0], item[1], item[2])
        )
        candidate = (tier, valid, value, source, provenance)
        if hour not in selected or candidate[:2] > selected[hour][:2]:
            selected[hour] = candidate
    numeric = tuple(item for item in expected if item in selected)
    missing = tuple(item for item in expected if item not in selected)
    return ObservationWindowAssessment(
        expected_bins=tuple(expected),
        values=tuple(selected[item][2] if item in selected else None for item in expected),
        numeric_bins=numeric,
        missing_bins=missing,
        temperature_sources=tuple(
            selected[item][3] if item in selected else None for item in expected
        ),
        report_valid_times=tuple(
            selected[item][1] if item in selected else None for item in expected
        ),
        temperature_provenance=tuple(
            selected[item][4] if item in selected else None for item in expected
        ),
    )


def validate_observation_window(
    rows: list[dict[str, str]],
    start: datetime,
    end: datetime,
    *,
    minimum_numeric_hours: int | None = None,
    maximum_missing_hours: int = 0,
    cutoff: datetime | None = None,
) -> int:
    assessment = assess_observation_window(rows, start, end, cutoff=cutoff)
    minimum = assessment.required_hours if minimum_numeric_hours is None else minimum_numeric_hours
    if not 0 <= minimum <= assessment.required_hours:
        raise ValueError("minimum numeric observation hours is outside the window")
    if maximum_missing_hours < 0:
        raise ValueError("maximum missing observation hours cannot be negative")
    if not assessment.accepts(
        minimum_numeric_hours=minimum,
        maximum_missing_hours=maximum_missing_hours,
    ):
        text = ", ".join(value.strftime("%Y-%m-%d %HZ") for value in assessment.missing_bins)
        raise ValueError(f"surface observations lack a numeric temperature in hourly bins: {text}")
    return assessment.numeric_hours


__all__ = [
    "OBSERVATION_MAXIMUM_MISSING_HOURS", "OBSERVATION_MINIMUM_NUMERIC_HOURS",
    "OBSERVATION_MISSINGNESS_POLICY_VERSION", "OBSERVATION_REQUIRED_HOURS",
    "OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION",
    "OBSERVATION_TEMPERATURE_SOURCES",
    "ObservationWindowAssessment", "assess_observation_window",
    "observation_temperature",
    "validate_model_component", "validate_observation_window",
    "validate_primary_model_component",
]
