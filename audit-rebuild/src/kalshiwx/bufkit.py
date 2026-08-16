"""Small, tolerant parser for BUFKIT profile sections."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import re

MISSING = -9999.0
META_RE = re.compile(
    r"STID[ \t]*=[ \t]*(?:(?!STNM\b)(\S+)[ \t]+)?"
    r"STNM[ \t]*=[ \t]*(\S+).*?TIME\s*=\s*(\d{6}/\d{4}).*?"
    r"SLAT\s*=\s*([-+\d.]+)\s+SLON\s*=\s*([-+\d.]+)\s+SELV\s*=\s*([-+\d.]+)",
    re.S,
)
STIM_RE = re.compile(r"\bSTIM\s*=\s*([-+\d.]+)")
SNPARM_RE = re.compile(r"SNPARM\s*=\s*([^\r\n]+)")


@dataclass(frozen=True)
class Station:
    station_id: str
    station_number: str
    latitude: float
    longitude: float
    elevation_m: float
    # Many archived BUFKIT files leave STID blank.  Preserve whether the ID
    # came from the file rather than silently making a caller-supplied hint
    # look like authenticated header evidence.
    station_id_present: bool = True


@dataclass(frozen=True)
class Profile:
    station: Station
    initialized_at: datetime
    valid_at: datetime
    lead_hours: float
    variables: tuple[str, ...]
    levels: tuple[dict[str, float | None], ...]


@dataclass(frozen=True)
class SurfaceForecast:
    valid_at: datetime
    values: dict[str, float | str | None]


def station_from_header(text: str, station_id_hint: str | None = None) -> Station:
    match = META_RE.search(text)
    if not match:
        raise ValueError("BUFKIT station metadata was not found")
    station_id = (match[1] or "").strip() or station_id_hint or match[2]
    return Station(
        station_id.lower(), match[2], float(match[4]), float(match[5]),
        float(match[6]), bool((match[1] or "").strip()),
    )


def _number(token: str) -> float | None:
    value = float(token)
    return None if value <= MISSING else value


def parse(
    text: str, max_lead_hours: float = 24, station_id_hint: str | None = None
) -> list[Profile]:
    parameter_match = SNPARM_RE.search(text)
    if not parameter_match:
        raise ValueError("SNPARM declaration was not found")
    variables = tuple(v.strip().upper() for v in parameter_match[1].split(";") if v.strip())
    profiles: list[Profile] = []
    starts = [m.start() for m in re.finditer(r"(?m)^STID\s*=", text)]
    for index, start in enumerate(starts):
        block = text[start : starts[index + 1] if index + 1 < len(starts) else len(text)]
        meta = META_RE.search(block)
        stim = STIM_RE.search(block)
        if not meta or not stim:
            continue
        lead = float(stim[1])
        if not 0 <= lead <= max_lead_hours:
            continue
        station_id = (meta[1] or "").strip() or station_id_hint or meta[2]
        station = Station(
            station_id.lower(), meta[2], float(meta[4]), float(meta[5]),
            float(meta[6]), bool((meta[1] or "").strip()),
        )
        initialized = datetime.strptime(meta[3], "%y%m%d/%H%M").replace(tzinfo=timezone.utc) - timedelta(hours=lead)

        # The profile header can wrap. Find its first variable, then consume numeric
        # rows until BUFKIT's surface time-series section begins.
        header = re.search(rf"(?m)^\s*{re.escape(variables[0])}(?:\s|$)", block)
        if not header:
            continue
        numeric: list[str] = []
        began = False
        for line in block[header.end() :].splitlines():
            stripped = line.strip()
            if stripped.startswith("STN "):
                break
            tokens = stripped.split()
            if tokens and all(_is_float(token) for token in tokens):
                numeric.extend(tokens)
                began = True
            elif began and stripped and any(char.isalpha() for char in stripped):
                break
        levels = []
        for offset in range(0, len(numeric) - len(variables) + 1, len(variables)):
            row = numeric[offset : offset + len(variables)]
            levels.append(dict(zip(variables, (_number(value) for value in row))))
        if levels:
            profiles.append(Profile(station, initialized, initialized + timedelta(hours=lead), lead, variables, tuple(levels)))
    # Year-crossing archive files can list profile blocks out of order the
    # same way their surface sections rotate (observed: the 2025-12-31 06Z
    # GFS file lists the 2026-01-01 leads first).  Lead time is the identity;
    # return canonical ascending order regardless of file order.
    profiles.sort(key=lambda profile: profile.lead_hours)
    return profiles


def parse_surface(text: str, initialized_at: datetime, max_lead_hours: float = 24) -> list[SurfaceForecast]:
    lines = text.splitlines()
    header_index = next((index for index, line in enumerate(lines) if line.startswith("STN YYMMDD/HHMM")), None)
    if header_index is None:
        return []
    first_row = next(
        (index for index in range(header_index + 1, len(lines)) if re.match(r"^\s*\d+\s+\d{6}/\d{4}\s", lines[index])),
        None,
    )
    if first_row is None:
        return []
    variables = tuple(token.upper() for line in lines[header_index:first_row] for token in line.split())
    size = len(variables)
    tokens = [token for line in lines[first_row:] for token in line.split()]
    forecasts = []
    for offset in range(0, len(tokens) - size + 1, size):
        row = tokens[offset : offset + size]
        if not re.fullmatch(r"\d{6}/\d{4}", row[1]):
            break
        valid = datetime.strptime(row[1], "%y%m%d/%H%M").replace(tzinfo=timezone.utc)
        lead = (valid - initialized_at).total_seconds() / 3600
        if 0 <= lead <= max_lead_hours:
            values: dict[str, float | str | None] = {"STN": row[0], "YYMMDD/HHMM": row[1]}
            values.update({name: _number(value) for name, value in zip(variables[2:], row[2:])})
            forecasts.append(SurfaceForecast(valid, values))
    # IEM-archived files can carry a mis-ordered surface section across a year
    # boundary (observed: the 2020-12-30 21Z RAP files list the 2021-01-01
    # rows first, then wrap back to the 2020-12-30/31 rows).  Row order is a
    # producer artifact; valid time is the identity, so return canonical
    # ascending order regardless of file order.
    forecasts.sort(key=lambda forecast: forecast.valid_at)
    return forecasts


def _is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except ValueError:
        return False
