"""Append-only capture of The Weather Company's Kalshi climate reports.

The raw response is the audit authority.  ``first_official.jsonl`` is only a
derived label ledger: preliminary rows are never written to it and a later
response can never replace the first official value observed for a station-day.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
from typing import Callable, Iterable
from urllib.parse import urlencode
import urllib.request


SCHEMA_VERSION = "kalshiwx_twc_settlements_v1"
PROVIDER = "the_weather_company"
SETTLEMENT_SOURCE = "https://weather.com/kalshi"
PRIMARY_API = f"{SETTLEMENT_SOURCE}/api/climate/primary"


@dataclass(frozen=True)
class TWCSettlement:
    schema_version: str
    target_date: str
    station_id: str
    cli_code: str
    city: str
    provider: str
    settlement_source: str
    source: str
    status: str
    captured_at: str
    checksum_sha256: str
    raw_capture: str
    max_temp_f: int | None
    min_temp_f: int | None
    issue_time: str | None

    @property
    def is_official(self) -> bool:
        return self.status == "official"

    @property
    def label_key(self) -> tuple[str, str]:
        return self.target_date, self.station_id

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class OfficialAppendResult:
    accepted: tuple[TWCSettlement, ...]
    already_recorded: tuple[TWCSettlement, ...]
    conflicts: tuple[TWCSettlement, ...]


@dataclass(frozen=True)
class CaptureResult:
    target_date: str
    captured_at: str
    checksum_sha256: str
    raw_path: Path
    records: tuple[TWCSettlement, ...]
    labels: OfficialAppendResult


def parse_twc_primary(
    raw: bytes,
    *,
    captured_at: datetime | str,
    raw_capture: str,
    expected_date: date | str | None = None,
    checksum_sha256: str | None = None,
    source: str | None = None,
) -> tuple[TWCSettlement, ...]:
    """Parse one raw ``primary`` response without weakening official status.

    ``status == 'official'`` and ``data.isOfficial is True`` must agree.  This
    deliberately fails closed if The Weather Company changes that contract.
    """

    if not isinstance(raw, bytes):
        raise TypeError("raw TWC capture must be bytes")
    actual_checksum = hashlib.sha256(raw).hexdigest()
    if checksum_sha256 is not None and checksum_sha256 != actual_checksum:
        raise ValueError("TWC raw-capture checksum does not match its bytes")
    captured = _captured_at(captured_at)
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("TWC primary response is not valid UTF-8 JSON") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("TWC primary response has no results list")

    target_date = _date_string(payload.get("date"), "response date")
    if expected_date is not None and target_date != _date_string(expected_date, "expected date"):
        raise ValueError(
            f"TWC response date {target_date} does not match expected date "
            f"{_date_string(expected_date, 'expected date')}"
        )

    records: list[TWCSettlement] = []
    seen: set[str] = set()
    for index, result in enumerate(payload["results"]):
        if not isinstance(result, dict):
            raise ValueError(f"TWC result {index} is not an object")
        station = result.get("station")
        data = result.get("data")
        if not isinstance(station, dict) or not isinstance(data, dict):
            raise ValueError(f"TWC result {index} has no station/data object")

        station_id = str(station.get("icao", "")).upper()
        cli_code = str(station.get("cliId", "")).upper()
        if not re.fullmatch(r"[A-Z0-9]{4}", station_id):
            raise ValueError(f"TWC result {index} has invalid ICAO station {station_id!r}")
        if not re.fullmatch(r"[A-Z0-9]{3,5}", cli_code):
            raise ValueError(f"TWC result {index} has invalid CLI code {cli_code!r}")
        if station_id in seen:
            raise ValueError(f"TWC response repeats station {station_id}")
        seen.add(station_id)
        if str(data.get("stationId", "")).upper() != cli_code:
            raise ValueError(f"TWC station identifier mismatch for {station_id}")
        report_date = _date_string(data.get("reportDate"), "report date")
        if report_date != target_date:
            raise ValueError(
                f"TWC report date {report_date} for {station_id} does not match {target_date}"
            )

        status = str(result.get("status", "")).strip().lower()
        if status not in {"official", "preliminary", "no-report", "no_report"}:
            raise ValueError(f"TWC result {station_id} has unknown status {status!r}")
        flag = data.get("isOfficial")
        if not isinstance(flag, bool):
            raise ValueError(f"TWC result {station_id} has non-boolean isOfficial")
        if (status == "official") != flag:
            raise ValueError(
                f"TWC result {station_id} has contradictory status/isOfficial fields"
            )
        max_temp = _whole_temperature(data.get("maxTemp"), "maxTemp", station_id)
        min_temp = _whole_temperature(data.get("minTemp"), "minTemp", station_id)
        if status == "official" and (max_temp is None or min_temp is None):
            raise ValueError(f"official TWC result {station_id} is missing a temperature")
        city = str(station.get("city") or data.get("location") or "").strip()
        if not city:
            raise ValueError(f"TWC result {station_id} has no city")
        issue_time = str(data.get("issueTime") or "").strip() or None
        records.append(TWCSettlement(
            schema_version=SCHEMA_VERSION,
            target_date=target_date,
            station_id=station_id,
            cli_code=cli_code,
            city=city,
            provider=PROVIDER,
            settlement_source=SETTLEMENT_SOURCE,
            source=source or f"{PRIMARY_API}?{urlencode({'date': target_date})}",
            status="no-report" if status == "no_report" else status,
            captured_at=captured,
            checksum_sha256=actual_checksum,
            raw_capture=raw_capture,
            max_temp_f=max_temp,
            min_temp_f=min_temp,
            issue_time=issue_time,
        ))
    return tuple(records)


def append_first_official(
    records: Iterable[TWCSettlement], labels_path: Path,
) -> OfficialAppendResult:
    """Append unseen official station-days while preserving prior labels."""

    candidates = sorted(
        (record for record in records if record.is_official),
        key=lambda record: record.label_key,
    )
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    accepted: list[TWCSettlement] = []
    already: list[TWCSettlement] = []
    conflicts: list[TWCSettlement] = []
    with labels_path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.seek(0)
        first = _read_label_rows(handle, labels_path)
        handle.seek(0, os.SEEK_END)
        for record in candidates:
            existing = first.get(record.label_key)
            if existing is None:
                handle.write(json.dumps(record.as_dict(), sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                first[record.label_key] = record.as_dict()
                accepted.append(record)
            elif (
                existing.get("max_temp_f") == record.max_temp_f
                and existing.get("min_temp_f") == record.min_temp_f
            ):
                already.append(record)
            else:
                conflicts.append(record)
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return OfficialAppendResult(tuple(accepted), tuple(already), tuple(conflicts))


def capture_twc_primary(
    target_date: date | str,
    archive_dir: Path,
    *,
    captured_at: datetime | str | None = None,
    opener: Callable = urllib.request.urlopen,
    write_labels: bool = True,
) -> CaptureResult:
    """Fetch, archive, parse, and optionally label one target date."""

    target = _date_string(target_date, "target date")
    source = f"{PRIMARY_API}?{urlencode({'date': target})}"
    request = urllib.request.Request(source, headers={"User-Agent": "kalshiwx/0.1"})
    with opener(request, timeout=30) as response:
        raw = response.read()
    if not isinstance(raw, bytes):
        raise TypeError("TWC response reader did not return bytes")
    observed_at = _captured_at(captured_at or datetime.now(timezone.utc))
    checksum = hashlib.sha256(raw).hexdigest()
    relative_raw = _raw_capture_name(target, observed_at, checksum)
    raw_path = archive_dir / relative_raw
    _write_raw_once(raw_path, raw)
    records = parse_twc_primary(
        raw,
        captured_at=observed_at,
        raw_capture=relative_raw.as_posix(),
        expected_date=target,
        checksum_sha256=checksum,
        source=source,
    )
    _append_jsonl_rows(
        archive_dir / "observations.jsonl",
        (record.as_dict() for record in records),
    )
    _append_jsonl(archive_dir / "captures.jsonl", {
        "schema_version": SCHEMA_VERSION,
        "target_date": target,
        "provider": PROVIDER,
        "settlement_source": SETTLEMENT_SOURCE,
        "source": source,
        "captured_at": observed_at,
        "checksum_sha256": checksum,
        "raw_capture": relative_raw.as_posix(),
        "byte_count": len(raw),
        "record_count": len(records),
        "official_record_count": sum(record.is_official for record in records),
    })
    labels = (
        append_first_official(records, archive_dir / "first_official.jsonl")
        if write_labels else OfficialAppendResult((), (), ())
    )
    return CaptureResult(target, observed_at, checksum, raw_path, records, labels)


def load_first_official(labels_path: Path) -> dict[tuple[str, str], dict]:
    """Load the immutable first-official label selected for each station-day."""

    if not labels_path.exists():
        return {}
    with labels_path.open(encoding="utf-8") as handle:
        return _read_label_rows(handle, labels_path)


def _read_label_rows(handle, path: Path) -> dict[tuple[str, str], dict]:
    result: dict[tuple[str, str], dict] = {}
    for number, line in enumerate(handle, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path}:{number}") from exc
        key = (str(row.get("target_date", "")), str(row.get("station_id", "")))
        if not all(key):
            raise ValueError(f"invalid label identity in {path}:{number}")
        if key in result:
            raise ValueError(f"duplicate first-official label {key} in {path}:{number}")
        if row.get("status") != "official":
            raise ValueError(f"non-official row in label ledger {path}:{number}")
        result[key] = row
    return result


def _append_jsonl(path: Path, row: dict) -> None:
    _append_jsonl_rows(path, (row,))


def _append_jsonl_rows(path: Path, rows: Iterable[dict]) -> None:
    encoded = [json.dumps(row, sort_keys=True) + "\n" for row in rows]
    if not encoded:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.writelines(encoded)
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _write_raw_once(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        if path.read_bytes() != raw:
            raise ValueError(f"refusing to overwrite different raw capture at {path}")


def _raw_capture_name(target: str, captured_at: str, checksum: str) -> Path:
    timestamp = re.sub(r"[^0-9]", "", captured_at)
    return Path("raw") / target / f"{timestamp}_{checksum[:16]}.json"


def _captured_at(value: datetime | str) -> str:
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    elif isinstance(value, datetime):
        parsed = value
    else:
        raise TypeError("captured_at must be a datetime or ISO-8601 string")
    if parsed.tzinfo is None:
        raise ValueError("captured_at must be timezone-aware")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _date_string(value: date | str | None, label: str) -> str:
    try:
        parsed = date.fromisoformat(value) if isinstance(value, str) else value
    except ValueError as exc:
        raise ValueError(f"invalid {label}: {value!r}") from exc
    if not isinstance(parsed, date) or isinstance(parsed, datetime):
        raise ValueError(f"invalid {label}: {value!r}")
    return parsed.isoformat()


def _whole_temperature(value, field: str, station_id: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"TWC {field} for {station_id} is not numeric")
    if int(value) != value:
        raise ValueError(f"TWC {field} for {station_id} is not whole-degree Fahrenheit")
    return int(value)


__all__ = [
    "CaptureResult",
    "OfficialAppendResult",
    "PRIMARY_API",
    "PROVIDER",
    "SCHEMA_VERSION",
    "SETTLEMENT_SOURCE",
    "TWCSettlement",
    "append_first_official",
    "capture_twc_primary",
    "load_first_official",
    "parse_twc_primary",
]
