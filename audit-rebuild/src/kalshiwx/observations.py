"""Historical NWS CLI labels and IEM ASOS surface observations."""

from __future__ import annotations

import csv
import http.client
from datetime import date, datetime, timedelta, timezone
from io import StringIO
import json
from pathlib import Path
from urllib.parse import urlencode
import urllib.request
import urllib.error
import time
from threading import BoundedSemaphore, Lock

from .locations import Location

IEM = "https://mesonet.agron.iastate.edu"


class ObservationClient:
    def __init__(self, base_url: str = IEM, timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._request_slots = BoundedSemaphore(4)
        self._asos_pacing_lock = Lock()
        self._last_asos_request = 0.0

    def cli_year(self, location: Location, year: int, destination: Path) -> list[dict]:
        if destination.exists() and destination.stat().st_size:
            cached = json.loads(destination.read_text(encoding="utf-8"))
            if len(location.cli_history) == 1 or cached.get("sources"):
                _validate_cli_identities(location, cached.get("results", []))
                return [
                    _normalize_cli_row(row, self.base_url)
                    for row in cached.get("results", [])
                ]
        collected: dict[str, dict] = {}
        source_payloads = []
        for source in location.cli_history:
            if not _source_overlaps_year(source.start_date, source.end_date, year):
                continue
            url = f"{self.base_url}/json/cli.py?{urlencode({'station': source.station_id, 'year': year})}"
            payload = json.loads(self._get(url))
            source_payloads.append({"station_id": source.station_id, "url": url, "payload": payload})
            for row in payload.get("results", []):
                _validate_cli_identity(row, source.station_id)
                valid = row.get("valid")
                if not isinstance(valid, str) or not _source_contains(source.start_date, source.end_date, valid):
                    continue
                prior = collected.get(valid)
                if prior is None or str(row.get("product", "")) > str(prior.get("product", "")):
                    collected[valid] = row
        rows = [collected[key] for key in sorted(collected)]
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_text(
            json.dumps(
                {
                    "location": location.slug,
                    "year": year,
                    "sources": source_payloads,
                    "results": rows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary.replace(destination)
        return [_normalize_cli_row(row, self.base_url) for row in rows]

    def surface_window(self, location: Location, start: datetime, end: datetime, destination: Path) -> list[dict[str, str]]:
        return self.surface_windows(
            [location], start, end, {location.slug: destination}
        )[location.slug]

    def surface_windows(
        self,
        locations: list[Location],
        start: datetime,
        end: datetime,
        destinations: dict[str, Path],
    ) -> dict[str, list[dict[str, str]]]:
        if start.tzinfo is None or end.tzinfo is None or end <= start:
            raise ValueError("surface observation bounds must be ordered timezone-aware datetimes")
        if len({location.iem_station for location in locations}) != len(locations):
            raise ValueError("ASOS station identifiers must be unique within a batch")
        start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
        filter_end = end + timedelta(hours=1)
        results: dict[str, list[dict[str, str]]] = {}
        missing = []
        for location in locations:
            destination = destinations[location.slug]
            if destination.exists() and destination.stat().st_size:
                with destination.open(encoding="utf-8", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                _validate_asos_identities(location, rows)
                results[location.slug] = rows
            else:
                destination.unlink(missing_ok=True)
                missing.append(location)
        if not missing:
            return results

        request_end = filter_end + timedelta(days=1)
        params: list[tuple[str, str | int]] = [
            *(("station", location.iem_station) for location in missing),
            *(("network", network) for network in sorted({location.iem_network for location in missing})),
            ("data", "all"),
            ("year1", start.year), ("month1", start.month), ("day1", start.day),
            ("year2", request_end.year), ("month2", request_end.month), ("day2", request_end.day),
            ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"), ("elev", "yes"),
            ("missing", "M"), ("trace", "T"), ("direct", "no"),
            ("report_type", "1"), ("report_type", "3"), ("report_type", "4"),
        ]
        url = f"{self.base_url}/cgi-bin/request/asos.py?{urlencode(params)}"
        text = self._get(url).decode("utf-8", "replace")
        by_station = {location.iem_station: [] for location in missing}
        for row in csv.DictReader(StringIO(text)):
            try:
                valid = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
            except (KeyError, ValueError):
                continue
            if start <= valid < filter_end:
                station = str(row.get("station", "")).upper()
                if station not in by_station:
                    raise ValueError(
                        f"ASOS batch returned unexpected station identifier: "
                        f"{station or '<missing>'}"
                    )
                by_station[station].append(row)
        for location in missing:
            rows = by_station[location.iem_station]
            _validate_asos_identities(location, rows)
            destination = destinations[location.slug]
            destination.parent.mkdir(parents=True, exist_ok=True)
            if rows:
                temporary = destination.with_suffix(destination.suffix + ".part")
                with temporary.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                temporary.replace(destination)
            results[location.slug] = rows
        return results

    def _get(self, url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": "kalshiwx/0.1"})
        for attempt in range(8):
            try:
                if "/cgi-bin/request/asos.py" in url:
                    with self._asos_pacing_lock:
                        delay = 1.05 - (time.monotonic() - self._last_asos_request)
                        if delay > 0:
                            time.sleep(delay)
                        self._last_asos_request = time.monotonic()
                with self._request_slots:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        return response.read()
            except urllib.error.HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 7:
                    raise
                retry_after = error.headers.get("Retry-After")
                delay = (
                    int(retry_after)
                    if retry_after and retry_after.isdigit()
                    else min(30, 2**attempt)
                )
                time.sleep(max(1, delay))
            except (
                http.client.IncompleteRead,
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
            ):
                # ConnectionRefusedError and ConnectionResetError inherit
                # ConnectionError. Definite HTTP 4xx errors never reach here.
                if attempt == 7:
                    raise
                delay = min(30, 2**attempt)
                time.sleep(max(1, delay))
        raise RuntimeError(f"failed to download {url}")


def _normalize_cli_row(row: dict, base_url: str = IEM) -> dict:
    """Normalize the exact NWS CLI settlement fields for database storage."""
    normalized = dict(row)
    normalized["high"] = _whole_fahrenheit(row.get("high"))
    normalized["low"] = _whole_fahrenheit(row.get("low"))
    for field in ("high_time", "low_time"):
        if str(row.get(field, "")).upper() in {"", "M", "MM", "NONE"}:
            normalized[field] = None
    link = row.get("link")
    if isinstance(link, str) and link.startswith("/"):
        normalized["link"] = base_url.rstrip("/") + link
    return normalized


def _validate_cli_identity(row: dict, expected_station: str) -> None:
    actual = str(row.get("station", "")).upper()
    if actual != expected_station.upper():
        raise ValueError(
            f"CLI station identifier mismatch: requested {expected_station.upper()}, "
            f"received {actual or '<missing>'}"
        )


def _validate_cli_identities(location: Location, rows: list[dict]) -> None:
    for row in rows:
        valid = row.get("valid")
        if not isinstance(valid, str):
            raise ValueError("CLI row has no valid calendar date")
        matches = [
            source
            for source in location.cli_history
            if _source_contains(source.start_date, source.end_date, valid)
        ]
        if len(matches) != 1:
            raise ValueError(
                f"CLI identifier history is ambiguous for {location.slug} on {valid}"
            )
        _validate_cli_identity(row, matches[0].station_id)


def _validate_asos_identities(location: Location, rows: list[dict[str, str]]) -> None:
    expected = location.iem_station.upper()
    mismatches = sorted(
        {str(row.get("station", "")).upper() or "<missing>" for row in rows}
        - {expected}
    )
    if mismatches:
        raise ValueError(
            f"ASOS station identifier mismatch: requested {expected}, received "
            f"{', '.join(mismatches)}"
        )


def _whole_fahrenheit(value: object) -> int | None:
    if value is None or (isinstance(value, str) and value.upper() in {"", "M", "MM"}):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"unexpected NWS CLI temperature value: {value!r}")
    integer = int(value)
    if value != integer:
        raise ValueError(f"NWS CLI temperature is not whole-degree Fahrenheit: {value!r}")
    return integer


def _source_overlaps_year(start: str | None, end: str | None, year: int) -> bool:
    return (start is None or date.fromisoformat(start).year <= year) and (
        end is None or date.fromisoformat(end).year >= year
    )


def _source_contains(start: str | None, end: str | None, valid: str) -> bool:
    value = date.fromisoformat(valid)
    return (start is None or value >= date.fromisoformat(start)) and (
        end is None or value <= date.fromisoformat(end)
    )
