"""Iowa Environmental Mesonet BUFKIT archive client."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
import hashlib
from html.parser import HTMLParser
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import urllib.error
import urllib.request
import time
from threading import BoundedSemaphore, Lock

from .bufkit import Station, station_from_header

BASE_URL = "https://mtarchive.geol.iastate.edu"
MODELS = ("gfs", "rap", "hrrr")


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "a":
            href = dict(attrs).get("href")
            if href and href.endswith(".buf"):
                self.links.append(href)


@dataclass(frozen=True)
class Candidate:
    filename: str
    station: Station
    distance_km: float


class ArchiveClient:
    def __init__(self, base_url: str = BASE_URL, workers: int = 16, timeout: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.workers = workers
        self.timeout = timeout
        self._filenames_cache: dict[tuple[datetime, str], list[str]] = {}
        self._listing_evidence_cache: dict[
            tuple[datetime, str], tuple[list[str], str, int]
        ] = {}
        self._filenames_lock = Lock()
        self._request_slots = BoundedSemaphore(32)

    def model_url(self, initialized_at: datetime, model: str) -> str:
        if model not in MODELS:
            raise ValueError(f"unsupported model: {model}")
        return f"{self.base_url}/{initialized_at:%Y/%m/%d}/bufkit/{initialized_at:%H}/{model}/"

    def listing_evidence(
        self, initialized_at: datetime, model: str,
    ) -> tuple[list[str], str, int]:
        """Return (filenames, listing sha256, listing bytes) for one run listing.

        A successful return proves the archive served the run directory index;
        absence of an exact station filename from that index is definite
        server-side absence, not a transient failure."""

        key = (initialized_at, model)
        with self._filenames_lock:
            cached = self._listing_evidence_cache.get(key)
            if cached is not None:
                return cached
            raw = self._get(self.model_url(initialized_at, model))
            parser = _Links()
            parser.feed(raw.decode("utf-8", "replace"))
            names = sorted(set(parser.links))
            record = (names, hashlib.sha256(raw).hexdigest(), len(raw))
            self._listing_evidence_cache[key] = record
            if names:
                self._filenames_cache[key] = names
            return record

    def filenames(self, initialized_at: datetime, model: str) -> list[str]:
        key = (initialized_at, model)
        with self._filenames_lock:
            if key in self._filenames_cache:
                return self._filenames_cache[key]
            parser = _Links()
            parser.feed(self._get(self.model_url(initialized_at, model)).decode("utf-8", "replace"))
            names = sorted(set(parser.links))
            if not names:
                raise FileNotFoundError(f"no BUFKIT files at {self.model_url(initialized_at, model)}")
            self._filenames_cache[key] = names
            return names

    def nearest(self, initialized_at: datetime, model: str, points: list[tuple[float, float]]) -> list[Candidate]:
        base = self.model_url(initialized_at, model)
        names = self.filenames(initialized_at, model)
        stations: list[tuple[str, Station]] = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = {
                pool.submit(self._station, base + name, _station_hint(name)): name
                for name in names
            }
            for future in as_completed(futures):
                try:
                    stations.append((futures[future], future.result()))
                except (ValueError, OSError, urllib.error.URLError):
                    continue
        if not stations:
            raise RuntimeError(f"could not read station metadata for {model}")
        return [
            min(
                (Candidate(name, station, haversine_km(lat, lon, station.latitude, station.longitude)) for name, station in stations),
                key=lambda item: item.distance_km,
            )
            for lat, lon in points
        ]

    def station_candidate(self, initialized_at: datetime, model: str, station_id: str, latitude: float, longitude: float) -> Candidate:
        """Use an exact BUFKIT station filename when present, otherwise nearest."""
        names = self.filenames(initialized_at, model)
        prefix = "gfs3" if model == "gfs" else model
        expected = f"{prefix}_{station_id.lower()}.buf"
        if expected in names:
            station = self._station(
                self.model_url(initialized_at, model) + expected, station_id
            )
            return Candidate(expected, station, haversine_km(latitude, longitude, station.latitude, station.longitude))
        return self.nearest(initialized_at, model, [(latitude, longitude)])[0]

    def download(self, initialized_at: datetime, model: str, filename: str, destination: Path) -> bytes:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.stat().st_size:
            return destination.read_bytes()
        destination.unlink(missing_ok=True)
        data = self._get(self.model_url(initialized_at, model) + filename)
        if not data.strip():
            raise ValueError(f"empty BUFKIT response for {model} {initialized_at:%Y-%m-%d %HZ}")
        temporary = destination.with_suffix(destination.suffix + ".part")
        temporary.write_bytes(data)
        temporary.replace(destination)
        return data

    def _station(self, url: str, station_id_hint: str | None = None) -> Station:
        return station_from_header(
            self._get(url, {"Range": "bytes=0-2047"}).decode("ascii", "replace"),
            station_id_hint,
        )

    def _get(self, url: str, headers: dict[str, str] | None = None) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": "kalshiwx/0.1", **(headers or {})})
        for attempt in range(8):
            try:
                with self._request_slots:
                    with urllib.request.urlopen(request, timeout=self.timeout) as response:
                        body = response.read()
                        declared = response.headers.get("Content-Length")
                        if (
                            declared is not None
                            and declared.isdigit()
                            and "Range" not in request.headers
                            and len(body) != int(declared)
                        ):
                            # A dropped connection can yield partial bytes
                            # without an exception; never accept (or cache) a
                            # body shorter than the server declared.
                            raise ConnectionResetError(
                                f"truncated body {len(body)} != {declared}: {url}"
                            )
                        return body
            except urllib.error.HTTPError as error:
                if error.code not in {429, 500, 502, 503, 504} or attempt == 7:
                    raise
                retry_after = error.headers.get("Retry-After")
                delay = int(retry_after) if retry_after and retry_after.isdigit() else min(30, 2**attempt)
                time.sleep(max(1, delay))
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                # ConnectionRefusedError and ConnectionResetError both inherit
                # ConnectionError.  Definite HTTP 4xx responses are handled by
                # the branch above and are never retried here.
                if attempt == 7:
                    raise
                time.sleep(max(1, min(30, 2**attempt)))
        raise RuntimeError(f"failed to download {url}")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 6371.0088 * 2 * asin(sqrt(a))


def _station_hint(filename: str) -> str | None:
    stem = Path(filename).stem
    return stem.split("_", 1)[1] if "_" in stem else None
