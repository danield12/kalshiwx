"""Date-aware nearby-ASOS discovery and streaming Parquet backfill."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
import hashlib
from io import StringIO
import json
import math
from pathlib import Path
import time
from typing import Callable, Iterable, Sequence
from urllib.parse import urlencode

from .locations import Location
from .storage_budget import StorageBudget
from .supplemental import IEM_ASOS, _request


NETWORK_GEOJSON = "https://mesonet.agron.iastate.edu/geojson/network/{network}.geojson"
CONUS_STATE_CODES = (
    "AL", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI",
    "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ", "NM", "NY",
    "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN",
    "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "DC",
)


def _parse_date(value: object) -> date | None:
    if value in {None, "", "null"}:
        return None
    text = str(value)
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


@dataclass(frozen=True, slots=True)
class AsosStation:
    sid: str
    network: str
    name: str
    latitude: float
    longitude: float
    elevation_m: float | None
    archive_begin: date | None
    archive_end: date | None
    online: bool | None
    ghcnh_id: str | None = None

    @property
    def key(self) -> str:
        return f"{self.network}:{self.sid}"

    def active_on(self, value: date) -> bool:
        return (
            (self.archive_begin is None or self.archive_begin <= value)
            and (self.archive_end is None or value <= self.archive_end)
        )

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["archive_begin"] = self.archive_begin.isoformat() if self.archive_begin else None
        result["archive_end"] = self.archive_end.isoformat() if self.archive_end else None
        return result


def parse_network_geojson(payload: bytes | str, network: str) -> list[AsosStation]:
    """Parse IEM station GeoJSON; GeoJSON coordinates are longitude, latitude."""

    document = json.loads(payload)
    result: list[AsosStation] = []
    for feature in document.get("features", []):
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates") or []
        properties = feature.get("properties") or {}
        if geometry.get("type") != "Point" or len(coordinates) < 2:
            continue
        sid = str(properties.get("sid") or "").upper().strip()
        if not sid:
            continue
        longitude, latitude = float(coordinates[0]), float(coordinates[1])
        if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
            raise ValueError(f"invalid IEM coordinates for {network}:{sid}")
        elevation = properties.get("elevation")
        try:
            elevation_m = None if elevation in {None, ""} else float(elevation)
        except (TypeError, ValueError):
            elevation_m = None
        online = properties.get("online")
        result.append(AsosStation(
            sid=sid,
            network=str(properties.get("network") or network),
            name=str(properties.get("sname") or properties.get("name") or sid),
            latitude=latitude,
            longitude=longitude,
            elevation_m=elevation_m,
            archive_begin=_parse_date(properties.get("archive_begin")),
            archive_end=_parse_date(properties.get("archive_end")),
            online=(bool(online) if online is not None else None),
            ghcnh_id=(str(properties["GHCNH_ID"]) if properties.get("GHCNH_ID") else None),
        ))
    return result


def load_station_catalog(
    cache_root: Path,
    *,
    state_codes: Iterable[str] = CONUS_STATE_CODES,
    refresh: bool = False,
    throttle_seconds: float = 1.05,
    requester: Callable[[str], tuple[bytes, dict[str, str]]] = _request,
) -> list[AsosStation]:
    """Download each state ASOS catalog once, then reuse the immutable cache."""

    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    stations: dict[str, AsosStation] = {}
    downloaded = False
    for state in state_codes:
        network = f"{state.upper()}_ASOS"
        path = cache_root / f"{network}.geojson"
        if refresh or not path.exists():
            if downloaded and throttle_seconds:
                time.sleep(throttle_seconds)
            data, _headers = requester(NETWORK_GEOJSON.format(network=network))
            temporary = path.with_suffix(".geojson.part")
            temporary.write_bytes(data)
            temporary.replace(path)
            downloaded = True
        for station in parse_network_geojson(path.read_bytes(), network):
            stations[station.key] = station
    if not stations:
        raise ValueError("IEM ASOS station catalog is empty")
    return sorted(stations.values(), key=lambda item: item.key)


def haversine_km(
    latitude_a: float, longitude_a: float, latitude_b: float, longitude_b: float,
) -> float:
    latitude_a, latitude_b = math.radians(latitude_a), math.radians(latitude_b)
    delta_latitude = latitude_b - latitude_a
    delta_longitude = math.radians(longitude_b - longitude_a)
    value = (
        math.sin(delta_latitude / 2) ** 2
        + math.cos(latitude_a) * math.cos(latitude_b) * math.sin(delta_longitude / 2) ** 2
    )
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(value)))


def settlement_station_id(location: Location, target_date: date) -> str:
    """Resolve dated CLI station transitions to an IEM station identifier."""

    for source in location.cli_history:
        start = _parse_date(source.start_date)
        end = _parse_date(source.end_date)
        if (start is None or start <= target_date) and (end is None or target_date <= end):
            return source.station_id.removeprefix("K")
    raise ValueError(
        f"no settlement station is configured for {location.slug} on {target_date}"
    )



def select_nearby_stations(
    locations: Sequence[Location],
    catalog: Sequence[AsosStation],
    target_date: date,
    *,
    stations_per_site: int = 8,
    radius_km: float = 300.0,
) -> tuple[dict[str, tuple[str, ...]], dict[str, AsosStation]]:
    if stations_per_site < 1 or radius_km <= 0:
        raise ValueError("stations_per_site and radius_km must be positive")
    active = [station for station in catalog if station.active_on(target_date)]
    selected: dict[str, AsosStation] = {}
    by_site: dict[str, tuple[str, ...]] = {}
    for location in locations:
        distances = sorted(
            (
                haversine_km(
                    location.latitude, location.longitude,
                    station.latitude, station.longitude,
                ),
                station.key,
                station,
            )
            for station in active
        )
        nearby = [station for distance, _key, station in distances if distance <= radius_km]
        if len(nearby) < stations_per_site:
            raise ValueError(
                f"only {len(nearby)} date-active ASOS stations found within "
                f"{radius_km:g} km of {location.slug}"
            )
        chosen = nearby[:stations_per_site]
        settlement_sid = settlement_station_id(location, target_date)
        settlement = next(
            (
                station for station in active
                if station.sid == settlement_sid
                and station.network == location.iem_network
            ),
            None,
        )
        if settlement is None:
            raise ValueError(
                f"date-active settlement station "
                f"{location.iem_network}:{settlement_sid} is missing for "
                f"{location.slug} on {target_date}"
            )
        if settlement not in chosen:
            chosen[-1] = settlement
        for station in chosen:
            selected[station.key] = station
        by_site[location.slug] = tuple(station.key for station in chosen)
    return by_site, selected


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_asos_backfill_window(
    start: datetime,
    end: datetime,
    locations: Sequence[Location],
    catalog: Sequence[AsosStation],
    *,
    output_root: Path,
    transient_root: Path,
    budget: StorageBudget,
    stations_per_site: int = 8,
    radius_km: float = 300.0,
    refresh: bool = False,
) -> dict[str, object]:
    """Download one union request, write Zstd Parquet, verify, then delete CSV."""

    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if end <= start:
        raise ValueError("ASOS bounds must be ordered")
    by_site, stations = select_nearby_stations(
        locations, catalog, start.date(),
        stations_per_site=stations_per_site, radius_km=radius_km,
    )
    stamp = f"{start:%Y%m%dT%H%MZ}-{end:%Y%m%dT%H%MZ}"
    parquet_path = Path(output_root) / f"{start:%Y/%m}" / f"{stamp}.parquet"
    manifest_path = parquet_path.with_suffix(".manifest.json")
    if manifest_path.exists() and parquet_path.exists() and not refresh:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["manifest_path"] = str(manifest_path)
        return manifest

    params: list[tuple[str, str]] = [
        *(("station", station.sid) for station in stations.values()),
        *(("network", network) for network in sorted({item.network for item in stations.values()})),
        ("data", "all"), ("sts", start.isoformat()), ("ets", end.isoformat()),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"),
        ("elev", "yes"), ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", "1"), ("report_type", "3"), ("report_type", "4"),
    ]
    url = f"{IEM_ASOS}?{urlencode(params)}"
    # Typical daily union requests are tens of MB; reserve a deliberately
    # conservative 250 MB before the response is materialized in memory/disk.
    budget.require(250_000_000, f"ASOS {stamp}")
    data, headers = _request(url)
    if not data:
        raise ValueError("IEM returned an empty ASOS response")
    raw_path = Path(transient_root) / f"{stamp}.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = raw_path.with_suffix(".csv.part")
    temporary.write_bytes(data)
    temporary.replace(raw_path)
    raw_sha256 = hashlib.sha256(data).hexdigest()

    rows: list[dict[str, str]] = []
    allowed_ids = {station.sid for station in stations.values()}
    coordinate_deltas: list[float] = []
    by_sid = {station.sid: station for station in stations.values()}
    for row in csv.DictReader(StringIO(data.decode("utf-8", "replace"))):
        station_id = str(row.get("station", "")).upper()
        try:
            valid = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        if station_id not in allowed_ids:
            raise ValueError(f"unexpected IEM station {station_id or '<missing>'}")
        if not start <= valid < end:
            continue
        row["station"] = station_id
        row["valid"] = valid.isoformat()
        rows.append(row)
        try:
            coordinate_deltas.append(haversine_km(
                float(row["lat"]), float(row["lon"]),
                by_sid[station_id].latitude, by_sid[station_id].longitude,
            ))
        except (KeyError, TypeError, ValueError):
            pass
    if not rows:
        raise ValueError("IEM returned no usable ASOS rows")

    import pyarrow as pa
    import pyarrow.parquet as pq

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    parquet_tmp = parquet_path.with_suffix(".parquet.part")
    table = pa.Table.from_pylist(rows)
    metadata = {
        **(table.schema.metadata or {}),
        b"kalshiwx_schema": b"nearby_asos_v1",
        b"raw_sha256": raw_sha256.encode(),
    }
    table = table.replace_schema_metadata(metadata)
    pq.write_table(table, parquet_tmp, compression="zstd", compression_level=9)
    verified = pq.read_table(parquet_tmp)
    if verified.num_rows != len(rows):
        raise RuntimeError("ASOS Parquet row-count verification failed")
    parquet_tmp.replace(parquet_path)

    manifest: dict[str, object] = {
        "schema_version": "nearby_asos_v1",
        "status": "verified",
        "start": start.isoformat(),
        "end": end.isoformat(),
        "url": url,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "upstream_last_modified": headers.get("Last-Modified"),
        "raw_byte_count": len(data),
        "raw_sha256": raw_sha256,
        "parquet_path": str(parquet_path),
        "parquet_byte_count": parquet_path.stat().st_size,
        "row_count": len(rows),
        "station_count": len({row["station"] for row in rows}),
        "selected_stations": {
            key: station.to_dict() for key, station in sorted(stations.items())
        },
        "stations_by_site": {key: list(value) for key, value in by_site.items()},
        "max_catalog_coordinate_delta_km": max(coordinate_deltas, default=None),
        "raw_deleted": True,
    }
    _atomic_json(manifest_path, manifest)
    raw_path.unlink(missing_ok=True)
    manifest["manifest_path"] = str(manifest_path)
    return manifest


__all__ = [
    "AsosStation", "CONUS_STATE_CODES", "haversine_km", "load_station_catalog",
    "parse_network_geojson", "run_asos_backfill_window", "select_nearby_stations",
    "settlement_station_id",
]
