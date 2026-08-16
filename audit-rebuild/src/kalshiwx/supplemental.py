"""Download timestamped supplemental public weather data.

The downloaders in this module deliberately preserve raw upstream products.
Feature extraction belongs in a separate step so the raw file, its checksum,
and the time it was observed can be audited before a forecast snapshot uses it.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import re
import time
from typing import Iterable
from urllib.parse import quote, urlencode
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET


USER_AGENT = "kalshiwx/0.1"
NBM_BUCKET = "noaa-nbm-grib2-pds"
HRRR_BUCKET = "noaa-hrrr-bdp-pds"
NDFD_BUCKET = "noaa-ndfd-pds"
GOES_BUCKETS = {
    16: "noaa-goes16", 17: "noaa-goes17",
    18: "noaa-goes18", 19: "noaa-goes19",
}
NOMADS = "https://nomads.ncep.noaa.gov/pub/data/nccf/com"
IEM_ASOS = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"

CHICAGO_NEARBY_STATIONS = {
    "ORD": "IL_ASOS",
    "PWK": "IL_ASOS",
    "DPA": "IL_ASOS",
    "ARR": "IL_ASOS",
    "UGN": "IL_ASOS",
    "GYY": "IN_ASOS",
    "RFD": "IL_ASOS",
}


@dataclass(frozen=True)
class S3Object:
    bucket: str
    key: str
    last_modified: str
    etag: str
    size: int

    @property
    def url(self) -> str:
        return f"https://{self.bucket}.s3.amazonaws.com/{quote(self.key, safe='/')}"


@dataclass(frozen=True)
class DownloadedAsset:
    source: str
    url: str
    local_path: str
    fetched_at: str
    byte_count: int
    sha256: str
    upstream_last_modified: str | None = None
    upstream_etag: str | None = None
    metadata: dict | None = None


@dataclass(frozen=True)
class GribIndexEntry:
    message: int
    start: int
    end: int | None
    description: str


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_integer_ranges(values: Iterable[str]) -> list[int]:
    """Parse values such as ``1``, ``1-6`` and ``1,3,8-10``."""
    result: set[int] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start_text, end_text = part.split("-", 1)
                start, end = int(start_text), int(end_text)
                if end < start:
                    raise ValueError(f"descending integer range: {part}")
                result.update(range(start, end + 1))
            else:
                result.add(int(part))
    if not result:
        raise ValueError("at least one integer value is required")
    return sorted(result)


def _request(url: str, timeout: int = 180) -> tuple[bytes, dict[str, str]]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), dict(response.headers.items())
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 7:
                raise
            retry_after = error.headers.get("Retry-After")
            delay = int(retry_after) if retry_after and retry_after.isdigit() else min(30, 2**attempt)
        except urllib.error.URLError:
            if attempt == 7:
                raise
            delay = min(30, 2**attempt)
        time.sleep(max(1, delay))
    raise RuntimeError(f"failed to download {url}")


def _metadata_path(destination: Path) -> Path:
    return destination.with_suffix(destination.suffix + ".metadata.json")


def store_asset(
    data: bytes,
    destination: Path,
    *,
    source: str,
    url: str,
    upstream_last_modified: str | None = None,
    upstream_etag: str | None = None,
    metadata: dict | None = None,
    fetched_at: datetime | None = None,
) -> DownloadedAsset:
    if not data:
        raise ValueError(f"empty response from {url}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    temporary.write_bytes(data)
    temporary.replace(destination)
    asset = DownloadedAsset(
        source=source,
        url=url,
        local_path=str(destination),
        fetched_at=(fetched_at or utc_now()).isoformat(),
        byte_count=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        upstream_last_modified=upstream_last_modified,
        upstream_etag=upstream_etag,
        metadata=metadata or {},
    )
    sidecar = _metadata_path(destination)
    sidecar_tmp = sidecar.with_suffix(sidecar.suffix + ".part")
    sidecar_tmp.write_text(json.dumps(asdict(asset), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sidecar_tmp.replace(sidecar)
    return asset


def download_url(
    url: str,
    destination: Path,
    *,
    source: str,
    metadata: dict | None = None,
    refresh: bool = False,
    upstream_last_modified: str | None = None,
    upstream_etag: str | None = None,
) -> DownloadedAsset:
    sidecar = _metadata_path(destination)
    if destination.exists() and destination.stat().st_size and sidecar.exists() and not refresh:
        return DownloadedAsset(**json.loads(sidecar.read_text(encoding="utf-8")))
    data, headers = _request(url)
    return store_asset(
        data,
        destination,
        source=source,
        url=url,
        upstream_last_modified=upstream_last_modified or headers.get("Last-Modified"),
        upstream_etag=upstream_etag or headers.get("ETag"),
        metadata=metadata,
    )


def parse_grib_index(text: str) -> list[GribIndexEntry]:
    """Parse a wgrib2-style ``message:byte-offset:description`` index."""

    partial: list[tuple[int, int, str]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            message_text, offset_text, description = line.split(":", 2)
            partial.append((int(message_text), int(offset_text), description))
        except ValueError as error:
            raise ValueError(f"invalid GRIB index line: {line!r}") from error
    if not partial:
        raise ValueError("GRIB index is empty")
    if any(right[1] <= left[1] for left, right in zip(partial, partial[1:])):
        raise ValueError("GRIB index offsets must be strictly increasing")
    return [
        GribIndexEntry(message, start, partial[index + 1][1] - 1 if index + 1 < len(partial) else None,
                       description)
        for index, (message, start, description) in enumerate(partial)
    ]


def select_grib_index(entries: Iterable[GribIndexEntry], patterns: Iterable[str]) -> list[GribIndexEntry]:
    """Select the union of regex matches while requiring every pattern to match."""

    entries = list(entries)
    selected: dict[int, GribIndexEntry] = {}
    for pattern in patterns:
        expression = re.compile(pattern)
        matches = [entry for entry in entries if expression.search(entry.description)]
        if not matches:
            raise ValueError(f"GRIB index pattern matched no messages: {pattern!r}")
        selected.update((entry.message, entry) for entry in matches)
    if not selected:
        raise ValueError("at least one GRIB index pattern is required")
    return sorted(selected.values(), key=lambda entry: entry.start)


def _request_range(url: str, start: int, end: int | None) -> tuple[bytes, dict[str, str]]:
    value = f"bytes={start}-{'' if end is None else end}"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": value})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                data = response.read()
                headers = dict(response.headers.items())
                if response.status not in {200, 206}:
                    raise RuntimeError(f"range request returned HTTP {response.status}")
                return data, headers
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 7:
                raise
            delay = min(30, 2**attempt)
        except urllib.error.URLError:
            if attempt == 7:
                raise
            delay = min(30, 2**attempt)
        time.sleep(max(1, delay))
    raise RuntimeError(f"failed range request {value} from {url}")


def download_indexed_grib(
    index_asset: DownloadedAsset,
    destination: Path,
    patterns: Iterable[str],
    *,
    refresh: bool = False,
) -> DownloadedAsset:
    """Download only matching GRIB messages using the index's byte ranges."""

    destination = Path(destination)
    patterns = tuple(patterns)
    if not patterns:
        raise ValueError("at least one GRIB index pattern is required")
    sidecar = _metadata_path(destination)
    if destination.exists() and destination.stat().st_size and sidecar.exists() and not refresh:
        cached = DownloadedAsset(**json.loads(sidecar.read_text(encoding="utf-8")))
        cached_patterns = (cached.metadata or {}).get("selection_patterns")
        if cached_patterns != list(patterns):
            raise ValueError(
                f"cached GRIB selection at {destination} was built with different patterns; "
                "use refresh=True or a different destination"
            )
        if (cached.metadata or {}).get("index_sha256") != index_asset.sha256:
            raise ValueError(
                f"cached GRIB selection at {destination} came from a different index; "
                "use refresh=True or a different destination"
            )
        return cached
    index_path = Path(index_asset.local_path)
    entries = parse_grib_index(index_path.read_text(encoding="utf-8"))
    selected = select_grib_index(entries, patterns)
    source_url = index_asset.url.removesuffix(".idx")
    blocks = []
    last_headers: dict[str, str] = {}
    for entry in selected:
        data, last_headers = _request_range(source_url, entry.start, entry.end)
        if not data.startswith(b"GRIB") or not data.endswith(b"7777"):
            raise ValueError(f"message {entry.message} did not produce a complete GRIB block")
        blocks.append(data)
    return store_asset(
        b"".join(blocks), destination, source=f"{index_asset.source} selected messages",
        url=source_url, upstream_last_modified=last_headers.get("Last-Modified"),
        upstream_etag=last_headers.get("ETag"),
        metadata={
            **(index_asset.metadata or {}),
            "selection_method": "grib_index_http_ranges",
            "selection_patterns": list(patterns),
            "index_url": index_asset.url,
            "index_sha256": index_asset.sha256,
            "selected_messages": [asdict(entry) for entry in selected],
        },
    )


def list_s3_objects(bucket: str, prefix: str) -> list[S3Object]:
    objects: list[S3Object] = []
    continuation: str | None = None
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if continuation:
            params["continuation-token"] = continuation
        data, _headers = _request(f"https://{bucket}.s3.amazonaws.com/?{urlencode(params)}")
        root = ET.fromstring(data)
        namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for item in root.findall("s3:Contents", namespace):
            objects.append(
                S3Object(
                    bucket=bucket,
                    key=item.findtext("s3:Key", default="", namespaces=namespace),
                    last_modified=item.findtext("s3:LastModified", default="", namespaces=namespace),
                    etag=item.findtext("s3:ETag", default="", namespaces=namespace).strip('"'),
                    size=int(item.findtext("s3:Size", default="0", namespaces=namespace)),
                )
            )
        truncated = root.findtext("s3:IsTruncated", default="false", namespaces=namespace) == "true"
        continuation = root.findtext("s3:NextContinuationToken", default="", namespaces=namespace) or None
        if not truncated or not continuation:
            break
    return objects


def download_s3_object(
    item: S3Object,
    destination: Path,
    *,
    source: str,
    metadata: dict | None = None,
    refresh: bool = False,
) -> DownloadedAsset:
    return download_url(
        item.url,
        destination,
        source=source,
        metadata={"s3_bucket": item.bucket, "s3_key": item.key, **(metadata or {})},
        refresh=refresh,
        upstream_last_modified=item.last_modified,
        upstream_etag=item.etag,
    )


def download_nbm(
    initialized_at: datetime,
    forecast_hours: Iterable[int],
    destination: Path,
    *,
    domain: str = "co",
    group: str = "core",
    indexes_only: bool = False,
    refresh: bool = False,
) -> list[DownloadedAsset]:
    initialized_at = initialized_at.astimezone(timezone.utc)
    assets = []
    for forecast_hour in forecast_hours:
        suffix = ".grib2.idx" if indexes_only else ".grib2"
        name = f"blend.t{initialized_at:%H}z.{group}.f{forecast_hour:03d}.{domain}{suffix}"
        key = f"blend.{initialized_at:%Y%m%d}/{initialized_at:%H}/{group}/{name}"
        item = S3Object(NBM_BUCKET, key, "", "", 0)
        assets.append(
            download_s3_object(
                item,
                destination / f"blend.{initialized_at:%Y%m%d}" / f"{initialized_at:%H}" / group / name,
                source="NOAA NBM NODD",
                metadata={
                    "initialized_at": initialized_at.isoformat(),
                    "forecast_hour": forecast_hour,
                    "domain": domain,
                    "group": group,
                    "availability": "observed_at_download",
                },
                refresh=refresh,
            )
        )
    return assets


def download_hrrr(
    initialized_at: datetime,
    forecast_hours: Iterable[int],
    destination: Path,
    *,
    domain: str = "conus",
    product: str = "wrfsfc",
    indexes_only: bool = False,
    refresh: bool = False,
) -> list[DownloadedAsset]:
    """Download HRRR GRIB2 files or indexes from the public NOAA archive."""

    initialized_at = initialized_at.astimezone(timezone.utc)
    if initialized_at.minute or initialized_at.second or initialized_at.microsecond:
        raise ValueError("HRRR initialized_at must be on an exact UTC hour")
    if domain != "conus":
        raise ValueError("the HRRR snow pipeline currently supports only the CONUS domain")
    if not re.fullmatch(r"[a-z0-9]+", product):
        raise ValueError(f"invalid HRRR product: {product!r}")
    assets = []
    for forecast_hour in forecast_hours:
        if isinstance(forecast_hour, bool) or not isinstance(forecast_hour, int):
            raise ValueError("HRRR forecast hours must be integers")
        if not 0 <= forecast_hour <= 48:
            raise ValueError("HRRR forecast hours must be in [0, 48]")
        suffix = ".grib2.idx" if indexes_only else ".grib2"
        name = (
            f"hrrr.t{initialized_at:%H}z.{product}"
            f"f{forecast_hour:02d}{suffix}"
        )
        key = f"hrrr.{initialized_at:%Y%m%d}/{domain}/{name}"
        item = S3Object(HRRR_BUCKET, key, "", "", 0)
        assets.append(
            download_s3_object(
                item,
                destination / f"hrrr.{initialized_at:%Y%m%d}" / domain / name,
                source="NOAA HRRR NODD",
                metadata={
                    "initialized_at": initialized_at.isoformat(),
                    "forecast_hour": forecast_hour,
                    "domain": domain,
                    "product": product,
                    "availability": (
                        "archive_object_timestamp_recorded_separately; "
                        "operational latency policy required"
                    ),
                },
                refresh=refresh,
            )
        )
    return assets


def download_lamp(
    initialized_at: datetime,
    elements: Iterable[str],
    destination: Path,
    *,
    refresh: bool = False,
) -> list[DownloadedAsset]:
    """Download GLMP CONUS forecast-element GRIB2 files for one LAMP cycle."""
    initialized_at = initialized_at.astimezone(timezone.utc)
    cycle = initialized_at.strftime("%H%M")
    directory = f"glmp/prod/glmp.{initialized_at:%Y%m%d}"
    assets = []
    for element in elements:
        if not re.fullmatch(r"[a-z0-9_]+", element):
            raise ValueError(f"invalid GLMP element: {element!r}")
        name = f"glmp.t{cycle}z.fcsts_{element}.g.co.grib2"
        url = f"{NOMADS}/{directory}/{name}"
        assets.append(
            download_url(
                url,
                destination / f"glmp.{initialized_at:%Y%m%d}" / name,
                source="NOAA GLMP/LAMP NOMADS",
                metadata={
                    "initialized_at": initialized_at.isoformat(),
                    "element": element,
                    "domain": "conus",
                    "availability": "observed_at_download",
                },
                refresh=refresh,
            )
        )
    return assets


def download_ndfd(
    elements: Iterable[str],
    destination: Path,
    *,
    periods: Iterable[str] = ("VP.001-003",),
    refresh: bool = False,
    captured_at: datetime | None = None,
) -> list[DownloadedAsset]:
    captured_at = (captured_at or utc_now()).astimezone(timezone.utc)
    capture_directory = destination / captured_at.strftime("%Y%m%dT%H%M%SZ")
    assets = []
    for period in periods:
        if not re.fullmatch(r"VP\.\d{3}-\d{3}", period):
            raise ValueError(f"invalid NDFD period group: {period!r}")
        available = {Path(item.key).name: item for item in list_s3_objects(NDFD_BUCKET, f"opnl/AR.conus/{period}/")}
        for element in elements:
            name = f"ds.{element}.bin"
            if name not in available:
                raise FileNotFoundError(f"NDFD element {element!r} is not available under {period}")
            item = available[name]
            assets.append(
                download_s3_object(
                    item,
                    capture_directory / period / name,
                    source="NOAA NDFD NODD",
                    metadata={
                        "captured_at": captured_at.isoformat(),
                        "element": element,
                        "period": period,
                        "domain": "conus",
                        "availability": "live_operational_capture",
                    },
                    refresh=refresh,
                )
            )
    return assets


_GOES_START = re.compile(r"_s(?P<year>\d{4})(?P<day>\d{3})(?P<hour>\d{2})(?P<minute>\d{2})(?P<second>\d{2})")


def goes_scan_start(key: str) -> datetime:
    match = _GOES_START.search(key)
    if not match:
        raise ValueError(f"GOES key does not contain a scan-start time: {key}")
    start = datetime(int(match["year"]), 1, 1, tzinfo=timezone.utc) + timedelta(
        days=int(match["day"]) - 1,
        hours=int(match["hour"]),
        minutes=int(match["minute"]),
        seconds=int(match["second"]),
    )
    return start


def list_goes_scans(
    product: str,
    start: datetime,
    end: datetime,
    *,
    satellite: int,
    every_minutes: int = 15,
) -> list[tuple[datetime, S3Object]]:
    """List, but do not download, regularly sampled GOES granules."""

    if satellite not in GOES_BUCKETS:
        raise ValueError(f"unsupported GOES satellite: {satellite}")
    if not re.fullmatch(r"[A-Z0-9-]+", product):
        raise ValueError(f"invalid GOES product: {product!r}")
    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if end <= start:
        raise ValueError("GOES bounds must be ordered")
    if every_minutes < 1:
        raise ValueError("GOES sampling interval must be positive")
    bucket = GOES_BUCKETS[satellite]
    cursor = start.replace(minute=0, second=0, microsecond=0)
    candidates: dict[str, S3Object] = {}
    while cursor < end:
        prefix = f"{product}/{cursor:%Y}/{cursor.timetuple().tm_yday:03d}/{cursor:%H}/"
        for item in list_s3_objects(bucket, prefix):
            candidates[item.key] = item
        cursor += timedelta(hours=1)
    selected: list[tuple[datetime, S3Object]] = []
    next_allowed = start
    for item in sorted(candidates.values(), key=lambda value: goes_scan_start(value.key)):
        scan_start = goes_scan_start(item.key)
        if start <= scan_start < end and scan_start >= next_allowed:
            selected.append((scan_start, item))
            next_allowed = scan_start + timedelta(minutes=every_minutes)
    return selected



def download_goes(
    product: str,
    start: datetime,
    end: datetime,
    destination: Path,
    *,
    satellite: int = 19,
    every_minutes: int = 15,
    refresh: bool = False,
) -> list[DownloadedAsset]:
    selected = list_goes_scans(
        product, start, end, satellite=satellite, every_minutes=every_minutes,
    )
    assets = []
    for scan_start, item in selected:
        path = destination / f"goes{satellite}" / product / scan_start.strftime("%Y/%j/%H") / Path(item.key).name
        assets.append(
            download_s3_object(
                item,
                path,
                source=f"NOAA GOES-{satellite} NODD",
                metadata={
                    "satellite": satellite,
                    "product": product,
                    "scan_start": scan_start.isoformat(),
                    "availability": "s3_last_modified",
                },
                refresh=refresh,
            )
        )
    return assets


def download_nearby_stations(
    start: datetime,
    end: datetime,
    destination: Path,
    *,
    stations: dict[str, str] | None = None,
    refresh: bool = False,
) -> DownloadedAsset:
    stations = stations or CHICAGO_NEARBY_STATIONS
    start, end = start.astimezone(timezone.utc), end.astimezone(timezone.utc)
    if end <= start:
        raise ValueError("nearby-station bounds must be ordered")
    params: list[tuple[str, str | int]] = [
        *(("station", station) for station in stations),
        *(("network", network) for network in sorted(set(stations.values()))),
        ("data", "all"),
        ("year1", start.year), ("month1", start.month), ("day1", start.day),
        ("year2", end.year), ("month2", end.month), ("day2", end.day),
        ("tz", "Etc/UTC"), ("format", "onlycomma"), ("latlon", "yes"), ("elev", "yes"),
        ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", "1"), ("report_type", "3"), ("report_type", "4"),
    ]
    url = f"{IEM_ASOS}?{urlencode(params)}"
    expected = {station.upper() for station in stations}
    output = StringIO()
    if destination.exists() and destination.stat().st_size and _metadata_path(destination).exists() and not refresh:
        return DownloadedAsset(**json.loads(_metadata_path(destination).read_text(encoding="utf-8")))
    data, headers = _request(url)
    rows = []
    reader = csv.DictReader(StringIO(data.decode("utf-8", "replace")))
    for row in reader:
        try:
            valid = datetime.strptime(row["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except (KeyError, ValueError):
            continue
        station = str(row.get("station", "")).upper()
        if station not in expected:
            raise ValueError(f"unexpected nearby ASOS station in response: {station or '<missing>'}")
        if start <= valid < end:
            rows.append(row)
    if not rows:
        raise ValueError("IEM returned no nearby-station rows in the requested interval")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return store_asset(
        output.getvalue().encode("utf-8"),
        destination,
        source="IEM ASOS archive",
        url=url,
        upstream_last_modified=headers.get("Last-Modified"),
        upstream_etag=headers.get("ETag"),
        metadata={
            "start": start.isoformat(),
            "end": end.isoformat(),
            "stations": stations,
            "row_count": len(rows),
            "availability": "historical_archive_not_receipt_time",
        },
    )
