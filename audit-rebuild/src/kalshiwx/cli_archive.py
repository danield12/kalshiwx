"""Bounded, resumable raw NWS CLI product acquisition from IEM AFOS.

The bulk service is queried once per exact six-character PIL and target year,
through January 15 of the next year so December labels have their seven-day
contract-expiration proxy plus bounded archive-ingestion margin available.
Raw ZIP bytes, a validated entry index, and fetch provenance are retained.
No function in this module interprets temperatures or decides label eligibility.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from io import BytesIO
import hashlib
import json
from pathlib import Path
import re
from threading import Lock
import time
from typing import Callable
from urllib.parse import urlencode
import urllib.error
import urllib.request
from zipfile import BadZipFile, ZipFile

from .locations import Location


UTC = timezone.utc
IEM = "https://mesonet.agron.iastate.edu"
AFOS_BULK_POLICY = {
    "version": "iem_afos_exact_pil_year_v6",
    "endpoint": "/cgi-bin/afos/retrieve.py",
    "format": "zip",
    "request_granularity": "one exact PIL / center / target year",
    "start": "target-year January 1 00:00Z inclusive",
    "end": "next-year January 15 00:00Z exclusive (expiration + margin)",
    "limit": 9999,
    "order": "asc",
    "minimum_request_spacing_seconds": 1.0,
    "resume": "reuse only checksum-valid ZIP + index + provenance triplets",
    "maximum_zip_entries": 9999,
    "maximum_uncompressed_bytes": 128 * 1024 * 1024,
    "multi_segment_identity": (
        "preserve ETX-delimited revision count and optional outer WMO BBB; "
        "each segment is interpreted only by the pure final-label selector"
    ),
    "physical_zip_entries": (
        "preserve every physical ZipInfo by stable ordinal/header offset/raw "
        "hash; duplicate filenames or outer product IDs are never dictionary-"
        "collapsed; byte-identical repeats are semantic duplicates while differing "
        "bytes are internal-WMO-ordered revision candidates"
    ),
    "availability_clocks": (
        "outer ZIP filename time is archive entered_at; internal WMO/local "
        "segment clocks are preserved and resolved separately by the selector"
    ),
    "truncation": (
        "entry_count must be strictly below API limit; the January 15 end is "
        "archive-ingestion margin only, while the pure selector independently "
        "enforces the earlier contract-expiration proxy cutoff"
    ),
}
AFOS_CACHE_SCHEMA_VERSION = "kalshiwx_afos_bulk_cache_v6"
AFOS_INDEX_SCHEMA_VERSION = "kalshiwx_afos_product_index_v6"
_FILENAME = re.compile(r"^(?P<pil>[A-Z0-9]{4,6})_(?P<stamp>\d{12})\.txt$")
_WMO = re.compile(
    rb"(?m)^(?P<wmo>[A-Z]{4}\d{2})[ \t]+(?P<center>[A-Z]{4})"
    rb"[ \t]+(?P<stamp>\d{6})(?:[ \t]+(?P<bbb>[A-Z]{3}))?[ \t]*\r*$"
)


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as stream:
        stream.write(value)
        stream.flush()
    temporary.replace(path)


def _atomic_json(path: Path, value: object) -> None:
    _atomic_bytes(path, json.dumps(
        value, indent=2, sort_keys=True, ensure_ascii=False,
    ).encode("utf-8") + b"\n")


@dataclass(frozen=True, slots=True)
class CliArchiveIdentity:
    location: str
    source_station: str
    pil: str
    center: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"K[A-Z0-9]{3}", self.source_station):
            raise ValueError("CLI source station must be an exact four-character ID")
        if self.pil != "CLI" + self.source_station.removeprefix("K"):
            raise ValueError("CLI PIL must exactly match the dated source station")
        if not re.fullmatch(r"[A-Z]{4}", self.center):
            raise ValueError("CLI center must be an exact four-character CCCC")


def archive_identity_for(location: Location, target_date: date) -> CliArchiveIdentity:
    """Resolve the dated CLI station/PIL contract for one target date."""

    matches = []
    for source in location.cli_history:
        start = date.min if source.start_date is None else date.fromisoformat(source.start_date)
        end = date.max if source.end_date is None else date.fromisoformat(source.end_date)
        if start <= target_date <= end:
            matches.append(source)
    if len(matches) != 1:
        raise ValueError(
            f"CLI source history is not unique for {location.slug}/{target_date}"
        )
    station = matches[0].station_id.upper()
    return CliArchiveIdentity(
        location=location.slug,
        source_station=station,
        pil="CLI" + station.removeprefix("K"),
        center=(location.wfo if len(location.wfo) == 4 else "K" + location.wfo).upper(),
    )


def bulk_request(identity: CliArchiveIdentity, year: int, base_url: str = IEM) -> dict[str, object]:
    if not 1980 <= year <= 9998:
        raise ValueError("AFOS target year is outside the supported range")
    start = f"{year:04d}-01-01T00:00Z"
    end = f"{year + 1:04d}-01-15T00:00Z"
    parameters = {
        "pil": identity.pil,
        "center": identity.center,
        "fmt": "zip",
        "sdate": start,
        "edate": end,
        "limit": 9999,
        "order": "asc",
    }
    return {
        "url": f"{base_url.rstrip('/')}{AFOS_BULK_POLICY['endpoint']}?{urlencode(parameters)}",
        "parameters": parameters,
        "target_year": year,
        "window_start": start,
        "window_end_exclusive": end,
    }


def index_zip(
    value: bytes, identity: CliArchiveIdentity, year: int,
    base_url: str = IEM,
) -> dict[str, object]:
    """Validate and index a raw bulk ZIP without deciding label eligibility."""

    request = bulk_request(identity, year, base_url)
    try:
        archive = ZipFile(BytesIO(value))
    except BadZipFile as error:
        raise ValueError("AFOS response is not a valid ZIP archive") from error
    entries = []
    total_bytes = 0
    infos = archive.infolist()
    if not infos or len(infos) >= int(AFOS_BULK_POLICY["maximum_zip_entries"]):
        raise ValueError("AFOS ZIP entry count is empty or reaches the API limit")
    for ordinal, info in enumerate(infos):
        if info.is_dir() or "/" in info.filename or "\\" in info.filename:
            raise ValueError(f"AFOS ZIP contains an unsafe entry: {info.filename}")
        match = _FILENAME.fullmatch(info.filename)
        if match is None or match.group("pil") != identity.pil:
            raise ValueError(f"AFOS ZIP filename identity differs: {info.filename}")
        total_bytes += info.file_size
        if total_bytes > int(AFOS_BULK_POLICY["maximum_uncompressed_bytes"]):
            raise ValueError("AFOS ZIP exceeds the frozen uncompressed size limit")
        raw = archive.read(info)
        if len(raw) != info.file_size or not raw.strip():
            raise ValueError(f"AFOS ZIP entry is empty/truncated: {info.filename}")
        header = _WMO.search(raw)
        if header is None:
            raise ValueError(f"AFOS product has no valid WMO header: {info.filename}")
        center = header.group("center").decode("ascii")
        if center != identity.center:
            raise ValueError(
                f"AFOS product center differs: {center} != {identity.center}"
            )
        if not re.search(
            rb"(?m)^" + re.escape(identity.pil.encode("ascii")) + rb"[ \t]*\r*$",
            raw,
        ):
            raise ValueError(f"AFOS product PIL differs: {info.filename}")
        entered_at = datetime.strptime(
            match.group("stamp"), "%Y%m%d%H%M",
        ).replace(tzinfo=UTC)
        if not (
            datetime(year, 1, 1, tzinfo=UTC)
            <= entered_at
            < datetime(year + 1, 1, 15, tzinfo=UTC)
        ):
            raise ValueError(f"AFOS entry lies outside request window: {info.filename}")
        wmo = header.group("wmo").decode("ascii")
        bbb = header.group("bbb")
        correction = None if bbb is None else bbb.decode("ascii")
        product_id = f"{match.group('stamp')}-{center}-{wmo}-{identity.pil}"
        if correction is not None:
            product_id += f"-{correction}"
        raw_sha256 = _sha256(raw)
        physical_entry_id = _sha256(_canonical({
            "zip_ordinal": ordinal,
            "header_offset": info.header_offset,
            "entry_name": info.filename,
            "raw_sha256": raw_sha256,
        }))
        entries.append({
            "zip_ordinal": ordinal,
            "header_offset": info.header_offset,
            "entry_name": info.filename,
            "physical_entry_id": physical_entry_id,
            "zip_crc32": info.CRC,
            "compressed_byte_count": info.compress_size,
            "product_id": product_id,
            "entered_at": entered_at.isoformat().replace("+00:00", "Z"),
            "pil": identity.pil,
            "center": center,
            "wmo": wmo,
            "outer_wmo_ddhhmm": header.group("stamp").decode("ascii"),
            "outer_wmo_bbb": correction,
            "archive_count": len([
                segment for segment in raw.split(b"\x03") if segment.strip()
            ]),
            "byte_count": len(raw),
            "sha256": raw_sha256,
        })
    by_name: dict[str, list[dict[str, object]]] = {}
    by_product: dict[str, list[dict[str, object]]] = {}
    for entry in entries:
        by_name.setdefault(str(entry["entry_name"]), []).append(entry)
        by_product.setdefault(str(entry["product_id"]), []).append(entry)
    for entry in entries:
        name_group = by_name[str(entry["entry_name"])]
        product_group = by_product[str(entry["product_id"])]
        hashes = {str(item["sha256"]) for item in product_group}
        entry.update({
            "duplicate_filename_count": len(name_group),
            "duplicate_product_id_count": len(product_group),
            "duplicate_product_content": (
                "unique" if len(product_group) == 1
                else "identical" if len(hashes) == 1 else "conflicting"
            ),
        })
    return {
        "schema_version": AFOS_INDEX_SCHEMA_VERSION,
        "policy": AFOS_BULK_POLICY,
        "identity": asdict(identity),
        "request": request,
        "zip_byte_count": len(value),
        "zip_sha256": _sha256(value),
        "entry_count": len(entries),
        "uncompressed_byte_count": total_bytes,
        "entries": entries,
        "entries_sha256": _sha256(_canonical(entries)),
    }


class AfosBulkClient:
    """Paced, bounded AFOS downloader with an injectable transport for tests."""

    def __init__(
        self,
        base_url: str = IEM,
        timeout: int = 60,
        *,
        transport: Callable[[str], bytes] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.transport = transport
        self._lock = Lock()
        self._last_request = 0.0

    def _download(self, url: str) -> bytes:
        with self._lock:
            elapsed = time.monotonic() - self._last_request
            delay = float(AFOS_BULK_POLICY["minimum_request_spacing_seconds"]) - elapsed
            if self._last_request and delay > 0:
                time.sleep(delay)
            try:
                if self.transport is not None:
                    return self.transport(url)
                request = urllib.request.Request(
                    url, headers={"User-Agent": "kalshiwx/0.1"},
                )
                for attempt in range(8):
                    try:
                        with urllib.request.urlopen(request, timeout=self.timeout) as response:
                            return response.read()
                    except urllib.error.HTTPError as error:
                        if error.code not in {429, 500, 502, 503, 504} or attempt == 7:
                            raise
                        time.sleep(max(1, min(30, 2**attempt)))
                    except (urllib.error.URLError, TimeoutError, ConnectionError):
                        if attempt == 7:
                            raise
                        time.sleep(max(1, min(30, 2**attempt)))
                raise RuntimeError(f"failed to download {url}")
            finally:
                self._last_request = time.monotonic()

    def cache_year(
        self, identity: CliArchiveIdentity, year: int, cache_root: Path,
    ) -> tuple[Path, Path, Path, dict[str, object]]:
        request = bulk_request(identity, year, self.base_url)
        window_end = datetime.fromisoformat(
            str(request["window_end_exclusive"]).replace("Z", "+00:00")
        ).astimezone(UTC)
        if datetime.now(UTC) < window_end:
            raise RuntimeError(
                "AFOS bulk request window is not checksum-complete yet: "
                f"{request['window_end_exclusive']}"
            )
        root = Path(cache_root) / identity.pil / str(year)
        zip_path = root / "products.zip"
        index_path = root / "index.json"
        provenance_path = root / "provenance.json"
        existence = tuple(
            path.is_file() for path in (zip_path, index_path, provenance_path)
        )
        if any(existence) and not all(existence):
            raise RuntimeError(f"partial AFOS cache triplet: {root}")
        if all(existence):
            index = json.loads(index_path.read_text(encoding="utf-8"))
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            value = zip_path.read_bytes()
            rebuilt = index_zip(value, identity, year, self.base_url)
            try:
                fetched_at = datetime.fromisoformat(
                    str(provenance.get("fetched_at", "")).replace("Z", "+00:00")
                ).astimezone(UTC)
            except (TypeError, ValueError) as error:
                raise RuntimeError(
                    f"cached AFOS fetch timestamp differs: {root}"
                ) from error
            if (
                index != rebuilt
                or provenance.get("schema_version") != AFOS_CACHE_SCHEMA_VERSION
                or provenance.get("policy") != AFOS_BULK_POLICY
                or provenance.get("identity") != asdict(identity)
                or provenance.get("request") != bulk_request(
                    identity, year, self.base_url,
                )
                or provenance.get("index_sha256") != _sha256_file(index_path)
                or provenance.get("zip_sha256") != rebuilt["zip_sha256"]
                or provenance.get("zip_byte_count") != rebuilt["zip_byte_count"]
                or fetched_at < window_end
                or fetched_at.isoformat().replace("+00:00", "Z")
                != provenance.get("fetched_at")
            ):
                raise RuntimeError(f"cached AFOS identity/checksum differs: {root}")
            return zip_path, index_path, provenance_path, rebuilt
        value = self._download(str(request["url"]))
        index = index_zip(value, identity, year, self.base_url)
        _atomic_bytes(zip_path, value)
        _atomic_json(index_path, index)
        provenance = {
            "schema_version": AFOS_CACHE_SCHEMA_VERSION,
            "policy": AFOS_BULK_POLICY,
            "identity": asdict(identity),
            "request": request,
            "fetched_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "zip_path": str(zip_path),
            "zip_byte_count": len(value),
            "zip_sha256": _sha256(value),
            "index_path": str(index_path),
            "index_byte_count": index_path.stat().st_size,
            "index_sha256": _sha256_file(index_path),
        }
        _atomic_json(provenance_path, provenance)
        return zip_path, index_path, provenance_path, index


def load_products(zip_path: Path, index: dict[str, object]) -> list[dict[str, object]]:
    """Load index-verified raw products for the pure selector."""

    if (
        index.get("schema_version") != AFOS_INDEX_SCHEMA_VERSION
        or index.get("policy") != AFOS_BULK_POLICY
        or not isinstance(index.get("identity"), dict)
        or not isinstance(index.get("request"), dict)
        or not isinstance(index.get("entries"), list)
        or hashlib.sha256(_canonical(index.get("entries"))).hexdigest()
        != index.get("entries_sha256")
        or int(index.get("entry_count", -1)) != len(index.get("entries", ()))
    ):
        raise RuntimeError(f"AFOS index identity/checksum differs: {zip_path}")
    value = Path(zip_path).read_bytes()
    if (
        len(value) != int(index.get("zip_byte_count", -1))
        or _sha256(value) != index.get("zip_sha256")
    ):
        raise RuntimeError(f"AFOS ZIP changed after indexing: {zip_path}")
    with ZipFile(BytesIO(value)) as archive:
        infos = archive.infolist()
        records = index.get("entries", ())
        if len(infos) != len(records):
            raise RuntimeError(f"AFOS ZIP entries differ from index: {zip_path}")
        products = []
        for ordinal, (info, record) in enumerate(zip(infos, records, strict=True)):
            if not isinstance(record, dict):
                raise RuntimeError(f"AFOS physical entry is malformed: {zip_path}")
            raw = archive.read(info)
            raw_sha256 = _sha256(raw)
            physical_entry_id = _sha256(_canonical({
                "zip_ordinal": ordinal,
                "header_offset": info.header_offset,
                "entry_name": info.filename,
                "raw_sha256": raw_sha256,
            }))
            if (
                record.get("zip_ordinal") != ordinal
                or record.get("header_offset") != info.header_offset
                or record.get("entry_name") != info.filename
                or record.get("physical_entry_id") != physical_entry_id
                or record.get("zip_crc32") != info.CRC
                or record.get("compressed_byte_count") != info.compress_size
                or len(raw) != int(record["byte_count"])
                or raw_sha256 != record["sha256"]
            ):
                raise RuntimeError(
                    f"AFOS product changed after indexing: {info.filename}#{ordinal}"
                )
            products.append({**record, "raw": raw})
    by_name: dict[str, list[dict[str, object]]] = {}
    by_product: dict[str, list[dict[str, object]]] = {}
    for record in products:
        by_name.setdefault(str(record["entry_name"]), []).append(record)
        by_product.setdefault(str(record["product_id"]), []).append(record)
    for record in products:
        name_group = by_name[str(record["entry_name"])]
        product_group = by_product[str(record["product_id"])]
        hashes = {str(item["sha256"]) for item in product_group}
        expected_content = (
            "unique" if len(product_group) == 1
            else "identical" if len(hashes) == 1 else "conflicting"
        )
        if (
            record.get("duplicate_filename_count") != len(name_group)
            or record.get("duplicate_product_id_count") != len(product_group)
            or record.get("duplicate_product_content") != expected_content
        ):
            raise RuntimeError(
                "AFOS physical duplicate classification differs from ZIP bytes: "
                f"{record['entry_name']}#{record['zip_ordinal']}"
            )
    return products


def load_selector_products(zip_path: Path, index: dict[str, object]):
    """Build the selector's typed inputs through one canonical field adapter."""

    from .final_cli_labels import product_from_afos_strict

    products = []
    for record in load_products(zip_path, index):
        raw = record["raw"]
        products.append(product_from_afos_strict(
            {
                "product_id": record["product_id"],
                "entered": record["entered_at"],
                "pil": record["pil"],
                "cccc": record["center"],
                "count": record["archive_count"],
            },
            raw,
            source_url=str(index["request"]["url"]),
            expected_raw_sha256=str(record["sha256"]),
            expected_byte_count=int(record["byte_count"]),
            physical_entry_id=str(record["physical_entry_id"]),
            zip_ordinal=int(record["zip_ordinal"]),
            header_offset=int(record["header_offset"]),
            entry_name=str(record["entry_name"]),
            zip_crc32=int(record["zip_crc32"]),
            compressed_byte_count=int(record["compressed_byte_count"]),
        ))
    return tuple(products)


__all__ = [
    "AFOS_BULK_POLICY", "AFOS_CACHE_SCHEMA_VERSION",
    "AFOS_INDEX_SCHEMA_VERSION", "AfosBulkClient", "CliArchiveIdentity",
    "archive_identity_for", "bulk_request", "index_zip", "load_products",
    "load_selector_products",
]
