"""Deterministic, point-in-time NWS CLI label selection.

This module is intentionally pure: callers supply AFOS metadata and raw product
bytes, and no function performs I/O or a network request.  Availability is the
conservative maximum of archive ``entered``, the resolved per-segment WMO issue
time, and a parseable local issue line.  This prevents a later ETX revision
stored under an earlier outer archive ID from being backdated.

The selector preserves the complete supplied post-day revision timeline.  A
stable chain uses its latest segment; any value-changing chain is quarantined
unless a separate, explicit contract-version policy resolves it.  Issuance
timing alone does not prove which revision an exchange ultimately used.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import re
from typing import Literal, Mapping, Sequence
from zoneinfo import ZoneInfo

from .chicago_features import site_settlement_window
from .locations import LOCATIONS, Location, get_location


UTC = timezone.utc
SELECTOR_SCHEMA_VERSION = "kalshiwx_final_cli_labels_v7"
# v8: heading-site patterns corrected against the measured archive
# vocabulary — every CLIDCA product reads "WASHINGTON NATIONAL DC" (v7
# matched zero DC products in six years), 27% of CLIDFW products use
# "DALLAS FORT WORTH" without the slash, and some CLIPHX products carry a
# double space before "AZ".  Mis-filed foreign summaries (Yuma in CLIPHX,
# Intercontinental in the Hobby feed) remain correctly rejected.
SELECTOR_POLICY_ID = "nws_cli_physical_afos_expiration_chain_v8"
CONTRACT_POLICY_ID = "NWS_CLI_KALSHI_MAX_EXPIRATION_PROXY_V1"
DEFAULT_QUERY_WINDOW_ID = (
    "caller_supplied_checksum_complete_set_all_exact_target_revisions_v1"
)

# This is an intentionally reviewed policy table rather than ``"K" + wfo``.
# A change in locations.py therefore cannot silently change historical labels.
EXPECTED_CCCC_BY_LOCATION: Mapping[str, str] = {
    "atlanta": "KFFC",
    "austin": "KEWX",
    "boston": "KBOX",
    "chicago": "KLOT",
    "dallas": "KFWD",
    "dc": "KLWX",
    "denver": "KBOU",
    "houston": "KHGX",
    "las-vegas": "KVEF",
    "los-angeles": "KLOX",
    "miami": "KMFL",
    "minneapolis": "KMPX",
    "new-orleans": "KLIX",
    "new-york": "KOKX",
    "oklahoma-city": "KOUN",
    "philadelphia": "KPHI",
    "phoenix": "KPSR",
    "san-antonio": "KEWX",
    "san-francisco": "KMTR",
    "seattle": "KSEW",
}

LaneName = Literal["high", "low"]
LaneStatus = Literal[
    "numeric", "missing", "conflict", "revision_conflict", "absent"
]
SelectionStatus = Literal[
    "selected",
    "partial",
    "quarantined_absent",
    "quarantined_missing",
    "quarantined_conflict",
    "quarantined_revision_conflict",
]

_PRODUCT_ID_RE = re.compile(
    r"^(?P<timestamp>\d{12})-(?P<cccc>[A-Z0-9]{4})-"
    r"(?P<ttaaii>[A-Z0-9]{6})-(?P<pil>[A-Z0-9]{6})"
    r"(?:-(?P<bbb>[A-Z0-9]{3}))?$"
)
_WMO_RE = re.compile(
    r"^(?P<ttaaii>[A-Z0-9]{6})\s+(?P<cccc>[A-Z0-9]{4})\s+"
    r"(?P<ddhhmm>\d{6})(?:\s+(?P<bbb>[A-Z0-9]{3}))?\s*$"
)
_HEADING_RE = re.compile(
    r"\.\.\.THE\s+(?P<site>.+?)\s+CLIMATE SUMMARY FOR\s+"
    r"(?:THE MONTH OF\s+)?(?P<month>[A-Z]+)\s+"
    r"(?P<day>\d{1,2})\s+(?P<year>\d{4})\b",
    re.IGNORECASE,
)
_VALID_AS_OF_RE = re.compile(
    r"^\s*VALID\b.*\bAS OF\b.*$", re.IGNORECASE | re.MULTILINE
)
_LOCAL_ISSUE_RE = re.compile(
    r"^\s*(?P<hhmm>\d{3,4})\s+(?P<ampm>[AP]M)\s+"
    r"(?P<zone>[A-Z]{3,4})\s+(?:MON|TUE|WED|THU|FRI|SAT|SUN)\s+"
    r"(?P<month>[A-Z]{3})\s+(?P<day>\d{1,2})\s+(?P<year>\d{4})\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_ZONE_OFFSETS = {
    "EST": -5, "EDT": -4,
    "CST": -6, "CDT": -5,
    "MST": -7, "MDT": -6,
    "PST": -8, "PDT": -7,
    "AKST": -9, "AKDT": -8,
}
_SHORT_MONTHS = {
    name: number
    for number, name in enumerate(
        "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1
    )
}
EXPECTED_HEADING_SITE_BY_LOCATION: Mapping[str, re.Pattern[str]] = {
    "atlanta": re.compile(r"ATLANTA", re.IGNORECASE),
    "austin": re.compile(r"AUSTIN(?: BERGSTROM| CAMP MABRY)?(?: TX)?", re.IGNORECASE),
    "boston": re.compile(r"BOSTON(?: MA)?", re.IGNORECASE),
    "chicago": re.compile(r"CHICAGO[- ]MIDWAY(?: AIRPORT)?(?: IL)?", re.IGNORECASE),
    "dallas": re.compile(r"DALLAS[/ ]FORT WORTH(?: TX)?", re.IGNORECASE),
    "dc": re.compile(
        r"(?:WASHINGTON NATIONAL|REAGAN NATIONAL)(?: DC| VA)?", re.IGNORECASE
    ),
    "denver": re.compile(r"DENVER(?: CO)?", re.IGNORECASE),
    "houston": re.compile(r"HOUSTON/HOBBY AIRPORT(?: TX)?", re.IGNORECASE),
    "las-vegas": re.compile(r"LAS VEGAS(?: NV)?", re.IGNORECASE),
    "los-angeles": re.compile(
        r"(?:LOS ANGELES AIRPORT|LOS ANGELES INTL AIRPORT(?: CA)?)", re.IGNORECASE
    ),
    "miami": re.compile(r"MIAMI(?: FL)?", re.IGNORECASE),
    "minneapolis": re.compile(r"TWIN CITIES(?: MN)?", re.IGNORECASE),
    "new-orleans": re.compile(r"NEW ORLEANS", re.IGNORECASE),
    "new-york": re.compile(r"(?:CENTRAL PARK|NEW YORK CITY)(?: NY)?", re.IGNORECASE),
    "oklahoma-city": re.compile(r"OKLAHOMA CITY", re.IGNORECASE),
    "philadelphia": re.compile(r"PHILADELPHIA(?: PA)?", re.IGNORECASE),
    "phoenix": re.compile(r"PHOENIX(?:\s+AZ)?", re.IGNORECASE),
    "san-antonio": re.compile(r"SAN ANTONIO(?: TX)?", re.IGNORECASE),
    "san-francisco": re.compile(r"SAN FRANCISCO AIRPORT", re.IGNORECASE),
    "seattle": re.compile(r"SEATTLE-TACOMA(?: WA)? AIRPORT", re.IGNORECASE),
}
_MONTHS = {
    name: number
    for number, name in enumerate(
        "JANUARY FEBRUARY MARCH APRIL MAY JUNE JULY AUGUST SEPTEMBER "
        "OCTOBER NOVEMBER DECEMBER".split(),
        1,
    )
}


class CliProductValidationError(ValueError):
    """Raised when AFOS metadata cannot safely identify supplied raw bytes."""


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _as_utc(value: datetime | str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise CliProductValidationError(
                f"invalid AFOS entered timestamp: {value!r}"
            ) from exc
    if value.tzinfo is None or value.utcoffset() is None:
        raise CliProductValidationError("AFOS entered timestamp must be timezone-aware")
    return value.astimezone(UTC)


def _iso_z(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class CliLabelIdentity:
    """Frozen site/date identity required for one historical CLI label."""

    location_slug: str
    target_date: date
    station_id: str
    pil: str
    cccc: str
    settlement_end: datetime
    revision_cutoff: datetime
    contract_policy_id: str
    source_start_date: date | None = None
    source_end_date: date | None = None

    def __post_init__(self) -> None:
        expected_pil = f"CLI{self.station_id.removeprefix('K')}"
        if not re.fullmatch(r"K[A-Z0-9]{3}", self.station_id):
            raise ValueError(f"invalid CLI station ID: {self.station_id!r}")
        if self.pil != expected_pil:
            raise ValueError(
                f"PIL {self.pil!r} does not exactly match station "
                f"{self.station_id!r} ({expected_pil})"
            )
        if not re.fullmatch(r"K[A-Z0-9]{3}", self.cccc):
            raise ValueError(f"invalid issuing CCCC: {self.cccc!r}")
        if self.settlement_end.tzinfo is None or self.settlement_end.utcoffset() is None:
            raise ValueError("settlement_end must be timezone-aware")
        object.__setattr__(self, "settlement_end", self.settlement_end.astimezone(UTC))
        if self.revision_cutoff.tzinfo is None or self.revision_cutoff.utcoffset() is None:
            raise ValueError("revision_cutoff must be timezone-aware")
        object.__setattr__(self, "revision_cutoff", self.revision_cutoff.astimezone(UTC))
        if self.revision_cutoff < self.settlement_end:
            raise ValueError("revision_cutoff cannot precede settlement_end")
        if self.contract_policy_id != CONTRACT_POLICY_ID:
            raise ValueError("unknown CLI contract cutoff policy")
        if self.source_start_date and self.target_date < self.source_start_date:
            raise ValueError("target date precedes CLI source regime")
        if self.source_end_date and self.target_date > self.source_end_date:
            raise ValueError("target date follows CLI source regime")

    @property
    def key(self) -> tuple[str, date]:
        return self.location_slug, self.target_date


def identity_for(location: Location | str, target_date: date) -> CliLabelIdentity:
    """Resolve the unique dated station/PIL/issuing-office identity.

    Notably, New Orleans resolves to ``KNEW``/``CLINEW`` through 2022-09-30
    and ``KMSY``/``CLIMSY`` from 2022-10-01.
    """

    if isinstance(location, str):
        location = get_location(location)
    sources = []
    for source in location.cli_history:
        start = date.fromisoformat(source.start_date) if source.start_date else None
        end = date.fromisoformat(source.end_date) if source.end_date else None
        if (start is None or target_date >= start) and (end is None or target_date <= end):
            sources.append((source, start, end))
    if len(sources) != 1:
        raise ValueError(
            f"expected one CLI source for {location.slug} on {target_date}, "
            f"found {len(sources)}"
        )
    cccc = EXPECTED_CCCC_BY_LOCATION.get(location.slug)
    if cccc is None:
        raise ValueError(f"no reviewed CCCC policy for {location.slug!r}")
    # Fail closed if the mutable location catalog and reviewed table diverge.
    if f"K{location.wfo}" != cccc:
        raise ValueError(
            f"reviewed CCCC {cccc} conflicts with location WFO {location.wfo}"
        )
    source, start, end = sources[0]
    _, settlement_end = site_settlement_window(target_date, location.slug)
    revision_cutoff = datetime.combine(
        target_date + timedelta(days=7), datetime.min.time().replace(hour=10),
        tzinfo=ZoneInfo("America/New_York"),
    ).astimezone(UTC)
    return CliLabelIdentity(
        location_slug=location.slug,
        target_date=target_date,
        station_id=source.station_id,
        pil=f"CLI{source.station_id.removeprefix('K')}",
        cccc=cccc,
        settlement_end=settlement_end,
        revision_cutoff=revision_cutoff,
        contract_policy_id=CONTRACT_POLICY_ID,
        source_start_date=start,
        source_end_date=end,
    )


@dataclass(frozen=True)
class CliProductInput:
    """One AFOS archive row and its exact ``nolimit=true`` response bytes."""

    product_id: str
    entered_at: datetime | str
    pil: str
    cccc: str
    raw_bytes: bytes
    archive_count: int | None = None
    source_url: str | None = None
    expected_raw_sha256: str | None = None
    expected_byte_count: int | None = None
    physical_entry_id: str | None = None
    zip_ordinal: int | None = None
    header_offset: int | None = None
    entry_name: str | None = None
    zip_crc32: int | None = None
    compressed_byte_count: int | None = None

    def __post_init__(self) -> None:
        match = _PRODUCT_ID_RE.fullmatch(self.product_id)
        if match is None:
            raise CliProductValidationError(
                f"invalid IEM product ID: {self.product_id!r}"
            )
        entered_at = _as_utc(self.entered_at)
        product_time = datetime.strptime(
            match.group("timestamp"), "%Y%m%d%H%M"
        ).replace(tzinfo=UTC)
        if entered_at != product_time:
            raise CliProductValidationError(
                f"metadata/product timestamp mismatch for {self.product_id}: "
                f"{_iso_z(entered_at)} != {_iso_z(product_time)}"
            )
        if self.pil != match.group("pil"):
            raise CliProductValidationError(
                f"metadata PIL {self.pil!r} disagrees with {self.product_id}"
            )
        if self.cccc != match.group("cccc"):
            raise CliProductValidationError(
                f"metadata CCCC {self.cccc!r} disagrees with {self.product_id}"
            )
        if not isinstance(self.raw_bytes, bytes):
            raise TypeError("raw_bytes must be bytes")
        if self.archive_count is not None:
            if type(self.archive_count) is not int or self.archive_count < 1:
                raise CliProductValidationError(
                    "archive_count must be a positive JSON integer"
                )
        raw_sha256 = _sha256(self.raw_bytes)
        if self.expected_raw_sha256 is not None:
            if self.expected_raw_sha256.lower() != raw_sha256:
                raise CliProductValidationError(
                    f"raw SHA-256 mismatch for {self.product_id}"
                )
        if self.expected_byte_count is not None:
            if type(self.expected_byte_count) is not int:
                raise CliProductValidationError(
                    "expected_byte_count must be a JSON integer"
                )
            if self.expected_byte_count != len(self.raw_bytes):
                raise CliProductValidationError(
                    f"raw byte-count mismatch for {self.product_id}"
                )
        physical = (
            self.physical_entry_id, self.zip_ordinal, self.header_offset,
            self.entry_name, self.zip_crc32, self.compressed_byte_count,
        )
        if any(value is not None for value in physical):
            if any(value is None for value in physical):
                raise CliProductValidationError(
                    "physical AFOS ZIP provenance must be complete"
                )
            if (
                not re.fullmatch(r"[0-9a-f]{64}", str(self.physical_entry_id))
                or type(self.zip_ordinal) is not int or self.zip_ordinal < 0
                or type(self.header_offset) is not int or self.header_offset < 0
                or type(self.entry_name) is not str
                or type(self.zip_crc32) is not int or not 0 <= self.zip_crc32 <= 0xFFFFFFFF
                or type(self.compressed_byte_count) is not int
                or self.compressed_byte_count < 1
            ):
                raise CliProductValidationError(
                    "physical AFOS ZIP provenance is malformed"
                )
            entry_match = re.fullmatch(
                r"(?P<pil>[A-Z0-9]{4,6})_(?P<stamp>\d{12})\.txt",
                self.entry_name,
            )
            if (
                entry_match is None
                or entry_match.group("pil") != self.pil
                or entry_match.group("stamp") != match.group("timestamp")
            ):
                raise CliProductValidationError(
                    "physical AFOS entry name disagrees with product identity"
                )
            expected_physical_id = _sha256(json.dumps({
                "zip_ordinal": self.zip_ordinal,
                "header_offset": self.header_offset,
                "entry_name": self.entry_name,
                "raw_sha256": raw_sha256,
            }, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
                "utf-8"
            ))
            if self.physical_entry_id != expected_physical_id:
                raise CliProductValidationError(
                    "physical AFOS entry identity hash differs"
                )
        object.__setattr__(self, "entered_at", entered_at)

    @property
    def raw_sha256(self) -> str:
        return _sha256(self.raw_bytes)


def product_from_afos(
    metadata: Mapping[str, object],
    raw_bytes: bytes,
    *,
    source_url: str | None = None,
    expected_raw_sha256: str | None = None,
    expected_byte_count: int | None = None,
    physical_entry_id: str | None = None,
    zip_ordinal: int | None = None,
    header_offset: int | None = None,
    entry_name: str | None = None,
    zip_crc32: int | None = None,
    compressed_byte_count: int | None = None,
) -> CliProductInput:
    """Construct and validate a product from an IEM AFOS metadata row."""

    try:
        product_id = str(metadata["product_id"])
        entered_at = metadata["entered"]
        pil = str(metadata["pil"])
        cccc = str(metadata["cccc"])
    except KeyError as exc:
        raise CliProductValidationError(
            f"AFOS metadata is missing {exc.args[0]!r}"
        ) from exc
    count_value = metadata.get("count")
    if count_value is not None and type(count_value) is not int:
        raise CliProductValidationError("AFOS count must be a JSON integer")
    archive_count = count_value
    resolved_url = source_url
    if resolved_url is None:
        candidate = metadata.get("text_link") or metadata.get("link")
        resolved_url = None if candidate is None else str(candidate)
    return CliProductInput(
        product_id=product_id,
        entered_at=entered_at,  # type: ignore[arg-type]
        pil=pil,
        cccc=cccc,
        raw_bytes=raw_bytes,
        archive_count=archive_count,
        source_url=resolved_url,
        expected_raw_sha256=expected_raw_sha256,
        expected_byte_count=expected_byte_count,
        physical_entry_id=physical_entry_id,
        zip_ordinal=zip_ordinal,
        header_offset=header_offset,
        entry_name=entry_name,
        zip_crc32=zip_crc32,
        compressed_byte_count=compressed_byte_count,
    )


def product_from_afos_strict(
    metadata: Mapping[str, object],
    raw_bytes: bytes,
    *,
    source_url: str,
    expected_raw_sha256: str,
    expected_byte_count: int,
    physical_entry_id: str | None = None,
    zip_ordinal: int | None = None,
    header_offset: int | None = None,
    entry_name: str | None = None,
    zip_crc32: int | None = None,
    compressed_byte_count: int | None = None,
) -> CliProductInput:
    """Production adapter boundary requiring checksum-complete provenance."""

    if "count" not in metadata:
        raise CliProductValidationError("production AFOS metadata requires count")
    if not source_url:
        raise CliProductValidationError("production AFOS product requires source_url")
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_raw_sha256):
        raise CliProductValidationError(
            "production AFOS product requires a 64-character raw SHA-256"
        )
    if type(expected_byte_count) is not int or expected_byte_count < 1:
        raise CliProductValidationError(
            "production AFOS product requires a positive integer byte count"
        )
    if any(value is None for value in (
        physical_entry_id, zip_ordinal, header_offset, entry_name, zip_crc32,
        compressed_byte_count,
    )):
        raise CliProductValidationError(
            "production AFOS product requires complete physical ZIP provenance"
        )
    return product_from_afos(
        metadata,
        raw_bytes,
        source_url=source_url,
        expected_raw_sha256=expected_raw_sha256,
        expected_byte_count=expected_byte_count,
        physical_entry_id=physical_entry_id,
        zip_ordinal=zip_ordinal,
        header_offset=header_offset,
        entry_name=entry_name,
        zip_crc32=zip_crc32,
        compressed_byte_count=compressed_byte_count,
    )


@dataclass(frozen=True)
class ParsedCliSegment:
    product_id: str
    archive_entered_at: datetime
    available_at: datetime | None
    pil: str
    cccc: str
    ttaaii: str
    correction: str | None
    segment_index: int
    archive_count: int
    source_url: str | None
    raw_byte_count: int
    raw_sha256: str
    product_id_sha256: str
    physical_entry_id: str | None
    zip_ordinal: int | None
    header_offset: int | None
    entry_name: str | None
    zip_crc32: int | None
    compressed_byte_count: int | None
    segment_byte_count: int
    segment_sha256: str
    wmo_header: str | None
    wmo_ddhhmm: str | None
    wmo_issued_at: datetime | None
    local_issue_at: datetime | None
    local_issue_date: date | None
    awips_id: str | None
    heading_date: date | None
    heading_site: str | None
    temperature_period: str | None
    inferred_target_date: date | None
    has_valid_as_of: bool
    high_f: int | None
    low_f: int | None
    rejection_reasons: tuple[str, ...]

    @property
    def is_full_day_report(self) -> bool:
        return not self.rejection_reasons


@dataclass(frozen=True)
class CliSegmentEvidence:
    product_id: str
    product_id_sha256: str
    correction: str | None
    archive_entered_at: datetime
    available_at: datetime | None
    segment_index: int
    raw_byte_count: int
    raw_sha256: str
    physical_entry_id: str | None
    zip_ordinal: int | None
    header_offset: int | None
    entry_name: str | None
    zip_crc32: int | None
    compressed_byte_count: int | None
    segment_byte_count: int
    segment_sha256: str
    source_url: str | None
    wmo_header: str | None
    heading_date: date | None
    high_f: int | None
    low_f: int | None


@dataclass(frozen=True)
class CliCandidateAudit:
    product_id: str
    archive_entered_at: datetime
    available_at: datetime | None
    pil: str
    cccc: str
    correction: str | None
    segment_index: int
    raw_byte_count: int
    raw_sha256: str
    physical_entry_id: str | None
    zip_ordinal: int | None
    header_offset: int | None
    entry_name: str | None
    zip_crc32: int | None
    compressed_byte_count: int | None
    segment_byte_count: int
    segment_sha256: str
    source_url: str | None
    heading_date: date | None
    heading_site: str | None
    inferred_target_date: date | None
    high_f: int | None
    low_f: int | None
    disposition: str
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class CliLaneSelection:
    lane: LaneName
    status: LaneStatus
    value_f: int | None
    available_at: datetime | None
    observed_numeric_values: tuple[int, ...]
    evidence: tuple[CliSegmentEvidence, ...]


@dataclass(frozen=True)
class FinalCliSelection:
    identity: CliLabelIdentity
    status: SelectionStatus
    high: CliLaneSelection
    low: CliLaneSelection
    available_at: datetime | None
    selected_product_ids: tuple[str, ...]
    selected_product_id_sha256: tuple[str, ...]
    selected_raw_sha256: tuple[str, ...]
    selected_segment_sha256: tuple[str, ...]
    selected_segments: tuple[CliSegmentEvidence, ...]
    revision_timeline: tuple[CliSegmentEvidence, ...]
    candidate_audit: tuple[CliCandidateAudit, ...]
    selector_schema_version: str = SELECTOR_SCHEMA_VERSION
    selector_policy_id: str = SELECTOR_POLICY_ID
    query_window_id: str = DEFAULT_QUERY_WINDOW_ID

    @property
    def policy_sha256(self) -> str:
        identity = (
            f"{self.selector_schema_version}\0{self.selector_policy_id}\0"
            f"{self.query_window_id}\0{self.identity.contract_policy_id}\0"
            f"{_iso_z(self.identity.revision_cutoff)}"
        ).encode("utf-8")
        return _sha256(identity)

    @property
    def query_window_sha256(self) -> str:
        """Hash of the caller-supplied acquisition/query-window identity."""

        return _sha256(self.query_window_id.encode("utf-8"))

    @property
    def high_f(self) -> int | None:
        return self.high.value_f

    @property
    def low_f(self) -> int | None:
        return self.low.value_f

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-ready provenance record."""

        def evidence(item: CliSegmentEvidence) -> dict[str, object]:
            return {
                "product_id": item.product_id,
                "product_id_sha256": item.product_id_sha256,
                "correction": item.correction,
                "archive_entered_at": _iso_z(item.archive_entered_at),
                "available_at": (
                    None if item.available_at is None else _iso_z(item.available_at)
                ),
                "segment_index": item.segment_index,
                "raw_byte_count": item.raw_byte_count,
                "raw_sha256": item.raw_sha256,
                "physical_entry_id": item.physical_entry_id,
                "zip_ordinal": item.zip_ordinal,
                "header_offset": item.header_offset,
                "entry_name": item.entry_name,
                "zip_crc32": item.zip_crc32,
                "compressed_byte_count": item.compressed_byte_count,
                "segment_byte_count": item.segment_byte_count,
                "segment_sha256": item.segment_sha256,
                "source_url": item.source_url,
                "wmo_header": item.wmo_header,
                "heading_date": (
                    None if item.heading_date is None else item.heading_date.isoformat()
                ),
                "high_f": item.high_f,
                "low_f": item.low_f,
            }

        def lane(item: CliLaneSelection) -> dict[str, object]:
            return {
                "status": item.status,
                "value_f": item.value_f,
                "available_at": (
                    None if item.available_at is None else _iso_z(item.available_at)
                ),
                "observed_numeric_values": list(item.observed_numeric_values),
                "segment_sha256": [part.segment_sha256 for part in item.evidence],
            }

        def candidate(item: CliCandidateAudit) -> dict[str, object]:
            return {
                "product_id": item.product_id,
                "archive_entered_at": _iso_z(item.archive_entered_at),
                "available_at": (
                    None if item.available_at is None else _iso_z(item.available_at)
                ),
                "pil": item.pil,
                "cccc": item.cccc,
                "correction": item.correction,
                "segment_index": item.segment_index,
                "raw_byte_count": item.raw_byte_count,
                "raw_sha256": item.raw_sha256,
                "physical_entry_id": item.physical_entry_id,
                "zip_ordinal": item.zip_ordinal,
                "header_offset": item.header_offset,
                "entry_name": item.entry_name,
                "zip_crc32": item.zip_crc32,
                "compressed_byte_count": item.compressed_byte_count,
                "segment_byte_count": item.segment_byte_count,
                "segment_sha256": item.segment_sha256,
                "source_url": item.source_url,
                "heading_date": (
                    None if item.heading_date is None else item.heading_date.isoformat()
                ),
                "heading_site": item.heading_site,
                "inferred_target_date": (
                    None if item.inferred_target_date is None
                    else item.inferred_target_date.isoformat()
                ),
                "high_f": item.high_f,
                "low_f": item.low_f,
                "disposition": item.disposition,
                "reasons": list(item.reasons),
            }

        return {
            "location": self.identity.location_slug,
            "target_date": self.identity.target_date.isoformat(),
            "station_id": self.identity.station_id,
            "pil": self.identity.pil,
            "cccc": self.identity.cccc,
            "settlement_end": _iso_z(self.identity.settlement_end),
            "revision_cutoff": _iso_z(self.identity.revision_cutoff),
            "contract_policy_id": self.identity.contract_policy_id,
            "source_tier": "NWS_CLI_proxy",
            "exchange_exact": False,
            "status": self.status,
            "available_at": None if self.available_at is None else _iso_z(self.available_at),
            "high": lane(self.high),
            "low": lane(self.low),
            "selected_product_ids": list(self.selected_product_ids),
            "selected_product_id_sha256": list(self.selected_product_id_sha256),
            "selected_raw_sha256": list(self.selected_raw_sha256),
            "selected_segment_sha256": list(self.selected_segment_sha256),
            "selected_segments": [evidence(item) for item in self.selected_segments],
            "revision_timeline": [evidence(item) for item in self.revision_timeline],
            "candidate_audit": [candidate(item) for item in self.candidate_audit],
            "selector_schema_version": self.selector_schema_version,
            "selector_policy_id": self.selector_policy_id,
            "query_window_id": self.query_window_id,
            "query_window_sha256": self.query_window_sha256,
            "policy_sha256": self.policy_sha256,
            "interpretation": (
                "latest segment at or before the frozen contract-expiration proxy "
                "of a stable exact-target YESTERDAY revision chain; after-cutoff "
                "segments are audited but non-governing; "
                "value-changing chains are quarantined absent an explicit contract-"
                "version policy"
            ),
        }


def _parse_heading(match: re.Match[str]) -> tuple[date | None, str]:
    month = _MONTHS.get(match.group("month").upper())
    if month is None:
        return None, match.group("site").strip()
    try:
        value = date(int(match.group("year")), month, int(match.group("day")))
    except ValueError:
        value = None
    return value, match.group("site").strip()


def _temperature_token(block: str, label: str) -> tuple[int | None, bool, bool]:
    matches = list(re.finditer(
        rf"^\s*{label}\s+(?P<token>\S+)", block, re.IGNORECASE | re.MULTILINE
    ))
    if len(matches) != 1:
        return None, False, len(matches) > 1
    match = matches[0]
    token = match.group("token").upper()
    if token in {"M", "MM"}:
        return None, True, False
    numeric = re.fullmatch(r"(-?\d+)(?:R)?", token)
    if numeric is None:
        return None, False, False
    return int(numeric.group(1)), True, False


def _temperature_block(text: str) -> tuple[str | None, str]:
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if re.fullmatch(r"\s*TEMPERATURE\s+\(F\)\s*", line, re.IGNORECASE):
            start = index + 1
            break
    if start is None:
        return None, ""
    end = len(lines)
    section_re = re.compile(
        r"\s*(?:PRECIPITATION|SNOWFALL|DEGREE DAYS|WIND|SKY COVER|"
        r"WEATHER CONDITIONS)\b",
        re.IGNORECASE,
    )
    for index in range(start, len(lines)):
        if section_re.match(lines[index]):
            end = index
            break
    block_lines = lines[start:end]
    period = next((line.strip().upper() for line in block_lines if line.strip()), None)
    return period, "\n".join(block_lines)


def _shift_month(value: datetime, offset: int) -> tuple[int, int]:
    index = value.year * 12 + value.month - 1 + offset
    return divmod(index, 12)[0], divmod(index, 12)[1] + 1


def _resolve_wmo_time(ddhhmm: str, anchor: datetime) -> tuple[datetime | None, str | None]:
    """Resolve WMO DDHHMM around an archive timestamp, including rollovers."""

    day, hour, minute = int(ddhhmm[:2]), int(ddhhmm[2:4]), int(ddhhmm[4:])
    candidates = []
    for month_offset in (-1, 0, 1):
        year, month = _shift_month(anchor, month_offset)
        try:
            candidate = datetime(year, month, day, hour, minute, tzinfo=UTC)
        except ValueError:
            continue
        distance = abs(candidate - anchor)
        if distance <= timedelta(days=7):
            candidates.append((distance, candidate))
    if not candidates:
        return None, "unresolvable_wmo_timestamp"
    candidates.sort()
    if len(candidates) > 1 and candidates[0][0] == candidates[1][0]:
        return None, "ambiguous_wmo_timestamp"
    return candidates[0][1], None


def _parse_local_issue_time(
    text: str,
) -> tuple[datetime | None, date | None, str | None]:
    match = _LOCAL_ISSUE_RE.search(text)
    if match is None:
        return None, None, None
    zone = match.group("zone").upper()
    offset = _ZONE_OFFSETS.get(zone)
    month = _SHORT_MONTHS.get(match.group("month").upper())
    if offset is None or month is None:
        return None, None, "unrecognized_local_issue_timezone_or_month"
    hhmm = match.group("hhmm").zfill(4)
    hour = int(hhmm[:-2])
    minute = int(hhmm[-2:])
    if not 1 <= hour <= 12 or minute > 59:
        return None, None, "invalid_local_issue_time"
    if match.group("ampm").upper() == "AM":
        hour = 0 if hour == 12 else hour
    elif hour != 12:
        hour += 12
    try:
        local = datetime(
            int(match.group("year")), month, int(match.group("day")),
            hour, minute, tzinfo=timezone(timedelta(hours=offset)),
        )
    except ValueError:
        return None, None, "invalid_local_issue_date"
    return local.astimezone(UTC), local.date(), None


def _split_segments(product: CliProductInput) -> list[tuple[int, bytes]]:
    # ETX separates retained revisions counted by IEM's ``count`` metadata.
    # SOH can delimit multiple WMO/AWIPS bulletins inside one archive revision
    # (including collectives containing a different station PIL).  Parse those
    # as distinct evidence but do not compare their count with AFOS ``count``.
    archive_parts = [value for value in product.raw_bytes.split(b"\x03") if value.strip()]
    if product.archive_count is not None and product.archive_count != len(archive_parts):
        raise CliProductValidationError(
            f"archive count mismatch for {product.product_id}: metadata says "
            f"{product.archive_count}, raw response has {len(archive_parts)}"
        )
    segments = []
    for archive_part in archive_parts:
        for bulletin in archive_part.split(b"\x01"):
            if bulletin.strip():
                segments.append((len(segments), bulletin))
    return segments


def _parse_segment(
    product: CliProductInput, segment_index: int, value: bytes, archive_count: int
) -> ParsedCliSegment:
    product_match = _PRODUCT_ID_RE.fullmatch(product.product_id)
    assert product_match is not None  # CliProductInput already validated it.
    try:
        text = value.decode("utf-8").replace("\r", "")
    except UnicodeDecodeError as exc:
        raise CliProductValidationError(
            f"non-UTF-8 segment {segment_index} in {product.product_id}"
        ) from exc
    lines = text.splitlines()
    wmo_matches: list[tuple[int, re.Match[str]]] = []
    for index, line in enumerate(lines):
        candidate = _WMO_RE.fullmatch(line.strip())
        if candidate is not None:
            wmo_matches.append((index, candidate))
    wmo_index = wmo_matches[0][0] if wmo_matches else None
    wmo_match = wmo_matches[0][1] if wmo_matches else None
    awips_matches = [
        line.strip() for line in lines
        if re.fullmatch(r"CLI[A-Z0-9]{3}", line.strip())
    ]
    awips_id = awips_matches[0] if awips_matches else None
    if wmo_index is not None:
        for line in lines[wmo_index + 1:]:
            if line.strip():
                if awips_id is None:
                    awips_id = line.strip()
                break

    reasons: list[str] = []
    if wmo_match is None:
        reasons.append("missing_wmo_header")
        wmo_header = None
        wmo_ddhhmm = None
    else:
        wmo_header = wmo_match.group(0).strip()
        wmo_ddhhmm = wmo_match.group("ddhhmm")
        if len(wmo_matches) != 1:
            reasons.append("multiple_wmo_headers")
        if wmo_match.group("ttaaii") != product_match.group("ttaaii"):
            reasons.append("wmo_ttaaii_mismatch")
        if wmo_match.group("cccc") != product.cccc:
            reasons.append("wmo_cccc_mismatch")
        if (
            product_match.group("bbb") is not None
            and wmo_match.group("bbb") != product_match.group("bbb")
        ):
            reasons.append("wmo_correction_mismatch")
    wmo_issued_at = None
    if wmo_ddhhmm is not None:
        wmo_issued_at, wmo_time_error = _resolve_wmo_time(
            wmo_ddhhmm, product.entered_at  # type: ignore[arg-type]
        )
        if wmo_time_error is not None:
            reasons.append(wmo_time_error)
    local_issue_at, local_issue_date, local_time_error = _parse_local_issue_time(text)
    if local_time_error is not None:
        reasons.append(local_time_error)
    if (
        wmo_issued_at is not None
        and local_issue_at is not None
        and abs(wmo_issued_at - local_issue_at) > timedelta(hours=48)
    ):
        reasons.append("local_issue_wmo_timestamp_inconsistent")
    clocks = [product.entered_at]  # type: ignore[list-item]
    if wmo_issued_at is not None:
        clocks.append(wmo_issued_at)
    if local_issue_at is not None:
        clocks.append(local_issue_at)
    available_at = max(clocks) if wmo_issued_at is not None else None
    if awips_id is None:
        reasons.append("missing_awips_id")
    elif awips_id != product.pil:
        reasons.append("awips_id_mismatch")
    if len(awips_matches) > 1:
        reasons.append("multiple_awips_ids")

    heading_matches = list(_HEADING_RE.finditer(text))
    heading_date = None
    heading_site = None
    if heading_matches:
        heading_date, heading_site = _parse_heading(heading_matches[0])
    if heading_date is None:
        reasons.append("missing_or_invalid_heading_date")
    if len(heading_matches) > 1:
        reasons.append("multiple_climate_summary_headings")
    temperature_headers = re.findall(
        r"^\s*TEMPERATURE\s+\(F\)\s*$", text, re.IGNORECASE | re.MULTILINE
    )
    period, temperature_block = _temperature_block(text)
    if not temperature_block:
        reasons.append("missing_temperature_section")
    if len(temperature_headers) > 1:
        reasons.append("multiple_temperature_sections")
    period_markers = re.findall(
        r"^\s*(YESTERDAY|TODAY)\s*$",
        temperature_block,
        re.IGNORECASE | re.MULTILINE,
    )
    if len(period_markers) != 1:
        reasons.append("ambiguous_temperature_period")
    if period != "YESTERDAY":
        reasons.append(
            "temperature_period_today" if period == "TODAY"
            else "temperature_period_not_yesterday"
        )
    inferred_target_date = None
    if local_issue_date is not None:
        if period == "YESTERDAY":
            inferred_target_date = local_issue_date - timedelta(days=1)
        elif period == "TODAY":
            inferred_target_date = local_issue_date
    has_valid_as_of = _VALID_AS_OF_RE.search(text) is not None
    if has_valid_as_of:
        reasons.append("valid_as_of_preliminary")
    high_f, high_recognized, high_duplicate = _temperature_token(
        temperature_block, "MAXIMUM"
    )
    low_f, low_recognized, low_duplicate = _temperature_token(
        temperature_block, "MINIMUM"
    )
    if high_duplicate:
        reasons.append("multiple_temperature_high_rows")
    if low_duplicate:
        reasons.append("multiple_temperature_low_rows")
    if not high_recognized:
        reasons.append("temperature_high_unparseable")
    if not low_recognized:
        reasons.append("temperature_low_unparseable")
    if high_f is not None and not -100 <= high_f <= 150:
        reasons.append("temperature_high_out_of_range")
    if low_f is not None and not -100 <= low_f <= 150:
        reasons.append("temperature_low_out_of_range")
    if high_f is not None and low_f is not None and high_f < low_f:
        reasons.append("temperature_high_below_low")

    return ParsedCliSegment(
        product_id=product.product_id,
        archive_entered_at=product.entered_at,  # type: ignore[arg-type]
        available_at=available_at,
        pil=(
            awips_id if awips_id is not None
            and re.fullmatch(r"CLI[A-Z0-9]{3}", awips_id)
            else product.pil
        ),
        cccc=(wmo_match.group("cccc") if wmo_match is not None else product.cccc),
        ttaaii=product_match.group("ttaaii"),
        correction=(
            wmo_match.group("bbb") if wmo_match is not None
            else product_match.group("bbb")
        ),
        segment_index=segment_index,
        archive_count=archive_count,
        source_url=product.source_url,
        raw_byte_count=len(product.raw_bytes),
        raw_sha256=product.raw_sha256,
        product_id_sha256=_sha256(product.product_id.encode("ascii")),
        physical_entry_id=product.physical_entry_id,
        zip_ordinal=product.zip_ordinal,
        header_offset=product.header_offset,
        entry_name=product.entry_name,
        zip_crc32=product.zip_crc32,
        compressed_byte_count=product.compressed_byte_count,
        segment_byte_count=len(value),
        segment_sha256=_sha256(value),
        wmo_header=wmo_header,
        wmo_ddhhmm=wmo_ddhhmm,
        wmo_issued_at=wmo_issued_at,
        local_issue_at=local_issue_at,
        local_issue_date=local_issue_date,
        awips_id=awips_id,
        heading_date=heading_date,
        heading_site=heading_site,
        temperature_period=period,
        inferred_target_date=inferred_target_date,
        has_valid_as_of=has_valid_as_of,
        high_f=high_f,
        low_f=low_f,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
    )


def parse_cli_products(products: Sequence[CliProductInput]) -> tuple[ParsedCliSegment, ...]:
    """Validate physical products, then split and parse each occurrence.

    An IEM outer product ID is not unique: one ZIP may contain multiple genuine
    revisions with the same filename/archive timestamp but later internal WMO
    clocks. Authenticated physical entries therefore remain distinct. Legacy
    callers without physical provenance retain the old fail-closed behavior.
    """

    unique_physical: dict[str, CliProductInput] = {}
    legacy: dict[str, CliProductInput] = {}
    for product in products:
        if product.physical_entry_id is None:
            if any(
                item.product_id == product.product_id
                for item in unique_physical.values()
            ):
                raise CliProductValidationError(
                    f"mixed authenticated/unauthenticated inputs for product ID "
                    f"{product.product_id}"
                )
            prior = legacy.get(product.product_id)
            if prior is not None and prior != product:
                raise CliProductValidationError(
                    f"conflicting inputs for product ID {product.product_id}"
                )
            legacy[product.product_id] = product
            continue
        if product.product_id in legacy:
            raise CliProductValidationError(
                f"mixed authenticated/unauthenticated inputs for product ID "
                f"{product.product_id}"
            )
        prior = unique_physical.get(product.physical_entry_id)
        if prior is not None and prior != product:
            raise CliProductValidationError(
                f"conflicting inputs for physical entry {product.physical_entry_id}"
            )
        unique_physical[product.physical_entry_id] = product
    parsed = []
    for product in sorted(
        (*legacy.values(), *unique_physical.values()),
        key=lambda item: (
            item.entered_at, item.product_id,
            -1 if item.zip_ordinal is None else item.zip_ordinal,
            "" if item.physical_entry_id is None else item.physical_entry_id,
        ),
    ):
        segments = _split_segments(product)
        archive_count = product.archive_count or len([
            value for value in product.raw_bytes.split(b"\x03") if value.strip()
        ])
        for segment_index, value in segments:
            parsed.append(_parse_segment(product, segment_index, value, archive_count))
    return tuple(parsed)


def _evidence(segment: ParsedCliSegment) -> CliSegmentEvidence:
    return CliSegmentEvidence(
        product_id=segment.product_id,
        product_id_sha256=segment.product_id_sha256,
        correction=segment.correction,
        archive_entered_at=segment.archive_entered_at,
        available_at=segment.available_at,
        segment_index=segment.segment_index,
        raw_byte_count=segment.raw_byte_count,
        raw_sha256=segment.raw_sha256,
        physical_entry_id=segment.physical_entry_id,
        zip_ordinal=segment.zip_ordinal,
        header_offset=segment.header_offset,
        entry_name=segment.entry_name,
        zip_crc32=segment.zip_crc32,
        compressed_byte_count=segment.compressed_byte_count,
        segment_byte_count=segment.segment_byte_count,
        segment_sha256=segment.segment_sha256,
        source_url=segment.source_url,
        wmo_header=segment.wmo_header,
        heading_date=segment.heading_date,
        high_f=segment.high_f,
        low_f=segment.low_f,
    )


def _candidate_audit(
    segment: ParsedCliSegment,
    identity: CliLabelIdentity,
    terminal_time: datetime | None,
    *,
    duplicate_non_governing: bool = False,
) -> CliCandidateAudit:
    reasons = list(segment.rejection_reasons)
    if segment.pil != identity.pil:
        reasons.append("identity_pil_mismatch")
    if segment.cccc != identity.cccc:
        reasons.append("identity_cccc_mismatch")
    if segment.heading_date != identity.target_date:
        reasons.append("identity_heading_date_mismatch")
    pattern = EXPECTED_HEADING_SITE_BY_LOCATION[identity.location_slug]
    if segment.heading_site is None or pattern.fullmatch(segment.heading_site) is None:
        reasons.append("identity_heading_site_mismatch")
    if segment.available_at is None:
        reasons.append("availability_unresolved")
    elif segment.available_at < identity.settlement_end:
        reasons.append("before_settlement_day_end")
    elif segment.available_at > identity.revision_cutoff:
        reasons.append("after_contract_revision_cutoff_non_governing")
    if duplicate_non_governing:
        reasons.append("authenticated_identical_physical_duplicate_non_governing")
    reasons_tuple = tuple(dict.fromkeys(reasons))
    if duplicate_non_governing:
        disposition = "duplicate_non_governing"
    elif reasons_tuple:
        disposition = "rejected"
    elif terminal_time is not None and segment.available_at == terminal_time:
        disposition = "terminal"
    else:
        disposition = "prior_qualifying_revision"
    return CliCandidateAudit(
        product_id=segment.product_id,
        archive_entered_at=segment.archive_entered_at,
        available_at=segment.available_at,
        pil=segment.pil,
        cccc=segment.cccc,
        correction=segment.correction,
        segment_index=segment.segment_index,
        raw_byte_count=segment.raw_byte_count,
        raw_sha256=segment.raw_sha256,
        physical_entry_id=segment.physical_entry_id,
        zip_ordinal=segment.zip_ordinal,
        header_offset=segment.header_offset,
        entry_name=segment.entry_name,
        zip_crc32=segment.zip_crc32,
        compressed_byte_count=segment.compressed_byte_count,
        segment_byte_count=segment.segment_byte_count,
        segment_sha256=segment.segment_sha256,
        source_url=segment.source_url,
        heading_date=segment.heading_date,
        heading_site=segment.heading_site,
        inferred_target_date=segment.inferred_target_date,
        high_f=segment.high_f,
        low_f=segment.low_f,
        disposition=disposition,
        reasons=reasons_tuple,
    )


def _lane(
    name: LaneName,
    timeline: Sequence[ParsedCliSegment],
    terminal_group: Sequence[ParsedCliSegment],
    terminal_invalid: bool,
) -> CliLaneSelection:
    attribute = "high_f" if name == "high" else "low_f"
    numeric_values = tuple(sorted({
        value for item in timeline
        if (value := getattr(item, attribute)) is not None
    }))
    terminal_numeric = tuple(sorted({
        value for item in terminal_group
        if (value := getattr(item, attribute)) is not None
    }))
    terminal_missing = any(
        getattr(item, attribute) is None for item in terminal_group
    )
    assert terminal_group
    lane_available_at = max(
        item.available_at or item.archive_entered_at for item in terminal_group
    )
    if terminal_invalid or len(terminal_numeric) > 1 or (
        terminal_numeric and terminal_missing
    ):
        status: LaneStatus = "conflict"
        value_f = None
        support = list(terminal_group)
    elif not terminal_numeric:
        status = "missing"
        value_f = None
        support = list(terminal_group)
    elif any(value != terminal_numeric[0] for value in numeric_values):
        status = "revision_conflict"
        value_f = None
        support = [item for item in timeline if getattr(item, attribute) is not None]
    else:
        status = "numeric"
        value_f = terminal_numeric[0]
        support = [item for item in timeline if getattr(item, attribute) == value_f]
    return CliLaneSelection(
        lane=name,
        status=status,
        value_f=value_f,
        available_at=lane_available_at,
        observed_numeric_values=numeric_values,
        evidence=tuple(_evidence(item) for item in support),
    )


def _absent_lane(name: LaneName) -> CliLaneSelection:
    return CliLaneSelection(name, "absent", None, None, (), ())


def _deduplicate_identical_physical_segments(
    candidates: Sequence[ParsedCliSegment],
) -> tuple[list[ParsedCliSegment], set[str]]:
    """Remove only byte-identical physical repeats from governing semantics.

    Every occurrence remains in ``candidate_audit``. Different raw or segment
    hashes under one outer product ID are genuine revision candidates and are
    deliberately *not* collapsed.
    """

    governing: list[ParsedCliSegment] = []
    seen: dict[tuple[object, ...], ParsedCliSegment] = {}
    duplicates: set[str] = set()
    for item in candidates:
        if item.physical_entry_id is None:
            governing.append(item)
            continue
        key = (
            item.product_id, item.archive_entered_at, item.raw_sha256,
            item.segment_index, item.segment_sha256,
        )
        if key in seen:
            duplicates.add(item.physical_entry_id)
            continue
        seen[key] = item
        governing.append(item)
    return governing, duplicates


def _selection_for(
    identity: CliLabelIdentity,
    candidates: Sequence[ParsedCliSegment],
    query_window_id: str,
) -> FinalCliSelection:
    all_candidates = sorted(candidates, key=lambda item: (
        item.available_at or item.archive_entered_at,
        item.product_id,
        item.segment_index,
        -1 if item.zip_ordinal is None else item.zip_ordinal,
        item.segment_sha256,
    ))
    candidates, duplicate_physical_ids = _deduplicate_identical_physical_segments(
        all_candidates
    )
    heading_site_pattern = EXPECTED_HEADING_SITE_BY_LOCATION[identity.location_slug]
    identity_target_post_day = sorted(
        (
            item for item in candidates
            if item.pil == identity.pil
            and item.cccc == identity.cccc
            and item.heading_date in {identity.target_date, None}
            and (item.available_at or item.archive_entered_at)
            >= identity.settlement_end
            and (
                item.heading_date == identity.target_date
                or item.inferred_target_date == identity.target_date
            )
        ),
        key=lambda item: (
            item.available_at or item.archive_entered_at,
            item.product_id,
            item.segment_index,
            item.segment_sha256,
        ),
    )
    potential_target_post_day = [
        item for item in identity_target_post_day
        if (item.available_at or item.archive_entered_at) <= identity.revision_cutoff
    ]
    qualifying = [
        item for item in potential_target_post_day
        if item.heading_date == identity.target_date
        and item.heading_site is not None
        and heading_site_pattern.fullmatch(item.heading_site) is not None
        and item.available_at is not None
        and item.is_full_day_report
    ]
    terminal_candidates = [
        item for item in potential_target_post_day
        if (item.available_at or item.archive_entered_at)
        == (potential_target_post_day[-1].available_at
            or potential_target_post_day[-1].archive_entered_at)
    ] if potential_target_post_day else []
    # TODAY/VALID-AS-OF is explicitly preliminary and cannot supersede a final
    # YESTERDAY report.  Any other malformed exact-target terminal correction
    # is fail-closed and participates in lane conflict disposition.
    terminal_malformed = [
        item for item in terminal_candidates
        if item not in qualifying
        and not (
            bool(item.rejection_reasons)
            and set(item.rejection_reasons) <= {
                "temperature_period_today", "valid_as_of_preliminary"
            }
        )
    ]
    if not qualifying:
        candidate_audit = tuple(
            _candidate_audit(
                item, identity, None,
                duplicate_non_governing=(
                    item.physical_entry_id in duplicate_physical_ids
                ),
            )
            for item in all_candidates
        )
        return FinalCliSelection(
            identity=identity,
            status="quarantined_absent",
            high=_absent_lane("high"),
            low=_absent_lane("low"),
            available_at=None,
            selected_product_ids=(),
            selected_product_id_sha256=(),
            selected_raw_sha256=(),
            selected_segment_sha256=(),
            selected_segments=(),
            revision_timeline=(),
            candidate_audit=candidate_audit,
            query_window_id=query_window_id,
        )

    available_at = max(
        item.available_at or item.archive_entered_at
        for item in (*qualifying, *terminal_malformed)
    )
    assert available_at is not None
    terminal_group = [
        item for item in (*qualifying, *terminal_malformed)
        if (item.available_at or item.archive_entered_at) == available_at
    ]
    terminal_invalid = bool(terminal_malformed)
    high = _lane("high", qualifying, terminal_group, terminal_invalid)
    low = _lane("low", qualifying, terminal_group, terminal_invalid)
    numeric_lanes = sum(item.status == "numeric" for item in (high, low))
    lane_statuses = {high.status, low.status}
    if "revision_conflict" in lane_statuses:
        status: SelectionStatus = "quarantined_revision_conflict"
    elif "conflict" in lane_statuses:
        status = "quarantined_conflict"
    elif numeric_lanes == 2:
        status: SelectionStatus = "selected"
    elif numeric_lanes == 1:
        status = "partial"
    else:
        status = "quarantined_missing"
    selected_keys = {
        (item.product_id, item.segment_index, item.segment_sha256)
        for lane in (high, low)
        for item in lane.evidence
        if item.available_at == lane.available_at
    }
    selected_segments = [
        item for item in (*qualifying, *terminal_malformed)
        if (item.product_id, item.segment_index, item.segment_sha256) in selected_keys
    ]
    selected_evidence = tuple(_evidence(item) for item in selected_segments)
    return FinalCliSelection(
        identity=identity,
        status=status,
        high=high,
        low=low,
        available_at=available_at,
        selected_product_ids=tuple(sorted({item.product_id for item in selected_segments})),
        selected_product_id_sha256=tuple(sorted({
            item.product_id_sha256 for item in selected_segments
        })),
        selected_raw_sha256=tuple(sorted({item.raw_sha256 for item in selected_segments})),
        selected_segment_sha256=tuple(
            item.segment_sha256 for item in selected_evidence
        ),
        selected_segments=selected_evidence,
        revision_timeline=tuple(_evidence(item) for item in qualifying),
        candidate_audit=tuple(
            _candidate_audit(
                item, identity, available_at,
                duplicate_non_governing=(
                    item.physical_entry_id in duplicate_physical_ids
                ),
            )
            for item in all_candidates
        ),
        query_window_id=query_window_id,
    )


def select_final_cli_labels(
    identities: Sequence[CliLabelIdentity],
    products: Sequence[CliProductInput],
    *,
    query_window_id: str = DEFAULT_QUERY_WINDOW_ID,
) -> dict[tuple[str, date], FinalCliSelection]:
    """Parse once and select deterministic labels for an identity batch."""

    if not query_window_id.strip():
        raise ValueError("query_window_id must identify the checksum-complete input set")
    parsed = parse_cli_products(products)
    by_heading_date: dict[date, list[ParsedCliSegment]] = defaultdict(list)
    unassignable_by_product_identity: dict[
        tuple[str, str], list[ParsedCliSegment]
    ] = defaultdict(list)
    for segment in parsed:
        if segment.heading_date is not None:
            by_heading_date[segment.heading_date].append(segment)
        else:
            unassignable_by_product_identity[(segment.pil, segment.cccc)].append(
                segment
            )
    identity_list = list(identities)
    identity_by_key: dict[tuple[str, date], CliLabelIdentity] = {}
    for identity in identity_list:
        if identity.key in identity_by_key:
            raise ValueError(f"duplicate CLI label identity: {identity.key}")
        identity_by_key[identity.key] = identity

    unassignable_assignments: dict[
        tuple[str, date], list[ParsedCliSegment]
    ] = defaultdict(list)
    for (pil, cccc), segments in unassignable_by_product_identity.items():
        matching_identities = [
            identity for identity in identity_list
            if identity.pil == pil and identity.cccc == cccc
        ]
        for segment in segments:
            inferred = [
                identity for identity in matching_identities
                if segment.inferred_target_date == identity.target_date
            ]
            if inferred:
                # Distinct locations sharing a product identity would be an
                # invalid catalog state; fail closed rather than fan out.
                if len(inferred) != 1:
                    raise ValueError(
                        "ambiguous inferred target for unassignable CLI segment "
                        f"{segment.product_id}#{segment.segment_index}"
                    )
                assigned = inferred[0]
            else:
                clock = segment.available_at or segment.archive_entered_at
                eligible = [
                    identity for identity in matching_identities
                    if identity.settlement_end <= clock
                    <= identity.revision_cutoff
                ]
                if not eligible:
                    continue
                # Non-overlapping fallback: bind to exactly the closest prior
                # settlement-day end, never every overlapping cutoff window.
                assigned = max(
                    eligible,
                    key=lambda identity: (
                        identity.settlement_end, identity.location_slug
                    ),
                )
            unassignable_assignments[assigned.key].append(segment)

    result: dict[tuple[str, date], FinalCliSelection] = {}
    for identity in identity_list:
        candidates = list(by_heading_date.get(identity.target_date, ()))
        candidates.extend(unassignable_assignments.get(identity.key, ()))
        candidates.sort(key=lambda item: (
            item.available_at or item.archive_entered_at,
            item.product_id,
            item.segment_index,
            item.segment_sha256,
        ))
        result[identity.key] = _selection_for(
            identity, candidates, query_window_id
        )
    return result


def select_final_cli_label(
    identity: CliLabelIdentity,
    products: Sequence[CliProductInput],
    *,
    query_window_id: str = DEFAULT_QUERY_WINDOW_ID,
) -> FinalCliSelection:
    """Convenience wrapper for one label; batch callers should use the plural API."""

    return select_final_cli_labels(
        (identity,), products, query_window_id=query_window_id
    )[identity.key]


__all__ = [
    "CliLabelIdentity",
    "CliLaneSelection",
    "CliCandidateAudit",
    "CliProductInput",
    "CliProductValidationError",
    "CONTRACT_POLICY_ID",
    "CliSegmentEvidence",
    "EXPECTED_CCCC_BY_LOCATION",
    "FinalCliSelection",
    "ParsedCliSegment",
    "SELECTOR_POLICY_ID",
    "SELECTOR_SCHEMA_VERSION",
    "identity_for",
    "parse_cli_products",
    "product_from_afos",
    "product_from_afos_strict",
    "select_final_cli_label",
    "select_final_cli_labels",
]
