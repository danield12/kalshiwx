"""Immutable, point-in-time forecast snapshot manifests.

The manifest records which source assets were allowed to contribute to one
forecast.  It deliberately stores both an upstream ``available_at`` timestamp
and our local ``ingested_at`` timestamp: the former enforces historical
point-in-time correctness, while the latter makes operational latency
auditable.

Only manifests whose non-missing assets were publicly available by the
decision time may be written.  Use :meth:`ForecastSnapshot.mask_late_sources`
to retain a late asset's provenance while explicitly marking its feature block
missing.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Literal, Mapping, Sequence


SNAPSHOT_SCHEMA_VERSION = 1
SUPPORTED_SCHEMA_VERSIONS = frozenset({SNAPSHOT_SCHEMA_VERSION})
LATE_SOURCE_REASON = "available_after_decision_time"
LATE_INGESTION_REASON = "ingested_after_decision_time"
UsabilityMode = Literal["historical", "prospective"]


class SnapshotValidationError(ValueError):
    """Raised when a snapshot cannot be used without violating its contract."""


def _require_text(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SnapshotValidationError(f"{field_name} must be a non-empty string")
    return value


def _utc_datetime(value: datetime, field_name: str) -> datetime:
    if not isinstance(value, datetime):
        raise SnapshotValidationError(f"{field_name} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise SnapshotValidationError(f"{field_name} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _optional_utc_datetime(value: datetime | None, field_name: str) -> datetime | None:
    return None if value is None else _utc_datetime(value, field_name)


def _format_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_datetime(value: object, field_name: str, *, optional: bool = False) -> datetime | None:
    if value is None and optional:
        return None
    if not isinstance(value, str):
        raise SnapshotValidationError(f"{field_name} must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise SnapshotValidationError(f"{field_name} is not a valid ISO-8601 timestamp") from error
    return _utc_datetime(parsed, field_name)


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


@dataclass(frozen=True)
class SourceAsset:
    """Provenance for one extracted feature block.

    Timestamp fields may be ``None`` only for an asset explicitly marked
    missing.  A late-but-observed asset keeps all of its timestamps and
    checksum when it is masked, which permits later latency analysis without
    allowing the values into the forecast.
    """

    source: str
    feature_block: str
    issued_at: datetime | None
    valid_at: datetime | None
    available_at: datetime | None
    ingested_at: datetime | None
    checksum: str | None
    extractor_version: str
    missing: bool = False
    missing_reason: str | None = None
    uri: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "issued_at", _optional_utc_datetime(self.issued_at, "issued_at"))
        object.__setattr__(self, "valid_at", _optional_utc_datetime(self.valid_at, "valid_at"))
        object.__setattr__(self, "available_at", _optional_utc_datetime(self.available_at, "available_at"))
        object.__setattr__(self, "ingested_at", _optional_utc_datetime(self.ingested_at, "ingested_at"))
        self.validate()

    def validate(self) -> None:
        _require_text(self.source, "source")
        _require_text(self.feature_block, "feature_block")
        _require_text(self.extractor_version, "extractor_version")
        if not isinstance(self.missing, bool):
            raise SnapshotValidationError("missing must be a boolean")
        if self.uri is not None:
            _require_text(self.uri, "uri")

        if self.missing:
            _require_text(self.missing_reason, "missing_reason")
        else:
            if self.missing_reason is not None:
                raise SnapshotValidationError("missing_reason is only valid when missing is true")
            for field_name in ("issued_at", "valid_at", "available_at", "ingested_at"):
                if getattr(self, field_name) is None:
                    raise SnapshotValidationError(f"{field_name} is required for a usable asset")
            _require_text(self.checksum, "checksum")

        if self.checksum is not None:
            _require_text(self.checksum, "checksum")
        if self.issued_at is not None and self.available_at is not None:
            if self.available_at < self.issued_at:
                raise SnapshotValidationError("available_at cannot precede issued_at")
        if self.available_at is not None and self.ingested_at is not None:
            if self.ingested_at < self.available_at:
                raise SnapshotValidationError("ingested_at cannot precede available_at")

    def is_usable_at(
        self,
        decision_time: datetime,
        *,
        mode: UsabilityMode = "historical",
    ) -> bool:
        """Return whether this block is eligible at ``decision_time``.

        Historical reconstruction uses the upstream publication timestamp.
        A prospective run must additionally have received the asset locally by
        the decision time.  Keeping those modes explicit prevents a backfill
        that was public on time but downloaded later from masquerading as a
        feature the live process actually possessed.
        """

        if mode not in {"historical", "prospective"}:
            raise ValueError(f"unknown source usability mode: {mode}")
        cutoff = _utc_datetime(decision_time, "decision_time")
        historically_usable = (
            not self.missing
            and self.available_at is not None
            and self.available_at <= cutoff
        )
        if mode == "historical":
            return historically_usable
        return (
            historically_usable
            and self.ingested_at is not None
            and self.ingested_at <= cutoff
        )

    def as_missing(self, reason: str) -> SourceAsset:
        """Return a copy whose feature values are explicitly unavailable."""

        return replace(self, missing=True, missing_reason=_require_text(reason, "reason"))

    def to_dict(self) -> dict[str, object]:
        return {
            "available_at": _format_datetime(self.available_at),
            "checksum": self.checksum,
            "extractor_version": self.extractor_version,
            "feature_block": self.feature_block,
            "ingested_at": _format_datetime(self.ingested_at),
            "issued_at": _format_datetime(self.issued_at),
            "missing": self.missing,
            "missing_reason": self.missing_reason,
            "source": self.source,
            "uri": self.uri,
            "valid_at": _format_datetime(self.valid_at),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SourceAsset:
        if not isinstance(value, Mapping):
            raise SnapshotValidationError("source asset must be a JSON object")
        allowed = {
            "available_at",
            "checksum",
            "extractor_version",
            "feature_block",
            "ingested_at",
            "issued_at",
            "missing",
            "missing_reason",
            "source",
            "uri",
            "valid_at",
        }
        unknown = set(value) - allowed
        if unknown:
            raise SnapshotValidationError(f"unknown source asset fields: {', '.join(sorted(unknown))}")
        required = {"source", "feature_block", "extractor_version", "missing"}
        absent = required - set(value)
        if absent:
            raise SnapshotValidationError(f"missing source asset fields: {', '.join(sorted(absent))}")
        return cls(
            source=value["source"],
            feature_block=value["feature_block"],
            issued_at=_parse_datetime(value.get("issued_at"), "issued_at", optional=True),
            valid_at=_parse_datetime(value.get("valid_at"), "valid_at", optional=True),
            available_at=_parse_datetime(value.get("available_at"), "available_at", optional=True),
            ingested_at=_parse_datetime(value.get("ingested_at"), "ingested_at", optional=True),
            checksum=value.get("checksum"),
            extractor_version=value["extractor_version"],
            missing=value["missing"],
            missing_reason=value.get("missing_reason"),
            uri=value.get("uri"),
        )


@dataclass(frozen=True)
class ForecastSnapshot:
    """Versioned manifest for one target and one fixed decision lane."""

    site: str
    target_kind: str
    target_date: date
    decision_lane: str
    decision_time: datetime
    assets: tuple[SourceAsset, ...] = ()
    schema_version: int = SNAPSHOT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "decision_time", _utc_datetime(self.decision_time, "decision_time"))
        if isinstance(self.assets, Sequence) and not isinstance(self.assets, (str, bytes)):
            assets = tuple(self.assets)
        else:
            raise SnapshotValidationError("assets must be a sequence of SourceAsset records")
        if not all(isinstance(asset, SourceAsset) for asset in assets):
            raise SnapshotValidationError("assets must contain only SourceAsset records")
        # Asset order is not forecast semantics.  Normalizing it here makes
        # equality, serialization, and hashes independent of collection order.
        assets = tuple(sorted(assets, key=lambda asset: _canonical_json(asset.to_dict())))
        object.__setattr__(self, "assets", assets)
        self._validate_structure()

    @property
    def manifest_version(self) -> int:
        """Backward-readable name for the serialized schema version."""

        return self.schema_version

    def _validate_structure(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise SnapshotValidationError(f"unsupported snapshot schema version: {self.schema_version!r}")
        _require_text(self.site, "site")
        if self.target_kind not in {"high", "low"}:
            raise SnapshotValidationError("target_kind must be 'high' or 'low'")
        if not isinstance(self.target_date, date) or isinstance(self.target_date, datetime):
            raise SnapshotValidationError("target_date must be a date")
        _require_text(self.decision_lane, "decision_lane")
        for asset in self.assets:
            asset.validate()

    def validate(self, *, mode: UsabilityMode = "historical") -> None:
        """Validate structure and enforce the point-in-time cutoff."""

        self._validate_structure()
        late = [
            asset
            for asset in self.assets
            if not asset.missing
            and not asset.is_usable_at(self.decision_time, mode=mode)
        ]
        if late:
            labels = ", ".join(f"{asset.source}/{asset.feature_block}" for asset in late)
            raise SnapshotValidationError(
                f"assets unavailable in {mode} mode at decision_time must be marked missing: {labels}"
            )

    @property
    def usable_assets(self) -> tuple[SourceAsset, ...]:
        return tuple(asset for asset in self.assets if asset.is_usable_at(self.decision_time))

    def usable_assets_for(self, mode: UsabilityMode) -> tuple[SourceAsset, ...]:
        """Return assets eligible under an explicit replay/runtime mode."""

        return tuple(
            asset
            for asset in self.assets
            if asset.is_usable_at(self.decision_time, mode=mode)
        )

    @property
    def missing_assets(self) -> tuple[SourceAsset, ...]:
        return tuple(asset for asset in self.assets if asset.missing)

    def mask_late_sources(
        self,
        reason: str | None = None,
        *,
        mode: UsabilityMode = "historical",
    ) -> ForecastSnapshot:
        """Return a valid snapshot with ineligible assets explicitly missing."""

        cutoff = self.decision_time

        def mask(asset: SourceAsset) -> SourceAsset:
            if asset.missing or asset.is_usable_at(cutoff, mode=mode):
                return asset
            asset_reason = reason
            if asset_reason is None:
                if asset.available_at is None or asset.available_at > cutoff:
                    asset_reason = LATE_SOURCE_REASON
                else:
                    asset_reason = LATE_INGESTION_REASON
            return asset.as_missing(asset_reason)

        masked = tuple(mask(asset) for asset in self.assets)
        result = replace(self, assets=masked)
        result.validate(mode=mode)
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "assets": [asset.to_dict() for asset in self.assets],
            "decision_lane": self.decision_lane,
            "decision_time": _format_datetime(self.decision_time),
            "schema_version": self.schema_version,
            "site": self.site,
            "target_date": self.target_date.isoformat(),
            "target_kind": self.target_kind,
        }

    def canonical_json(self) -> str:
        """Serialize without insignificant whitespace or insertion ordering."""

        return _canonical_json(self.to_dict())

    @property
    def content_hash(self) -> str:
        """SHA-256 of the canonical UTF-8 manifest (without a trailing newline)."""

        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @property
    def snapshot_hash(self) -> str:
        return self.content_hash

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ForecastSnapshot:
        if not isinstance(value, Mapping):
            raise SnapshotValidationError("forecast snapshot must be a JSON object")
        allowed = {
            "assets",
            "decision_lane",
            "decision_time",
            "schema_version",
            "site",
            "target_date",
            "target_kind",
        }
        unknown = set(value) - allowed
        if unknown:
            raise SnapshotValidationError(f"unknown snapshot fields: {', '.join(sorted(unknown))}")
        absent = allowed - set(value)
        if absent:
            raise SnapshotValidationError(f"missing snapshot fields: {', '.join(sorted(absent))}")
        if not isinstance(value["assets"], list):
            raise SnapshotValidationError("assets must be a JSON array")
        target_date_value = value["target_date"]
        if not isinstance(target_date_value, str):
            raise SnapshotValidationError("target_date must be an ISO-8601 date string")
        try:
            parsed_target_date = date.fromisoformat(target_date_value)
        except ValueError as error:
            raise SnapshotValidationError("target_date is not a valid ISO-8601 date") from error
        snapshot = cls(
            site=value["site"],
            target_kind=value["target_kind"],
            target_date=parsed_target_date,
            decision_lane=value["decision_lane"],
            decision_time=_parse_datetime(value["decision_time"], "decision_time"),
            assets=tuple(SourceAsset.from_dict(asset) for asset in value["assets"]),
            schema_version=value["schema_version"],
        )
        snapshot.validate()
        return snapshot

    @classmethod
    def from_json(cls, value: str | bytes) -> ForecastSnapshot:
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise SnapshotValidationError("invalid forecast snapshot JSON") from error
        return cls.from_dict(decoded)


def write_manifest(snapshot: ForecastSnapshot, path: str | os.PathLike[str]) -> Path:
    """Atomically write a validated canonical manifest and return its path."""

    if not isinstance(snapshot, ForecastSnapshot):
        raise TypeError("snapshot must be a ForecastSnapshot")
    snapshot.validate()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(file_descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(snapshot.canonical_json())
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, destination)
        temporary_path = None
        # Persist the directory entry where the platform supports it.
        try:
            directory_fd = os.open(destination.parent, os.O_RDONLY)
        except OSError:
            directory_fd = None
        if directory_fd is not None:
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination


def read_manifest(path: str | os.PathLike[str]) -> ForecastSnapshot:
    """Read and fully validate a forecast snapshot manifest."""

    return ForecastSnapshot.from_json(Path(path).read_bytes())
