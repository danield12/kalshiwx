"""Point-in-time-safe joins between base tensors and spatial patch stores.

The patch feature store is intentionally append-only and source-oriented,
while training datasets are target-date-oriented.  This module is the small,
strict boundary between the two: it selects an *exact* scheduled issuance for
each target date, verifies persisted provenance, and masks any record that was
not publicly available by the forecast decision time.

An older issuance is never used as an implicit fallback.  That matters for
weather backtests because silently substituting yesterday's run both changes
the feature meaning and hides operational data outages.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from .feature_store import PATCH_STORE_SCHEMA_VERSION, PatchStoreSchema
from .patches import Int16Packing, PatchSpec
from .timing import chicago_decision_time


PATCH_FUSION_DATASET_SCHEMA_VERSION = "patch_fusion_v1"
DEFAULT_MAX_MATERIALIZED_BYTES = 8 * 1024**3
UTC = timezone.utc


class PatchDatasetError(ValueError):
    """Raised when a patch store or target-date join is ambiguous or unsafe."""


def _parse_datetime(value: object, field: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise PatchDatasetError(f"{field} must be a non-empty ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise PatchDatasetError(f"invalid {field}: {value!r}") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise PatchDatasetError(f"{field} must be timezone-aware")
    return parsed.astimezone(UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def schema_from_dict(value: Mapping[str, object]) -> PatchStoreSchema:
    """Reconstruct and validate a :class:`PatchStoreSchema` from Zarr attrs."""

    if not isinstance(value, Mapping):
        raise PatchDatasetError("patch schema must be a JSON object")
    allowed = {
        "schema_version", "source", "feature_block", "patch", "channels",
        "time_count", "packing", "extractor_version",
    }
    unknown = set(value) - allowed
    if unknown:
        raise PatchDatasetError(f"unknown patch schema fields: {', '.join(sorted(unknown))}")
    missing = allowed - set(value)
    if missing:
        raise PatchDatasetError(f"missing patch schema fields: {', '.join(sorted(missing))}")
    patch = value["patch"]
    packing = value["packing"]
    if not isinstance(patch, Mapping) or not isinstance(packing, Mapping):
        raise PatchDatasetError("patch and packing schema fields must be JSON objects")
    try:
        return PatchStoreSchema(
            source=str(value["source"]),
            feature_block=str(value["feature_block"]),
            patch=PatchSpec(
                name=str(patch["name"]), rows=int(patch["rows"]),
                columns=int(patch["columns"]), spacing_km=float(patch["spacing_km"]),
                version=int(patch["version"]),
            ),
            channels=tuple(str(item) for item in value["channels"]),
            time_count=int(value["time_count"]),
            packing=Int16Packing(
                tuple(float(item) for item in packing["scales"]),
                tuple(float(item) for item in packing["offsets"]),
            ),
            extractor_version=str(value["extractor_version"]),
            schema_version=int(value["schema_version"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise PatchDatasetError(f"invalid patch schema: {error}") from error


def schema_from_json(value: str) -> PatchStoreSchema:
    try:
        decoded = json.loads(value)
    except (TypeError, json.JSONDecodeError) as error:
        raise PatchDatasetError("schema_json is not valid JSON") from error
    return schema_from_dict(decoded)


@dataclass(frozen=True, slots=True)
class IssueSchedule:
    """UTC issuance expected for each target date."""

    hour: int
    minute: int = 0
    day_offset: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.hour, bool) or not isinstance(self.hour, int) or not 0 <= self.hour <= 23:
            raise ValueError("issue hour must be in [0, 23]")
        if isinstance(self.minute, bool) or not isinstance(self.minute, int) or not 0 <= self.minute <= 59:
            raise ValueError("issue minute must be in [0, 59]")
        if isinstance(self.day_offset, bool) or not isinstance(self.day_offset, int):
            raise ValueError("issue day offset must be an integer")

    def for_target(self, target_date: date) -> datetime:
        return datetime.combine(
            target_date + timedelta(days=self.day_offset),
            time(self.hour, self.minute), UTC,
        )

    def to_dict(self) -> dict[str, int]:
        return {"hour": self.hour, "minute": self.minute, "day_offset": self.day_offset}


@dataclass(frozen=True, slots=True)
class DecisionSchedule:
    """Optional fixed UTC decision lane, overriding the Chicago defaults."""

    hour: int
    minute: int = 0
    day_offset: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.hour, bool) or not isinstance(self.hour, int) or not 0 <= self.hour <= 23:
            raise ValueError("decision hour must be in [0, 23]")
        if isinstance(self.minute, bool) or not isinstance(self.minute, int) or not 0 <= self.minute <= 59:
            raise ValueError("decision minute must be in [0, 59]")
        if isinstance(self.day_offset, bool) or not isinstance(self.day_offset, int):
            raise ValueError("decision day offset must be an integer")

    def for_target(self, target_date: date) -> datetime:
        return datetime.combine(
            target_date + timedelta(days=self.day_offset),
            time(self.hour, self.minute), UTC,
        )

    def to_dict(self) -> dict[str, int]:
        return {"hour": self.hour, "minute": self.minute, "day_offset": self.day_offset}


@dataclass(frozen=True, slots=True)
class PatchRecordRef:
    shard: Path
    row_index: int
    record_id: str
    site: str
    issued_at: datetime
    available_at: datetime
    ingested_at: datetime
    valid_times: tuple[datetime, ...]
    source_checksum: str
    snapshot_hash: str | None


@dataclass(frozen=True, slots=True)
class PatchSelection:
    """Metadata-only result suitable for a future lazy/batched loader."""

    target_date: date
    decision_time: datetime
    expected_issued_at: datetime
    status: str
    reference: PatchRecordRef | None


def _valid_times(row: Mapping[str, object]) -> tuple[datetime, ...]:
    from_list = row.get("valid_times")
    from_json = row.get("valid_times_json")
    if from_json is not None:
        try:
            decoded = json.loads(str(from_json))
        except json.JSONDecodeError as error:
            raise PatchDatasetError("valid_times_json is not valid JSON") from error
        if from_list is not None and list(from_list) != decoded:
            raise PatchDatasetError("valid_times and valid_times_json disagree")
        raw = decoded
    else:
        raw = from_list
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise PatchDatasetError("patch index is missing valid_times")
    return tuple(_parse_datetime(item, "valid_time") for item in raw)


class PatchShardReader:
    """Read-only, validated view of one patch-geometry directory.

    ``directory`` is the directory containing monthly ``.zarr`` and
    ``.parquet`` pairs, for example ``.../core-surface/fine-v1-64x64-3km``.
    """

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        shards = sorted(self.directory.glob("????-??.zarr"))
        if not shards:
            raise PatchDatasetError(f"no monthly Zarr shards found in {self.directory}")
        self.schema: PatchStoreSchema | None = None
        self.records: dict[tuple[str, datetime], list[PatchRecordRef]] = {}
        self.valid_time_records: dict[
            tuple[str, datetime], list[PatchRecordRef]
        ] = {}
        self._groups: dict[Path, object] = {}
        for shard in shards:
            self._load_shard(shard)
        assert self.schema is not None

    def _load_shard(self, shard: Path) -> None:
        import pyarrow.parquet as parquet
        import zarr

        group = zarr.open_group(shard, mode="r")
        schema_json = group.attrs.get("schema_json")
        schema = schema_from_json(schema_json)
        if schema.schema_version != PATCH_STORE_SCHEMA_VERSION:
            raise PatchDatasetError(f"unsupported schema version in {shard}")
        if self.schema is None:
            self.schema = schema
        elif self.schema.canonical_json != schema.canonical_json:
            raise PatchDatasetError(f"schema changed across monthly shards at {shard}")
        index_path = shard.with_suffix(".parquet")
        if not index_path.exists():
            raise PatchDatasetError(f"missing Parquet index for {shard}")
        rows = parquet.read_table(index_path).to_pylist()
        if "values" not in group:
            raise PatchDatasetError(f"missing values array in {shard}")
        values = group["values"]
        expected_tail = (schema.time_count, len(schema.channels), *schema.patch.shape)
        if tuple(values.shape[1:]) != expected_tail:
            raise PatchDatasetError(
                f"tensor shape {values.shape} does not match schema {(None, *expected_tail)} in {shard}"
            )
        if values.shape[0] != len(rows):
            raise PatchDatasetError(f"index/tensor row mismatch in {shard}")
        seen_rows: set[int] = set()
        for row in rows:
            reference = self._validate_row(row, shard, len(rows))
            if reference.row_index in seen_rows:
                raise PatchDatasetError(f"duplicate row_index {reference.row_index} in {index_path}")
            seen_rows.add(reference.row_index)
            self.records.setdefault((reference.site, reference.issued_at), []).append(reference)
            # Only NDFD is selected by target valid time. Other production
            # products use exact issue cycles, so indexing all of their valid
            # hours would multiply startup memory and work for no benefit.
            if schema.source == "ndfd":
                for valid_at in reference.valid_times:
                    self.valid_time_records.setdefault(
                        (reference.site, valid_at), [],
                    ).append(reference)
        if seen_rows != set(range(len(rows))):
            raise PatchDatasetError(f"row_index values are not contiguous in {index_path}")

    def _validate_row(
        self, row: Mapping[str, object], shard: Path, row_count: int,
    ) -> PatchRecordRef:
        assert self.schema is not None
        required = {
            "record_id", "site", "issued_at", "available_at", "ingested_at",
            "source_checksum", "schema_hash", "row_index",
        }
        missing = required - set(row)
        if missing:
            raise PatchDatasetError(f"missing patch index fields: {', '.join(sorted(missing))}")
        schema = self.schema
        if str(row["schema_hash"]) != schema.content_hash:
            raise PatchDatasetError(f"schema_hash mismatch in {shard}")
        site_value = row["site"]
        if not isinstance(site_value, str) or not site_value.strip():
            raise PatchDatasetError("site must be non-empty")
        site = site_value
        issued = _parse_datetime(row["issued_at"], "issued_at")
        available = _parse_datetime(row["available_at"], "available_at")
        ingested = _parse_datetime(row["ingested_at"], "ingested_at")
        if available < issued:
            raise PatchDatasetError("available_at cannot precede issued_at")
        if ingested < available:
            raise PatchDatasetError("ingested_at cannot precede available_at")
        if issued.strftime("%Y-%m") != shard.stem:
            raise PatchDatasetError(f"issued_at is stored in the wrong monthly shard: {shard}")
        valid_times = _valid_times(row)
        if len(valid_times) != schema.time_count:
            raise PatchDatasetError("valid_times length does not match patch schema")
        if any(right <= left for left, right in zip(valid_times, valid_times[1:])):
            raise PatchDatasetError("valid_times must be strictly increasing")
        raw_index = row["row_index"]
        if isinstance(raw_index, bool) or not isinstance(raw_index, (int, np.integer)):
            raise PatchDatasetError("row_index must be an integer")
        row_index = int(raw_index)
        if not 0 <= row_index < row_count:
            raise PatchDatasetError("row_index is outside its shard")
        checksum_value, record_value = row["source_checksum"], row["record_id"]
        if (
            not isinstance(checksum_value, str) or not checksum_value.strip()
            or not isinstance(record_value, str) or not record_value.strip()
        ):
            raise PatchDatasetError("source_checksum and record_id must be non-empty")
        checksum, record_id = checksum_value, record_value
        snapshot = row.get("snapshot_hash")
        if snapshot is not None and not isinstance(snapshot, str):
            raise PatchDatasetError("snapshot_hash must be a string or null")
        snapshot_hash = snapshot
        base = {
            "site": site,
            "issued_at": _iso(issued),
            "available_at": _iso(available),
            "ingested_at": _iso(ingested),
            "valid_times": [_iso(item) for item in valid_times],
            "source_checksum": checksum,
            "snapshot_hash": snapshot_hash,
            "schema_hash": schema.content_hash,
        }
        expected_id = hashlib.sha256(_canonical(base).encode("utf-8")).hexdigest()
        if record_id != expected_id:
            raise PatchDatasetError(f"record_id provenance hash mismatch in {shard}")
        return PatchRecordRef(
            shard=shard, row_index=row_index, record_id=record_id, site=site,
            issued_at=issued, available_at=available, ingested_at=ingested,
            valid_times=valid_times, source_checksum=checksum, snapshot_hash=snapshot_hash,
        )

    def select(self, site: str, issued_at: datetime) -> PatchRecordRef | None:
        if issued_at.tzinfo is None or issued_at.utcoffset() is None:
            raise ValueError("issued_at must be timezone-aware")
        candidates = self.records.get((site, issued_at.astimezone(UTC)), ())
        if len(candidates) > 1:
            signatures = {
                (
                    item.available_at,
                    item.valid_times,
                    item.source_checksum,
                    item.snapshot_hash,
                )
                for item in candidates
            }
            if len(signatures) == 1:
                import zarr

                packed = []
                for item in candidates:
                    if item.shard not in self._groups:
                        self._groups[item.shard] = zarr.open_group(item.shard, mode="r")
                    packed.append(
                        np.asarray(self._groups[item.shard]["values"][item.row_index])
                    )
                if all(np.array_equal(packed[0], value) for value in packed[1:]):
                    return min(
                        candidates,
                        key=lambda item: (item.ingested_at, item.row_index),
                    )
            raise PatchDatasetError(
                f"ambiguous patch records for {site} at {_iso(issued_at)}: "
                f"{len(candidates)} non-identical rows"
            )
        return candidates[0] if candidates else None

    def read(self, reference: PatchRecordRef) -> tuple[np.ndarray, np.ndarray]:
        packed = self.read_packed_many((reference,))[0]
        values, available = self.schema.packing.decode(packed, channel_axis=1)
        available = np.asarray(available, dtype=bool) & np.isfinite(values)
        values = np.asarray(values, dtype=np.float32)
        values[~available] = np.nan
        return values, available

    def read_packed_many(
        self, references: Sequence[PatchRecordRef],
    ) -> np.ndarray:
        """Read several records with one Zarr selection per physical shard."""

        import zarr

        references = tuple(references)
        assert self.schema is not None
        tail = (
            self.schema.time_count,
            len(self.schema.channels),
            *self.schema.patch.shape,
        )
        output = np.empty((len(references), *tail), dtype=np.int16)
        grouped: dict[Path, list[tuple[int, PatchRecordRef]]] = {}
        for position, reference in enumerate(references):
            if reference.shard.parent != self.directory:
                raise PatchDatasetError(
                    f"patch reference is outside reader directory: {reference.shard}"
                )
            grouped.setdefault(reference.shard, []).append((position, reference))
        for shard, selected in grouped.items():
            if shard not in self._groups:
                self._groups[shard] = zarr.open_group(shard, mode="r")
            array = self._groups[shard]["values"]
            indices = [item.row_index for _, item in selected]
            packed = np.asarray(array.oindex[indices])
            if packed.shape != (len(indices), *tail) or packed.dtype != np.int16:
                raise PatchDatasetError(
                    f"batched packed tensor has unexpected shape or dtype in {shard}"
                )
            for local, (position, _reference) in enumerate(selected):
                output[position] = packed[local]
        return output

    def read_many(
        self, references: Sequence[PatchRecordRef],
    ) -> tuple[np.ndarray, np.ndarray]:
        packed = self.read_packed_many(references)
        values, available = self.schema.packing.decode(packed, channel_axis=2)
        available = np.asarray(available, dtype=bool) & np.isfinite(values)
        values = np.asarray(values, dtype=np.float32)
        values[~available] = np.nan
        return values, available


class CompositePatchReader:
    """One logical feature block spanning compatible source directories.

    This is primarily used for GOES operational satellite transitions. A
    site/issuance must resolve to at most one physical reader.
    """

    def __init__(self, readers: Sequence[PatchShardReader]):
        self.readers = tuple(readers)
        if not self.readers:
            raise ValueError("at least one patch reader is required")
        self.schema = self.readers[0].schema
        comparable = (
            "feature_block", "patch", "channels", "time_count", "packing",
            "extractor_version",
        )
        for reader in self.readers[1:]:
            different = [
                field for field in comparable
                if getattr(reader.schema, field) != getattr(self.schema, field)
            ]
            if different:
                raise PatchDatasetError(
                    "composite patch readers differ in " + ", ".join(different)
                )

    def select(self, site: str, issued_at: datetime) -> PatchRecordRef | None:
        candidates = [
            reference for reader in self.readers
            if (reference := reader.select(site, issued_at)) is not None
        ]
        if len(candidates) > 1:
            raise PatchDatasetError(
                f"ambiguous composite patch records for {site} at {_iso(issued_at)}"
            )
        return candidates[0] if candidates else None

    def read(self, reference: PatchRecordRef) -> tuple[np.ndarray, np.ndarray]:
        for reader in self.readers:
            if reference.shard.parent == reader.directory:
                return reader.read(reference)
        raise PatchDatasetError(
            f"patch reference is outside the composite reader: {reference.shard}"
        )

    def read_many(
        self, references: Sequence[PatchRecordRef],
    ) -> tuple[np.ndarray, np.ndarray]:
        packed = self.read_packed_many(references)
        values, available = self.schema.packing.decode(packed, channel_axis=2)
        available = np.asarray(available, dtype=bool) & np.isfinite(values)
        values = np.asarray(values, dtype=np.float32)
        values[~available] = np.nan
        return values, available

    def read_packed_many(
        self, references: Sequence[PatchRecordRef],
    ) -> np.ndarray:
        """Read packed records spanning compatible physical readers."""

        references = tuple(references)
        tail = (
            self.schema.time_count,
            len(self.schema.channels),
            *self.schema.patch.shape,
        )
        packed = np.empty((len(references), *tail), dtype=np.int16)
        grouped: dict[PatchShardReader, list[tuple[int, PatchRecordRef]]] = {}
        for position, reference in enumerate(references):
            reader = next(
                (
                    candidate for candidate in self.readers
                    if reference.shard.parent == candidate.directory
                ),
                None,
            )
            if reader is None:
                raise PatchDatasetError(
                    f"patch reference is outside the composite reader: {reference.shard}"
                )
            grouped.setdefault(reader, []).append((position, reference))
        for reader, selected in grouped.items():
            batch = reader.read_packed_many([
                reference for _position, reference in selected
            ])
            for local, (position, _reference) in enumerate(selected):
                packed[position] = batch[local]
        return packed


@dataclass(frozen=True, slots=True)
class PatchBlockInput:
    """Named tensor input and its point-in-time issuance schedule."""

    name: str
    reader: PatchShardReader | CompositePatchReader
    issue_schedule: IssueSchedule

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ValueError("patch block name must be a lowercase identifier")


@dataclass(slots=True)
class JoinedPatchBlock:
    values: np.ndarray
    mask: np.ndarray
    present: np.ndarray
    status: np.ndarray
    issued_at: np.ndarray
    available_at: np.ndarray
    ingested_at: np.ndarray
    record_id: np.ndarray
    source_checksum: np.ndarray
    snapshot_hash: np.ndarray
    valid_times: np.ndarray

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {
            prefix: self.values,
            f"{prefix}_mask": self.mask,
            f"{prefix}_present": self.present,
            f"{prefix}_status": self.status,
            f"{prefix}_issued_at": self.issued_at,
            f"{prefix}_available_at": self.available_at,
            f"{prefix}_ingested_at": self.ingested_at,
            f"{prefix}_record_id": self.record_id,
            f"{prefix}_source_checksum": self.source_checksum,
            f"{prefix}_snapshot_hash": self.snapshot_hash,
            f"{prefix}_valid_times": self.valid_times,
        }


def select_patch_references(
    reader: PatchShardReader,
    target_dates: Sequence[date],
    decision_times: Sequence[datetime],
    site: str,
    issue_schedule: IssueSchedule,
    require_ingested_by_decision: bool = False,
) -> tuple[PatchSelection, ...]:
    """Select and cutoff-classify rows without materializing patch tensors."""

    if len(target_dates) != len(decision_times):
        raise ValueError("target_dates and decision_times must have equal length")
    selected: list[PatchSelection] = []
    for target_date, decision_time in zip(target_dates, decision_times):
        if decision_time.tzinfo is None or decision_time.utcoffset() is None:
            raise ValueError("decision times must be timezone-aware")
        decision_time = decision_time.astimezone(UTC)
        expected_issue = issue_schedule.for_target(target_date)
        reference = reader.select(site, expected_issue)
        if reference is None:
            status = "missing"
        elif reference.issued_at > decision_time:
            status = "issued_after_decision"
        elif reference.available_at > decision_time:
            status = "available_after_decision"
        elif require_ingested_by_decision and reference.ingested_at > decision_time:
            status = "ingested_after_decision"
        else:
            status = "usable"
        selected.append(PatchSelection(
            target_date=target_date, decision_time=decision_time,
            expected_issued_at=expected_issue, status=status, reference=reference,
        ))
    return tuple(selected)


def _join_block(
    reader: PatchShardReader,
    target_dates: Sequence[date],
    decision_times: Sequence[datetime],
    site: str,
    issue_schedule: IssueSchedule,
    require_ingested_by_decision: bool,
) -> JoinedPatchBlock:
    schema = reader.schema
    shape = (len(target_dates), schema.time_count, len(schema.channels), *schema.patch.shape)
    values = np.full(shape, np.nan, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    present = np.zeros(len(target_dates), dtype=bool)
    status = np.full(len(target_dates), "missing", dtype="U32")
    issued_text = np.full(len(target_dates), "", dtype="U32")
    available_text = np.full(len(target_dates), "", dtype="U32")
    ingested_text = np.full(len(target_dates), "", dtype="U32")
    record_id = np.full(len(target_dates), "", dtype="U64")
    checksum = np.full(len(target_dates), "", dtype="U128")
    snapshot = np.full(len(target_dates), "", dtype="U128")
    valid_times = np.full((len(target_dates), schema.time_count), "", dtype="U32")
    selections = select_patch_references(
        reader, target_dates, decision_times, site, issue_schedule,
        require_ingested_by_decision,
    )
    for index, selection in enumerate(selections):
        reference = selection.reference
        if reference is None:
            continue
        issued_text[index] = _iso(reference.issued_at)
        available_text[index] = _iso(reference.available_at)
        ingested_text[index] = _iso(reference.ingested_at)
        record_id[index] = reference.record_id
        checksum[index] = reference.source_checksum
        snapshot[index] = reference.snapshot_hash or ""
        valid_times[index] = [_iso(item) for item in reference.valid_times]
        status[index] = selection.status
        if selection.status != "usable":
            continue
        block_values, block_mask = reader.read(reference)
        values[index] = block_values
        mask[index] = block_mask
        present[index] = True
        status[index] = "usable"
    return JoinedPatchBlock(
        values, mask, present, status, issued_text, available_text, ingested_text,
        record_id, checksum, snapshot, valid_times,
    )


def _validate_base_dataset(base: Mapping[str, np.ndarray]) -> tuple[list[date], int]:
    required = {"dates", "sequence", "target", "baseline", "feature_names"}
    missing = required - set(base)
    if missing:
        raise PatchDatasetError(f"base dataset is missing: {', '.join(sorted(missing))}")
    dates = np.asarray(base["dates"])
    if dates.ndim != 1:
        raise PatchDatasetError("base dates must be one-dimensional")
    try:
        target_dates = [date.fromisoformat(str(item)) for item in dates]
    except ValueError as error:
        raise PatchDatasetError("base dates must use YYYY-MM-DD") from error
    count = len(target_dates)
    if len(set(target_dates)) != count or target_dates != sorted(target_dates):
        raise PatchDatasetError("base dates must be unique and sorted")
    if np.asarray(base["sequence"]).ndim != 3 or len(base["sequence"]) != count:
        raise PatchDatasetError("base sequence must have shape [sample, time, feature]")
    target = np.asarray(base["target"])
    baseline = np.asarray(base["baseline"])
    if target.shape != (count,) or baseline.shape != (count,):
        raise PatchDatasetError("base target and baseline must be one-dimensional and match dates")
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(baseline)):
        raise PatchDatasetError("base target and baseline must be finite")
    if np.asarray(base["feature_names"]).ndim != 1:
        raise PatchDatasetError("base feature_names must be one-dimensional")
    if len(base["feature_names"]) != np.asarray(base["sequence"]).shape[2]:
        raise PatchDatasetError("base feature_names do not match sequence channels")
    return target_dates, count


def _compatible_geometry_pair(fine: PatchShardReader, context: PatchShardReader) -> None:
    left, right = fine.schema, context.schema
    fields = ("source", "feature_block", "channels", "time_count", "packing", "extractor_version")
    different = [field for field in fields if getattr(left, field) != getattr(right, field)]
    if different:
        raise PatchDatasetError(
            "fine/context schemas differ outside geometry: " + ", ".join(different)
        )
    if left.patch.identifier == right.patch.identifier:
        raise PatchDatasetError("fine and context stores use the same patch geometry")


def estimate_materialized_bytes(
    sample_count: int,
    base_sequence: np.ndarray,
    fine_schema: PatchStoreSchema,
    context_schema: PatchStoreSchema,
) -> int:
    """Conservative in-memory size of float32 values plus boolean masks."""

    if sample_count < 0:
        raise ValueError("sample_count cannot be negative")
    patch_elements = 0
    for schema in (fine_schema, context_schema):
        patch_elements += (
            sample_count * schema.time_count * len(schema.channels)
            * schema.patch.rows * schema.patch.columns
        )
    # Four bytes per float32 value and one byte per explicit boolean mask.
    # Include a float32 copy of the base sequence and a small 10% allowance
    # for provenance arrays and per-record decode buffers.
    payload = patch_elements * 5 + np.asarray(base_sequence, dtype=np.float32).nbytes
    return int(payload * 1.1)


def assemble_patch_fusion_dataset(
    base: Mapping[str, np.ndarray],
    fine_reader: PatchShardReader,
    context_reader: PatchShardReader,
    *,
    site: str,
    target_kind: str,
    issue_schedule: IssueSchedule,
    decision_schedule: DecisionSchedule | None = None,
    require_ingested_by_decision: bool = False,
    max_output_bytes: int | None = DEFAULT_MAX_MATERIALIZED_BYTES,
) -> dict[str, np.ndarray]:
    """Join base samples to fine/context tensors without dropping missing days."""

    if target_kind not in {"high", "low"}:
        raise ValueError("target_kind must be 'high' or 'low'")
    if not site.strip():
        raise ValueError("site must be non-empty")
    target_dates, count = _validate_base_dataset(base)
    _compatible_geometry_pair(fine_reader, context_reader)
    estimated_bytes = estimate_materialized_bytes(
        count, base["sequence"], fine_reader.schema, context_reader.schema,
    )
    if max_output_bytes is not None:
        if isinstance(max_output_bytes, bool) or max_output_bytes < 1:
            raise ValueError("max_output_bytes must be positive or None")
        if estimated_bytes > max_output_bytes:
            estimate_gib = estimated_bytes / 1024**3
            limit_gib = max_output_bytes / 1024**3
            raise PatchDatasetError(
                f"materialized dataset is estimated at {estimate_gib:.2f} GiB, above the "
                f"{limit_gib:.2f} GiB limit; raise max_output_bytes only if sufficient memory "
                "is available, or consume select_patch_references() lazily"
            )
    if decision_schedule is None:
        decision: Callable[[date], datetime] = lambda item: chicago_decision_time(item, target_kind)
        decision_description: object = {"kind": "chicago_default", "target_kind": target_kind}
    else:
        decision = decision_schedule.for_target
        decision_description = {"kind": "fixed_utc", **decision_schedule.to_dict()}
    decision_times = [decision(item) for item in target_dates]
    fine = _join_block(
        fine_reader, target_dates, decision_times, site, issue_schedule,
        require_ingested_by_decision,
    )
    context = _join_block(
        context_reader, target_dates, decision_times, site, issue_schedule,
        require_ingested_by_decision,
    )
    # Provenance must agree even when both tensors were correctly masked as
    # late.  ``present`` means usable values; non-empty IDs mean records exist.
    both = (fine.record_id != "") & (context.record_id != "")
    mismatches = np.flatnonzero(
        both & (
            (fine.issued_at != context.issued_at)
            | (fine.source_checksum != context.source_checksum)
            | np.any(fine.valid_times != context.valid_times, axis=1)
        )
    )
    if mismatches.size:
        raise PatchDatasetError(
            f"fine/context provenance differs for target date {target_dates[int(mismatches[0])]}"
        )
    base_schema = str(base["schema_version"]) if "schema_version" in base else "unknown"
    arrays: dict[str, np.ndarray] = {
        "dataset_schema_version": np.asarray(PATCH_FUSION_DATASET_SCHEMA_VERSION),
        "base_schema_version": np.asarray(base_schema),
        "site": np.asarray(site),
        "target_kind": np.asarray(target_kind),
        "dates": np.asarray([item.isoformat() for item in target_dates]),
        "decision_times": np.asarray([_iso(item) for item in decision_times]),
        "target": np.asarray(base["target"], dtype=np.float32),
        "baseline": np.asarray(base["baseline"], dtype=np.float32),
        "base_sequence": np.asarray(base["sequence"], dtype=np.float32),
        "base_feature_names": np.asarray([str(item) for item in base["feature_names"]]),
        "issue_schedule_json": np.asarray(_canonical(issue_schedule.to_dict())),
        "decision_schedule_json": np.asarray(_canonical(decision_description)),
        "require_ingested_by_decision": np.asarray(require_ingested_by_decision),
        "estimated_materialized_bytes": np.asarray(estimated_bytes, dtype=np.int64),
        "fine_schema_json": np.asarray(fine_reader.schema.canonical_json),
        "context_schema_json": np.asarray(context_reader.schema.canonical_json),
        "fine_channels": np.asarray(fine_reader.schema.channels),
        "context_channels": np.asarray(context_reader.schema.channels),
        **fine.arrays("fine"),
        **context.arrays("context"),
    }
    return arrays


def build_patch_fusion_dataset(
    base_path: Path,
    fine_store: Path,
    context_store: Path,
    **kwargs: object,
) -> dict[str, np.ndarray]:
    """Load an existing v3 NPZ and return its joined patch-fusion arrays."""

    with np.load(base_path, allow_pickle=False) as loaded:
        base = {key: np.asarray(loaded[key]) for key in loaded.files}
    return assemble_patch_fusion_dataset(
        base, PatchShardReader(fine_store), PatchShardReader(context_store), **kwargs,
    )


def write_patch_fusion_dataset(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Atomically write a compressed, pickle-free patch-fusion NPZ."""

    output = Path(path)
    object_arrays = [
        key for key, value in arrays.items() if np.asarray(value).dtype.hasobject
    ]
    if object_arrays:
        raise PatchDatasetError(
            "object arrays would require pickle and cannot be written: "
            + ", ".join(sorted(object_arrays))
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".part")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)


__all__ = [
    "DEFAULT_MAX_MATERIALIZED_BYTES", "PATCH_FUSION_DATASET_SCHEMA_VERSION",
    "DecisionSchedule", "IssueSchedule", "JoinedPatchBlock", "PatchDatasetError",
    "PatchRecordRef", "PatchSelection", "PatchShardReader",
    "assemble_patch_fusion_dataset", "build_patch_fusion_dataset", "schema_from_dict",
    "schema_from_json", "select_patch_references", "estimate_materialized_bytes",
    "write_patch_fusion_dataset",
]
