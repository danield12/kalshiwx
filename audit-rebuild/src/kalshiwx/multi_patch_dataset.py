"""Point-in-time joins for every gridded feature block used by fusion models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Callable, Mapping, Sequence

import numpy as np

from .patch_dataset import (
    DEFAULT_MAX_MATERIALIZED_BYTES,
    CompositePatchReader,
    DecisionSchedule,
    IssueSchedule,
    JoinedPatchBlock,
    PatchDatasetError,
    PatchRecordRef,
    PatchShardReader,
    _canonical,
    _iso,
    _validate_base_dataset,
)
from .timing import chicago_decision_time


UTC = timezone.utc
MULTI_PATCH_DATASET_SCHEMA_VERSION = "patch_fusion_v2"


@dataclass(frozen=True, slots=True)
class ValidTimeSchedule:
    """Expected valid time for products whose issuance is not on a fixed cycle."""

    hour: int
    minute: int = 0
    day_offset: int = 0

    def __post_init__(self) -> None:
        if not 0 <= self.hour <= 23 or not 0 <= self.minute <= 59:
            raise ValueError("valid-time hour/minute is outside its UTC range")

    def for_target(self, target_date: date) -> datetime:
        return datetime.combine(
            target_date + timedelta(days=self.day_offset),
            time(self.hour, self.minute), UTC,
        )

    def to_dict(self) -> dict[str, int]:
        return {"hour": self.hour, "minute": self.minute, "day_offset": self.day_offset}


@dataclass(frozen=True, slots=True)
class PatchBlock:
    """One named spatial tensor, optionally spanning compatible archives."""

    name: str
    reader: PatchShardReader | CompositePatchReader
    issue_schedule: IssueSchedule | None = None
    valid_time_schedule: ValidTimeSchedule | None = None

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ValueError("patch block name must be a lowercase identifier")
        if (self.issue_schedule is None) == (self.valid_time_schedule is None):
            raise ValueError("patch block needs exactly one selection schedule")

    def schedule_dict(self) -> dict[str, object]:
        if self.issue_schedule is not None:
            return {"kind": "exact_issue", **self.issue_schedule.to_dict()}
        assert self.valid_time_schedule is not None
        return {"kind": "target_valid_time", **self.valid_time_schedule.to_dict()}


def _physical_readers(reader: PatchShardReader | CompositePatchReader) -> tuple[PatchShardReader, ...]:
    return reader.readers if isinstance(reader, CompositePatchReader) else (reader,)


def _valid_time_reference(
    reader: PatchShardReader | CompositePatchReader,
    *,
    site: str,
    expected_valid_at: datetime,
    decision_time: datetime,
) -> PatchRecordRef | None:
    candidates: list[PatchRecordRef] = []
    for physical in _physical_readers(reader):
        candidates.extend(
            reference
            for reference in physical.valid_time_records.get(
                (site, expected_valid_at), (),
            )
            if reference.issued_at <= decision_time
        )
    if not candidates:
        return None
    latest_issue = max(item.issued_at for item in candidates)
    latest = [item for item in candidates if item.issued_at == latest_issue]
    if len(latest) != 1:
        raise PatchDatasetError(
            f"ambiguous patch records for {site} valid at {_iso(expected_valid_at)}"
        )
    return latest[0]


def _select_reference(
    block: PatchBlock,
    target_date: date,
    decision_time: datetime,
    site: str,
) -> PatchRecordRef | None:
    if block.issue_schedule is not None:
        return block.reader.select(site, block.issue_schedule.for_target(target_date))
    assert block.valid_time_schedule is not None
    return _valid_time_reference(
        block.reader,
        site=site,
        expected_valid_at=block.valid_time_schedule.for_target(target_date),
        decision_time=decision_time,
    )


def _join_block(
    block: PatchBlock,
    target_dates: Sequence[date],
    decision_times: Sequence[datetime],
    site: str,
    require_ingested_by_decision: bool,
) -> JoinedPatchBlock:
    schema = block.reader.schema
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
    for index, (target_date, decision_time) in enumerate(zip(target_dates, decision_times)):
        reference = _select_reference(block, target_date, decision_time, site)
        if reference is None:
            continue
        issued_text[index] = _iso(reference.issued_at)
        available_text[index] = _iso(reference.available_at)
        ingested_text[index] = _iso(reference.ingested_at)
        record_id[index] = reference.record_id
        checksum[index] = reference.source_checksum
        snapshot[index] = reference.snapshot_hash or ""
        valid_times[index] = [_iso(item) for item in reference.valid_times]
        if reference.issued_at > decision_time:
            status[index] = "issued_after_decision"
        elif reference.available_at > decision_time:
            status[index] = "available_after_decision"
        elif require_ingested_by_decision and reference.ingested_at > decision_time:
            status[index] = "ingested_after_decision"
        else:
            block_values, block_mask = block.reader.read(reference)
            values[index] = block_values
            mask[index] = block_mask
            present[index] = True
            status[index] = "usable"
    return JoinedPatchBlock(
        values, mask, present, status, issued_text, available_text, ingested_text,
        record_id, checksum, snapshot, valid_times,
    )


def estimate_multi_block_bytes(
    sample_count: int,
    base_sequence: np.ndarray,
    blocks: Sequence[PatchBlock],
) -> int:
    elements = sum(
        sample_count * block.reader.schema.time_count * len(block.reader.schema.channels)
        * block.reader.schema.patch.rows * block.reader.schema.patch.columns
        for block in blocks
    )
    payload = elements * 5 + np.asarray(base_sequence, dtype=np.float32).nbytes
    return int(payload * 1.1)


def assemble_multi_patch_dataset(
    base: Mapping[str, np.ndarray],
    blocks: Sequence[PatchBlock],
    *,
    site: str,
    target_kind: str,
    decision_schedule: DecisionSchedule | None = None,
    require_ingested_by_decision: bool = False,
    max_output_bytes: int | None = DEFAULT_MAX_MATERIALIZED_BYTES,
) -> dict[str, np.ndarray]:
    """Materialize all named patch blocks while retaining missing-era samples."""

    if target_kind not in {"high", "low"}:
        raise ValueError("target_kind must be 'high' or 'low'")
    blocks = tuple(blocks)
    if not blocks or len({block.name for block in blocks}) != len(blocks):
        raise ValueError("patch blocks must be non-empty and uniquely named")
    target_dates, count = _validate_base_dataset(base)
    estimated = estimate_multi_block_bytes(count, base["sequence"], blocks)
    if max_output_bytes is not None and estimated > max_output_bytes:
        raise PatchDatasetError(
            f"materialized dataset is estimated at {estimated / 1024**3:.2f} GiB, above "
            f"the {max_output_bytes / 1024**3:.2f} GiB limit"
        )
    if decision_schedule is None:
        decision_times = [chicago_decision_time(item, target_kind) for item in target_dates]
        decision_description: object = {"kind": "chicago_default", "target_kind": target_kind}
    else:
        decision_times = [decision_schedule.for_target(item) for item in target_dates]
        decision_description = {"kind": "fixed_utc", **decision_schedule.to_dict()}
    base_schema = str(base["schema_version"]) if "schema_version" in base else "unknown"
    arrays: dict[str, np.ndarray] = {
        "dataset_schema_version": np.asarray(MULTI_PATCH_DATASET_SCHEMA_VERSION),
        "base_schema_version": np.asarray(base_schema),
        "site": np.asarray(site),
        "target_kind": np.asarray(target_kind),
        "dates": np.asarray([item.isoformat() for item in target_dates]),
        "decision_times": np.asarray([_iso(item) for item in decision_times]),
        "target": np.asarray(base["target"], dtype=np.float32),
        "baseline": np.asarray(base["baseline"], dtype=np.float32),
        "base_sequence": np.asarray(base["sequence"], dtype=np.float32),
        "base_feature_names": np.asarray([str(item) for item in base["feature_names"]]),
        "patch_block_names": np.asarray([block.name for block in blocks]),
        "decision_schedule_json": np.asarray(_canonical(decision_description)),
        "require_ingested_by_decision": np.asarray(require_ingested_by_decision),
        "estimated_materialized_bytes": np.asarray(estimated, dtype=np.int64),
    }
    schedules: dict[str, object] = {}
    for block in blocks:
        joined = _join_block(
            block, target_dates, decision_times, site, require_ingested_by_decision,
        )
        arrays.update(joined.arrays(block.name))
        arrays[f"{block.name}_channels"] = np.asarray(block.reader.schema.channels)
        arrays[f"{block.name}_schema_json"] = np.asarray(block.reader.schema.canonical_json)
        schedules[block.name] = block.schedule_dict()
    arrays["patch_schedules_json"] = np.asarray(_canonical(schedules))
    return arrays


def _safe_name(*parts: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", "_".join(parts).lower()).strip("_")


def discover_patch_blocks(
    feature_root: Path,
    *,
    target_kind: str,
) -> tuple[PatchBlock, ...]:
    """Discover production NBM, HRRR, GOES, and lane-matched NDFD stores."""

    root = Path(feature_root) / "patches"
    directories = sorted({path.parent for path in root.glob("*/*/*/????-??.zarr")})
    grouped: dict[tuple[str, str, str], list[PatchShardReader]] = {}
    schedules: dict[tuple[str, str, str], IssueSchedule | ValidTimeSchedule] = {}
    for directory in directories:
        reader = PatchShardReader(directory)
        schema = reader.schema
        source = schema.source
        feature = schema.feature_block
        if source == "nbm":
            if "f001-f018" not in feature:
                continue
            schedule: IssueSchedule | ValidTimeSchedule = IssueSchedule(
                12 if target_kind == "high" else 0,
            )
            family = source
        elif source == "hrrr":
            if (
                not feature.startswith("snow-depth-conus-")
                or not feature.endswith("-v2")
            ):
                continue
            schedule = IssueSchedule(
                12 if target_kind == "high" else 0,
            )
            family = source
        elif source.startswith("goes"):
            lane_window = "0600-1400" if target_kind == "high" else "1800-0200"
            if lane_window not in feature:
                continue
            schedule = IssueSchedule(6, day_offset=0) if target_kind == "high" else IssueSchedule(18, day_offset=-1)
            family = "goes"
        elif source == "ndfd":
            if not feature.startswith(f"{target_kind}-"):
                continue
            schedule = ValidTimeSchedule(0, day_offset=1) if target_kind == "high" else ValidTimeSchedule(12)
            family = source
        else:
            continue
        key = (family, feature, schema.patch.identifier)
        grouped.setdefault(key, []).append(reader)
        schedules[key] = schedule
    result = []
    for key, readers in sorted(grouped.items()):
        family, feature, geometry = key
        reader = readers[0] if len(readers) == 1 else CompositePatchReader(readers)
        name = _safe_name(family, feature, geometry)
        schedule = schedules[key]
        result.append(PatchBlock(
            name=name, reader=reader,
            issue_schedule=schedule if isinstance(schedule, IssueSchedule) else None,
            valid_time_schedule=schedule if isinstance(schedule, ValidTimeSchedule) else None,
        ))
    return tuple(result)


def build_all_patch_dataset(
    base_path: Path,
    feature_root: Path,
    *, materialize: bool = False,
    blocks: Sequence[PatchBlock] | None = None,
    progress: Callable[[int, int], None] | None = None,
    **kwargs: object,
) -> dict[str, np.ndarray]:
    from .supplemental_features import append_downloaded_tabular_features

    with np.load(base_path, allow_pickle=False) as loaded:
        base = {key: np.asarray(loaded[key]) for key in loaded.files}
    base = append_downloaded_tabular_features(
        base, feature_root, site=str(kwargs["site"]),
        target_kind=str(kwargs["target_kind"]),
        progress=progress,
    )
    if blocks is None:
        blocks = discover_patch_blocks(
            feature_root, target_kind=str(kwargs["target_kind"]),
        )
    if materialize:
        return assemble_multi_patch_dataset(base, blocks, **kwargs)
    return assemble_lazy_patch_metadata(
        base, blocks, feature_root=feature_root, **kwargs,
    )


__all__ = [
    "PatchBlock", "ValidTimeSchedule", "assemble_multi_patch_dataset",
    "LazyPatchArray", "assemble_lazy_patch_metadata", "build_all_patch_dataset",
    "discover_patch_blocks", "estimate_multi_block_bytes", "load_multi_patch_dataset",
]


class LazyPatchArray:
    """NumPy-like sample axis backed by immutable patch-store references."""

    def __init__(
        self, block: PatchBlock, target_dates: Sequence[date],
        decision_times: Sequence[datetime], site: str,
        require_ingested_by_decision: bool, *, masks: bool = False,
    ) -> None:
        self.block = block
        self.target_dates = tuple(target_dates)
        self.decision_times = tuple(decision_times)
        self.site = site
        self.require_ingested_by_decision = require_ingested_by_decision
        self.masks = masks
        schema = block.reader.schema
        self.shape = (
            len(target_dates), schema.time_count, len(schema.channels),
            *schema.patch.shape,
        )
        self.ndim = 5
        self.dtype = np.dtype(bool if masks else np.float32)
        self.references: list[PatchRecordRef | None] = []
        self.usable: list[bool] = []
        for target_date, decision_time in zip(target_dates, decision_times):
            reference = _select_reference(block, target_date, decision_time, site)
            usable = bool(
                reference is not None
                and reference.issued_at <= decision_time
                and reference.available_at <= decision_time
                and (
                    not require_ingested_by_decision
                    or reference.ingested_at <= decision_time
                )
            )
            self.references.append(reference)
            self.usable.append(usable)

    def __len__(self) -> int:
        return self.shape[0]

    def read_pair(self, item):
        indices = np.arange(len(self))[item]
        scalar = np.asarray(indices).ndim == 0
        selected = [int(indices)] if scalar else [int(index) for index in np.asarray(indices).ravel()]
        values = np.full(
            (len(selected), *self.shape[1:]), np.nan, dtype=np.float32,
        )
        masks = np.zeros((len(selected), *self.shape[1:]), dtype=bool)
        usable = [
            (position, self.references[index])
            for position, index in enumerate(selected)
            if self.usable[index]
        ]
        if usable:
            batch_values, batch_masks = self.block.reader.read_many([
                reference for _position, reference in usable
            ])
            for local, (position, _reference) in enumerate(usable):
                values[position] = batch_values[local]
                masks[position] = batch_masks[local]
        if scalar:
            return values[0], masks[0]
        return values, masks

    def _one(self, index: int) -> np.ndarray:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        values, mask = self.read_pair(index)
        return mask if self.masks else values

    def __getitem__(self, item):
        if isinstance(item, (int, np.integer)):
            return self._one(int(item))
        indices = np.arange(len(self))[item]
        if np.asarray(indices).ndim == 0:
            return self._one(int(indices))
        return np.stack([self._one(int(index)) for index in np.asarray(indices).ravel()])


def assemble_lazy_patch_metadata(
    base: Mapping[str, np.ndarray], blocks: Sequence[PatchBlock], *,
    feature_root: Path, site: str, target_kind: str,
    decision_schedule: DecisionSchedule | None = None,
    require_ingested_by_decision: bool = False,
    max_output_bytes: int | None = None,
) -> dict[str, np.ndarray]:
    """Persist compact joins while leaving patch payloads in their Zarr stores."""

    del max_output_bytes
    target_dates, _count = _validate_base_dataset(base)
    if decision_schedule is None:
        decision_times = [chicago_decision_time(item, target_kind) for item in target_dates]
        decision_description: object = {"kind": "chicago_default", "target_kind": target_kind}
    else:
        decision_times = [decision_schedule.for_target(item) for item in target_dates]
        decision_description = {"kind": "fixed_utc", **decision_schedule.to_dict()}
    arrays: dict[str, np.ndarray] = {
        "dataset_schema_version": np.asarray(MULTI_PATCH_DATASET_SCHEMA_VERSION),
        "storage_mode": np.asarray("lazy_patch_stores_v1"),
        "patch_feature_root": np.asarray(str(Path(feature_root).resolve())),
        "base_schema_version": np.asarray(str(base.get("schema_version", "unknown"))),
        "site": np.asarray(site), "target_kind": np.asarray(target_kind),
        "dates": np.asarray([item.isoformat() for item in target_dates]),
        "decision_times": np.asarray([_iso(item) for item in decision_times]),
        "target": np.asarray(base["target"], dtype=np.float32),
        "baseline": np.asarray(base["baseline"], dtype=np.float32),
        "base_sequence": np.asarray(base["sequence"], dtype=np.float32),
        "base_feature_names": np.asarray([str(item) for item in base["feature_names"]]),
        "patch_block_names": np.asarray([block.name for block in blocks]),
        "decision_schedule_json": np.asarray(_canonical(decision_description)),
        "require_ingested_by_decision": np.asarray(require_ingested_by_decision),
    }
    schedules = {}
    for block in blocks:
        present, status = [], []
        for target_date, decision_time in zip(target_dates, decision_times):
            reference = _select_reference(block, target_date, decision_time, site)
            if reference is None:
                value = "missing"
            elif reference.issued_at > decision_time:
                value = "issued_after_decision"
            elif reference.available_at > decision_time:
                value = "available_after_decision"
            elif require_ingested_by_decision and reference.ingested_at > decision_time:
                value = "ingested_after_decision"
            else:
                value = "usable"
            status.append(value)
            present.append(value == "usable")
        arrays[f"{block.name}_present"] = np.asarray(present, dtype=bool)
        arrays[f"{block.name}_status"] = np.asarray(status, dtype="U32")
        arrays[f"{block.name}_channels"] = np.asarray(block.reader.schema.channels)
        arrays[f"{block.name}_schema_json"] = np.asarray(block.reader.schema.canonical_json)
        schedules[block.name] = block.schedule_dict()
    arrays["patch_schedules_json"] = np.asarray(_canonical(schedules))
    return arrays


def load_multi_patch_dataset(path: Path) -> dict[str, object]:
    """Load either a materialized v2 dataset or its lazy store-backed form."""

    with np.load(path, allow_pickle=False) as loaded:
        arrays: dict[str, object] = {key: np.asarray(loaded[key]) for key in loaded.files}
    if str(arrays.get("storage_mode", "")) != "lazy_patch_stores_v1":
        return arrays
    blocks = discover_patch_blocks(
        Path(str(arrays["patch_feature_root"])),
        target_kind=str(arrays["target_kind"]),
    )
    expected = tuple(str(value) for value in arrays["patch_block_names"])
    by_name = {block.name: block for block in blocks}
    if set(by_name) != set(expected):
        raise PatchDatasetError(
            "discovered patch blocks differ from the saved lazy dataset schema"
        )
    target_dates = [date.fromisoformat(str(value)) for value in arrays["dates"]]
    decision_times = [
        datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC)
        for value in arrays["decision_times"]
    ]
    require_ingested = bool(arrays["require_ingested_by_decision"])
    for name in expected:
        block = by_name[name]
        values = LazyPatchArray(
            block, target_dates, decision_times, str(arrays["site"]), require_ingested,
        )
        masks = LazyPatchArray(
            block, target_dates, decision_times, str(arrays["site"]), require_ingested,
            masks=True,
        )
        if not np.array_equal(np.asarray(values.usable), arrays[f"{name}_present"]):
            raise PatchDatasetError(f"lazy patch availability changed for block {name}")
        arrays[name] = values
        arrays[f"{name}_mask"] = masks
    return arrays
