"""Shared lazy-data and normalization utilities for pooled all-site CNNs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Mapping, Sequence

import numpy as np

from .multi_patch_dataset import (
    LazyPatchArray,
    PatchDatasetError,
    discover_patch_blocks,
)
from .multi_patch_training import (
    MultiInputNormalization,
    PatchNormalization,
)
from .patch_training import (
    _finish_moments,
    transform_patch_channels_numpy,
    transformed_patch_channel_names,
)
from .patches import INT16_MISSING


UTC = timezone.utc
CONTIGUOUS_CACHE_SCHEMA = "kalshiwx_pooled_contiguous_patch_cache_v1"


class ContiguousPackedPatchArray:
    """NumPy-like lazy patch array backed by one packed memory-mapped file."""

    def __init__(self, packed, packing, *, offset: int, length: int, masks=False):
        self.packed = packed
        self.packing = packing
        self.offset = int(offset)
        self.shape = (int(length), *tuple(packed.shape[1:]))
        self.ndim = len(self.shape)
        self.dtype = np.dtype(bool if masks else np.float32)
        self.masks = bool(masks)
        self.cache_key = str(Path(packed.filename).resolve())

    def __len__(self) -> int:
        return self.shape[0]

    def read_absolute_pair(self, indices):
        packed = np.asarray(self.packed[np.asarray(indices, dtype=np.int64)])
        values, available = self.packing.decode(packed, channel_axis=2)
        available = np.asarray(available, dtype=bool) & np.isfinite(values)
        values = np.asarray(values, dtype=np.float32)
        values[~available] = np.nan
        return values, available

    def read_pair(self, item):
        indices = np.arange(len(self))[item]
        scalar = np.asarray(indices).ndim == 0
        selected = np.asarray([indices] if scalar else indices, dtype=np.int64).ravel()
        values, available = self.read_absolute_pair(selected + self.offset)
        if scalar:
            return values[0], available[0]
        return values, available

    def __getitem__(self, item):
        values, available = self.read_pair(item)
        return available if self.masks else values


def _contiguous_cache_identity(lanes, name: str) -> dict[str, object]:
    hasher = hashlib.sha256()
    total_rows = 0
    tail = None
    schema_json = None
    for arrays in lanes:
        source = arrays[name]
        if not isinstance(source, LazyPatchArray):
            raise ValueError(f"contiguous cache requires lazy patch input: {name}")
        current_tail = tuple(int(value) for value in source.shape[1:])
        current_schema = source.block.reader.schema.canonical_json
        if tail is None:
            tail, schema_json = current_tail, current_schema
        elif current_tail != tail or current_schema != schema_json:
            raise ValueError(f"pooled cache schema differs by lane: {name}")
        hasher.update(str(arrays["site"]).encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(str(arrays["target_kind"]).encode("utf-8"))
        hasher.update(b"\0")
        for usable, reference in zip(source.usable, source.references, strict=True):
            token = reference.record_id if usable and reference is not None else "-"
            hasher.update(token.encode("ascii"))
            hasher.update(b"\n")
        total_rows += len(source)
    assert tail is not None and schema_json is not None
    return {
        "schema_version": CONTIGUOUS_CACHE_SCHEMA,
        "block": name,
        "rows": total_rows,
        "tail_shape": list(tail),
        "dtype": "int16",
        "patch_schema_json": schema_json,
        "record_fingerprint": hasher.hexdigest(),
    }


def attach_pooled_contiguous_cache(
    lanes: Sequence[dict[str, object]],
    blocks: Sequence[str],
    cache_dir: Path,
    *,
    max_chunk_bytes: int = 256 * 1024**2,
) -> dict[str, object]:
    """Build/reuse packed sample-major files and attach memory-mapped arrays."""

    lanes = tuple(lanes)
    if not lanes:
        raise ValueError("contiguous cache requires at least one lane")
    root = Path(cache_dir) / str(lanes[0]["target_kind"])
    root.mkdir(parents=True, exist_ok=True)
    inventory = {}
    offsets = np.cumsum([
        0, *(len(np.asarray(arrays["target"])) for arrays in lanes[:-1])
    ])
    for name in blocks:
        identity = _contiguous_cache_identity(lanes, name)
        fingerprint = str(identity["record_fingerprint"])
        stem = f"{hashlib.sha256(name.encode()).hexdigest()[:12]}-{fingerprint[:16]}"
        path = root / f"{stem}.npy"
        manifest_path = root / f"{stem}.json"
        expected_shape = (int(identity["rows"]), *identity["tail_shape"])
        expected_bytes = int(np.prod(expected_shape, dtype=np.int64)) * 2
        reusable = False
        if path.is_file() and manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                packed = np.load(path, mmap_mode="r", allow_pickle=False)
                reusable = bool(
                    manifest == identity
                    and packed.shape == expected_shape
                    and packed.dtype == np.dtype(np.int16)
                )
            except (OSError, ValueError, json.JSONDecodeError):
                reusable = False
        if not reusable:
            free = shutil.disk_usage(root).free
            if free < expected_bytes + 5 * 1024**3:
                raise ValueError(
                    f"insufficient free space for contiguous cache block {name}: "
                    f"need {expected_bytes / 1024**3:.1f} GiB plus 5 GiB reserve"
                )
            temporary = path.with_suffix(".npy.part")
            temporary.unlink(missing_ok=True)
            print(
                f"[cache] building {name}: {expected_bytes / 1024**3:.1f} GiB",
                flush=True,
            )
            packed = np.lib.format.open_memmap(
                temporary, mode="w+", dtype=np.int16, shape=expected_shape,
            )
            sample_bytes = int(np.prod(expected_shape[1:], dtype=np.int64)) * 2
            chunk_rows = max(1, min(64, max_chunk_bytes // sample_bytes))
            cursor = 0
            for lane_index, arrays in enumerate(lanes, start=1):
                source = arrays[name]
                for start in range(0, len(source), chunk_rows):
                    stop = min(len(source), start + chunk_rows)
                    chunk = np.full(
                        (stop - start, *expected_shape[1:]),
                        INT16_MISSING,
                        dtype=np.int16,
                    )
                    usable = [
                        (position, source.references[index])
                        for position, index in enumerate(range(start, stop))
                        if source.usable[index]
                    ]
                    if usable:
                        selected = source.block.reader.read_packed_many([
                            reference for _position, reference in usable
                        ])
                        for local, (position, _reference) in enumerate(usable):
                            chunk[position] = selected[local]
                    packed[cursor + start:cursor + stop] = chunk
                cursor += len(source)
                print(
                    f"[cache] {name}: lane {lane_index}/{len(lanes)}",
                    flush=True,
                )
            packed.flush()
            del packed
            os.replace(temporary, path)
            temporary_manifest = manifest_path.with_suffix(".json.part")
            temporary_manifest.write_text(
                json.dumps(identity, indent=2) + "\n", encoding="utf-8",
            )
            os.replace(temporary_manifest, manifest_path)
        else:
            print(f"[cache] reusing {name}: {path}", flush=True)
        packed = np.load(path, mmap_mode="r", allow_pickle=False)
        for arrays, offset in zip(lanes, offsets, strict=True):
            source = arrays[name]
            arrays[name] = ContiguousPackedPatchArray(
                packed, source.block.reader.schema.packing,
                offset=int(offset), length=len(source),
            )
            arrays[f"{name}_mask"] = ContiguousPackedPatchArray(
                packed, source.block.reader.schema.packing,
                offset=int(offset), length=len(source), masks=True,
            )
        inventory[name] = {
            **identity,
            "path": str(path),
            "bytes": expected_bytes,
        }
    return {
        "schema_version": CONTIGUOUS_CACHE_SCHEMA,
        "root": str(root),
        "blocks": inventory,
        "bytes": sum(item["bytes"] for item in inventory.values()),
    }


@dataclass(slots=True)
class TrainingLossEarlyStopper:
    """Stop after training NLL fails to improve by a meaningful amount."""

    patience: int = 8
    min_delta: float = 1e-4
    min_epochs: int = 20
    best_loss: float = float("inf")
    best_epoch: int = 0
    stale_epochs: int = 0

    def __post_init__(self) -> None:
        if (
            not isinstance(self.patience, int)
            or isinstance(self.patience, bool)
            or self.patience < 0
        ):
            raise ValueError("patience must be a nonnegative integer")
        if not np.isfinite(self.min_delta) or self.min_delta < 0.0:
            raise ValueError("min_delta must be finite and nonnegative")
        if (
            isinstance(self.min_epochs, bool)
            or not isinstance(self.min_epochs, int)
            or self.min_epochs < 1
        ):
            raise ValueError("min_epochs must be a positive integer")

    @property
    def enabled(self) -> bool:
        return self.patience > 0

    def update(self, epoch: int, loss: float) -> tuple[bool, bool]:
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1:
            raise ValueError("epoch must be a positive integer")
        if not np.isfinite(loss):
            raise ValueError("training loss must be finite")
        improved = loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = float(loss)
            self.best_epoch = epoch
            self.stale_epochs = 0
        else:
            self.stale_epochs += 1
        should_stop = bool(
            self.enabled
            and epoch >= self.min_epochs
            and self.stale_epochs >= self.patience
        )
        return improved, should_stop


def load_pooled_lazy_datasets(paths: Sequence[Path]) -> list[dict[str, object]]:
    """Load lane metadata while sharing one set of physical patch readers."""

    paths = tuple(Path(path) for path in paths)
    if not paths:
        raise ValueError("at least one pooled dataset path is required")
    lanes: list[dict[str, object]] = []
    shared_blocks = None
    expected_blocks = None
    expected_features = None
    expected_kind = None
    expected_root = None
    for path in paths:
        with np.load(path, allow_pickle=False) as loaded:
            arrays: dict[str, object] = {
                key: np.asarray(loaded[key]) for key in loaded.files
            }
        if str(arrays.get("storage_mode", "")) != "lazy_patch_stores_v1":
            raise PatchDatasetError(
                f"pooled CNN requires a lazy patch-store dataset: {path}"
            )
        kind = str(arrays["target_kind"])
        feature_root = Path(str(arrays["patch_feature_root"]))
        blocks = tuple(str(value) for value in arrays["patch_block_names"])
        features = tuple(str(value) for value in arrays["base_feature_names"])
        if shared_blocks is None:
            shared_blocks = discover_patch_blocks(feature_root, target_kind=kind)
            expected_blocks = blocks
            expected_features = features
            expected_kind = kind
            expected_root = feature_root
        elif (
            blocks != expected_blocks
            or features != expected_features
            or kind != expected_kind
            or feature_root != expected_root
        ):
            raise PatchDatasetError(f"pooled dataset schema differs: {path}")
        assert shared_blocks is not None and expected_blocks is not None
        by_name = {block.name: block for block in shared_blocks}
        if set(by_name) != set(expected_blocks):
            raise PatchDatasetError(
                "discovered patch blocks differ from the pooled dataset schema"
            )
        target_dates = [date.fromisoformat(str(value)) for value in arrays["dates"]]
        decision_times = [
            datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC)
            for value in arrays["decision_times"]
        ]
        require_ingested = bool(arrays["require_ingested_by_decision"])
        for name in expected_blocks:
            values = LazyPatchArray(
                by_name[name], target_dates, decision_times,
                str(arrays["site"]), require_ingested,
            )
            masks = LazyPatchArray(
                by_name[name], target_dates, decision_times,
                str(arrays["site"]), require_ingested, masks=True,
            )
            if not np.array_equal(
                np.asarray(values.usable), arrays[f"{name}_present"],
            ):
                raise PatchDatasetError(
                    f"lazy patch availability changed for {path}: {name}"
                )
            arrays[name] = values
            arrays[f"{name}_mask"] = masks
        lanes.append(arrays)
    return lanes


def fit_pooled_input_normalization(
    lanes: Sequence[Mapping[str, object]],
    train_masks: Sequence[np.ndarray],
    blocks: Sequence[str],
) -> MultiInputNormalization:
    """Fit one normalization contract across every selected site row."""

    lanes = tuple(lanes)
    train_masks = tuple(np.asarray(mask, dtype=bool) for mask in train_masks)
    if not lanes or len(lanes) != len(train_masks):
        raise ValueError("pooled lanes and training masks must be nonempty and aligned")
    features = int(np.asarray(lanes[0]["base_sequence"]).shape[2])
    base_total = np.zeros(features, dtype=np.float64)
    base_squared = np.zeros(features, dtype=np.float64)
    base_count = np.zeros(features, dtype=np.int64)
    target_total = 0.0
    target_squared = 0.0
    target_count = 0
    for arrays, train in zip(lanes, train_masks, strict=True):
        base = np.asarray(arrays["base_sequence"], dtype=np.float32)
        target = np.asarray(arrays["target"], dtype=np.float64)
        if base.shape[2] != features or train.shape != target.shape:
            raise ValueError("pooled lane shapes are incompatible")
        for index in np.flatnonzero(train):
            sample = base[index]
            available = np.isfinite(sample)
            clean = np.where(available, sample, 0.0)
            base_total += clean.sum(axis=0, dtype=np.float64)
            base_squared += (clean * clean).sum(axis=0, dtype=np.float64)
            base_count += available.sum(axis=0, dtype=np.int64)
        selected_target = target[train]
        target_total += float(selected_target.sum(dtype=np.float64))
        target_squared += float(np.square(selected_target).sum(dtype=np.float64))
        target_count += len(selected_target)
    if target_count == 0:
        raise ValueError("pooled training masks select no rows")
    base_mean, base_scale = _finish_moments(
        base_total, base_squared, base_count,
    )
    target_mean = target_total / target_count
    target_variance = target_squared / target_count - target_mean * target_mean
    target_scale = float(np.sqrt(max(target_variance, 1e-6)))
    patch_normalization: dict[str, PatchNormalization] = {}
    for name in blocks:
        raw_channels = tuple(str(value) for value in lanes[0][f"{name}_channels"])
        transformed = transformed_patch_channel_names(raw_channels)
        total = np.zeros(len(transformed), dtype=np.float64)
        squared = np.zeros(len(transformed), dtype=np.float64)
        count = np.zeros(len(transformed), dtype=np.int64)
        for arrays, train in zip(lanes, train_masks, strict=True):
            if tuple(str(value) for value in arrays[f"{name}_channels"]) != raw_channels:
                raise ValueError(f"pooled patch channels differ for {name}")
            values = arrays[name]
            masks = arrays[f"{name}_mask"]
            for index in np.flatnonzero(train):
                if hasattr(values, "read_pair"):
                    raw_values, raw_masks = values.read_pair(int(index))
                else:
                    raw_values = values[index]
                    raw_masks = masks[index]
                sample, available = transform_patch_channels_numpy(
                    raw_values[None, ...], raw_masks[None, ...], raw_channels,
                )
                clean = np.where(available, sample, 0.0)
                axes = (0, 1, 3, 4)
                total += clean.sum(axis=axes, dtype=np.float64)
                squared += (clean * clean).sum(axis=axes, dtype=np.float64)
                count += available.sum(axis=axes, dtype=np.int64)
        mean, scale = _finish_moments(total, squared, count)
        patch_normalization[name] = PatchNormalization(
            mean, scale, raw_channels, transformed,
        )
    return MultiInputNormalization(
        base_mean=base_mean,
        base_scale=base_scale,
        base_observed=base_count > 0,
        target_mean=float(target_mean),
        target_scale=target_scale,
        patches=patch_normalization,
    )


def retarget_pooled_input_normalization(
    normalization: MultiInputNormalization,
    lanes: Sequence[Mapping[str, object]],
    train_masks: Sequence[np.ndarray],
) -> MultiInputNormalization:
    """Reuse input moments while fitting target moments for a new transform."""

    lanes = tuple(lanes)
    train_masks = tuple(np.asarray(mask, dtype=bool) for mask in train_masks)
    if not lanes or len(lanes) != len(train_masks):
        raise ValueError("pooled lanes and training masks must be nonempty and aligned")
    target_total = 0.0
    target_squared = 0.0
    target_count = 0
    for arrays, train in zip(lanes, train_masks, strict=True):
        target = np.asarray(arrays["target"], dtype=np.float64)
        if train.shape != target.shape:
            raise ValueError("pooled target and training mask shapes are incompatible")
        selected = target[train]
        target_total += float(selected.sum(dtype=np.float64))
        target_squared += float(np.square(selected).sum(dtype=np.float64))
        target_count += len(selected)
    if target_count == 0:
        raise ValueError("pooled training masks select no target rows")
    target_mean = target_total / target_count
    target_variance = target_squared / target_count - target_mean * target_mean
    return MultiInputNormalization(
        base_mean=normalization.base_mean,
        base_scale=normalization.base_scale,
        base_observed=normalization.base_observed,
        target_mean=float(target_mean),
        target_scale=float(np.sqrt(max(target_variance, 1e-6))),
        patches=normalization.patches,
    )


class PooledMultiArrayDataset:
    """Map several site arrays into one mask-padded PyTorch dataset."""

    def __init__(
        self,
        lanes: Sequence[Mapping[str, object]],
        blocks: Sequence[str],
        selections: Sequence[np.ndarray],
        location_indices: Sequence[int],
    ) -> None:
        self.lanes = tuple(lanes)
        self.blocks = tuple(blocks)
        self.location_indices = tuple(int(value) for value in location_indices)
        if not (
            len(self.lanes) == len(selections) == len(self.location_indices)
        ):
            raise ValueError("pooled dataset inputs must have matching lengths")
        self.rows = [
            (lane_index, int(row))
            for lane_index, selection in enumerate(selections)
            for row in np.flatnonzero(np.asarray(selection, dtype=bool))
        ]
        if not self.rows:
            raise ValueError("pooled dataset selection is empty")
        base_shapes = [np.asarray(arrays["base_sequence"]).shape for arrays in self.lanes]
        feature_counts = {shape[2] for shape in base_shapes}
        if len(feature_counts) != 1:
            raise ValueError("pooled base feature counts differ")
        self.max_time = max(shape[1] for shape in base_shapes)
        self.base_features = feature_counts.pop()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int) -> dict[str, object]:
        lane_index, row = self.rows[item]
        arrays = self.lanes[lane_index]
        source_base = np.asarray(arrays["base_sequence"])[row]
        base = np.full(
            (self.max_time, self.base_features), np.nan, dtype=np.float32,
        )
        base[: len(source_base)] = source_base
        patches, masks = {}, {}
        for name in self.blocks:
            values = arrays[name]
            if hasattr(values, "read_pair"):
                patches[name], masks[name] = values.read_pair(row)
            else:
                patches[name] = values[row]
                masks[name] = arrays[f"{name}_mask"][row]
        return {
            "base": base,
            "patches": patches,
            "masks": masks,
            "target": np.asarray(arrays["target"])[row],
            "baseline": np.asarray(arrays["baseline"])[row],
            "location_index": self.location_indices[lane_index],
            "lane_index": lane_index,
            "row_index": row,
        }

    def __getitems__(self, items: Sequence[int]) -> list[dict[str, object]]:
        """Fetch a DataLoader batch with one physical read per block/shard."""

        selected = [self.rows[int(item)] for item in items]
        samples = []
        for lane_index, row in selected:
            arrays = self.lanes[lane_index]
            source_base = np.asarray(arrays["base_sequence"])[row]
            base = np.full(
                (self.max_time, self.base_features), np.nan, dtype=np.float32,
            )
            base[: len(source_base)] = source_base
            samples.append({
                "base": base,
                "patches": {},
                "masks": {},
                "target": np.asarray(arrays["target"])[row],
                "baseline": np.asarray(arrays["baseline"])[row],
                "location_index": self.location_indices[lane_index],
                "lane_index": lane_index,
                "row_index": row,
            })
        for name in self.blocks:
            sources = [self.lanes[lane_index][name] for lane_index, _row in selected]
            if (
                sources
                and all(hasattr(source, "cache_key") for source in sources)
                and len({source.cache_key for source in sources}) == 1
            ):
                absolute = [
                    source.offset + row
                    for source, (_lane_index, row)
                    in zip(sources, selected, strict=True)
                ]
                values, masks = sources[0].read_absolute_pair(absolute)
                for position, sample in enumerate(samples):
                    sample["patches"][name] = values[position]
                    sample["masks"][name] = masks[position]
            elif (
                sources
                and all(hasattr(source, "references") for source in sources)
                and len({id(source.block.reader) for source in sources}) == 1
            ):
                shape = tuple(sources[0].shape[1:])
                values = np.full(
                    (len(selected), *shape), np.nan, dtype=np.float32,
                )
                masks = np.zeros((len(selected), *shape), dtype=bool)
                usable = [
                    (position, source.references[row])
                    for position, (source, (_lane_index, row))
                    in enumerate(zip(sources, selected, strict=True))
                    if source.usable[row]
                ]
                if usable:
                    batch_values, batch_masks = sources[0].block.reader.read_many([
                        reference for _position, reference in usable
                    ])
                    for local, (position, _reference) in enumerate(usable):
                        values[position] = batch_values[local]
                        masks[position] = batch_masks[local]
                for position, sample in enumerate(samples):
                    sample["patches"][name] = values[position]
                    sample["masks"][name] = masks[position]
            else:
                for position, ((lane_index, row), sample) in enumerate(
                    zip(selected, samples, strict=True)
                ):
                    source = self.lanes[lane_index][name]
                    if hasattr(source, "read_pair"):
                        value, mask = source.read_pair(row)
                    else:
                        value = source[row]
                        mask = self.lanes[lane_index][f"{name}_mask"][row]
                    sample["patches"][name] = value
                    sample["masks"][name] = mask
        return samples


__all__ = [
    "CONTIGUOUS_CACHE_SCHEMA",
    "ContiguousPackedPatchArray",
    "PooledMultiArrayDataset",
    "TrainingLossEarlyStopper",
    "attach_pooled_contiguous_cache",
    "fit_pooled_input_normalization",
    "load_pooled_lazy_datasets",
    "retarget_pooled_input_normalization",
]
