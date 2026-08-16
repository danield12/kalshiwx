"""Compressed, append-only storage for station-centred weather patches.

One monthly Zarr shard holds fixed-shape packed tensors; a small Parquet index
holds their point-in-time provenance.  The schema is explicit and hashed, so a
channel, geometry, unit, or quantization change cannot silently mix with an
older training dataset.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
from typing import Iterator

import numpy as np

from .patches import INT16_MISSING, Int16Packing, PatchSpec


PATCH_STORE_SCHEMA_VERSION = 1


def _utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{name} must be a timezone-aware datetime")
    return value.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _utc(value, "timestamp").isoformat().replace("+00:00", "Z")


def _canonical(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True, slots=True)
class PatchStoreSchema:
    source: str
    feature_block: str
    patch: PatchSpec
    channels: tuple[str, ...]
    time_count: int
    packing: Int16Packing
    extractor_version: str
    schema_version: int = PATCH_STORE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name, value in (("source", self.source), ("feature_block", self.feature_block),
                            ("extractor_version", self.extractor_version)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not self.channels or len(set(self.channels)) != len(self.channels):
            raise ValueError("channels must be non-empty and unique")
        if any(not isinstance(channel, str) or not channel.strip() for channel in self.channels):
            raise ValueError("every channel must be a non-empty string")
        if self.time_count < 1:
            raise ValueError("time_count must be positive")
        if self.packing.channel_count != len(self.channels):
            raise ValueError("packing parameters must match channel count")
        if self.schema_version != PATCH_STORE_SCHEMA_VERSION:
            raise ValueError(f"unsupported patch-store schema version: {self.schema_version}")

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "feature_block": self.feature_block,
            "patch": {
                "name": self.patch.name,
                "rows": self.patch.rows,
                "columns": self.patch.columns,
                "spacing_km": self.patch.spacing_km,
                "version": self.patch.version,
            },
            "channels": list(self.channels),
            "time_count": self.time_count,
            "packing": {"scales": list(self.packing.scales), "offsets": list(self.packing.offsets)},
            "extractor_version": self.extractor_version,
        }

    @property
    def canonical_json(self) -> str:
        return _canonical(self.to_dict())

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_json.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class PatchRecord:
    site: str
    issued_at: datetime
    available_at: datetime
    ingested_at: datetime
    valid_times: tuple[datetime, ...]
    values: np.ndarray
    available: np.ndarray
    source_checksum: str
    snapshot_hash: str | None = None

    def validate(self, schema: PatchStoreSchema) -> None:
        if not isinstance(self.site, str) or not self.site.strip():
            raise ValueError("site must be a non-empty string")
        issued = _utc(self.issued_at, "issued_at")
        available = _utc(self.available_at, "available_at")
        ingested = _utc(self.ingested_at, "ingested_at")
        if available < issued:
            raise ValueError("available_at cannot precede issued_at")
        if ingested < available:
            raise ValueError("ingested_at cannot precede available_at")
        if len(self.valid_times) != schema.time_count:
            raise ValueError(f"expected {schema.time_count} valid times")
        valid_times = tuple(_utc(value, "valid_time") for value in self.valid_times)
        if any(right <= left for left, right in zip(valid_times, valid_times[1:])):
            raise ValueError("valid_times must be strictly increasing")
        expected = (schema.time_count, len(schema.channels), *schema.patch.shape)
        if np.asarray(self.values).shape != expected:
            raise ValueError(f"patch values must have shape {expected}")
        try:
            np.broadcast_to(np.asarray(self.available, dtype=bool), expected)
        except ValueError as error:
            raise ValueError("available mask is not broadcastable to values") from error
        if not isinstance(self.source_checksum, str) or not self.source_checksum.strip():
            raise ValueError("source_checksum must be a non-empty string")

    def metadata(self, schema: PatchStoreSchema) -> dict[str, object]:
        self.validate(schema)
        base = {
            "site": self.site,
            "issued_at": _iso(self.issued_at),
            "available_at": _iso(self.available_at),
            "ingested_at": _iso(self.ingested_at),
            "valid_times": [_iso(value) for value in self.valid_times],
            "source_checksum": self.source_checksum,
            "snapshot_hash": self.snapshot_hash,
            "schema_hash": schema.content_hash,
        }
        return {"record_id": hashlib.sha256(_canonical(base).encode("utf-8")).hexdigest(), **base}


class PatchStore:
    """Append/read one source and fixed tensor schema beneath ``root``."""

    def __init__(self, root: Path, schema: PatchStoreSchema):
        self.root = Path(root)
        self.schema = schema

    def _paths(self, issued_at: datetime) -> tuple[Path, Path, Path]:
        stamp = _utc(issued_at, "issued_at").strftime("%Y-%m")
        directory = self.root / self.schema.source / self.schema.feature_block / self.schema.patch.identifier
        return directory / f"{stamp}.zarr", directory / f"{stamp}.parquet", directory / f"{stamp}.lock"

    @contextmanager
    def _locked(self, lock_path: Path):
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    @staticmethod
    def _read_rows(index_path: Path) -> list[dict[str, object]]:
        if not index_path.exists():
            return []
        import pyarrow.parquet as parquet

        return parquet.read_table(index_path).to_pylist()

    @staticmethod
    def _write_rows(index_path: Path, rows: list[dict[str, object]]) -> None:
        import pyarrow as arrow
        import pyarrow.parquet as parquet

        index_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = index_path.with_suffix(index_path.suffix + ".part")
        parquet.write_table(arrow.Table.from_pylist(rows), temporary, compression="zstd")
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        temporary.replace(index_path)

    def _open_values(self, zarr_path: Path):
        import zarr
        from zarr.codecs import BloscCodec, BloscShuffle

        group = zarr.open_group(zarr_path, mode="a")
        stored_schema = group.attrs.get("schema_json")
        if stored_schema is None:
            group.attrs["schema_json"] = self.schema.canonical_json
        elif stored_schema != self.schema.canonical_json:
            raise ValueError(f"schema mismatch in {zarr_path}")
        if "values" not in group:
            shape = (0, self.schema.time_count, len(self.schema.channels), *self.schema.patch.shape)
            chunks = (1, self.schema.time_count, len(self.schema.channels), *self.schema.patch.shape)
            group.create_array(
                "values", shape=shape, chunks=chunks, dtype="i2", fill_value=int(INT16_MISSING),
                compressors=[BloscCodec(cname="zstd", clevel=5, shuffle=BloscShuffle.bitshuffle)],
            )
        return group["values"]

    def append(self, record: PatchRecord) -> tuple[Path, int, str]:
        """Idempotently append a record and return ``(shard, row, record_id)``."""

        metadata = record.metadata(self.schema)
        valid_times = metadata.pop("valid_times")
        zarr_path, index_path, lock_path = self._paths(record.issued_at)
        with self._locked(lock_path):
            rows = self._read_rows(index_path)
            values_array = self._open_values(zarr_path)
            if values_array.shape[0] > len(rows):
                # Recover an append interrupted before its index commit.
                values_array.resize((len(rows), *values_array.shape[1:]))
            if values_array.shape[0] != len(rows):
                raise RuntimeError(f"index/tensor row mismatch in {zarr_path}")
            for existing in rows:
                if existing["record_id"] == metadata["record_id"]:
                    return zarr_path, int(existing["row_index"]), str(metadata["record_id"])
            packed = self.schema.packing.encode(
                record.values, available=record.available, channel_axis=1,
            )
            old_count = values_array.shape[0]
            values_array.append(packed[None, ...], axis=0)
            row = {
                **metadata,
                "valid_times_json": _canonical(valid_times),
                "row_index": old_count,
            }
            try:
                self._write_rows(index_path, [*rows, row])
            except Exception:
                values_array.resize((old_count, *values_array.shape[1:]))
                raise
            return zarr_path, old_count, str(metadata["record_id"])

    def index(self, issued_at: datetime) -> list[dict[str, object]]:
        _zarr_path, index_path, _lock = self._paths(issued_at)
        return self._read_rows(index_path)

    def read(self, issued_at: datetime, row_index: int) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        zarr_path, index_path, _lock = self._paths(issued_at)
        rows = self._read_rows(index_path)
        if not 0 <= row_index < len(rows):
            raise IndexError(row_index)
        values_array = self._open_values(zarr_path)
        packed = np.asarray(values_array[row_index])
        values, available = self.schema.packing.decode(packed, channel_axis=1)
        metadata = dict(rows[row_index])
        metadata["valid_times"] = json.loads(str(metadata.pop("valid_times_json")))
        return values, available, metadata


__all__ = ["PATCH_STORE_SCHEMA_VERSION", "PatchRecord", "PatchStore", "PatchStoreSchema"]
