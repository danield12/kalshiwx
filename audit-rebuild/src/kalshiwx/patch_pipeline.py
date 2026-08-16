"""Extract selected GRIB messages into compact patches for many sites at once."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Iterable, Sequence

import numpy as np

from .feature_store import PatchRecord, PatchStore, PatchStoreSchema
from .grib import CurvilinearSamplingPlan, GribMessage, GribSelector, read_grib_messages
from .patches import Int16Packing, PatchSpec, grid_for_location


@dataclass(frozen=True, slots=True)
class PatchField:
    name: str
    selector: GribSelector
    scale: float
    offset: float

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", self.name):
            raise ValueError("field name must be a lowercase identifier")
        if not np.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("field scale must be finite and positive")
        if not np.isfinite(self.offset):
            raise ValueError("field offset must be finite")


def parse_patch_field(value: str) -> PatchField:
    """Parse ``NAME=SHORT,LEVEL_TYPE,LEVEL,SCALE,OFFSET``.

    Use ``*`` for an unconstrained level type or level.  Examples::

        temperature=2t,heightAboveGround,2,0.01,273.15
        mslp=msl,meanSea,0,1,100000
    """

    try:
        name, definition = value.split("=", 1)
        short_name, type_text, level_text, scale_text, offset_text = definition.split(",")
    except ValueError as error:
        raise ValueError(
            "field must use NAME=SHORT,LEVEL_TYPE,LEVEL,SCALE,OFFSET"
        ) from error
    type_of_level = None if type_text.strip() in {"", "*"} else type_text.strip()
    level = None if level_text.strip() in {"", "*"} else float(level_text)
    return PatchField(
        name.strip(),
        GribSelector(short_name.strip(), type_of_level, level, name.strip()),
        float(scale_text), float(offset_text),
    )


def _parse_timestamp(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        parsed = parsedate_to_datetime(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def asset_provenance(path: Path) -> tuple[datetime, datetime, str]:
    """Return conservative ``available_at``, ``ingested_at``, and checksum."""

    sidecar = path.with_suffix(path.suffix + ".metadata.json")
    if sidecar.exists():
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        ingested = _parse_timestamp(metadata["fetched_at"])
        upstream = metadata.get("upstream_last_modified")
        available = _parse_timestamp(upstream) if upstream else ingested
        return available, ingested, str(metadata["sha256"])
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    return modified, modified, checksum


def combined_checksum(checksums: Iterable[str]) -> str:
    digest = hashlib.sha256()
    for checksum in checksums:
        digest.update(checksum.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _grid_key(message: GribMessage) -> tuple[object, ...]:
    latitude, longitude = message.latitudes, message.longitudes
    points = ((0, 0), (0, -1), (-1, 0), (-1, -1),
              (latitude.shape[0] // 2, latitude.shape[1] // 2))
    return (
        latitude.shape,
        *(round(float(latitude[index]), 7) for index in points),
        *(round(float(longitude[index]), 7) for index in points),
    )


def extract_grib_sequence(
    paths: Sequence[Path],
    fields: Sequence[PatchField],
    locations: Sequence[object],
    patch_specs: Sequence[PatchSpec],
    *,
    source: str,
    feature_block: str,
    issued_at: datetime,
    available_at: datetime,
    ingested_at: datetime,
    source_checksum: str,
    output_root: Path,
    extractor_version: str = "grib-patches-v1",
    method: str = "nearest",
    max_distance_km: float = 50.0,
    progress: Callable[[str, int, int], None] | None = None,
) -> list[dict[str, object]]:
    """Extract every location/spec and append them to monthly feature shards."""

    if not paths or not fields or not locations or not patch_specs:
        raise ValueError("paths, fields, locations, and patch_specs must be non-empty")
    if len({field.name for field in fields}) != len(fields):
        raise ValueError("patch field names must be unique")
    issued_at = issued_at.astimezone(timezone.utc)
    available_at = available_at.astimezone(timezone.utc)
    ingested_at = ingested_at.astimezone(timezone.utc)

    targets: list[tuple[object, PatchSpec, int, int]] = []
    latitude_parts, longitude_parts = [], []
    cursor = 0
    for location in locations:
        for spec in patch_specs:
            grid = grid_for_location(location, spec)
            size = spec.rows * spec.columns
            targets.append((location, spec, cursor, cursor + size))
            latitude_parts.append(grid.latitude.ravel())
            longitude_parts.append(grid.longitude.ravel())
            cursor += size
    target_latitudes = np.concatenate(latitude_parts)
    target_longitudes = np.concatenate(longitude_parts)

    tensor = {
        (getattr(location, "slug"), spec.identifier): np.full(
            (len(paths), len(fields), *spec.shape), np.nan, dtype=np.float32
        )
        for location, spec, _start, _end in targets
    }
    masks = {key: np.zeros(value.shape, dtype=bool) for key, value in tensor.items()}
    valid_times: list[datetime] = []
    plans: dict[tuple[object, ...], CurvilinearSamplingPlan] = {}

    if progress is not None:
        progress("extract", 0, len(paths))
    for time_index, path in enumerate(paths):
        decoded = read_grib_messages(path, [field.selector for field in fields])
        by_name: dict[str, list[GribMessage]] = {field.name: [] for field in fields}
        for selector, message in decoded:
            by_name[selector.name].append(message)
        for name, messages in by_name.items():
            if len(messages) != 1:
                raise ValueError(f"{path}: selector {name!r} matched {len(messages)} messages; expected 1")
        times = {messages[0].inventory.valid_at for messages in by_name.values()}
        if len(times) != 1 or None in times:
            raise ValueError(f"{path}: selected fields do not share one valid time")
        valid = datetime.fromisoformat(times.pop())
        valid_times.append(valid.astimezone(timezone.utc))

        for channel_index, field in enumerate(fields):
            message = by_name[field.name][0]
            key = _grid_key(message)
            if key not in plans:
                plans[key] = CurvilinearSamplingPlan.build(
                    message.latitudes, message.longitudes,
                    target_latitudes, target_longitudes,
                    method=method, max_distance_km=max_distance_km,
                )
            sampled, sampled_mask = plans[key].sample(message.values)
            for location, spec, start, end in targets:
                target_key = (getattr(location, "slug"), spec.identifier)
                tensor[target_key][time_index, channel_index] = sampled[start:end].reshape(spec.shape)
                masks[target_key][time_index, channel_index] = sampled_mask[start:end].reshape(spec.shape)
        if progress is not None:
            progress("extract", time_index + 1, len(paths))

    if any(right <= left for left, right in zip(valid_times, valid_times[1:])):
        raise ValueError("GRIB inputs must be ordered by strictly increasing valid time")
    results: list[dict[str, object]] = []
    append_total = len(locations) * len(patch_specs)
    append_count = 0
    if progress is not None:
        progress("store", 0, append_total)
    for spec in patch_specs:
        schema = PatchStoreSchema(
            source=source, feature_block=feature_block, patch=spec,
            channels=tuple(field.name for field in fields), time_count=len(paths),
            packing=Int16Packing(tuple(field.scale for field in fields),
                                 tuple(field.offset for field in fields)),
            extractor_version=extractor_version,
        )
        store = PatchStore(output_root, schema)
        for location in locations:
            key = (getattr(location, "slug"), spec.identifier)
            shard, row, record_id = store.append(PatchRecord(
                site=getattr(location, "slug"), issued_at=issued_at,
                available_at=available_at, ingested_at=ingested_at,
                valid_times=tuple(valid_times), values=tensor[key], available=masks[key],
                source_checksum=source_checksum,
            ))
            results.append({"site": getattr(location, "slug"), "patch": spec.identifier,
                            "shard": str(shard), "row": row, "record_id": record_id})
            append_count += 1
            if progress is not None:
                progress("store", append_count, append_total)
    return results


__all__ = ["PatchField", "asset_provenance", "combined_checksum",
           "extract_grib_sequence", "parse_patch_field"]
