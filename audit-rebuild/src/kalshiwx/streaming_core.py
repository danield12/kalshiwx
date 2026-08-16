"""Bounded, resumable compiler for the BUFKIT/ASOS/CLI training backbone.

The original backfill retains every parsed pressure level in one SQLite file.
That is useful for inspection but scales poorly.  This module uses that proven
parser only inside a small date chunk, writes checksum-verified compact tensors,
and then removes the explicitly-owned transient chunk.  It contains no Kalshi
API client and cannot submit exchange orders.
"""

from __future__ import annotations

from argparse import Namespace
import csv
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Iterable, Mapping, Sequence

import numpy as np

from .chicago_features import (
    LEGACY_SITE_SCHEMA_VERSION,
    SITE_SCHEMA_VERSION,
    V2_SITE_SCHEMA_VERSION,
    extract_site_dataset,
    site_research_timeline,
)
from .bundles import bundle_for
from .cli import run_backfill
from .completeness import (
    OBSERVATION_MAXIMUM_MISSING_HOURS,
    OBSERVATION_MINIMUM_NUMERIC_HOURS,
    OBSERVATION_MISSINGNESS_POLICY_VERSION,
    OBSERVATION_REQUIRED_HOURS,
    OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION,
    OBSERVATION_TEMPERATURE_SOURCES,
    assess_observation_window,
)
from .locations import LOCATIONS, Location
from .observations import ObservationClient
from .storage_budget import StorageBudget


LEGACY_STREAM_SCHEMA_VERSION = "streaming_core_backfill_v1"
LEGACY_CHUNK_SCHEMA_VERSION = "streaming_core_chunk_v1"
LEGACY_SHARD_SCHEMA_VERSION = "streaming_core_shard_v1"
LEGACY_MARKER_SCHEMA_VERSION = "streaming_core_transient_v1"
V2_STREAM_SCHEMA_VERSION = "streaming_core_backfill_v2"
V2_CHUNK_SCHEMA_VERSION = "streaming_core_chunk_v2"
V2_SHARD_SCHEMA_VERSION = "streaming_core_shard_v2"
V2_MARKER_SCHEMA_VERSION = "streaming_core_transient_v2"
V2_MATERIALIZED_DATASET_SCHEMA_VERSION = "streaming_core_materialized_dataset_v2"
STREAM_SCHEMA_VERSION = "streaming_core_backfill_v3"
CHUNK_SCHEMA_VERSION = "streaming_core_chunk_v3"
SHARD_SCHEMA_VERSION = "streaming_core_shard_v3"
MARKER_SCHEMA_VERSION = "streaming_core_transient_v3"
MATERIALIZED_DATASET_SCHEMA_VERSION = "streaming_core_materialized_dataset_v3"
MATERIALIZATION_SCHEMA_VERSION = "streaming_core_materialization_v3"
V2_SHARD_DIRECTORY = "shards-v2"
V2_CHUNK_DIRECTORY = "chunks-v2"
V3_SHARD_DIRECTORY = "shards-v3"
V3_CHUNK_DIRECTORY = "chunks-v3"
UTC = timezone.utc
TRANSIENT_PLANNING_BYTES_PER_SITE_DAY = 11_500_000
COMPACT_PLANNING_BYTES_PER_SITE_DAY = 125_000

# These are replay policies, not claims about the local download time.  Exact
# cycle identity is enforced by bundle_for/extract_site_dataset.  Historical
# BUFKIT receipt timestamps are not available from the IEM archive.
AVAILABILITY_POLICY = {
    "mode": "historical_archive_exact_cycle",
    "decision_hours_utc": {"high": 14, "low": 2},
    "high_cycles": ["gfs:06Z", "rap:09Z", "hrrr:12Z"],
    "low_cycles": ["gfs:prior-18Z", "rap:prior-21Z", "hrrr:00Z"],
    "observations": "only reports with valid time strictly before decision cutoff",
    "limitation": (
        "IEM historical files do not prove their original wall-clock receipt time; "
        "the experiment therefore uses only precommitted model cycles and report "
        "valid times, and must not set require_ingested_by_decision"
    ),
}
OBSERVATION_MISSINGNESS_POLICY = {
    "version": OBSERVATION_MISSINGNESS_POLICY_VERSION,
    "required_hourly_bins_per_window": OBSERVATION_REQUIRED_HOURS,
    "minimum_numeric_bins_per_window": OBSERVATION_MINIMUM_NUMERIC_HOURS,
    "maximum_missing_bins_per_window": OBSERVATION_MAXIMUM_MISSING_HOURS,
    "missing_value_encoding": "NaN",
    "availability_encoding": "asos_available=0 only at the missing valid-time bin",
    "interpolation": "none",
    "future_values_allowed": False,
    "maximum_masked_window_fraction_per_chunk": 0.02,
    "minimum_masked_window_allowance_per_chunk": 1,
    "maximum_masked_window_fraction_archive": 0.01,
    "maximum_masked_window_fraction_per_site_lane_archive": 0.02,
    "rationale": (
        "retain isolated archive gaps without fabricating temperatures; fail closed "
        "on two or more missing hours in any 8-hour decision window or broad outages"
    ),
}
V2_OBSERVATION_MISSINGNESS_POLICY = {
    **OBSERVATION_MISSINGNESS_POLICY,
    "version": "asos_hourly_causal_mask_v1",
}
OBSERVATION_TEMPERATURE_SOURCE_POLICY = {
    "version": OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION,
    "hourly_precedence": [
        "finite_tmpf", "same_report_official_metar_t_group",
        "same_report_madishf_synthetic_whole_c_t_group",
        "same_report_pre_rmk_temperature_token_whole_c",
    ],
    "same_report_only": True,
    "latest_report_within_source_tier": True,
    "interpolation": "none",
    "future_values_allowed": False,
    "official_metar_t_group_units": (
        "signed tenths Celsius converted exactly to Fahrenheit"
    ),
    "madishf_metar_t_group_units": (
        "synthetic signed whole Celsius (tenths digit is not independent precision) "
        "converted exactly to Fahrenheit"
    ),
    "pre_rmk_temperature_token_units": (
        "signed whole Celsius converted exactly to Fahrenheit"
    ),
    "metar_identity_validation": "CSV station and valid time must match ICAO DDHHMMZ",
    "corrected_or_conflicting_equal_time_reports": "fail_closed",
    "malformed_or_pre_rmk_t_groups": "fail_closed",
    "official_t_body_ambient_validation": (
        "exact one pre-RMK body token; FMH midpoint-toward-positive-infinity rounding"
    ),
    "madishf_body_validation": "exact ambient and, when present, dew sign/value",
    "native_tmpf_metar_consistency_f": {
        "official_metar_t_group_tenths_c": 0.11,
        "madishf_or_coarse_whole_c": 0.81,
    },
    "nonempty_invalid_identity_metar": "fail_entire_row_including_native_tmpf",
    "per_bin_provenance_schema": "asos_temperature_bin_provenance_v1",
    "per_bin_provenance_fields": [
        "canonical_row_sha256", "raw_metar_sha256", "source_token",
        "raw_tmpf_token", "metar_temperature_token", "metar_t_group_token",
        "decoded_celsius", "decoded_fahrenheit", "encoded_negative",
        "negative_zero", "source_resolution_celsius",
        "source_resolution_fahrenheit", "report_valid_time", "source",
    ],
}


def _canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_bytes(path: Path, value: bytes) -> None:
    """Write immutable provenance bytes with the same fsync/rename contract."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_bytes(value)
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _date_strings(start: date, end: date) -> tuple[str, ...]:
    return tuple(
        (start + timedelta(days=offset)).isoformat()
        for offset in range((end - start).days + 1)
    )


@dataclass(frozen=True, slots=True)
class CoreChunk:
    start: date
    end: date

    @property
    def chunk_id(self) -> str:
        return f"{self.start:%Y%m%d}-{self.end:%Y%m%d}"

    @property
    def dates(self) -> tuple[str, ...]:
        return _date_strings(self.start, self.end)


@dataclass(frozen=True, slots=True)
class StreamingCoreConfig:
    start_date: date
    end_date: date
    output_root: Path = Path("data/streaming-core-v1")
    transient_root: Path = Path("data/transient/streaming-core-v1")
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    chunk_days: int = 7
    download_workers: int = 4
    archive_workers: int = 12
    allow_missing: bool = False
    keep_transient: bool = False
    max_chunks: int | None = None
    base_url: str = "https://mtarchive.geol.iastate.edu"
    max_storage_gb: float = 900.0
    reserve_free_gb: float = 50.0
    retry_incomplete_attempts: int = 3
    retry_backoff_seconds: float = 2.0
    retry_download_workers: int = 1
    retry_archive_workers: int = 4
    upgrade_legacy_v1: bool = False
    upgrade_legacy_v2: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_root", Path(self.output_root))
        object.__setattr__(self, "transient_root", Path(self.transient_root))
        if self.end_date < self.start_date:
            raise ValueError("end_date cannot precede start_date")
        if self.chunk_days < 1 or self.download_workers < 1 or self.archive_workers < 1:
            raise ValueError("chunk and worker counts must be positive")
        if self.max_chunks is not None and self.max_chunks < 1:
            raise ValueError("max_chunks must be positive")
        if self.max_storage_gb <= 0 or self.reserve_free_gb < 0:
            raise ValueError("storage cap must be positive and reserve cannot be negative")
        if self.retry_incomplete_attempts < 0 or self.retry_backoff_seconds < 0:
            raise ValueError("retry attempts and backoff cannot be negative")
        if self.retry_download_workers < 1 or self.retry_archive_workers < 1:
            raise ValueError("retry worker counts must be positive")
        if not self.locations or len({item.slug for item in self.locations}) != len(self.locations):
            raise ValueError("locations must be non-empty and unique")
        unknown = {item.slug for item in self.locations} - set(LOCATIONS)
        if unknown:
            raise ValueError(f"unsupported locations: {sorted(unknown)}")

    def identity(self) -> dict[str, object]:
        return {
            "schema_version": STREAM_SCHEMA_VERSION,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "sites": [item.slug for item in self.locations],
            "chunk_days": self.chunk_days,
            "base_url": self.base_url,
            "shard_schema_version": SHARD_SCHEMA_VERSION,
            "base_feature_schema_version": SITE_SCHEMA_VERSION,
            "availability_policy": AVAILABILITY_POLICY,
            "observation_missingness_policy": OBSERVATION_MISSINGNESS_POLICY,
            "observation_temperature_source_policy": (
                OBSERVATION_TEMPERATURE_SOURCE_POLICY
            ),
        }

    def legacy_v1_identity(self) -> dict[str, object]:
        return {
            "schema_version": LEGACY_STREAM_SCHEMA_VERSION,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "sites": [item.slug for item in self.locations],
            "chunk_days": self.chunk_days,
            "base_url": self.base_url,
            "shard_schema_version": LEGACY_SHARD_SCHEMA_VERSION,
            "base_feature_schema_version": LEGACY_SITE_SCHEMA_VERSION,
            "availability_policy": AVAILABILITY_POLICY,
        }

    def legacy_v2_identity(self) -> dict[str, object]:
        """Exact pre-decoder identity; never accepted as V3 training data."""

        return {
            "schema_version": V2_STREAM_SCHEMA_VERSION,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "sites": [item.slug for item in self.locations],
            "chunk_days": self.chunk_days,
            "base_url": self.base_url,
            "shard_schema_version": V2_SHARD_SCHEMA_VERSION,
            "base_feature_schema_version": V2_SITE_SCHEMA_VERSION,
            "availability_policy": AVAILABILITY_POLICY,
            "observation_missingness_policy": V2_OBSERVATION_MISSINGNESS_POLICY,
        }

    @property
    def legacy_v1_identity_hash(self) -> str:
        return hashlib.sha256(_canonical(self.legacy_v1_identity())).hexdigest()

    @property
    def legacy_v2_identity_hash(self) -> str:
        return hashlib.sha256(_canonical(self.legacy_v2_identity())).hexdigest()

    @property
    def identity_hash(self) -> str:
        return hashlib.sha256(_canonical(self.identity())).hexdigest()

    @property
    def manifest_path(self) -> Path:
        return self.output_root / "manifest.json"

    def chunks(self) -> tuple[CoreChunk, ...]:
        chunks = []
        cursor = self.start_date
        while cursor <= self.end_date:
            end = min(self.end_date, cursor + timedelta(days=self.chunk_days - 1))
            chunks.append(CoreChunk(cursor, end))
            cursor = end + timedelta(days=1)
        return tuple(chunks)


def empirical_storage_plan(config: StreamingCoreConfig) -> dict[str, object]:
    """Return a clearly labelled estimate derived from two one-site/day pilots."""

    site_days = len(config.locations) * len(_date_strings(config.start_date, config.end_date))
    chunk_site_days = len(config.locations) * min(
        config.chunk_days, len(_date_strings(config.start_date, config.end_date)),
    )
    # 5.1 MB SQLite + 3.3 MB raw per site/day were observed on 2019 and 2024
    # Chicago pilots.  Add 35% headroom for denser stations/dates.
    transient_per_site_day = TRANSIENT_PLANNING_BYTES_PER_SITE_DAY
    # Both compact lane shards were about 99 KB total for one site/day.
    compact_per_site_day = COMPACT_PLANNING_BYTES_PER_SITE_DAY
    return {
        "estimate_kind": "empirical_upper_planning_estimate_not_a_quota",
        "site_days": site_days,
        "estimated_peak_transient_bytes": chunk_site_days * transient_per_site_day,
        "estimated_final_compact_bytes": site_days * compact_per_site_day,
        "pilot_basis": {
            "raw_plus_sqlite_bytes_per_site_day": 8_400_000,
            "planning_headroom_fraction": 0.35,
            "compact_two_lane_bytes_per_site_day": 99_000,
        },
    }


def _load_or_create_manifest(config: StreamingCoreConfig) -> dict[str, object]:
    if config.manifest_path.exists():
        manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("schema_version") == LEGACY_STREAM_SCHEMA_VERSION
            and config.upgrade_legacy_v1
        ):
            return _upgrade_legacy_v1_manifest(config, manifest)
        if (
            manifest.get("schema_version") == V2_STREAM_SCHEMA_VERSION
            and config.upgrade_legacy_v2
        ):
            return _upgrade_legacy_v2_manifest(config, manifest)
        if manifest.get("identity_hash") != config.identity_hash:
            raise RuntimeError(
                f"streaming manifest belongs to another configuration: {config.manifest_path}"
            )
        if manifest.get("schema_version") != STREAM_SCHEMA_VERSION:
            raise RuntimeError(f"unsupported streaming manifest: {config.manifest_path}")
        migration = manifest.get("schema_migration", {})
        legacy_marker_migrator = None
        if migration.get("legacy_identity_hash") == config.legacy_v1_identity_hash:
            legacy_marker_migrator = _migrate_legacy_transient_marker
        elif migration.get("legacy_identity_hash") == config.legacy_v2_identity_hash:
            legacy_marker_migrator = _migrate_legacy_v2_transient_marker
        if legacy_marker_migrator is not None:
            for chunk_id in migration.get("retained_transient_markers_migrated", ()):
                marker = (
                    config.transient_root / str(chunk_id)
                    / ".kalshiwx-streaming-core-transient.json"
                )
                if marker.is_file():
                    legacy_marker_migrator(config, marker, str(chunk_id))
        return manifest
    return {
        "schema_version": STREAM_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "created_at": datetime.now(UTC).isoformat(),
        "updated_at": datetime.now(UTC).isoformat(),
        "status": "planned",
        "chunks": {},
        "storage_plan": empirical_storage_plan(config),
    }


def _save_manifest(config: StreamingCoreConfig, manifest: dict[str, object]) -> None:
    planned_ids = tuple(chunk.chunk_id for chunk in config.chunks())
    statuses = {
        chunk_id: str(manifest.get("chunks", {}).get(chunk_id, {}).get(
            "status", "pending",
        ))
        for chunk_id in planned_ids
    }
    completed = sum(
        status in {"verified", "cleaned"} for status in statuses.values()
    )
    status_counts = {
        status: sum(value == status for value in statuses.values())
        for status in (
            "pending", "reacquire_required", "running", "verified", "cleaned",
            "failed",
        )
    }
    manifest.update({
        "completed_chunks": completed,
        "planned_chunks": len(planned_ids),
        "remaining_chunks": len(planned_ids) - completed,
        "chunk_status_counts": status_counts,
    })
    manifest["updated_at"] = datetime.now(UTC).isoformat()
    _atomic_json(config.manifest_path, manifest)


def _label_cache_path(config: StreamingCoreConfig, location: Location, year: int) -> Path:
    return config.output_root / "label-cache" / "cli" / location.station_id / f"{year}.json"


def _link_or_copy(source: Path, destination: Path) -> None:
    """Hard-link cached input when possible, with an exact-byte EXDEV fallback."""

    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)


def prepare_label_cache(
    config: StreamingCoreConfig,
    chunk: CoreChunk,
    chunk_archive: Path,
    *,
    client: ObservationClient | None = None,
) -> list[dict[str, object]]:
    """Cache each annual CLI response once and hard-link it into a chunk."""

    client = client or ObservationClient()
    records: list[dict[str, object]] = []
    for location in config.locations:
        for year in range(chunk.start.year, chunk.end.year + 1):
            source = _label_cache_path(config, location, year)
            provenance = source.with_suffix(".provenance.json")
            if source.exists() and provenance.exists():
                record = json.loads(provenance.read_text(encoding="utf-8"))
                if (
                    source.stat().st_size != int(record.get("byte_count", -1))
                    or sha256_file(source) != record.get("sha256")
                ):
                    raise RuntimeError(f"cached CLI label checksum mismatch: {source}")
            else:
                if source.exists() and not provenance.exists():
                    # An unprovenanced file may still be valid, but adopting it
                    # silently would make the receipt record ambiguous.
                    raise RuntimeError(f"CLI cache exists without provenance: {source}")
                client.cli_year(location, year, source)
                record = {
                    "schema_version": "streaming_core_cli_cache_v1",
                    "location": location.slug,
                    "station_id": location.station_id,
                    "year": year,
                    "provider": "Iowa Environmental Mesonet parsed NWS CLI archive",
                    "fetched_at": datetime.now(UTC).isoformat(),
                    "byte_count": source.stat().st_size,
                    "sha256": sha256_file(source),
                    "historical_archive": True,
                }
                _atomic_json(provenance, record)
            destination = chunk_archive / "cli" / location.station_id / f"{year}.json"
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                if sha256_file(destination) != record["sha256"]:
                    raise RuntimeError(f"chunk CLI label differs from cache: {destination}")
            else:
                _link_or_copy(source, destination)
                if (
                    destination.stat().st_size != int(record["byte_count"])
                    or sha256_file(destination) != record["sha256"]
                ):
                    raise RuntimeError(f"chunk CLI label copy verification failed: {destination}")
            records.append({**record, "cache_path": str(source)})
    return records


def _write_transient_marker(
    root: Path, config: StreamingCoreConfig, chunk: CoreChunk,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    marker = root / ".kalshiwx-streaming-core-transient.json"
    value = {
        "schema_version": MARKER_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "chunk_id": chunk.chunk_id,
        "created_at": datetime.now(UTC).isoformat(),
    }
    if marker.exists():
        existing = json.loads(marker.read_text(encoding="utf-8"))
        expected = (MARKER_SCHEMA_VERSION, config.identity_hash, chunk.chunk_id)
        actual = (
            existing.get("schema_version"), existing.get("identity_hash"),
            existing.get("chunk_id"),
        )
        legacy = (
            LEGACY_MARKER_SCHEMA_VERSION,
            config.legacy_v1_identity_hash,
            chunk.chunk_id,
        )
        legacy_v2 = (
            V2_MARKER_SCHEMA_VERSION,
            config.legacy_v2_identity_hash,
            chunk.chunk_id,
        )
        if actual in {legacy, legacy_v2}:
            root = json.loads(config.manifest_path.read_text(encoding="utf-8"))
            migration = root.get("schema_migration", {})
            expected_legacy_hash = actual[1]
            if (
                root.get("schema_version") != STREAM_SCHEMA_VERSION
                or root.get("identity_hash") != config.identity_hash
                or migration.get("legacy_identity_hash")
                != expected_legacy_hash
            ):
                raise RuntimeError(f"transient marker cannot be upgraded safely: {marker}")
            if actual == legacy_v2:
                _migrate_legacy_v2_transient_marker(config, marker, chunk.chunk_id)
            else:
                _migrate_legacy_transient_marker(config, marker, chunk.chunk_id)
            existing = json.loads(marker.read_text(encoding="utf-8"))
            actual = (
                existing.get("schema_version"), existing.get("identity_hash"),
                existing.get("chunk_id"),
            )
        if actual != expected:
            raise RuntimeError(f"transient marker identity mismatch: {marker}")
    else:
        _atomic_json(marker, value)
    return marker


def _require_chunk_storage(
    config: StreamingCoreConfig, chunk: CoreChunk,
) -> dict[str, object]:
    """Enforce the configured cap/reserve before a bounded chunk is acquired."""

    site_days = len(config.locations) * len(chunk.dates)
    transient_bytes = site_days * TRANSIENT_PLANNING_BYTES_PER_SITE_DAY
    compact_bytes = site_days * COMPACT_PLANNING_BYTES_PER_SITE_DAY
    output_budget = StorageBudget(
        config.output_root, config.max_storage_gb, config.reserve_free_gb,
    )
    transient_budget = StorageBudget(
        config.transient_root, config.max_storage_gb, config.reserve_free_gb,
    )
    same_filesystem = os.stat(config.output_root).st_dev == os.stat(config.transient_root).st_dev
    if same_filesystem:
        snapshot = output_budget.require(
            transient_bytes + compact_bytes,
            f"streaming core chunk {chunk.chunk_id}",
        )
        snapshots = {"combined_filesystem": snapshot.to_dict()}
    else:
        snapshots = {
            "output_filesystem": output_budget.require(
                compact_bytes, f"streaming core output {chunk.chunk_id}",
            ).to_dict(),
            "transient_filesystem": transient_budget.require(
                transient_bytes, f"streaming core transient {chunk.chunk_id}",
            ).to_dict(),
        }
    return {
        "same_filesystem": same_filesystem,
        "estimated_transient_bytes": transient_bytes,
        "estimated_compact_bytes": compact_bytes,
        "require_overhead_fraction": 0.10,
        "max_storage_gb": config.max_storage_gb,
        "reserve_free_gb": config.reserve_free_gb,
        "snapshots": snapshots,
    }


def safe_cleanup_transient(root: Path, parent: Path, *, identity_hash: str, chunk_id: str) -> None:
    """Delete only a marked direct child of the configured transient root."""

    root, parent = Path(root), Path(parent)
    if not root.exists():
        return
    if root.is_symlink() or not root.is_dir():
        raise RuntimeError(f"refusing to delete non-directory transient path: {root}")
    resolved_root, resolved_parent = root.resolve(), parent.resolve()
    if resolved_root.parent != resolved_parent or resolved_root == resolved_parent:
        raise RuntimeError(f"refusing to delete path outside transient root: {root}")
    marker = root / ".kalshiwx-streaming-core-transient.json"
    if not marker.is_file():
        raise RuntimeError(f"refusing to delete unmarked transient directory: {root}")
    value = json.loads(marker.read_text(encoding="utf-8"))
    expected = (MARKER_SCHEMA_VERSION, identity_hash, chunk_id)
    actual = (value.get("schema_version"), value.get("identity_hash"), value.get("chunk_id"))
    if actual != expected:
        raise RuntimeError(f"refusing to delete mismatched transient directory: {root}")
    shutil.rmtree(root)


def _is_ephemeral_sqlite_sidecar(path: Path) -> bool:
    return path.name.endswith(("-wal", "-shm", "-journal"))


def _quiesce_sqlite(database: Path) -> None:
    """Checkpoint the durable DB before hashing; WAL/SHM files are not inputs."""

    with sqlite3.connect(database) as connection:
        busy, _log_frames, _checkpointed = connection.execute(
            "PRAGMA wal_checkpoint(TRUNCATE)"
        ).fetchone()
        if busy:
            raise RuntimeError(f"SQLite database is busy during checkpoint: {database}")


def _raw_inventory(root: Path) -> tuple[list[dict[str, object]], str]:
    records = []
    for path in sorted(Path(root).rglob("*")):
        # SQLite owns and removes these process-coordination files. The durable
        # database is checkpointed and hashed separately below.
        if _is_ephemeral_sqlite_sidecar(path):
            continue
        try:
            if not path.is_file():
                continue
            before = path.stat()
            checksum = sha256_file(path)
            after = path.stat()
        except FileNotFoundError as error:
            raise RuntimeError(f"raw input disappeared during inventory: {path}") from error
        if (
            before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ino != after.st_ino
        ):
            raise RuntimeError(f"raw input changed during inventory: {path}")
        records.append({
            "path": path.relative_to(root).as_posix(),
            "byte_count": after.st_size,
            "sha256": checksum,
        })
    digest = hashlib.sha256(_canonical(records)).hexdigest()
    return records, digest


def _resolve_recorded_observation(database: Path, raw_file: object) -> Path:
    """Resolve the same persisted ASOS path forms accepted by extraction."""

    path = Path(str(raw_file))
    for candidate in (path, database.resolve().parent.parent / path):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"recorded observation file is missing: {raw_file}")


def _completeness(
    database: Path, locations: Sequence[Location], chunk: CoreChunk,
) -> dict[str, object]:
    expected = {(item.slug, value) for item in locations for value in chunk.dates}
    complete: set[tuple[str, str]] = set()
    reasons: dict[tuple[str, str], str | None] = {}
    sample_rows: dict[tuple[str, str], dict[str, object]] = {}
    quality_rows: dict[tuple[str, str, str], dict[str, object]] = {}
    observation_files: dict[tuple[str, str, str, str], str] = {}
    with sqlite3.connect(database) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute(
            "SELECT g.name AS site,s.target_date,s.status,s.data_flag,s.failure_reason,"
            "s.high_observation_hours,s.low_observation_hours "
            "FROM dataset_samples s JOIN grids g ON g.id=s.grid_id"
        ):
            key = (str(row["site"]), str(row["target_date"]))
            if key not in expected:
                continue
            sample_rows[key] = dict(row)
            if row["status"] == "complete" and row["data_flag"] == "OK":
                complete.add(key)
            else:
                reasons[key] = row["failure_reason"]
        quality_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='observation_window_quality'"
        ).fetchone()
        if quality_table:
            quality_columns = {
                str(row[1])
                for row in db.execute(
                    "PRAGMA table_info(observation_window_quality)"
                )
            }
            source_policy = (
                "q.temperature_source_policy_version"
                if "temperature_source_policy_version" in quality_columns
                else "NULL"
            )
            sources = (
                "q.temperature_sources_json"
                if "temperature_sources_json" in quality_columns
                else "NULL"
            )
            report_times = (
                "q.report_valid_times_json"
                if "report_valid_times_json" in quality_columns
                else "NULL"
            )
            for row in db.execute(
                "SELECT g.name AS site,q.target_date,q.window_kind,q.policy_version,"
                "q.required_hour_count,q.numeric_hour_count,q.missing_bins_json,"
                f"{source_policy} AS temperature_source_policy_version,"
                f"{sources} AS temperature_sources_json,"
                f"{report_times} AS report_valid_times_json,"
                "q.accepted FROM observation_window_quality q "
                "JOIN grids g ON g.id=q.grid_id"
            ):
                key = (str(row["site"]), str(row["target_date"]), str(row["window_kind"]))
                if key[:2] in expected:
                    quality_rows[key] = dict(row)
        observation_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='observation_files'"
        ).fetchone()
        if observation_table:
            for row in db.execute(
                "SELECT g.name AS site,o.window_kind,o.start_at,o.end_at,o.raw_file "
                "FROM observation_files o JOIN grids g ON g.id=o.grid_id"
            ):
                observation_files[(
                    str(row["site"]), str(row["window_kind"]),
                    str(row["start_at"]), str(row["end_at"]),
                )] = str(row["raw_file"])
    missing = sorted(expected - complete)
    masked_windows: list[dict[str, object]] = []
    quality_issues: list[str] = []
    invalid_reasons: dict[tuple[str, str], list[str]] = {}
    invalid_windows: dict[tuple[str, str, str], dict[str, object]] = {}
    source_windows: list[dict[str, object]] = []

    def invalidate(
        site: str,
        target_date: str,
        kind: str,
        reason: str,
        *,
        requires_raw_refresh: bool = False,
    ) -> None:
        message = f"{site}/{kind}/{target_date} {reason}"
        quality_issues.append(message)
        invalid_reasons.setdefault((site, target_date), []).append(message)
        window = invalid_windows.setdefault(
            (site, target_date, kind),
            {
                "site": site,
                "date": target_date,
                "kind": kind,
                "reasons": [],
                "requires_raw_refresh": False,
            },
        )
        window["reasons"].append(message)
        window["requires_raw_refresh"] = bool(
            window["requires_raw_refresh"] or requires_raw_refresh
        )

    for site, target_date in sorted(complete):
        sample = sample_rows[(site, target_date)]
        for kind, field in (
            ("high", "high_observation_hours"),
            ("low", "low_observation_hours"),
        ):
            numeric = int(sample[field])
            quality = quality_rows.get((site, target_date, kind))
            if quality is None:
                invalidate(
                    site, target_date, kind,
                    "has no observation quality/source record",
                )
                continue
            try:
                missing_bins = json.loads(str(quality["missing_bins_json"]))
                temperature_sources = json.loads(
                    str(quality["temperature_sources_json"])
                )
                report_valid_times = json.loads(
                    str(quality["report_valid_times_json"])
                )
            except (TypeError, ValueError, json.JSONDecodeError):
                invalidate(site, target_date, kind, "has invalid source-audit JSON")
                continue
            if not all(
                isinstance(value, list)
                for value in (
                    missing_bins, temperature_sources, report_valid_times,
                )
            ):
                invalidate(site, target_date, kind, "source audit is not list-valued")
                continue
            try:
                parsed_missing_bins = tuple(
                    datetime.fromisoformat(str(value)).astimezone(UTC)
                    for value in missing_bins
                )
                parsed_report_times = tuple(
                    datetime.fromisoformat(str(value)).astimezone(UTC)
                    if value is not None else None
                    for value in report_valid_times
                )
            except (TypeError, ValueError):
                invalidate(site, target_date, kind, "has invalid source-audit timestamps")
                continue
            bundle = bundle_for(date.fromisoformat(target_date), kind)
            observation_start = bundle.observation_start
            expected_bins = tuple(
                observation_start + timedelta(hours=offset)
                for offset in range(OBSERVATION_REQUIRED_HOURS)
            )
            normalized_missing_bins = tuple(
                value.isoformat() for value in parsed_missing_bins
            )
            record = {
                "site": site,
                "date": target_date,
                "kind": kind,
                "policy_version": str(quality["policy_version"]),
                "required_hours": int(quality["required_hour_count"]),
                "numeric_hours": int(quality["numeric_hour_count"]),
                "missing_bins": list(normalized_missing_bins),
                "accepted": bool(quality["accepted"]),
            }
            source_record = {
                "site": site,
                "date": target_date,
                "kind": kind,
                "policy_version": str(
                    quality["temperature_source_policy_version"]
                ),
                "temperature_sources": list(temperature_sources),
                "report_valid_times": [
                    value.isoformat() if value is not None else None
                    for value in parsed_report_times
                ],
            }
            expected_missing_mask = tuple(
                value in set(parsed_missing_bins) for value in expected_bins
            )
            sources_valid = (
                len(temperature_sources) == OBSERVATION_REQUIRED_HOURS
                and len(parsed_report_times) == OBSERVATION_REQUIRED_HOURS
                and all(
                    source is None or source in OBSERVATION_TEMPERATURE_SOURCES
                    for source in temperature_sources
                )
                and all(
                    (source is None) == missing
                    and (report_time is None) == missing
                    and (
                        report_time is None
                        or (
                            report_time.replace(minute=0, second=0, microsecond=0)
                            == expected_bin
                            and report_time < bundle.observation_end + timedelta(hours=1)
                        )
                    )
                    for source, report_time, missing, expected_bin in zip(
                        temperature_sources,
                        parsed_report_times,
                        expected_missing_mask,
                        expected_bins,
                    )
                )
            )
            if (
                record["policy_version"] != OBSERVATION_MISSINGNESS_POLICY_VERSION
                or record["required_hours"] != OBSERVATION_REQUIRED_HOURS
                or record["numeric_hours"] != numeric
                or len(record["missing_bins"]) != OBSERVATION_REQUIRED_HOURS - numeric
                or len(set(parsed_missing_bins)) != len(parsed_missing_bins)
                or tuple(sorted(parsed_missing_bins)) != parsed_missing_bins
                or not set(parsed_missing_bins) <= set(expected_bins)
                or not record["accepted"]
                or numeric < OBSERVATION_MINIMUM_NUMERIC_HOURS
                or len(record["missing_bins"]) > OBSERVATION_MAXIMUM_MISSING_HOURS
            ):
                invalidate(site, target_date, kind, "violates the observation mask policy")
            if (
                source_record["policy_version"]
                != OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION
                or not sources_valid
                or sum(source is not None for source in temperature_sources) != numeric
            ):
                invalidate(
                    site, target_date, kind,
                    "violates the observation temperature-source policy",
                )
            observation_key = (
                site, kind, bundle.observation_start.isoformat(),
                bundle.observation_end.isoformat(),
            )
            raw_file = observation_files.get(observation_key)
            if raw_file is None:
                invalidate(
                    site, target_date, kind,
                    "has no recorded raw observation window for reassessment",
                )
            else:
                try:
                    observation_path = _resolve_recorded_observation(database, raw_file)
                    with observation_path.open(
                        encoding="utf-8", newline="",
                    ) as stream:
                        raw_rows = list(csv.DictReader(stream))
                    raw_assessment = assess_observation_window(
                        raw_rows,
                        bundle.observation_start,
                        bundle.observation_end,
                        cutoff=bundle.observation_end + timedelta(hours=1),
                    )
                    raw_missing = [
                        item.isoformat() for item in raw_assessment.missing_bins
                    ]
                    if (
                        raw_assessment.numeric_hours != numeric
                        or raw_missing != record["missing_bins"]
                        or list(raw_assessment.temperature_sources)
                        != source_record["temperature_sources"]
                        or [
                            value.isoformat() if value is not None else None
                            for value in raw_assessment.report_valid_times
                        ] != source_record["report_valid_times"]
                    ):
                        invalidate(
                            site, target_date, kind,
                            "raw ASOS window disagrees with persisted count/missing-bin audit",
                            requires_raw_refresh=True,
                        )
                except (OSError, ValueError) as error:
                    invalidate(
                        site, target_date, kind,
                        f"raw ASOS reassessment failed: {type(error).__name__}: {error}",
                        requires_raw_refresh=True,
                    )
            source_windows.append(source_record)
            if record["missing_bins"]:
                masked_windows.append(record)
    expected_windows = len(expected) * 2
    masked_fraction = len(masked_windows) / expected_windows if expected_windows else 0.0
    masked_allowance = max(
        int(OBSERVATION_MISSINGNESS_POLICY["minimum_masked_window_allowance_per_chunk"]),
        int(
            expected_windows
            * float(OBSERVATION_MISSINGNESS_POLICY[
                "maximum_masked_window_fraction_per_chunk"
            ])
        ),
    )
    if len(masked_windows) > masked_allowance:
        quality_issues.append(
            f"{len(masked_windows)} masked observation windows exceed chunk allowance "
            f"{masked_allowance} ({masked_fraction:.6f} observed)"
        )
    source_counts = {
        source: sum(
            item == source
            for window in source_windows
            for item in window["temperature_sources"]
        )
        for source in OBSERVATION_TEMPERATURE_SOURCES
    }
    return {
        "expected_site_dates": len(expected),
        "complete_site_dates": len(complete),
        "missing_site_dates": [
            {"site": site, "date": value, "reason": reasons.get((site, value))}
            for site, value in missing
        ],
        "observation_missingness": {
            "policy": OBSERVATION_MISSINGNESS_POLICY,
            "expected_windows": expected_windows,
            "masked_windows_count": len(masked_windows),
            "masked_windows_fraction": masked_fraction,
            "masked_windows_allowance": masked_allowance,
            "masked_windows": masked_windows,
            "invalid_site_dates": [
                {"site": site, "date": target_date, "reasons": reasons}
                for (site, target_date), reasons in sorted(invalid_reasons.items())
            ],
            "invalid_windows": [
                value for _key, value in sorted(invalid_windows.items())
            ],
            "quality_issues": quality_issues,
            "ready": not quality_issues,
        },
        "observation_temperature_sources": {
            "policy": OBSERVATION_TEMPERATURE_SOURCE_POLICY,
            "expected_windows": expected_windows,
            "audited_windows": len(source_windows),
            "source_counts": source_counts,
            "windows": source_windows,
            "ready": not invalid_windows and len(source_windows) == expected_windows,
        },
    }


def _classify_incomplete_reason(reason: object) -> str:
    """Separate likely transport failures from known archive/data absence."""

    value = str(reason or "").lower()
    definite_absence = (
        "http error 404", "404: not found", "no bufkit files",
        "missing numeric cli high/low label", "no complete cli high/low label",
        "empty bufkit response",
    )
    nonretryable = (
        "http error 400", "http error 401", "http error 403",
        "http error 405", "http error 410", "http error 422",
        "identifier mismatch", "ambiguous",
    )
    transient = (
        "connection refused", "connection reset", "connection aborted",
        "timed out", "timeout", "temporary failure", "name or service not known",
        "nodename nor servname", "remote disconnected", "incomplete read",
        "http error 429", "http error 500", "http error 502", "http error 503",
        "http error 504", "failed to download",
    )
    if any(token in value for token in definite_absence):
        return "definite_source_absence"
    if "surface observations lack a numeric temperature in hourly bins" in value:
        # A prior decoder may have classified a same-report METAR temperature as
        # missing. Reassess the retained authentic bytes under the current policy;
        # persistent two-bin gaps still fail closed after the bounded retries.
        return "observation_source_reassessment"
    if any(token in value for token in nonretryable):
        return "nonretryable_data_or_request_error"
    if any(token in value for token in transient):
        return "transient_network"
    return "indeterminate"


def _classified_missing(completeness: Mapping[str, object]) -> list[dict[str, object]]:
    return [
        {
            **dict(item),
            "classification": _classify_incomplete_reason(item.get("reason")),
        }
        for item in completeness.get("missing_site_dates", ())
    ]


def _classified_repair_candidates(
    completeness: Mapping[str, object],
) -> list[dict[str, object]]:
    candidates = _classified_missing(completeness)
    present = {(str(item["site"]), str(item["date"])) for item in candidates}
    invalid_windows = completeness.get("observation_missingness", {}).get(
        "invalid_windows", (),
    )
    for item in completeness.get("observation_missingness", {}).get(
        "invalid_site_dates", (),
    ):
        key = (str(item["site"]), str(item["date"]))
        if key in present:
            continue
        candidates.append({
            "site": key[0],
            "date": key[1],
            "reason": "; ".join(map(str, item.get("reasons", ()))),
            "classification": "observation_quality_reassessment",
            "invalid_windows": [
                dict(window) for window in invalid_windows
                if (str(window.get("site")), str(window.get("date"))) == key
            ],
        })
        present.add(key)
    return sorted(candidates, key=lambda item: (str(item["date"]), str(item["site"])))


def _quarantine_invalid_observation_files(
    database: Path,
    candidates: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Atomically retain suspect ASOS CSVs while forcing an exact re-download.

    Only a raw file whose bytes disagree with its persisted 7/8 audit is moved.
    Policy-metadata-only repairs continue to reuse the authenticated cached CSV.
    """

    refresh_windows = {
        (
            str(window["site"]),
            str(window["date"]),
            str(window["kind"]),
        ): tuple(map(str, window.get("reasons", ())))
        for item in candidates
        if item.get("classification") == "observation_quality_reassessment"
        for window in item.get("invalid_windows", ())
        if window.get("requires_raw_refresh")
    }
    if not refresh_windows:
        return []
    recorded: dict[tuple[str, str, str, str], str] = {}
    with sqlite3.connect(database) as db:
        for row in db.execute(
            "SELECT g.name,o.window_kind,o.start_at,o.end_at,o.raw_file "
            "FROM observation_files o JOIN grids g ON g.id=o.grid_id"
        ):
            recorded[(str(row[0]), str(row[1]), str(row[2]), str(row[3]))] = str(
                row[4]
            )
    quarantined: list[dict[str, object]] = []
    handled_paths: set[Path] = set()
    for (site, target_date, kind), reasons in sorted(refresh_windows.items()):
        bundle = bundle_for(date.fromisoformat(target_date), kind)
        raw_file = recorded.get((
            site,
            kind,
            bundle.observation_start.isoformat(),
            bundle.observation_end.isoformat(),
        ))
        if raw_file is None:
            quarantined.append({
                "site": site,
                "date": target_date,
                "kind": kind,
                "action": "no_recorded_raw_file",
                "reasons": list(reasons),
            })
            continue
        try:
            source = _resolve_recorded_observation(database, raw_file).resolve()
        except FileNotFoundError:
            quarantined.append({
                "site": site,
                "date": target_date,
                "kind": kind,
                "action": "recorded_raw_file_already_missing",
                "recorded_path": raw_file,
                "reasons": list(reasons),
            })
            continue
        if source in handled_paths:
            raise RuntimeError(
                f"one suspect ASOS file is shared by multiple windows: {source}"
            )
        handled_paths.add(source)
        before = source.stat()
        checksum = sha256_file(source)
        suffix = f".quality-invalid.{checksum[:16]}"
        destination = source.with_name(source.name + suffix)
        counter = 1
        while destination.exists():
            destination = source.with_name(source.name + suffix + f".{counter}")
            counter += 1
        os.replace(source, destination)
        if (
            destination.stat().st_size != before.st_size
            or sha256_file(destination) != checksum
        ):
            raise RuntimeError(
                f"quarantined ASOS file failed byte verification: {destination}"
            )
        quarantined.append({
            "site": site,
            "date": target_date,
            "kind": kind,
            "action": "quarantined_for_redownload",
            "original_path": str(source),
            "quarantine_path": str(destination),
            "byte_count": before.st_size,
            "sha256": checksum,
            "reasons": list(reasons),
        })
    return quarantined


def _invalidate_quality_reassessment_rows(
    database: Path, candidates: Sequence[Mapping[str, object]],
) -> list[dict[str, str]]:
    """Make only audit-invalid complete rows eligible for V2 backfill repair."""

    invalidated: list[dict[str, str]] = []
    with sqlite3.connect(database) as db:
        for item in candidates:
            if item.get("classification") != "observation_quality_reassessment":
                continue
            site, target_date = str(item["site"]), str(item["date"])
            cursor = db.execute(
                "UPDATE dataset_samples SET status='incomplete',"
                "data_flag='MISSING_DATA',failure_reason=? "
                "WHERE target_date=? AND status='complete' AND data_flag='OK' "
                "AND grid_id=(SELECT id FROM grids WHERE name=?)",
                (
                    "V2 observation quality reassessment required",
                    target_date,
                    site,
                ),
            )
            if cursor.rowcount != 1:
                raise RuntimeError(
                    f"could not invalidate exact quality-reassessment row: "
                    f"{site}/{target_date}"
                )
            invalidated.append({"site": site, "date": target_date})
        db.commit()
    return invalidated


def _retry_incomplete_site_dates(
    config: StreamingCoreConfig,
    chunk: CoreChunk,
    database: Path,
    archive: Path,
    completeness: dict[str, object],
    *,
    progress=None,
    runner=run_backfill,
    sleeper=time.sleep,
) -> tuple[dict[str, object], dict[str, object]]:
    """Repair retryable gaps and audit-invalid 7/8 rows in the retained DB."""

    progress = progress or (lambda _message: None)
    audit: dict[str, object] = {
        "schema_version": "streaming_core_incomplete_retry_v1",
        "configured_attempts": config.retry_incomplete_attempts,
        "backoff_seconds": config.retry_backoff_seconds,
        "download_workers": config.retry_download_workers,
        "archive_workers": config.retry_archive_workers,
        "initial_missing": _classified_missing(completeness),
        "initial_quality_invalid": list(
            completeness.get("observation_missingness", {}).get(
                "invalid_site_dates", (),
            )
        ),
        "attempts": [],
    }
    current = completeness
    for attempt in range(1, config.retry_incomplete_attempts + 1):
        classified = _classified_repair_candidates(current)
        retryable = [
            item for item in classified
            if item["classification"] in {
                "transient_network", "indeterminate",
                "observation_quality_reassessment",
                "observation_source_reassessment",
            }
        ]
        if not retryable:
            break
        delay = min(30.0, config.retry_backoff_seconds * (2 ** (attempt - 1)))
        if delay:
            progress(
                f"[retry-wait] {chunk.chunk_id}: {delay:g}s before attempt {attempt}"
            )
            sleeper(delay)
        by_date: dict[str, list[str]] = {}
        for item in retryable:
            by_date.setdefault(str(item["date"]), []).append(str(item["site"]))
        entry: dict[str, object] = {
            "attempt": attempt,
            "started_at": datetime.now(UTC).isoformat(),
            "delay_seconds": delay,
            "candidates": retryable,
            "skipped_nonretryable": [item for item in classified if item not in retryable],
            "runs": [],
        }
        entry["quarantined_observation_files"] = (
            _quarantine_invalid_observation_files(database, retryable)
        )
        entry["invalidated_quality_rows"] = _invalidate_quality_reassessment_rows(
            database, retryable,
        )
        before = {(str(item["site"]), str(item["date"])) for item in classified}
        for target_date, sites in sorted(by_date.items()):
            selected_sites = sorted(set(sites))
            progress(
                f"[retry] {target_date}: {', '.join(selected_sites)} "
                f"(attempt {attempt}/{config.retry_incomplete_attempts})"
            )
            run_record: dict[str, object] = {
                "date": target_date,
                "sites": selected_sites,
            }
            try:
                exit_code = runner(Namespace(
                    start_date=date.fromisoformat(target_date),
                    end_date=date.fromisoformat(target_date),
                    location=selected_sites,
                    download_workers=config.retry_download_workers,
                    database=database,
                    archive_dir=archive,
                    base_url=config.base_url,
                    workers=config.retry_archive_workers,
                    minimum_observation_hours=OBSERVATION_MINIMUM_NUMERIC_HOURS,
                    maximum_missing_observation_hours=OBSERVATION_MAXIMUM_MISSING_HOURS,
                    observation_policy_version=OBSERVATION_MISSINGNESS_POLICY_VERSION,
                ))
                run_record["exit_code"] = exit_code
            except (OSError, RuntimeError, ValueError) as error:
                run_record.update({
                    "exit_code": None,
                    "runner_error_type": type(error).__name__,
                    "runner_error": str(error)[:1000],
                    "runner_error_classification": _classify_incomplete_reason(error),
                })
            entry["runs"].append(run_record)
        current = _completeness(database, config.locations, chunk)
        after = {
            (str(item["site"]), str(item["date"]))
            for item in _classified_repair_candidates(current)
        }
        entry.update({
            "ended_at": datetime.now(UTC).isoformat(),
            "recovered_site_dates": [
                {"site": site, "date": target_date}
                for site, target_date in sorted(before - after)
            ],
            "missing_after": _classified_missing(current),
            "quality_invalid_after": list(
                current.get("observation_missingness", {}).get(
                    "invalid_site_dates", (),
                )
            ),
        })
        audit["attempts"].append(entry)
        if not _classified_repair_candidates(current):
            break
    audit["final_missing"] = _classified_missing(current)
    audit["final_quality_invalid"] = list(
        current.get("observation_missingness", {}).get(
            "invalid_site_dates", (),
        )
    )
    audit["completed_at"] = datetime.now(UTC).isoformat()
    return current, audit


def _source_inventory(database: Path, chunk: CoreChunk) -> dict[str, object]:
    """Persist source identities needed to audit a compact chunk."""

    with sqlite3.connect(database) as db:
        db.row_factory = sqlite3.Row
        models = [dict(row) for row in db.execute(
            "SELECT g.name AS site,r.model,r.initialized_at,r.source_url,"
            "rg.station_id,rg.actual_lat,rg.actual_lon,rg.distance_km,rg.raw_file "
            "FROM runs r JOIN run_grids rg ON rg.run_id=r.id "
            "JOIN grids g ON g.id=rg.grid_id ORDER BY g.name,r.initialized_at,r.model"
        )]
        observations = [dict(row) for row in db.execute(
            "SELECT g.name AS site,o.window_kind,o.start_at,o.end_at,o.raw_file,o.row_count "
            "FROM observation_files o JOIN grids g ON g.id=o.grid_id "
            "ORDER BY g.name,o.start_at,o.window_kind"
        )]
        quality_table = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' "
            "AND name='observation_window_quality'"
        ).fetchone()
        quality_columns = (
            {
                str(row[1])
                for row in db.execute(
                    "PRAGMA table_info(observation_window_quality)"
                )
            }
            if quality_table else set()
        )
        source_policy = (
            "q.temperature_source_policy_version"
            if "temperature_source_policy_version" in quality_columns
            else "NULL"
        )
        sources = (
            "q.temperature_sources_json"
            if "temperature_sources_json" in quality_columns else "NULL"
        )
        report_times = (
            "q.report_valid_times_json"
            if "report_valid_times_json" in quality_columns else "NULL"
        )
        observation_quality = (
            [dict(row) for row in db.execute(
                "SELECT g.name AS site,q.target_date,q.window_kind,q.policy_version,"
                "q.required_hour_count,q.numeric_hour_count,q.missing_bins_json,"
                f"{source_policy} AS temperature_source_policy_version,"
                f"{sources} AS temperature_sources_json,"
                f"{report_times} AS report_valid_times_json,q.accepted "
                "FROM observation_window_quality q JOIN grids g ON g.id=q.grid_id "
                "WHERE q.target_date BETWEEN ? AND ? "
                "ORDER BY g.name,q.target_date,q.window_kind",
                (chunk.start.isoformat(), chunk.end.isoformat()),
            )]
            if quality_table else []
        )
        labels = [dict(row) for row in db.execute(
            "SELECT g.name AS site,c.valid_date,c.high_f,c.low_f,c.high_time,c.low_time,"
            "c.product_id,c.raw_link FROM climate_labels c JOIN grids g ON g.id=c.grid_id "
            "WHERE c.valid_date BETWEEN ? AND ? ORDER BY g.name,c.valid_date",
            (chunk.start.isoformat(), chunk.end.isoformat()),
        )]
    return {
        "model_files": models,
        "observation_files": observations,
        "observation_window_quality": observation_quality,
        "labels": labels,
        "availability_policy": AVAILABILITY_POLICY,
        "observation_temperature_source_policy": (
            OBSERVATION_TEMPERATURE_SOURCE_POLICY
        ),
    }


def _feature_schema_hash(names: Sequence[str], sequence_shape: Sequence[int]) -> str:
    return hashlib.sha256(_canonical({
        "feature_names": list(names),
        "sample_tail_shape": list(sequence_shape[1:]),
        "base_schema_version": SITE_SCHEMA_VERSION,
    })).hexdigest()


def _observation_mask_audit(
    *, site: str, kind: str, dates: np.ndarray, sequence: np.ndarray,
    names: Sequence[str], error_type=ValueError,
) -> list[dict[str, object]]:
    """Reconstruct exact ASOS missing valid-times from each compact sample."""

    try:
        observation_index = list(names).index("asos_tmpf")
        available_index = list(names).index("asos_available")
    except ValueError as error:
        raise error_type("base feature schema lacks ASOS value/availability channels") from error
    observation = sequence[:, :, observation_index]
    available = sequence[:, :, available_index]
    if not np.all(np.isin(available, (0.0, 1.0))):
        raise error_type(f"ASOS availability is not binary for {site}/{kind}")
    if np.any((available == 1.0) & ~np.isfinite(observation)):
        raise error_type(f"ASOS availability marks non-finite values present for {site}/{kind}")
    if np.any((available == 0.0) & np.isfinite(observation)):
        raise error_type(f"ASOS missingness mask hides finite values for {site}/{kind}")
    masked_windows: list[dict[str, object]] = []
    for row_index, date_value in enumerate(dates.tolist()):
        target_day = date.fromisoformat(str(date_value))
        timeline_start, _timeline_end = site_research_timeline(target_day, kind, site)
        observation_start = bundle_for(target_day, kind).observation_start
        offset_hours = (observation_start - timeline_start).total_seconds() / 3600.0
        observation_offset = int(offset_hours)
        if offset_hours != observation_offset:
            raise error_type(f"ASOS window is not hourly aligned for {site}/{kind}/{date_value}")
        observation_end = observation_offset + OBSERVATION_REQUIRED_HOURS
        if observation_offset < 0 or observation_end > sequence.shape[1]:
            raise error_type(f"ASOS window is outside tensor for {site}/{kind}/{date_value}")
        window = available[row_index, observation_offset:observation_end]
        outside = np.concatenate((
            available[row_index, :observation_offset],
            available[row_index, observation_end:],
        ))
        if np.any(outside != 0.0):
            raise error_type(f"ASOS availability exists outside its window for {site}/{kind}/{date_value}")
        numeric = int(np.sum(window))
        if numeric not in {
            OBSERVATION_REQUIRED_HOURS,
            OBSERVATION_MINIMUM_NUMERIC_HOURS,
        }:
            raise error_type(
                f"ASOS mask has {numeric} numeric bins for {site}/{kind}/{date_value}; "
                "expected 7 or 8"
            )
        missing_bins = [
            (observation_start + timedelta(hours=hour)).isoformat()
            for hour, present in enumerate(window.tolist())
            if not present
        ]
        if missing_bins:
            masked_windows.append({
                "date": str(date_value),
                "missing_bins": missing_bins,
            })
    return masked_windows


def _write_shard(
    path: Path,
    *,
    site: str,
    kind: str,
    chunk: CoreChunk,
    dataset,
    raw_inventory_sha256: str,
    config_identity_hash: str,
) -> dict[str, object]:
    dates = np.asarray(dataset.dates, dtype="U10")
    sequence = np.asarray(dataset.sequence, dtype=np.float32)
    target = np.asarray(dataset.target, dtype=np.float32)
    baseline = np.asarray(dataset.baseline, dtype=np.float32)
    names = np.asarray(dataset.feature_names, dtype=str)
    if (
        sequence.ndim != 3 or len(dates) != len(sequence)
        or len(target) != len(dates) or len(baseline) != len(dates)
    ):
        raise ValueError(f"invalid compact tensor shapes for {site}/{kind}")
    if not len(dates) or len(set(dates.tolist())) != len(dates):
        raise ValueError(f"empty or duplicate compact dates for {site}/{kind}")
    if not np.all(np.isfinite(target)) or not np.all(np.isfinite(baseline)):
        raise ValueError(f"non-finite target/baseline for {site}/{kind}")
    masked_observation_windows = _observation_mask_audit(
        site=site, kind=kind, dates=dates, sequence=sequence, names=names.tolist(),
    )
    masked_observation_dates = [
        str(item["date"]) for item in masked_observation_windows
    ]
    expected_dates = set(chunk.dates)
    if not set(dates.tolist()) <= expected_dates:
        raise ValueError(f"compact shard contains a date outside {chunk.chunk_id}")
    feature_hash = _feature_schema_hash(names.tolist(), sequence.shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(
        temporary,
        schema_version=np.asarray(SHARD_SCHEMA_VERSION),
        base_schema_version=np.asarray(SITE_SCHEMA_VERSION),
        config_identity_hash=np.asarray(config_identity_hash),
        chunk_id=np.asarray(chunk.chunk_id),
        site=np.asarray(site),
        kind=np.asarray(kind),
        dates=dates,
        sequence=sequence,
        target=target,
        baseline=baseline,
        feature_names=names,
        feature_schema_sha256=np.asarray(feature_hash),
        raw_inventory_sha256=np.asarray(raw_inventory_sha256),
        availability_policy_json=np.asarray(json.dumps(AVAILABILITY_POLICY, sort_keys=True)),
        observation_missingness_policy_json=np.asarray(
            json.dumps(OBSERVATION_MISSINGNESS_POLICY, sort_keys=True)
        ),
        observation_temperature_source_policy_json=np.asarray(
            json.dumps(OBSERVATION_TEMPERATURE_SOURCE_POLICY, sort_keys=True)
        ),
    )
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    record = {
        "path": str(path),
        "byte_count": path.stat().st_size,
        "sha256": sha256_file(path),
        "site": site,
        "kind": kind,
        "samples": len(dates),
        "first_date": dates[0].item(),
        "last_date": dates[-1].item(),
        "feature_schema_sha256": feature_hash,
        "raw_inventory_sha256": raw_inventory_sha256,
        "masked_observation_dates": masked_observation_dates,
        "masked_observation_windows": masked_observation_windows,
    }
    verify_shard(record, expected_identity_hash=config_identity_hash)
    return record


def verify_shard(
    record: Mapping[str, object], *, expected_identity_hash: str | None = None,
) -> dict[str, object]:
    path = Path(str(record["path"]))
    if not path.is_file() or path.stat().st_size != int(record["byte_count"]):
        raise RuntimeError(f"compact shard size mismatch: {path}")
    if sha256_file(path) != record["sha256"]:
        raise RuntimeError(f"compact shard checksum mismatch: {path}")
    with np.load(path, allow_pickle=False) as values:
        if str(values["schema_version"]) != SHARD_SCHEMA_VERSION:
            raise RuntimeError(f"compact shard schema mismatch: {path}")
        if str(values["base_schema_version"]) != SITE_SCHEMA_VERSION:
            raise RuntimeError(f"base feature schema mismatch: {path}")
        if json.loads(str(values["observation_missingness_policy_json"])) != (
            OBSERVATION_MISSINGNESS_POLICY
        ):
            raise RuntimeError(f"observation missingness policy mismatch: {path}")
        if json.loads(
            str(values["observation_temperature_source_policy_json"])
        ) != OBSERVATION_TEMPERATURE_SOURCE_POLICY:
            raise RuntimeError(
                f"observation temperature-source policy mismatch: {path}"
            )
        identity = str(values["config_identity_hash"])
        if expected_identity_hash is not None and identity != expected_identity_hash:
            raise RuntimeError(f"compact shard identity mismatch: {path}")
        if (str(values["site"]), str(values["kind"])) != (
            str(record["site"]), str(record["kind"]),
        ):
            raise RuntimeError(f"compact shard lane mismatch: {path}")
        dates, sequence = values["dates"], values["sequence"]
        target, baseline = values["target"], values["baseline"]
        date_values = dates.tolist()
        if sequence.ndim != 3 or len(dates) != int(record["samples"]) or not len(dates):
            raise RuntimeError(f"compact shard tensor mismatch: {path}")
        if len(sequence) != len(target) or len(target) != len(baseline):
            raise RuntimeError(f"compact shard row-count mismatch: {path}")
        if date_values != sorted(date_values) or len(set(date_values)) != len(date_values):
            raise RuntimeError(f"compact shard dates are not sorted and unique: {path}")
        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(baseline)):
            raise RuntimeError(f"compact shard target/baseline is non-finite: {path}")
        if date_values[0] != record["first_date"] or date_values[-1] != record["last_date"]:
            raise RuntimeError(f"compact shard date bounds mismatch: {path}")
        feature_hash = _feature_schema_hash(values["feature_names"].tolist(), sequence.shape)
        if feature_hash != str(values["feature_schema_sha256"]):
            raise RuntimeError(f"compact shard feature checksum mismatch: {path}")
        if feature_hash != record["feature_schema_sha256"]:
            raise RuntimeError(f"compact shard manifest feature mismatch: {path}")
        if str(values["raw_inventory_sha256"]) != record["raw_inventory_sha256"]:
            raise RuntimeError(f"compact shard source inventory mismatch: {path}")
        masked_windows = _observation_mask_audit(
            site=str(record["site"]),
            kind=str(record["kind"]),
            dates=dates,
            sequence=sequence,
            names=values["feature_names"].tolist(),
            error_type=RuntimeError,
        )
        masked_dates = [str(item["date"]) for item in masked_windows]
        if masked_dates != list(record.get("masked_observation_dates", ())):
            raise RuntimeError(f"compact shard masked-date audit mismatch: {path}")
        if masked_windows != list(record.get("masked_observation_windows", ())):
            raise RuntimeError(f"compact shard masked-bin audit mismatch: {path}")
    return {"path": str(path), "samples": int(record["samples"]), "verified": True}


def verify_completed_chunk(
    entry: Mapping[str, object], *, expected_identity_hash: str,
) -> dict[str, object]:
    path = Path(str(entry["manifest_path"]))
    if not path.is_file() or path.stat().st_size != int(entry["manifest_bytes"]):
        raise RuntimeError(f"chunk manifest size mismatch: {path}")
    if sha256_file(path) != entry["manifest_sha256"]:
        raise RuntimeError(f"chunk manifest checksum mismatch: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != CHUNK_SCHEMA_VERSION
        or payload.get("config_identity_hash") != expected_identity_hash
        or payload.get("observation_temperature_source_policy")
        != OBSERVATION_TEMPERATURE_SOURCE_POLICY
    ):
        raise RuntimeError(f"chunk manifest identity mismatch: {path}")
    observation_audit = payload.get("completeness", {}).get("observation_missingness")
    source_audit = payload.get("completeness", {}).get(
        "observation_temperature_sources"
    )
    if (
        not isinstance(observation_audit, dict)
        or observation_audit.get("policy") != OBSERVATION_MISSINGNESS_POLICY
        or not observation_audit.get("ready")
        or observation_audit.get("quality_issues")
    ):
        raise RuntimeError(f"chunk observation missingness audit is not ready: {path}")
    if (
        not isinstance(source_audit, dict)
        or source_audit.get("policy") != OBSERVATION_TEMPERATURE_SOURCE_POLICY
        or not source_audit.get("ready")
        or int(source_audit.get("audited_windows", -1))
        != int(source_audit.get("expected_windows", -2))
    ):
        raise RuntimeError(
            f"chunk observation temperature-source audit is not ready: {path}"
        )
    for record in payload.get("shards", ()):
        verify_shard(record, expected_identity_hash=expected_identity_hash)
    return payload


def _backup_legacy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size or sha256_file(destination) != sha256_file(source):
            raise RuntimeError(f"legacy backup differs from source: {destination}")
        return
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copy2(source, destination)
    if destination.stat().st_size != source.stat().st_size or sha256_file(destination) != sha256_file(source):
        raise RuntimeError(f"legacy backup verification failed: {destination}")


def _migrate_legacy_transient_marker(
    config: StreamingCoreConfig, marker: Path, chunk_id: str,
) -> None:
    """Atomically adopt one retained V1 transient after the V2 root commits."""

    marker_value = json.loads(marker.read_text(encoding="utf-8"))
    actual = (
        marker_value.get("schema_version"),
        marker_value.get("identity_hash"),
        marker_value.get("chunk_id"),
    )
    current = (MARKER_SCHEMA_VERSION, config.identity_hash, chunk_id)
    if actual == current:
        return
    legacy = (
        LEGACY_MARKER_SCHEMA_VERSION,
        config.legacy_v1_identity_hash,
        chunk_id,
    )
    if actual != legacy:
        raise RuntimeError(f"legacy transient marker identity mismatch: {marker}")
    backup = (
        config.output_root / "legacy-v1-backup" / "transient-markers"
        / f"{chunk_id}.json"
    )
    _backup_legacy_file(marker, backup)
    _atomic_json(marker, {
        "schema_version": MARKER_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "chunk_id": chunk_id,
        "created_at": marker_value.get("created_at"),
        "schema_migration": {
            "from": LEGACY_MARKER_SCHEMA_VERSION,
            "migrated_at": datetime.now(UTC).isoformat(),
            "legacy_identity_hash": config.legacy_v1_identity_hash,
        },
    })


def _migrate_legacy_v2_transient_marker(
    config: StreamingCoreConfig, marker: Path, chunk_id: str,
) -> None:
    """Atomically adopt retained V2 raw/SQLite without changing their bytes."""

    marker_value = json.loads(marker.read_text(encoding="utf-8"))
    actual = (
        marker_value.get("schema_version"),
        marker_value.get("identity_hash"),
        marker_value.get("chunk_id"),
    )
    current = (MARKER_SCHEMA_VERSION, config.identity_hash, chunk_id)
    if actual == current:
        return
    legacy = (V2_MARKER_SCHEMA_VERSION, config.legacy_v2_identity_hash, chunk_id)
    if actual != legacy:
        raise RuntimeError(f"legacy V2 transient marker identity mismatch: {marker}")
    backup = (
        config.output_root / "legacy-v2-backup" / "transient-markers"
        / f"{chunk_id}.json"
    )
    _backup_legacy_file(marker, backup)
    _atomic_json(marker, {
        "schema_version": MARKER_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "chunk_id": chunk_id,
        "created_at": marker_value.get("created_at"),
        "schema_migration": {
            "from": V2_MARKER_SCHEMA_VERSION,
            "to": MARKER_SCHEMA_VERSION,
            "migrated_at": datetime.now(UTC).isoformat(),
            "legacy_identity_hash": config.legacy_v2_identity_hash,
            "retained_payload_bytes_rewritten": False,
        },
    })


def _verified_legacy_v2_chunk_inventory(
    config: StreamingCoreConfig,
    chunk_id: str,
    entry: Mapping[str, object],
    backup_root: Path,
) -> dict[str, object]:
    """Verify and preserve V2 outputs, but never promote them into V3."""

    chunk_path = Path(str(entry.get("manifest_path", "")))
    if (
        not chunk_path.is_file()
        or chunk_path.stat().st_size != int(entry.get("manifest_bytes", -1))
        or sha256_file(chunk_path) != entry.get("manifest_sha256")
    ):
        raise RuntimeError(f"legacy V2 chunk manifest checksum mismatch: {chunk_path}")
    payload = json.loads(chunk_path.read_text(encoding="utf-8"))
    if (
        payload.get("schema_version") != V2_CHUNK_SCHEMA_VERSION
        or payload.get("config_identity_hash") != config.legacy_v2_identity_hash
        or payload.get("chunk_id") != chunk_id
    ):
        raise RuntimeError(f"legacy V2 chunk identity mismatch: {chunk_path}")
    expected_chunk = next(
        (item for item in config.chunks() if item.chunk_id == chunk_id), None,
    )
    if expected_chunk is None or (
        payload.get("start"), payload.get("end")
    ) != (expected_chunk.start.isoformat(), expected_chunk.end.isoformat()):
        raise RuntimeError(f"legacy V2 chunk is outside configured coverage: {chunk_path}")
    expected_site_dates = len(config.locations) * len(expected_chunk.dates)
    completeness = payload.get("completeness", {})
    if (
        int(completeness.get("expected_site_dates", -1)) != expected_site_dates
        or int(completeness.get("complete_site_dates", -1)) != expected_site_dates
        or completeness.get("missing_site_dates")
        or payload.get("missing_lanes")
    ):
        raise RuntimeError(f"legacy V2 chunk is not complete: {chunk_path}")
    missingness = completeness.get("observation_missingness", {})
    if missingness.get("policy") != V2_OBSERVATION_MISSINGNESS_POLICY:
        raise RuntimeError(f"legacy V2 chunk missingness policy mismatch: {chunk_path}")

    backup_chunk = backup_root / "chunks-v2" / chunk_path.name
    _backup_legacy_file(chunk_path, backup_chunk)
    expected_lanes = {
        (location.slug, kind)
        for location in config.locations
        for kind in ("high", "low")
    }
    actual_lanes: set[tuple[str, str]] = set()
    shard_inventory: list[dict[str, object]] = []
    for record in payload.get("shards", ()):
        lane = (str(record.get("site")), str(record.get("kind")))
        if lane in actual_lanes:
            raise RuntimeError(f"legacy V2 chunk has duplicate lane {lane}: {chunk_path}")
        actual_lanes.add(lane)
        shard_path = Path(str(record.get("path", "")))
        if (
            not shard_path.is_file()
            or shard_path.stat().st_size != int(record.get("byte_count", -1))
            or sha256_file(shard_path) != record.get("sha256")
        ):
            raise RuntimeError(f"legacy V2 shard checksum mismatch: {shard_path}")
        with np.load(shard_path, allow_pickle=False) as values:
            required = {
                "schema_version", "base_schema_version", "config_identity_hash",
                "chunk_id", "site", "kind", "dates", "sequence", "target",
                "baseline", "availability_policy_json",
                "observation_missingness_policy_json",
            }
            if not required <= set(values.files):
                raise RuntimeError(f"legacy V2 shard payload is incomplete: {shard_path}")
            if (
                str(values["schema_version"]) != V2_SHARD_SCHEMA_VERSION
                or str(values["base_schema_version"]) != V2_SITE_SCHEMA_VERSION
                or str(values["config_identity_hash"])
                != config.legacy_v2_identity_hash
                or str(values["chunk_id"]) != chunk_id
                or (str(values["site"]), str(values["kind"])) != lane
                or json.loads(str(values["availability_policy_json"]))
                != AVAILABILITY_POLICY
                or json.loads(str(values["observation_missingness_policy_json"]))
                != V2_OBSERVATION_MISSINGNESS_POLICY
            ):
                raise RuntimeError(f"legacy V2 shard identity mismatch: {shard_path}")
            # A V2 shard carrying a decoder policy is not the exact known legacy
            # identity. Conversely, absence cannot prove V3 tensor equivalence.
            if "observation_temperature_source_policy_json" in values.files:
                raise RuntimeError(
                    f"legacy V2 shard unexpectedly carries decoder policy: {shard_path}"
                )
            dates = values["dates"].tolist()
            sequence = values["sequence"]
            if (
                dates != list(expected_chunk.dates)
                or sequence.ndim != 3
                or len(sequence) != len(values["target"])
                or len(sequence) != len(values["baseline"])
                or not np.all(np.isfinite(values["target"]))
                or not np.all(np.isfinite(values["baseline"]))
            ):
                raise RuntimeError(f"legacy V2 shard coverage mismatch: {shard_path}")
        relative = shard_path.resolve().relative_to(config.output_root.resolve())
        backup_shard = backup_root / relative
        _backup_legacy_file(shard_path, backup_shard)
        shard_inventory.append({
            "site": lane[0],
            "kind": lane[1],
            "original_path": str(shard_path),
            "backup_path": str(backup_shard),
            "byte_count": shard_path.stat().st_size,
            "sha256": sha256_file(shard_path),
        })
    if actual_lanes != expected_lanes:
        raise RuntimeError(f"legacy V2 chunk lane coverage is incomplete: {chunk_path}")
    return {
        "original_manifest_path": str(chunk_path),
        "backup_manifest_path": str(backup_chunk),
        "manifest_bytes": chunk_path.stat().st_size,
        "manifest_sha256": sha256_file(chunk_path),
        "shards": shard_inventory,
        "shard_inventory_sha256": hashlib.sha256(
            _canonical(shard_inventory)
        ).hexdigest(),
        "equivalence_proof": None,
        "eligible_for_v3_reuse": False,
    }


def _upgrade_legacy_v2_manifest(
    config: StreamingCoreConfig,
    manifest: dict[str, object],
) -> dict[str, object]:
    """Atomically invalidate V2 tensors and adopt only retained authentic inputs.

    The V3 same-report METAR decoder can change ASOS values and masks. Compact
    V2 shards therefore remain immutable evidence, but all V2 completed chunks
    are marked for reacquisition. Only an explicitly retained raw/SQLite chunk
    is adopted, after exact marker validation and a checksummed marker backup.
    """

    if manifest.get("identity_hash") != config.legacy_v2_identity_hash:
        raise RuntimeError("legacy V2 manifest does not match requested range/sites")
    if manifest.get("config") != config.legacy_v2_identity():
        raise RuntimeError("legacy V2 configuration differs from exact known identity")
    backup_root = config.output_root / "legacy-v2-backup"
    backup_manifest = backup_root / "manifest.json"
    _backup_legacy_file(config.manifest_path, backup_manifest)

    migrated_chunks: dict[str, dict[str, object]] = {}
    reacquire_chunks: list[str] = []
    for chunk_id, old_entry in sorted(manifest.get("chunks", {}).items()):
        expected_chunk = next(
            (item for item in config.chunks() if item.chunk_id == chunk_id), None,
        )
        if expected_chunk is None:
            raise RuntimeError(f"legacy V2 manifest contains unknown chunk: {chunk_id}")
        old_status = str(old_entry.get("status", "pending"))
        new_entry: dict[str, object] = {
            "status": "reacquire_required",
            "start": expected_chunk.start.isoformat(),
            "end": expected_chunk.end.isoformat(),
            "legacy_v2_status": old_status,
            "reason": (
                "V3 temperature decoder changes tensor/source semantics; V2 compact "
                "outputs have no per-shard equivalence proof"
            ),
        }
        if old_status in {"verified", "cleaned"}:
            new_entry["legacy_v2_artifacts"] = _verified_legacy_v2_chunk_inventory(
                config, chunk_id, old_entry, backup_root,
            )
            reacquire_chunks.append(chunk_id)
        transient_root = config.transient_root / chunk_id
        if transient_root.exists():
            marker = transient_root / ".kalshiwx-streaming-core-transient.json"
            if not marker.is_file():
                raise RuntimeError(f"legacy V2 transient is unmarked: {transient_root}")
            marker_value = json.loads(marker.read_text(encoding="utf-8"))
            if (
                marker_value.get("schema_version"),
                marker_value.get("identity_hash"),
                marker_value.get("chunk_id"),
            ) != (
                V2_MARKER_SCHEMA_VERSION,
                config.legacy_v2_identity_hash,
                chunk_id,
            ):
                raise RuntimeError(f"legacy V2 transient marker mismatch: {marker}")
            marker_backup = (
                backup_root / "transient-markers" / f"{chunk_id}.json"
            )
            _backup_legacy_file(marker, marker_backup)
            new_entry.update({
                "transient_root": str(transient_root),
                "retained_authentic_inputs": True,
                "legacy_v2_marker_backup": str(marker_backup),
                "legacy_v2_marker_sha256": sha256_file(marker_backup),
            })
        migrated_chunks[chunk_id] = new_entry

    retained_markers = []
    if config.transient_root.exists():
        known = {item.chunk_id for item in config.chunks()}
        for transient_root in sorted(config.transient_root.iterdir()):
            if not transient_root.is_dir():
                continue
            chunk_id = transient_root.name
            if chunk_id not in known:
                raise RuntimeError(f"unrecognized legacy V2 transient directory: {transient_root}")
            if chunk_id not in migrated_chunks:
                raise RuntimeError(
                    f"retained legacy V2 transient is absent from root manifest: {chunk_id}"
                )
            retained_markers.append(chunk_id)

    migrated = {
        "schema_version": STREAM_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "created_at": manifest.get("created_at", datetime.now(UTC).isoformat()),
        "status": "planned",
        "chunks": migrated_chunks,
        "storage_plan": empirical_storage_plan(config),
        "schema_migration": {
            "from": V2_STREAM_SCHEMA_VERSION,
            "to": STREAM_SCHEMA_VERSION,
            "migrated_at": datetime.now(UTC).isoformat(),
            "legacy_identity_hash": config.legacy_v2_identity_hash,
            "legacy_manifest_path": str(backup_manifest),
            "legacy_manifest_bytes": backup_manifest.stat().st_size,
            "legacy_manifest_sha256": sha256_file(backup_manifest),
            "legacy_v2_outputs_preserved": True,
            "verified_chunks_require_reacquisition": reacquire_chunks,
            "retained_transient_markers_migrated": retained_markers,
            "compact_shards_reused": [],
            "reuse_requires_per_shard_equivalence_proof": True,
        },
    }
    # This atomic root write is the migration commit boundary. Marker adoption
    # is resumable: every V3 load and _write_transient_marker repairs a V2 marker.
    _save_manifest(config, migrated)
    for chunk_id in retained_markers:
        marker = (
            config.transient_root / chunk_id
            / ".kalshiwx-streaming-core-transient.json"
        )
        _migrate_legacy_v2_transient_marker(config, marker, chunk_id)
    return migrated


def _upgrade_legacy_v1_manifest(
    config: StreamingCoreConfig,
    manifest: dict[str, object],
) -> dict[str, object]:
    """Explicitly upgrade verified strict-v1 outputs and retained transients.

    V1 required all eight ASOS bins. Therefore any verified V1 shard is a
    byte-content-compatible zero-masked input under V2. Derived V1 artifacts
    are hard-linked into a recovery directory before atomic V2 rewrites. Failed
    raw/SQLite chunks are not copied or deleted; only their ownership marker is
    migrated after exact legacy identity validation.
    """

    raise RuntimeError(
        "direct V1-to-V3 promotion is forbidden: decoder provenance cannot be "
        "reconstructed from compact shards; reacquire from authentic raw sources"
    )

    if manifest.get("identity_hash") != config.legacy_v1_identity_hash:
        raise RuntimeError("legacy streaming manifest does not match the requested V2 range/sites")
    if manifest.get("config") != config.legacy_v1_identity():
        raise RuntimeError("legacy streaming configuration differs from the exact V1 identity")
    backup_root = config.output_root / "legacy-v1-backup"
    _backup_legacy_file(config.manifest_path, backup_root / "manifest.json")
    migrated_chunks = []
    migrated_transients = []
    for chunk_id, entry in sorted(manifest.get("chunks", {}).items()):
        status = entry.get("status")
        if status in {"verified", "cleaned"}:
            chunk_path = Path(str(entry["manifest_path"]))
            if (
                not chunk_path.is_file()
                or chunk_path.stat().st_size != int(entry["manifest_bytes"])
                or sha256_file(chunk_path) != entry["manifest_sha256"]
            ):
                raise RuntimeError(f"legacy chunk manifest checksum mismatch: {chunk_path}")
            payload = json.loads(chunk_path.read_text(encoding="utf-8"))
            if (
                payload.get("schema_version") != LEGACY_CHUNK_SCHEMA_VERSION
                or payload.get("config_identity_hash") != config.legacy_v1_identity_hash
                or payload.get("completeness", {}).get("missing_site_dates")
                or payload.get("missing_lanes")
            ):
                raise RuntimeError(f"legacy chunk is not strict and complete: {chunk_path}")
            legacy_chunk = CoreChunk(
                date.fromisoformat(str(payload["start"])),
                date.fromisoformat(str(payload["end"])),
            )
            expected_site_dates = len(config.locations) * len(legacy_chunk.dates)
            completeness = payload["completeness"]
            if (
                int(completeness.get("expected_site_dates", -1)) != expected_site_dates
                or int(completeness.get("complete_site_dates", -1)) != expected_site_dates
            ):
                raise RuntimeError(f"legacy chunk site-date coverage is incomplete: {chunk_path}")
            lane_keys = [
                (str(item.get("site")), str(item.get("kind")))
                for item in payload.get("shards", ())
            ]
            expected_lanes = {
                (location.slug, kind)
                for location in config.locations
                for kind in ("high", "low")
            }
            if len(lane_keys) != len(set(lane_keys)) or set(lane_keys) != expected_lanes:
                raise RuntimeError(f"legacy chunk lane coverage is incomplete: {chunk_path}")
            _backup_legacy_file(
                chunk_path,
                backup_root / "chunks" / chunk_path.name,
            )
            upgraded_records = []
            for record in payload.get("shards", ()):
                shard_path = Path(str(record["path"]))
                if (
                    not shard_path.is_file()
                    or shard_path.stat().st_size != int(record["byte_count"])
                    or sha256_file(shard_path) != record["sha256"]
                ):
                    raise RuntimeError(f"legacy shard checksum mismatch: {shard_path}")
                with np.load(shard_path, allow_pickle=False) as values:
                    if (
                        str(values["schema_version"]) != LEGACY_SHARD_SCHEMA_VERSION
                        or str(values["config_identity_hash"])
                        != config.legacy_v1_identity_hash
                        or str(values["base_schema_version"])
                        != LEGACY_SITE_SCHEMA_VERSION
                    ):
                        raise RuntimeError(f"legacy shard identity mismatch: {shard_path}")
                    if (
                        str(values["site"]) != str(record["site"])
                        or str(values["kind"]) != str(record["kind"])
                        or str(values["chunk_id"]) != chunk_id
                        or json.loads(str(values["availability_policy_json"]))
                        != AVAILABILITY_POLICY
                    ):
                        raise RuntimeError(f"legacy shard provenance mismatch: {shard_path}")
                    dates = values["dates"].copy()
                    sequence = values["sequence"].copy()
                    target = values["target"].copy()
                    baseline = values["baseline"].copy()
                    names = values["feature_names"].tolist()
                    if (
                        dates.tolist() != list(legacy_chunk.dates)
                        or len(sequence) != len(dates)
                        or len(target) != len(dates)
                        or len(baseline) != len(dates)
                        or not np.all(np.isfinite(target))
                        or not np.all(np.isfinite(baseline))
                    ):
                        raise RuntimeError(f"legacy shard sample coverage mismatch: {shard_path}")
                    try:
                        observation_index = names.index("asos_tmpf")
                        available_index = names.index("asos_available")
                    except ValueError as error:
                        raise RuntimeError(
                            f"legacy shard lacks ASOS mask channels: {shard_path}"
                        ) from error
                    observation = sequence[:, :, observation_index]
                    available = sequence[:, :, available_index]
                    if (
                        not np.all(np.isin(available, (0.0, 1.0)))
                        or np.any((available == 1.0) & ~np.isfinite(observation))
                        or np.any((available == 0.0) & np.isfinite(observation))
                        or not np.all(np.sum(available, axis=1) == OBSERVATION_REQUIRED_HOURS)
                    ):
                        raise RuntimeError(
                            f"legacy shard does not prove strict 8-of-8 ASOS coverage: {shard_path}"
                        )
                    dataset = Namespace(
                        dates=dates,
                        sequence=sequence,
                        target=target,
                        baseline=baseline,
                        feature_names=names,
                    )
                    raw_hash = str(values["raw_inventory_sha256"])
                relative = shard_path.resolve().relative_to(config.output_root.resolve())
                _backup_legacy_file(shard_path, backup_root / relative)
                v2_shard_path = (
                    config.output_root / V2_SHARD_DIRECTORY
                    / str(record["site"]) / str(record["kind"])
                    / shard_path.name
                )
                upgraded_records.append(_write_shard(
                    v2_shard_path,
                    site=str(record["site"]),
                    kind=str(record["kind"]),
                    chunk=legacy_chunk,
                    dataset=dataset,
                    raw_inventory_sha256=raw_hash,
                    config_identity_hash=config.identity_hash,
                ))
            expected_site_dates = int(payload["completeness"]["expected_site_dates"])
            payload["schema_version"] = CHUNK_SCHEMA_VERSION
            payload["config_identity_hash"] = config.identity_hash
            payload["shards"] = upgraded_records
            payload["completeness"]["observation_missingness"] = {
                "policy": OBSERVATION_MISSINGNESS_POLICY,
                "expected_windows": expected_site_dates * 2,
                "masked_windows_count": 0,
                "masked_windows_fraction": 0.0,
                "masked_windows": [],
                "quality_issues": [],
                "ready": True,
                "migration_basis": "V1 admitted only 8-of-8 numeric observation windows",
            }
            payload["schema_migration"] = {
                "from": LEGACY_CHUNK_SCHEMA_VERSION,
                "to": CHUNK_SCHEMA_VERSION,
                "migrated_at": datetime.now(UTC).isoformat(),
                "legacy_manifest_sha256": sha256_file(backup_root / "chunks" / chunk_path.name),
            }
            v2_chunk_path = config.output_root / V2_CHUNK_DIRECTORY / chunk_path.name
            _atomic_json(v2_chunk_path, payload)
            entry.update({
                "manifest_path": str(v2_chunk_path),
                "manifest_bytes": v2_chunk_path.stat().st_size,
                "manifest_sha256": sha256_file(v2_chunk_path),
                "shards": len(upgraded_records),
                "samples": sum(int(item["samples"]) for item in upgraded_records),
                "schema_migrated_at": datetime.now(UTC).isoformat(),
            })
            verify_completed_chunk(entry, expected_identity_hash=config.identity_hash)
            migrated_chunks.append(chunk_id)
        chunk_root = config.transient_root / chunk_id
        marker = chunk_root / ".kalshiwx-streaming-core-transient.json"
        if chunk_root.exists() and marker.is_file():
            marker_value = json.loads(marker.read_text(encoding="utf-8"))
            actual = (
                marker_value.get("schema_version"),
                marker_value.get("identity_hash"),
                marker_value.get("chunk_id"),
            )
            expected = (
                LEGACY_MARKER_SCHEMA_VERSION,
                config.legacy_v1_identity_hash,
                chunk_id,
            )
            if actual != expected:
                raise RuntimeError(f"legacy transient marker identity mismatch: {marker}")
            _backup_legacy_file(
                marker,
                backup_root / "transient-markers" / f"{chunk_id}.json",
            )
            migrated_transients.append(chunk_id)
    manifest.update({
        "schema_version": STREAM_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "schema_migration": {
            "from": LEGACY_STREAM_SCHEMA_VERSION,
            "to": STREAM_SCHEMA_VERSION,
            "migrated_at": datetime.now(UTC).isoformat(),
            "legacy_identity_hash": config.legacy_v1_identity_hash,
            "legacy_backup_root": str(backup_root),
            "verified_chunks_rewritten": migrated_chunks,
            "retained_transient_markers_migrated": migrated_transients,
        },
    })
    _save_manifest(config, manifest)
    # The root manifest is the commit boundary. A crash before this loop leaves
    # V1 markers untouched; a crash during it is repaired by _write_transient_marker.
    for chunk_id in migrated_transients:
        marker = (
            config.transient_root / chunk_id
            / ".kalshiwx-streaming-core-transient.json"
        )
        _migrate_legacy_transient_marker(config, marker, chunk_id)
    return manifest


def materialize_streaming_core(
    streaming_manifest: Path,
    output_dir: Path,
    *,
    sites: Iterable[str] | None = None,
    kinds: Iterable[str] = ("high", "low"),
    require_complete: bool = True,
) -> dict[str, object]:
    """Merge verified chunks into the canonical base files used by trainers."""

    streaming_manifest = Path(streaming_manifest)
    source_manifest_bytes = streaming_manifest.read_bytes()
    source_manifest_sha256 = hashlib.sha256(source_manifest_bytes).hexdigest()
    root = json.loads(source_manifest_bytes.decode("utf-8"))
    if root.get("schema_version") != STREAM_SCHEMA_VERSION:
        raise RuntimeError(f"unsupported streaming manifest: {streaming_manifest}")
    if require_complete and root.get("status") != "complete":
        raise RuntimeError(f"streaming archive is not complete: {streaming_manifest}")
    identity_hash = str(root["identity_hash"])
    configured_sites = tuple(map(str, root["config"]["sites"]))
    selected_sites = tuple(dict.fromkeys(sites or configured_sites))
    unknown = set(selected_sites) - set(configured_sites)
    if unknown:
        raise ValueError(f"sites are outside streaming archive: {sorted(unknown)}")
    selected_kinds = tuple(dict.fromkeys(kinds))
    if not selected_kinds or set(selected_kinds) - {"high", "low"}:
        raise ValueError("kinds must contain high and/or low")

    verified_chunks = []
    for chunk_id, entry in sorted(root.get("chunks", {}).items()):
        if entry.get("status") not in {"verified", "cleaned"}:
            if require_complete:
                raise RuntimeError(f"streaming chunk is not verified: {chunk_id}")
            continue
        payload = verify_completed_chunk(entry, expected_identity_hash=identity_hash)
        if require_complete and (
            payload.get("completeness", {}).get("missing_site_dates")
            or payload.get("missing_lanes")
        ):
            raise RuntimeError(f"streaming chunk has explicitly missing inputs: {chunk_id}")
        verified_chunks.append(payload)
    if not verified_chunks:
        raise RuntimeError("streaming archive contains no verified chunks")

    observation_expected = sum(
        int(chunk["completeness"]["observation_missingness"]["expected_windows"])
        for chunk in verified_chunks
    )
    observation_masked = [
        dict(item)
        for chunk in verified_chunks
        for item in chunk["completeness"]["observation_missingness"]["masked_windows"]
    ]
    masked_keys = [
        (item["site"], item["kind"], item["date"]) for item in observation_masked
    ]
    if len(masked_keys) != len(set(masked_keys)):
        raise RuntimeError("observation missingness audit overlaps across chunks")
    archive_masked_fraction = (
        len(observation_masked) / observation_expected if observation_expected else 0.0
    )
    per_site_lane: dict[str, dict[str, object]] = {}
    verified_dates = sum(
        int(chunk["completeness"]["expected_site_dates"]) // len(configured_sites)
        for chunk in verified_chunks
    )
    for site in configured_sites:
        for kind in ("high", "low"):
            count = sum(
                item["site"] == site and item["kind"] == kind
                for item in observation_masked
            )
            fraction = count / verified_dates if verified_dates else 0.0
            per_site_lane[f"{site}/{kind}"] = {
                "expected_windows": verified_dates,
                "masked_windows": count,
                "masked_fraction": fraction,
            }
    archive_quality_issues = []
    if archive_masked_fraction > float(
        OBSERVATION_MISSINGNESS_POLICY["maximum_masked_window_fraction_archive"]
    ):
        archive_quality_issues.append(
            f"archive masked fraction {archive_masked_fraction:.6f} exceeds "
            f"{OBSERVATION_MISSINGNESS_POLICY['maximum_masked_window_fraction_archive']:.6f}"
        )
    for lane, audit in per_site_lane.items():
        if audit["masked_fraction"] > float(
            OBSERVATION_MISSINGNESS_POLICY[
                "maximum_masked_window_fraction_per_site_lane_archive"
            ]
        ):
            archive_quality_issues.append(
                f"{lane} masked fraction {audit['masked_fraction']:.6f} exceeds "
                f"{OBSERVATION_MISSINGNESS_POLICY['maximum_masked_window_fraction_per_site_lane_archive']:.6f}"
            )
    if require_complete and archive_quality_issues:
        raise RuntimeError("observation archive readiness failed: " + "; ".join(archive_quality_issues[:10]))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    source_snapshot = output_dir / "streaming-source-manifest.snapshot.json"
    _atomic_bytes(source_snapshot, source_manifest_bytes)
    if sha256_file(source_snapshot) != source_manifest_sha256:
        raise RuntimeError("immutable source-manifest snapshot verification failed")
    result: dict[str, object] = {
        "schema_version": MATERIALIZATION_SCHEMA_VERSION,
        "streaming_manifest": str(source_snapshot),
        "streaming_manifest_sha256": source_manifest_sha256,
        "streaming_live_manifest_path": str(streaming_manifest),
        "streaming_live_manifest_sha256_at_materialization": source_manifest_sha256,
        "streaming_manifest_snapshot_immutable": True,
        "config_identity_hash": identity_hash,
        "observation_temperature_source_policy": (
            OBSERVATION_TEMPERATURE_SOURCE_POLICY
        ),
        "created_at": datetime.now(UTC).isoformat(),
        "observation_missingness": {
            "policy": OBSERVATION_MISSINGNESS_POLICY,
            "expected_windows": observation_expected,
            "masked_windows_count": len(observation_masked),
            "masked_windows_fraction": archive_masked_fraction,
            "masked_windows": observation_masked,
            "per_site_lane": per_site_lane,
            "quality_issues": archive_quality_issues,
            "ready": not archive_quality_issues,
            "partial_archive": not require_complete,
        },
        "datasets": {},
    }
    for site in selected_sites:
        for kind in selected_kinds:
            records = []
            for chunk in verified_chunks:
                matches = [
                    item for item in chunk.get("shards", ())
                    if item.get("site") == site and item.get("kind") == kind
                ]
                if len(matches) > 1:
                    raise RuntimeError(
                        f"chunk {chunk['chunk_id']} has duplicate {site}/{kind} shards"
                    )
                records.extend(matches)
            if not records:
                raise RuntimeError(f"no verified shards exist for {site}/{kind}")
            dates_parts = []
            sequence_parts = []
            target_parts = []
            baseline_parts = []
            feature_names = None
            expected_tail = None
            for record in records:
                verify_shard(record, expected_identity_hash=identity_hash)
                with np.load(Path(str(record["path"])), allow_pickle=False) as values:
                    names = values["feature_names"].copy()
                    tail = tuple(values["sequence"].shape[1:])
                    if feature_names is None:
                        feature_names, expected_tail = names, tail
                    elif not np.array_equal(feature_names, names) or expected_tail != tail:
                        raise RuntimeError(f"feature schema changed across {site}/{kind} chunks")
                    dates_parts.append(values["dates"].copy())
                    sequence_parts.append(values["sequence"].copy())
                    target_parts.append(values["target"].copy())
                    baseline_parts.append(values["baseline"].copy())
            dates = np.concatenate(dates_parts)
            sequence = np.concatenate(sequence_parts)
            target = np.concatenate(target_parts)
            baseline = np.concatenate(baseline_parts)
            date_values = dates.tolist()
            if date_values != sorted(date_values) or len(set(date_values)) != len(date_values):
                raise RuntimeError(
                    f"dates overlap or are not strictly ordered across {site}/{kind} chunks"
                )
            if not np.all(np.isfinite(target)) or not np.all(np.isfinite(baseline)):
                raise RuntimeError(f"materialized target/baseline is non-finite: {site}/{kind}")
            destination = output_dir / f"{site}_{kind}_surface_profile_site_v3_dataset.npz"
            temporary = destination.with_name(destination.stem + ".part.npz")
            np.savez_compressed(
                temporary,
                dates=dates,
                sequence=sequence,
                target=target,
                baseline=baseline,
                feature_names=feature_names,
                schema_version=np.asarray(SITE_SCHEMA_VERSION),
                streaming_dataset_schema_version=np.asarray(
                    MATERIALIZED_DATASET_SCHEMA_VERSION
                ),
                site=np.asarray(site),
                target_kind=np.asarray(kind),
                observation_missingness_policy_json=np.asarray(
                    json.dumps(OBSERVATION_MISSINGNESS_POLICY, sort_keys=True)
                ),
                observation_temperature_source_policy_json=np.asarray(
                    json.dumps(
                        OBSERVATION_TEMPERATURE_SOURCE_POLICY, sort_keys=True,
                    )
                ),
                streaming_config_identity_hash=np.asarray(identity_hash),
                streaming_input_shards_sha256=np.asarray(
                    hashlib.sha256(_canonical([
                        {"path": item["path"], "sha256": item["sha256"]}
                        for item in records
                    ])).hexdigest()
                ),
            )
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            # Reopen through the exact no-pickle contract used by training.
            with np.load(destination, allow_pickle=False) as saved:
                if (
                    str(saved["schema_version"]) != SITE_SCHEMA_VERSION
                    or str(saved["streaming_dataset_schema_version"])
                    != MATERIALIZED_DATASET_SCHEMA_VERSION
                    or str(saved["site"]) != site
                    or str(saved["target_kind"]) != kind
                    or json.loads(str(saved["observation_missingness_policy_json"]))
                    != OBSERVATION_MISSINGNESS_POLICY
                    or json.loads(str(
                        saved["observation_temperature_source_policy_json"]
                    )) != OBSERVATION_TEMPERATURE_SOURCE_POLICY
                    or len(saved["dates"]) != len(dates)
                    or saved["sequence"].shape != sequence.shape
                ):
                    raise RuntimeError(f"materialized dataset verification failed: {destination}")
            key = f"{site}/{kind}"
            result["datasets"][key] = {
                "path": str(destination),
                "byte_count": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "samples": len(dates),
                "first_date": str(dates[0]),
                "last_date": str(dates[-1]),
                "input_shards": len(records),
                "feature_schema_sha256": _feature_schema_hash(
                    feature_names.tolist(), sequence.shape,
                ),
            }
    manifest_path = output_dir / "streaming-materialization-manifest.json"
    _atomic_json(manifest_path, result)
    result["manifest_path"] = str(manifest_path)
    result["manifest_sha256"] = sha256_file(manifest_path)
    return result


def _archive_observation_readiness(
    config: StreamingCoreConfig,
    manifest: Mapping[str, object],
) -> dict[str, object]:
    """Aggregate verified chunk audits before declaring the archive trainable."""

    expected_windows = len(config.locations) * len(
        _date_strings(config.start_date, config.end_date)
    ) * 2
    masked_windows: list[dict[str, object]] = []
    issues: list[str] = []
    for chunk in config.chunks():
        entry = manifest.get("chunks", {}).get(chunk.chunk_id, {})
        if entry.get("status") not in {"verified", "cleaned"}:
            issues.append(f"chunk is not verified: {chunk.chunk_id}")
            continue
        payload = verify_completed_chunk(
            entry, expected_identity_hash=config.identity_hash,
        )
        masked_windows.extend(
            dict(item)
            for item in payload["completeness"]["observation_missingness"][
                "masked_windows"
            ]
        )
    keys = [
        (item["site"], item["kind"], item["date"])
        for item in masked_windows
    ]
    if len(keys) != len(set(keys)):
        issues.append("masked-window audit overlaps across chunks")
    fraction = len(masked_windows) / expected_windows if expected_windows else 0.0
    archive_limit = float(
        OBSERVATION_MISSINGNESS_POLICY["maximum_masked_window_fraction_archive"]
    )
    if fraction > archive_limit:
        issues.append(
            f"archive masked fraction {fraction:.6f} exceeds {archive_limit:.6f}"
        )
    dates_count = len(_date_strings(config.start_date, config.end_date))
    per_site_lane: dict[str, dict[str, object]] = {}
    lane_limit = float(
        OBSERVATION_MISSINGNESS_POLICY[
            "maximum_masked_window_fraction_per_site_lane_archive"
        ]
    )
    for location in config.locations:
        for kind in ("high", "low"):
            count = sum(
                item["site"] == location.slug and item["kind"] == kind
                for item in masked_windows
            )
            lane_fraction = count / dates_count if dates_count else 0.0
            lane = f"{location.slug}/{kind}"
            per_site_lane[lane] = {
                "expected_windows": dates_count,
                "masked_windows": count,
                "masked_fraction": lane_fraction,
            }
            if lane_fraction > lane_limit:
                issues.append(
                    f"{lane} masked fraction {lane_fraction:.6f} exceeds "
                    f"{lane_limit:.6f}"
                )
    return {
        "policy": OBSERVATION_MISSINGNESS_POLICY,
        "expected_windows": expected_windows,
        "masked_windows_count": len(masked_windows),
        "masked_windows_fraction": fraction,
        "masked_windows": masked_windows,
        "per_site_lane": per_site_lane,
        "quality_issues": issues,
        "ready": not issues,
    }


def _acquire_chunk(
    config: StreamingCoreConfig,
    chunk: CoreChunk,
    chunk_root: Path,
) -> tuple[Path, Path, list[dict[str, object]], int]:
    archive = chunk_root / "archive"
    database = chunk_root / "kalshiwx.sqlite3"
    label_records = prepare_label_cache(config, chunk, archive)
    result = run_backfill(Namespace(
        start_date=chunk.start,
        end_date=chunk.end,
        location=[item.slug for item in config.locations],
        download_workers=config.download_workers,
        database=database,
        archive_dir=archive,
        base_url=config.base_url,
        workers=config.archive_workers,
        minimum_observation_hours=OBSERVATION_MINIMUM_NUMERIC_HOURS,
        maximum_missing_observation_hours=OBSERVATION_MAXIMUM_MISSING_HOURS,
        observation_policy_version=OBSERVATION_MISSINGNESS_POLICY_VERSION,
    ))
    return database, archive, label_records, result


def build_streaming_core(
    config: StreamingCoreConfig,
    *,
    progress=None,
) -> dict[str, object]:
    """Build and verify compact chunks, resuming only checksum-valid outputs."""

    progress = progress or (lambda _message: None)
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.transient_root.mkdir(parents=True, exist_ok=True)
    manifest = _load_or_create_manifest(config)
    manifest["status"] = "running"
    _save_manifest(config, manifest)
    selected_chunks = config.chunks()
    if config.max_chunks is not None:
        selected_chunks = selected_chunks[:config.max_chunks]

    for chunk_index, chunk in enumerate(selected_chunks, 1):
        progress(f"[chunk] {chunk.chunk_id} ({chunk_index}/{len(selected_chunks)})")
        chunk_root = config.transient_root / chunk.chunk_id
        existing = manifest["chunks"].get(chunk.chunk_id)
        if existing and existing.get("status") in {"verified", "cleaned"}:
            verify_completed_chunk(existing, expected_identity_hash=config.identity_hash)
            if not config.keep_transient:
                safe_cleanup_transient(
                    chunk_root, config.transient_root,
                    identity_hash=config.identity_hash, chunk_id=chunk.chunk_id,
                )
            existing["status"] = "cleaned" if not config.keep_transient else "verified"
            existing["last_verified_at"] = datetime.now(UTC).isoformat()
            _save_manifest(config, manifest)
            progress(f"[skip] {chunk.chunk_id}: checksum-verified")
            continue

        _write_transient_marker(chunk_root, config, chunk)
        manifest["chunks"][chunk.chunk_id] = {
            "status": "running",
            "start": chunk.start.isoformat(),
            "end": chunk.end.isoformat(),
            "transient_root": str(chunk_root),
            "started_at": datetime.now(UTC).isoformat(),
        }
        _save_manifest(config, manifest)
        try:
            storage_guard = _require_chunk_storage(config, chunk)
            manifest["chunks"][chunk.chunk_id]["storage_guard"] = storage_guard
            _save_manifest(config, manifest)
            progress(f"[acquire] {chunk.chunk_id}")
            database, archive, label_records, acquisition_exit = _acquire_chunk(
                config, chunk, chunk_root,
            )
            completeness = _completeness(database, config.locations, chunk)
            retry_audit = None
            if (
                completeness["missing_site_dates"]
                or completeness["observation_missingness"]["invalid_site_dates"]
            ):
                completeness, retry_audit = _retry_incomplete_site_dates(
                    config,
                    chunk,
                    database,
                    archive,
                    completeness,
                    progress=progress,
                )
                manifest["chunks"][chunk.chunk_id]["incomplete_retry"] = retry_audit
                _save_manifest(config, manifest)
            if completeness["missing_site_dates"] and not config.allow_missing:
                raise RuntimeError(
                    f"{chunk.chunk_id} has {len(completeness['missing_site_dates'])} "
                    "incomplete site-dates; transient data retained"
                )
            observation_audit = completeness["observation_missingness"]
            if not observation_audit["ready"]:
                raise RuntimeError(
                    f"{chunk.chunk_id} violates observation missingness readiness: "
                    + "; ".join(observation_audit["quality_issues"][:5])
                )
            _quiesce_sqlite(database)
            raw_files, raw_hash = _raw_inventory(chunk_root)
            source_inventory = _source_inventory(database, chunk)
            source_inventory_hash = hashlib.sha256(_canonical(source_inventory)).hexdigest()
            shards = []
            missing_lanes = []
            for location in config.locations:
                for kind in ("high", "low"):
                    progress(f"[compact] {chunk.chunk_id} {location.slug}/{kind}")
                    try:
                        dataset = extract_site_dataset(database, location.slug, kind, np)
                    except ValueError as error:
                        if not config.allow_missing:
                            raise
                        missing_lanes.append({
                            "site": location.slug, "kind": kind, "error": str(error),
                        })
                        continue
                    expected_lane_dates = set(chunk.dates)
                    actual_lane_dates = set(map(str, dataset.dates.tolist()))
                    omitted_lane_dates = sorted(expected_lane_dates - actual_lane_dates)
                    if omitted_lane_dates and not config.allow_missing:
                        raise RuntimeError(
                            f"{chunk.chunk_id} {location.slug}/{kind} compact extraction "
                            f"omitted {len(omitted_lane_dates)} complete dates: "
                            + ", ".join(omitted_lane_dates[:10])
                        )
                    if omitted_lane_dates:
                        missing_lanes.append({
                            "site": location.slug,
                            "kind": kind,
                            "missing_dates": omitted_lane_dates,
                            "error": "complete database rows were omitted during compact extraction",
                        })
                    shard_path = (
                        config.output_root / V3_SHARD_DIRECTORY / location.slug / kind
                        / f"{chunk.chunk_id}.npz"
                    )
                    shards.append(_write_shard(
                        shard_path,
                        site=location.slug,
                        kind=kind,
                        chunk=chunk,
                        dataset=dataset,
                        raw_inventory_sha256=raw_hash,
                        config_identity_hash=config.identity_hash,
                    ))

            actual_masked_windows = {
                (
                    str(item["site"]),
                    str(item["kind"]),
                    str(window["date"]),
                    tuple(map(str, window["missing_bins"])),
                )
                for item in shards
                for window in item.get("masked_observation_windows", ())
            }
            audited_masked_windows = {
                (
                    str(item["site"]),
                    str(item["kind"]),
                    str(item["date"]),
                    tuple(map(str, item["missing_bins"])),
                )
                for item in observation_audit["masked_windows"]
            }
            if actual_masked_windows != audited_masked_windows:
                missing_from_shards = sorted(
                    audited_masked_windows - actual_masked_windows
                )
                missing_from_audit = sorted(
                    actual_masked_windows - audited_masked_windows
                )
                raise RuntimeError(
                    f"{chunk.chunk_id} ASOS shard masks disagree with SQLite audit; "
                    f"audit_only={missing_from_shards[:5]}, "
                    f"shard_only={missing_from_audit[:5]}"
                )

            # Raw inputs and the transient database must remain byte-identical
            # until every output shard has passed verification.
            _quiesce_sqlite(database)
            raw_files_after, raw_hash_after = _raw_inventory(chunk_root)
            if raw_hash_after != raw_hash or raw_files_after != raw_files:
                raise RuntimeError(f"transient inputs changed during compaction: {chunk.chunk_id}")
            chunk_payload = {
                "schema_version": CHUNK_SCHEMA_VERSION,
                "config_identity_hash": config.identity_hash,
                "observation_temperature_source_policy": (
                    OBSERVATION_TEMPERATURE_SOURCE_POLICY
                ),
                "chunk_id": chunk.chunk_id,
                "start": chunk.start.isoformat(),
                "end": chunk.end.isoformat(),
                "created_at": datetime.now(UTC).isoformat(),
                "historical_archive_replay": True,
                "acquisition_exit_code": acquisition_exit,
                "incomplete_retry": retry_audit,
                "completeness": completeness,
                "raw_inventory_sha256": raw_hash,
                "raw_inventory": raw_files,
                "source_inventory_sha256": source_inventory_hash,
                "source_inventory": source_inventory,
                "label_cache": label_records,
                "shards": shards,
                "missing_lanes": missing_lanes,
            }
            chunk_manifest = (
                config.output_root / V3_CHUNK_DIRECTORY / f"{chunk.chunk_id}.json"
            )
            _atomic_json(chunk_manifest, chunk_payload)
            entry = {
                "status": "verified",
                "start": chunk.start.isoformat(),
                "end": chunk.end.isoformat(),
                "manifest_path": str(chunk_manifest),
                "manifest_bytes": chunk_manifest.stat().st_size,
                "manifest_sha256": sha256_file(chunk_manifest),
                "shards": len(shards),
                "samples": sum(int(item["samples"]) for item in shards),
                "missing_site_dates": len(completeness["missing_site_dates"]),
                "masked_observation_windows": observation_audit["masked_windows_count"],
                "masked_observation_fraction": observation_audit["masked_windows_fraction"],
                "transient_root": str(chunk_root),
                "verified_at": datetime.now(UTC).isoformat(),
            }
            verify_completed_chunk(entry, expected_identity_hash=config.identity_hash)
            manifest["chunks"][chunk.chunk_id] = entry
            _save_manifest(config, manifest)
            if not config.keep_transient:
                safe_cleanup_transient(
                    chunk_root, config.transient_root,
                    identity_hash=config.identity_hash, chunk_id=chunk.chunk_id,
                )
                entry["status"] = "cleaned"
                entry["cleaned_at"] = datetime.now(UTC).isoformat()
                _save_manifest(config, manifest)
            progress(
                f"[ready] {chunk.chunk_id}: {len(shards)} shards, "
                f"{entry['samples']} lane samples"
            )
        except Exception as error:
            current = manifest["chunks"].setdefault(chunk.chunk_id, {})
            current.update({
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "failed_at": datetime.now(UTC).isoformat(),
                "transient_retained": chunk_root.exists(),
            })
            manifest["status"] = "failed"
            _save_manifest(config, manifest)
            raise

    completed = {
        item.chunk_id for item in config.chunks()
        if manifest["chunks"].get(item.chunk_id, {}).get("status") in {"verified", "cleaned"}
    }
    all_chunks_complete = len(completed) == len(config.chunks())
    if all_chunks_complete:
        archive_readiness = _archive_observation_readiness(config, manifest)
        manifest["observation_archive_readiness"] = archive_readiness
        manifest["status"] = (
            "complete" if archive_readiness["ready"] else "quality_failed"
        )
    else:
        manifest["status"] = "partial"
    _save_manifest(config, manifest)
    return manifest


__all__ = [
    "AVAILABILITY_POLICY", "CHUNK_SCHEMA_VERSION", "CoreChunk", "MARKER_SCHEMA_VERSION",
    "OBSERVATION_MISSINGNESS_POLICY",
    "SHARD_SCHEMA_VERSION", "STREAM_SCHEMA_VERSION", "StreamingCoreConfig",
    "build_streaming_core", "empirical_storage_plan", "prepare_label_cache",
    "materialize_streaming_core", "safe_cleanup_transient", "sha256_file", "verify_completed_chunk",
    "verify_shard",
]
