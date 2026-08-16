"""Bounded BUFKIT+CLI primary corpus with zero historical-ASOS dependency.

The primary model cannot use historical ASOS causally because the archive lacks
original receipt timestamps. This compiler therefore downloads, validates, and
materializes only exact precommitted model cycles plus official CLI labels.
Historical ASOS is a separately versioned, non-evaluative diagnostic sidecar.
"""

from __future__ import annotations

from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import time
from typing import Iterable, Mapping, Sequence
import urllib.error

import numpy as np

from .archive import ArchiveClient, haversine_km
from .bundles import PRIMARY_MODEL_CYCLE_POLICY, primary_bundle_for
from .bufkit import parse, parse_surface
from .cli_archive import (
    AFOS_BULK_POLICY,
    AFOS_CACHE_SCHEMA_VERSION,
    AFOS_INDEX_SCHEMA_VERSION,
    IEM as AFOS_BASE_URL,
    AfosBulkClient,
    archive_identity_for,
    bulk_request,
    load_products,
    load_selector_products,
)
from .chicago_features import (
    PRIMARY_SITE_SCHEMA_VERSION,
    extract_primary_site_dataset,
    primary_feature_names,
    primary_site_research_timeline,
    site_settlement_window,
)
from .completeness import validate_primary_model_component
from .database import (
    connect,
    record_sample_status,
    replace_profiles,
    replace_surface_forecasts,
    upsert_grid,
    upsert_labels,
    upsert_run,
)
from .final_cli_labels import (
    CONTRACT_POLICY_ID,
    SELECTOR_POLICY_ID,
    SELECTOR_SCHEMA_VERSION,
    identity_for,
    select_final_cli_labels,
)
from .locations import LOCATIONS, STANDARD_UTC_OFFSET_HOURS, Location
from .storage_budget import StorageBudget
from .streaming_core import (
    COMPACT_PLANNING_BYTES_PER_SITE_DAY,
    TRANSIENT_PLANNING_BYTES_PER_SITE_DAY,
    CoreChunk,
    _atomic_bytes,
    _atomic_json,
    _canonical,
    _date_strings,
    _feature_schema_hash,
    _link_or_copy,
    _raw_inventory,
    _quiesce_sqlite,
    empirical_storage_plan,
    sha256_file,
)


UTC = timezone.utc


def _is_canonical_utc_z(value: str) -> bool:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return False
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ") == value


STREAM_SCHEMA_VERSION = "streaming_core_primary_backfill_v3"
CHUNK_SCHEMA_VERSION = "streaming_core_primary_chunk_v3"
SHARD_SCHEMA_VERSION = "streaming_core_primary_shard_v2"
MARKER_SCHEMA_VERSION = "streaming_core_primary_transient_v2"
MATERIALIZATION_SCHEMA_VERSION = "streaming_core_primary_materialization_v2"
MATERIALIZED_DATASET_SCHEMA_VERSION = "streaming_core_primary_dataset_v2"
NWS_CLI_PROVIDER_POLICY = {
    "version": "nws_cli_expiration_bounded_revision_chain_v3",
    "provider": "National Weather Service Daily Climate Report (CLI)",
    "source_tier": "NWS_CLI_proxy",
    "exchange_exact": False,
    "target_date_interval": [None, "2026-08-13"],
    "selection": (
        "preserve and classify every raw exact-station/exact-target-date "
        "full-day YESTERDAY revision segment; only segments issued at or after "
        "the fixed-local-standard-time settlement end and at or before the "
        "explicit expiration proxy can govern"
    ),
    "revision_chain": (
        "use the latest stable qualifying segment available at or before the "
        "frozen contract-expiration proxy; post-cutoff revisions are retained "
        "as non-governing audit evidence"
    ),
    "contract_cutoff_policy_id": CONTRACT_POLICY_ID,
    "selector_schema_version": SELECTOR_SCHEMA_VERSION,
    "selector_policy_id": SELECTOR_POLICY_ID,
    "multi_segment_product": (
        "split ETX-delimited segments, validate declared count, resolve each "
        "internal WMO DDHHMM conservatively, and never backdate availability "
        "to an earlier outer archive timestamp"
    ),
    "preliminary_rejected": "TODAY or VALID AS OF product",
    "missing_or_absent": "quarantine only the affected lane before model acquisition",
    "post_boundary_provider": "TWC is a separate identity and is forbidden here",
}
PRIMARY_MODEL_HORIZON_POLICY = {
    "version": "primary_causal_horizons_v1",
    "gfs": "require every hourly lead strictly before site settlement end",
    "rap": "require every hourly lead strictly before site settlement end",
    "hrrr": {
        "required_archived_leads": [0, 36],
        "low_pacific_tail": (
            "exactly lead 37 is structural NaN with hrrr_available=0; "
            "Eastern/Central/Mountain/Phoenix are fully covered"
        ),
    },
    "parse_horizon": (
        "integer hours from cycle initialization through the last valid hour "
        "strictly before settlement end"
    ),
    "baseline": "mean per-model extrema over each model's causally available window",
    "tensor_structural_masks": (
        "availability is exactly zero before each cycle initialization and one "
        "through its validated in-window horizon; only Pacific-low HRRR has "
        "an in-window zero at final lead 37"
    ),
}
PRIMARY_STATION_POLICY = {
    "version": "primary_exact_bufkit_station_v2",
    "filename": "exact {gfs3|rap|hrrr}_{frozen_bufkit_station}.buf only",
    "nearest_fallback_allowed": False,
    "header_station": (
        "persist whether STID is present; an absent STID may be inferred only "
        "from the exact filename and is never claimed as header evidence"
    ),
    "station_number_and_geometry": "must be stable in every parsed profile",
    "maximum_coordinate_distance_km": 20.0,
    "maximum_elevation_difference_m": 100.0,
}
PRIMARY_POLICY = {
    "version": "bufkit_cli_primary_v3",
    "inputs": [
        "exact precommitted GFS/RAP/HRRR BUFKIT cycles",
        "official NWS CLI integer high/low label",
    ],
    "historical_asos": "excluded_from_download_status_tensor_and_readiness",
    "historical_asos_reason": (
        "archive report-valid time is not proof of availability at decision time"
    ),
    "model_cycle_missingness": "verified_absent_cycle_lane_quarantine_v1",
    "model_cycle_missingness_contract": (
        "a lane is quarantined non-sample only when one of its exact "
        "precommitted station files is absent from a successfully retrieved "
        "archive run listing, the run listing is empty, or the run listing "
        "itself returns HTTP 404; transient network failures, HTTP 5xx, and "
        "rate limits remain fail-closed retries; no cycle substitution, no "
        "interpolation; per-cycle absence evidence is retained in the chunk "
        "manifest and re-derived from a fresh listing on every acquisition "
        "attempt"
    ),
    "label_missingness": "authenticated_row_quarantine_non_sample",
    "model_cycle_policy": PRIMARY_MODEL_CYCLE_POLICY,
    "model_horizon_policy": PRIMARY_MODEL_HORIZON_POLICY,
    "station_policy": PRIMARY_STATION_POLICY,
    "label_provider_policy": NWS_CLI_PROVIDER_POLICY,
    "label_archive_policy": AFOS_BULK_POLICY,
    "live_orders": False,
}
PRIMARY_FEATURE_NAMES = tuple(primary_feature_names())
PRIMARY_FEATURE_SCHEMA_SHA256 = hashlib.sha256(_canonical({
    "base_schema_version": PRIMARY_SITE_SCHEMA_VERSION,
    "feature_names": list(PRIMARY_FEATURE_NAMES),
})).hexdigest()
PRIMARY_POLICY.update({
    "feature_schema_sha256": PRIMARY_FEATURE_SCHEMA_SHA256,
    "feature_count": len(PRIMARY_FEATURE_NAMES),
})
AVAILABILITY_POLICY = {
    "mode": "historical_archive_cutoff_conservative_exact_cycle_v2",
    "high_cycles": ["gfs:06Z", "rap:09Z", "hrrr:06Z"],
    "low_cycles": ["gfs:prior-18Z", "rap:prior-21Z", "hrrr:prior-18Z"],
    "receipt_time_limitation": (
        "historical BUFKIT archive receipt time is unavailable; cycle identity is "
        "precommitted and never chosen from outcomes"
    ),
}

PRIMARY_DATABASE_SCHEMA_VERSION = "streaming_primary_source_database_v2"
PRIMARY_DATABASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS primary_model_sources (
  grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  target_date TEXT NOT NULL,
  target_kind TEXT NOT NULL CHECK(target_kind IN ('high','low')),
  model TEXT NOT NULL CHECK(model IN ('gfs','rap','hrrr')),
  initialized_at TEXT NOT NULL,
  evidence_json TEXT NOT NULL,
  PRIMARY KEY(grid_id,target_date,target_kind,model)
);
CREATE TABLE IF NOT EXISTS primary_label_status (
  grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  target_date TEXT NOT NULL,
  target_kind TEXT NOT NULL CHECK(target_kind IN ('high','low')),
  status TEXT NOT NULL,
  value_f INTEGER,
  available_at TEXT,
  selector_policy_sha256 TEXT NOT NULL,
  provenance_json TEXT NOT NULL,
  PRIMARY KEY(grid_id,target_date,target_kind)
);
CREATE TABLE IF NOT EXISTS primary_source_absences (
  grid_id INTEGER NOT NULL REFERENCES grids(id) ON DELETE CASCADE,
  target_date TEXT NOT NULL,
  target_kind TEXT NOT NULL CHECK(target_kind IN ('high','low')),
  model TEXT NOT NULL CHECK(model IN ('gfs','rap','hrrr')),
  initialized_at TEXT NOT NULL,
  evidence_json TEXT NOT NULL,
  PRIMARY KEY(grid_id,target_date,target_kind,model)
);
"""

SOURCE_ABSENCE_SCHEMA_VERSION = "streaming_primary_source_absence_v1"
SOURCE_ABSENCE_KINDS = (
    "station_file_absent_from_listing",
    "run_listing_empty",
    "run_listing_http_404",
    "station_file_defective_content",
)
SOURCE_ABSENT_SAMPLE_REASON = "primary_source_absent"


def _ensure_primary_tables(db: sqlite3.Connection) -> None:
    db.executescript(PRIMARY_DATABASE_SCHEMA)


def _record_primary_model_source(
    db: sqlite3.Connection, grid_id: int, evidence: Mapping[str, object],
) -> None:
    db.execute(
        "INSERT INTO primary_model_sources(" 
        "grid_id,target_date,target_kind,model,initialized_at,evidence_json" 
        ") VALUES (?,?,?,?,?,?) ON CONFLICT(" 
        "grid_id,target_date,target_kind,model) DO UPDATE SET " 
        "initialized_at=excluded.initialized_at,evidence_json=excluded.evidence_json",
        (
            grid_id, evidence["target_date"], evidence["target_kind"],
            evidence["model"], evidence["initialized_at"],
            json.dumps(evidence, sort_keys=True, separators=(",", ":")),
        ),
    )


def _record_primary_source_absence(
    db: sqlite3.Connection, grid_id: int, evidence: Mapping[str, object],
) -> None:
    db.execute(
        "INSERT INTO primary_source_absences("
        "grid_id,target_date,target_kind,model,initialized_at,evidence_json"
        ") VALUES (?,?,?,?,?,?) ON CONFLICT("
        "grid_id,target_date,target_kind,model) DO UPDATE SET "
        "initialized_at=excluded.initialized_at,evidence_json=excluded.evidence_json",
        (
            grid_id, evidence["target_date"], evidence["target_kind"],
            evidence["model"], evidence["initialized_at"],
            json.dumps(evidence, sort_keys=True, separators=(",", ":")),
        ),
    )


def _verify_source_absence_evidence(
    record: Mapping[str, object], *, location: Location, target_date: str,
    kind: str, base_url: str,
) -> None:
    """Fail closed unless one absence record matches the frozen lane contract."""

    target = date.fromisoformat(target_date)
    cycles = {
        cycle.model: cycle for cycle in primary_bundle_for(target, kind).cycles
    }
    model = str(record.get("model"))
    cycle = cycles.get(model)
    if cycle is None:
        raise RuntimeError(
            f"source absence names a model outside the frozen lane cycles: "
            f"{location.slug}/{target_date}/{kind}/{model}"
        )
    prefix = "gfs3" if model == "gfs" else model
    expected_filename = f"{prefix}_{location.bufkit_station.lower()}.buf"
    expected_listing_url = ArchiveClient(base_url, 1).model_url(
        cycle.initialized_at, model,
    )
    absence_kind = str(record.get("absence_kind"))
    listing_sha256 = record.get("listing_sha256")
    listing_entry_count = record.get("listing_entry_count")
    listing_byte_count = record.get("listing_byte_count")
    listed_evidence_ok = (
        absence_kind in {"station_file_absent_from_listing", "run_listing_empty"}
        and isinstance(listing_sha256, str) and len(listing_sha256) == 64
        and isinstance(listing_byte_count, int) and listing_byte_count >= 0
        and isinstance(listing_entry_count, int) and listing_entry_count >= 0
        and (absence_kind != "run_listing_empty" or listing_entry_count == 0)
        and (
            absence_kind != "station_file_absent_from_listing"
            or (listing_entry_count > 0 and listing_byte_count > 0)
        )
    )
    http_404_evidence_ok = (
        absence_kind == "run_listing_http_404"
        and listing_sha256 is None
        and listing_entry_count == 0
        and listing_byte_count == 0
    )
    raw_sha256 = record.get("raw_sha256")
    raw_byte_count = record.get("raw_byte_count")
    failure_reason = record.get("failure_reason")
    defective_evidence_ok = (
        absence_kind == "station_file_defective_content"
        and isinstance(listing_sha256, str) and len(listing_sha256) == 64
        and isinstance(listing_byte_count, int) and listing_byte_count >= 0
        and isinstance(listing_entry_count, int) and listing_entry_count > 0
        and isinstance(raw_sha256, str) and len(raw_sha256) == 64
        and isinstance(raw_byte_count, int) and raw_byte_count > 0
        and isinstance(failure_reason, str) and bool(failure_reason)
    )
    if (
        record.get("schema_version") != SOURCE_ABSENCE_SCHEMA_VERSION
        or record.get("site") != location.slug
        or record.get("target_date") != target_date
        or record.get("target_kind") != kind
        or record.get("initialized_at") != cycle.initialized_at.isoformat()
        or record.get("expected_filename") != expected_filename
        or record.get("listing_url") != expected_listing_url
        or absence_kind not in SOURCE_ABSENCE_KINDS
        or not (listed_evidence_ok or http_404_evidence_ok or defective_evidence_ok)
        or not _is_canonical_utc_z(str(record.get("observed_at")))
    ):
        raise RuntimeError(
            f"source absence evidence differs from the frozen contract: "
            f"{location.slug}/{target_date}/{kind}/{model}"
        )


def _record_primary_label(
    db: sqlite3.Connection, grid_id: int, target_date: str, kind: str,
    selection,
) -> None:
    lane = getattr(selection, kind)
    provenance = selection.as_dict()
    available_at = None if lane.available_at is None else (
        lane.available_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    value = lane.value_f if lane.status == "numeric" else None
    db.execute(
        "INSERT INTO primary_label_status(" 
        "grid_id,target_date,target_kind,status,value_f,available_at," 
        "selector_policy_sha256,provenance_json) VALUES (?,?,?,?,?,?,?,?) " 
        "ON CONFLICT(grid_id,target_date,target_kind) DO UPDATE SET " 
        "status=excluded.status,value_f=excluded.value_f," 
        "available_at=excluded.available_at," 
        "selector_policy_sha256=excluded.selector_policy_sha256," 
        "provenance_json=excluded.provenance_json",
        (
            grid_id, target_date, kind, lane.status, value, available_at,
            selection.policy_sha256,
            json.dumps(provenance, sort_keys=True, separators=(",", ":")),
        ),
    )


def _location_contract(location: Location) -> dict[str, object]:
    return {
        "slug": location.slug,
        "city": location.city,
        "state": location.state,
        "station_id": location.station_id,
        "cli_code": location.cli_code,
        "cli_sources": [
            {
                "station_id": source.station_id,
                "start_date": source.start_date,
                "end_date": source.end_date,
            }
            for source in location.cli_history
        ],
        "wfo": location.wfo,
        "timezone": location.timezone,
        "fixed_standard_utc_offset_hours": STANDARD_UTC_OFFSET_HOURS[location.slug],
        "standard_time_settlement": "fixed local standard midnight-to-midnight",
        "bufkit_station": location.bufkit_station,
        "latitude": location.latitude,
        "longitude": location.longitude,
        "elevation_m": location.elevation_m,
    }


def _corpus_policy(
    locations: Sequence[Location], *, model_archive_base_url: str,
    label_archive_base_url: str,
) -> dict[str, object]:
    contracts = [_location_contract(location) for location in locations]
    policy = json.loads(_canonical(PRIMARY_POLICY))
    policy.update({
        "artifact_schemas": {
            "root": STREAM_SCHEMA_VERSION,
            "chunk": CHUNK_SCHEMA_VERSION,
            "shard": SHARD_SCHEMA_VERSION,
            "materialization": MATERIALIZATION_SCHEMA_VERSION,
            "dataset": MATERIALIZED_DATASET_SCHEMA_VERSION,
            "base_feature": PRIMARY_SITE_SCHEMA_VERSION,
        },
        "model_archive_base_url": model_archive_base_url.rstrip("/"),
        "label_archive_base_url": label_archive_base_url.rstrip("/"),
        "location_contracts": contracts,
        "location_registry_sha256": hashlib.sha256(_canonical(contracts)).hexdigest(),
        "timeline_semantics": (
            "hourly inclusive from primary cycle/research start through "
            "settlement_end minus one hour; never include settlement_end"
        ),
    })
    return policy


def verify_primary_corpus_policy(
    value: Mapping[str, object], *, expected_sites: Sequence[str],
) -> tuple[dict[str, object], str]:
    """Recompute a stored corpus policy from current frozen code/contracts."""

    sites = tuple(map(str, expected_sites))
    try:
        locations = tuple(LOCATIONS[site] for site in sites)
        base_url = str(value["model_archive_base_url"])
        label_base_url = str(value["label_archive_base_url"])
    except (KeyError, TypeError) as error:
        raise RuntimeError("primary corpus policy cannot be reconstructed") from error
    expected = _corpus_policy(
        locations, model_archive_base_url=base_url,
        label_archive_base_url=label_base_url,
    )
    if value != expected:
        raise RuntimeError("primary corpus policy differs from frozen contract")
    return expected, hashlib.sha256(_canonical(expected)).hexdigest()


@dataclass(frozen=True, slots=True)
class StreamingPrimaryConfig:
    start_date: date
    end_date: date
    output_root: Path = Path("data/streaming-primary-v3")
    transient_root: Path = Path("data/transient/streaming-primary-v3")
    locations: tuple[Location, ...] = tuple(LOCATIONS.values())
    chunk_days: int = 7
    download_workers: int = 2
    archive_workers: int = 4
    # Operational only (like the worker counts above): lane compaction is 40
    # independent read-only extractions per chunk; >1 fans them across
    # processes.  1 preserves the historical serial path exactly.
    compact_workers: int = 1
    keep_transient: bool = False
    max_chunks: int | None = None
    base_url: str = "https://mtarchive.geol.iastate.edu"
    afos_base_url: str = AFOS_BASE_URL
    max_storage_gb: float = 900.0
    reserve_free_gb: float = 50.0
    retry_incomplete_attempts: int = 3
    retry_backoff_seconds: float = 2.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "output_root", Path(self.output_root))
        object.__setattr__(self, "transient_root", Path(self.transient_root))
        if self.end_date < self.start_date:
            raise ValueError("end_date cannot precede start_date")
        if self.end_date > date(2026, 8, 13):
            raise ValueError(
                "NWS CLI primary target dates must end on/before 2026-08-13; "
                "the later TWC provider regime requires a separate identity"
            )
        latest_mature_target = date.today() - timedelta(days=8)
        if self.end_date > latest_mature_target:
            raise ValueError(
                "NWS_CLI_proxy labels require a matured seven-day expiration "
                f"window; latest permitted target today is {latest_mature_target}"
            )
        annual_window_end = datetime(
            self.end_date.year + 1, 1, 15, tzinfo=UTC,
        )
        if datetime.now(UTC) < annual_window_end:
            raise ValueError(
                "the checksum-complete AFOS annual cache for the requested end "
                f"date is unavailable until {annual_window_end:%Y-%m-%d}; use a "
                "separately versioned completed per-target acquisition for newer dates"
            )
        if self.chunk_days < 1 or self.download_workers < 1 or self.archive_workers < 1:
            raise ValueError("chunk and worker counts must be positive")
        if self.max_chunks is not None and self.max_chunks < 1:
            raise ValueError("max_chunks must be positive")
        if self.retry_incomplete_attempts < 0 or self.retry_backoff_seconds < 0:
            raise ValueError("retry attempts/backoff cannot be negative")
        if not self.locations or len({item.slug for item in self.locations}) != len(
            self.locations
        ):
            raise ValueError("locations must be non-empty and unique")

    def identity(self) -> dict[str, object]:
        location_contracts = [_location_contract(item) for item in self.locations]
        corpus_policy = self.corpus_policy()
        return {
            "schema_version": STREAM_SCHEMA_VERSION,
            "start_date": self.start_date.isoformat(),
            "end_date": self.end_date.isoformat(),
            "sites": [item.slug for item in self.locations],
            "location_contracts": location_contracts,
            "location_registry_sha256": hashlib.sha256(
                _canonical(location_contracts)
            ).hexdigest(),
            "chunk_days": self.chunk_days,
            "base_url": self.base_url,
            "afos_base_url": self.afos_base_url,
            "shard_schema_version": SHARD_SCHEMA_VERSION,
            "base_feature_schema_version": PRIMARY_SITE_SCHEMA_VERSION,
            "availability_policy": AVAILABILITY_POLICY,
            "primary_policy": corpus_policy,
            "primary_corpus_policy_sha256": hashlib.sha256(
                _canonical(corpus_policy)
            ).hexdigest(),
        }

    def corpus_policy(self) -> dict[str, object]:
        return _corpus_policy(
            self.locations, model_archive_base_url=self.base_url,
            label_archive_base_url=self.afos_base_url,
        )

    @property
    def identity_hash(self) -> str:
        return hashlib.sha256(_canonical(self.identity())).hexdigest()

    @property
    def manifest_path(self) -> Path:
        return self.output_root / "manifest.json"

    def chunks(self) -> tuple[CoreChunk, ...]:
        result = []
        cursor = self.start_date
        while cursor <= self.end_date:
            end = min(self.end_date, cursor + timedelta(days=self.chunk_days - 1))
            result.append(CoreChunk(cursor, end))
            cursor = end + timedelta(days=1)
        return tuple(result)


def prepare_label_cache(
    config: StreamingPrimaryConfig,
    chunk: CoreChunk,
    chunk_archive: Path,
    *,
    client: AfosBulkClient | None = None,
):
    """Acquire checksum-complete raw AFOS years and select sparse lane labels."""

    client = client or AfosBulkClient(config.afos_base_url)
    records: list[dict[str, object]] = []
    identities = []
    queries: dict[tuple[object, int], None] = {}
    for location in config.locations:
        for target_text in chunk.dates:
            target = date.fromisoformat(target_text)
            identities.append(identity_for(location, target))
            queries[(archive_identity_for(location, target), target.year)] = None
    all_selector_products = []
    prior_query_products: set[tuple[object, ...]] = set()
    cache_root = config.output_root / "label-cache" / "afos"
    for archive_identity, year in sorted(
        queries, key=lambda item: (item[0].pil, item[0].center, item[1]),
    ):
        zip_path, index_path, provenance_path, index = client.cache_year(
            archive_identity, year, cache_root,
        )
        current_products = load_selector_products(zip_path, index)
        new_query_products: set[tuple[object, ...]] = set()
        for product in current_products:
            authenticated = (
                product.product_id, product.entered_at, product.pil, product.cccc,
                product.archive_count, product.raw_sha256,
                len(product.raw_bytes),
            )
            if authenticated in prior_query_products:
                # The same physical product can occur in overlapping target-year
                # queries. Retain only the first query's occurrences. Different
                # raw bytes under one outer ID remain genuine revision candidates.
                continue
            all_selector_products.append(product)
            new_query_products.add(authenticated)
        prior_query_products.update(new_query_products)
        destination_root = chunk_archive / "afos" / archive_identity.pil / str(year)
        destination_root.mkdir(parents=True, exist_ok=True)
        linked = {}
        for name, source in (
            ("products.zip", zip_path), ("index.json", index_path),
            ("provenance.json", provenance_path),
        ):
            destination = destination_root / name
            if not destination.exists():
                _link_or_copy(source, destination)
            if sha256_file(destination) != sha256_file(source):
                raise RuntimeError(f"chunk AFOS cache differs: {destination}")
            linked[name] = {
                "path": str(destination), "byte_count": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "durable_path": str(source),
                "durable_byte_count": source.stat().st_size,
                "durable_sha256": sha256_file(source),
            }
        records.append({
            "schema_version": "streaming_primary_label_query_v5",
            "identity": index["identity"], "target_year": year,
            "request": index["request"], "policy": index["policy"],
            "query_complete": True, "zip_sha256": index["zip_sha256"],
            "entries_sha256": index["entries_sha256"],
            "entry_count": index["entry_count"], "linked": linked,
        })
    query_identity = _label_query_identity(records)
    query_hash = hashlib.sha256(_canonical(query_identity)).hexdigest()
    query_window_id = (
        "afos_target_year_through_next_jan15_expiration_proxy_v1:" + query_hash
    )
    selected = select_final_cli_labels(
        tuple(identities), tuple(all_selector_products),
        query_window_id=query_window_id,
    )
    expected_keys = {
        (location.slug, date.fromisoformat(target))
        for location in config.locations for target in chunk.dates
    }
    if set(selected) != expected_keys:
        raise RuntimeError("raw CLI selector identity coverage differs")
    return records, {
        (site, target.isoformat()): value
        for (site, target), value in selected.items()
    }, query_window_id


def _label_query_identity(records: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    return [{
        "identity": record["identity"], "target_year": record["target_year"],
        "request": record["request"], "policy": record["policy"],
        "zip_sha256": record["zip_sha256"],
        "entries_sha256": record["entries_sha256"],
        "entry_count": record["entry_count"],
    } for record in records]


def _verify_label_cache_records(
    records: object, *, expected_sites: Sequence[str],
    expected_chunk: CoreChunk, corpus_policy: Mapping[str, object],
    output_root: Path,
) -> tuple[str, dict[tuple[str, str], object]]:
    """Authenticate durable AFOS triplets and their exact query-set identity."""

    if not isinstance(records, list):
        raise RuntimeError("primary compact label query inventory is malformed")
    expected: dict[tuple[str, str, int], object] = {}
    label_identities = []
    for site in expected_sites:
        location = LOCATIONS[site]
        for target_text in expected_chunk.dates:
            target = date.fromisoformat(target_text)
            label_identities.append(identity_for(location, target))
            identity = archive_identity_for(location, target)
            expected[(identity.pil, identity.center, target.year)] = identity
    found: dict[tuple[str, str, int], Mapping[str, object]] = {}
    base_url = str(corpus_policy["label_archive_base_url"])
    all_selector_products = []
    prior_query_products: set[tuple[object, ...]] = set()
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("identity"), dict):
            raise RuntimeError("primary compact label query record is malformed")
        identity_value = record["identity"]
        key = (
            str(identity_value.get("pil")), str(identity_value.get("center")),
            int(record.get("target_year", -1)),
        )
        identity = expected.get(key)
        linked = record.get("linked")
        if (
            identity is None or key in found
            or record.get("schema_version") != "streaming_primary_label_query_v5"
            or identity_value != asdict(identity)
            or record.get("request") != bulk_request(identity, key[2], base_url)
            or record.get("policy") != AFOS_BULK_POLICY
            or record.get("query_complete") is not True
            or not isinstance(record.get("zip_sha256"), str)
            or len(str(record["zip_sha256"])) != 64
            or not isinstance(record.get("entries_sha256"), str)
            or len(str(record["entries_sha256"])) != 64
            or type(record.get("entry_count")) is not int
            or not 0 < int(record["entry_count"]) < int(AFOS_BULK_POLICY["limit"])
            or not isinstance(linked, dict)
            or set(linked) != {"products.zip", "index.json", "provenance.json"}
        ):
            raise RuntimeError(f"primary compact label query identity differs: {key}")
        durable_root = (
            Path(output_root) / "label-cache" / "afos" / identity.pil / str(key[2])
        )
        paths: dict[str, Path] = {}
        for name in ("products.zip", "index.json", "provenance.json"):
            evidence = linked[name]
            if not isinstance(evidence, dict):
                raise RuntimeError(f"primary durable label cache evidence differs: {key}")
            durable = Path(str(evidence.get("durable_path", "")))
            expected_path = durable_root / name
            if (
                durable.resolve() != expected_path.resolve()
                or not durable.is_file()
                or durable.stat().st_size != evidence.get("durable_byte_count")
                or sha256_file(durable) != evidence.get("durable_sha256")
                or evidence.get("durable_byte_count") != evidence.get("byte_count")
                or evidence.get("durable_sha256") != evidence.get("sha256")
            ):
                raise RuntimeError(f"primary durable label cache checksum differs: {key}")
            paths[name] = durable
        try:
            index = json.loads(paths["index.json"].read_text(encoding="utf-8"))
            provenance = json.loads(
                paths["provenance.json"].read_text(encoding="utf-8")
            )
            fetched_at = datetime.fromisoformat(
                str(provenance.get("fetched_at", "")).replace("Z", "+00:00")
            ).astimezone(UTC)
            window_end = datetime.fromisoformat(
                str(record["request"]["window_end_exclusive"]).replace(
                    "Z", "+00:00"
                )
            ).astimezone(UTC)
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError("primary durable AFOS metadata is malformed") from error
        except (TypeError, ValueError) as error:
            raise RuntimeError("primary durable AFOS clocks are malformed") from error
        loaded = load_products(paths["products.zip"], index)
        current_products = load_selector_products(paths["products.zip"], index)
        new_query_products: set[tuple[object, ...]] = set()
        for product in current_products:
            authenticated = (
                product.product_id, product.entered_at, product.pil, product.cccc,
                product.archive_count, product.raw_sha256,
                len(product.raw_bytes),
            )
            if authenticated in prior_query_products:
                continue
            all_selector_products.append(product)
            new_query_products.add(authenticated)
        prior_query_products.update(new_query_products)
        if (
            index.get("schema_version") != AFOS_INDEX_SCHEMA_VERSION
            or index.get("identity") != asdict(identity)
            or index.get("request") != record.get("request")
            or index.get("policy") != AFOS_BULK_POLICY
            or index.get("zip_sha256") != record.get("zip_sha256")
            or index.get("entries_sha256") != record.get("entries_sha256")
            or index.get("entry_count") != record.get("entry_count")
            or len(loaded) != record.get("entry_count")
            or provenance.get("schema_version") != AFOS_CACHE_SCHEMA_VERSION
            or provenance.get("policy") != AFOS_BULK_POLICY
            or provenance.get("identity") != asdict(identity)
            or provenance.get("request") != record.get("request")
            or provenance.get("zip_sha256") != record.get("zip_sha256")
            or provenance.get("zip_byte_count") != paths["products.zip"].stat().st_size
            or provenance.get("index_sha256") != sha256_file(paths["index.json"])
            or provenance.get("index_byte_count") != paths["index.json"].stat().st_size
            or fetched_at < window_end
            or fetched_at.isoformat().replace("+00:00", "Z")
            != provenance.get("fetched_at")
        ):
            raise RuntimeError(f"primary durable AFOS semantic identity differs: {key}")
        found[key] = record
    if set(found) != set(expected):
        raise RuntimeError("primary label query set differs from planned dated PILs")
    ordered = [
        found[key] for key in sorted(found, key=lambda item: (item[0], item[1], item[2]))
    ]
    query_hash = hashlib.sha256(
        _canonical(_label_query_identity(ordered))
    ).hexdigest()
    query_window_id = (
        "afos_target_year_through_next_jan15_expiration_proxy_v1:" + query_hash
    )
    selected = select_final_cli_labels(
        tuple(label_identities), tuple(all_selector_products),
        query_window_id=query_window_id,
    )
    return query_window_id, {
        (site, target.isoformat()): value
        for (site, target), value in selected.items()
    }


def _write_marker(
    root: Path, config: StreamingPrimaryConfig, chunk: CoreChunk,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    marker = root / ".kalshiwx-streaming-primary-transient.json"
    expected = (MARKER_SCHEMA_VERSION, config.identity_hash, chunk.chunk_id)
    if marker.exists():
        value = json.loads(marker.read_text(encoding="utf-8"))
        actual = (
            value.get("schema_version"), value.get("identity_hash"),
            value.get("chunk_id"),
        )
        if actual != expected:
            raise RuntimeError(f"primary transient marker mismatch: {marker}")
    else:
        _atomic_json(marker, {
            "schema_version": MARKER_SCHEMA_VERSION,
            "identity_hash": config.identity_hash,
            "chunk_id": chunk.chunk_id,
            "created_at": datetime.now(UTC).isoformat(),
        })
    return marker


def safe_cleanup_transient(
    root: Path, parent: Path, *, identity_hash: str, chunk_id: str,
) -> None:
    root, parent = Path(root), Path(parent)
    if not root.exists():
        return
    if root.is_symlink() or not root.is_dir() or root.resolve().parent != parent.resolve():
        raise RuntimeError(f"refusing to delete unsafe primary transient: {root}")
    marker = root / ".kalshiwx-streaming-primary-transient.json"
    if not marker.is_file():
        raise RuntimeError(f"refusing to delete unmarked primary transient: {root}")
    value = json.loads(marker.read_text(encoding="utf-8"))
    if (
        value.get("schema_version"), value.get("identity_hash"),
        value.get("chunk_id"),
    ) != (MARKER_SCHEMA_VERSION, identity_hash, chunk_id):
        raise RuntimeError(f"refusing to delete mismatched primary transient: {root}")
    shutil.rmtree(root)


def _save_manifest(
    config: StreamingPrimaryConfig, manifest: dict[str, object],
) -> None:
    planned = tuple(chunk.chunk_id for chunk in config.chunks())
    statuses = {
        chunk_id: str(
            manifest.get("chunks", {}).get(chunk_id, {}).get("status", "pending")
        )
        for chunk_id in planned
    }
    completed = sum(value in {"verified", "cleaned"} for value in statuses.values())
    manifest.update({
        "completed_chunks": completed,
        "planned_chunks": len(planned),
        "remaining_chunks": len(planned) - completed,
        "chunk_status_counts": {
            status: sum(value == status for value in statuses.values())
            for status in ("pending", "running", "verified", "cleaned", "failed")
        },
        "updated_at": datetime.now(UTC).isoformat(),
    })
    _atomic_json(config.manifest_path, manifest)


def _load_or_create_manifest(
    config: StreamingPrimaryConfig,
) -> dict[str, object]:
    if config.manifest_path.exists():
        manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("schema_version") != STREAM_SCHEMA_VERSION
            or manifest.get("identity_hash") != config.identity_hash
            or manifest.get("config") != config.identity()
        ):
            raise RuntimeError("primary streaming manifest identity differs")
        return manifest
    return {
        "schema_version": STREAM_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "config": config.identity(),
        "created_at": datetime.now(UTC).isoformat(),
        "status": "planned",
        "chunks": {},
        "storage_plan": empirical_storage_plan(Namespace(
            locations=config.locations,
            start_date=config.start_date,
            end_date=config.end_date,
            chunk_days=config.chunk_days,
        )),
    }


def verify_primary_root_identity(
    root: Mapping[str, object],
) -> tuple[StreamingPrimaryConfig, dict[str, object]]:
    """Recompute the full primary contract rather than trusting stored hashes."""

    stored = root.get("config")
    if not isinstance(stored, dict):
        raise RuntimeError("primary root config is absent or malformed")
    try:
        sites = tuple(map(str, stored["sites"]))
        locations = tuple(LOCATIONS[site] for site in sites)
        config = StreamingPrimaryConfig(
            start_date=date.fromisoformat(str(stored["start_date"])),
            end_date=date.fromisoformat(str(stored["end_date"])),
            locations=locations,
            chunk_days=int(stored["chunk_days"]),
            base_url=str(stored["base_url"]),
            afos_base_url=str(stored["afos_base_url"]),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError("primary root config cannot be reconstructed") from error
    expected = config.identity()
    expected_hash = hashlib.sha256(_canonical(expected)).hexdigest()
    if (
        root.get("schema_version") != STREAM_SCHEMA_VERSION
        or stored != expected
        or root.get("identity_hash") != expected_hash
    ):
        raise RuntimeError("primary root canonical config/identity differs")
    if root.get("status") == "complete":
        planned = {chunk.chunk_id for chunk in config.chunks()}
        stored_chunks = root.get("chunks")
        if (
            not isinstance(stored_chunks, dict)
            or set(stored_chunks) != planned
            or any(
                not isinstance(entry, dict)
                or entry.get("status") not in {"verified", "cleaned"}
                for entry in stored_chunks.values()
            )
        ):
            raise RuntimeError(
                "complete primary root does not contain every planned terminal chunk"
            )
    return config, config.corpus_policy()


def _require_storage(
    config: StreamingPrimaryConfig, chunk: CoreChunk,
) -> dict[str, object]:
    site_days = len(config.locations) * len(chunk.dates)
    # Primary has no ASOS CSVs; retain conservative historical planning bound.
    required = site_days * (
        TRANSIENT_PLANNING_BYTES_PER_SITE_DAY + COMPACT_PLANNING_BYTES_PER_SITE_DAY
    )
    snapshot = StorageBudget(
        config.output_root, config.max_storage_gb, config.reserve_free_gb,
    ).require(required, f"streaming primary chunk {chunk.chunk_id}")
    return {
        "estimated_required_bytes": required,
        "reserve_free_gb": config.reserve_free_gb,
        "snapshot": snapshot.to_dict(),
    }


def _required_model_lead(
    location: Location, target_date: date, kind: str, initialized_at: datetime,
) -> int:
    """Last inclusive lead inside the half-open settlement window."""

    _start, settlement_end = site_settlement_window(target_date, location.slug)
    hours = (
        settlement_end - timedelta(hours=1) - initialized_at
    ).total_seconds() / 3600.0
    rounded = round(hours)
    if abs(hours - rounded) > 1e-6 or rounded < 0:
        raise RuntimeError("primary settlement horizon is not a nonnegative hour")
    return int(rounded)


def _expected_primary_tensor_structure(
    site: str, kind: str, target_date: date,
) -> dict[str, object]:
    location = LOCATIONS[site]
    timeline_start, timeline_end = primary_site_research_timeline(
        target_date, kind, site,
    )
    settlement_start, settlement_end = site_settlement_window(target_date, site)
    length = int((timeline_end - timeline_start).total_seconds() / 3600) + 1
    valid_times = [timeline_start + timedelta(hours=index) for index in range(length)]
    masks: dict[str, list[float]] = {}
    for cycle in primary_bundle_for(target_date, kind).cycles:
        required = _required_model_lead(
            location, target_date, kind, cycle.initialized_at,
        )
        last = min(required, 36) if cycle.model == "hrrr" else required
        masks[cycle.model] = [
            float(
                cycle.initialized_at <= valid
                <= cycle.initialized_at + timedelta(hours=last)
            )
            for valid in valid_times
        ]
    return {
        "length": length,
        "valid_times": valid_times,
        "model_masks": masks,
        "settlement_window": [
            float(settlement_start <= valid < settlement_end)
            for valid in valid_times
        ],
        "hours_from_settlement_start": [
            (valid - settlement_start).total_seconds() / 3600
            for valid in valid_times
        ],
    }


def validate_primary_tensor_structure(
    *, site: str, kind: str, dates: Sequence[str], sequence: np.ndarray,
    feature_names: Sequence[str],
) -> None:
    """Fail closed on timeline endpoints and structural availability masks."""

    names = tuple(map(str, feature_names))
    if names != PRIMARY_FEATURE_NAMES:
        raise ValueError("primary tensor feature names differ from exact allowlist")
    if site not in LOCATIONS or kind not in {"high", "low"}:
        raise ValueError("primary tensor lane identity is invalid")
    if sequence.ndim != 3 or len(sequence) != len(dates):
        raise ValueError("primary tensor sample dimensions differ")
    indices = {name: names.index(name) for name in (
        "gfs_available", "rap_available", "hrrr_available",
        "day_sin", "day_cos", "settlement_window",
        "hours_from_settlement_start",
    )}
    t2ms = {
        model: names.index(f"{model}_surface_T2MS")
        for model in ("gfs", "rap", "hrrr")
    }
    for row, target_text in enumerate(map(str, dates)):
        target = date.fromisoformat(target_text)
        expected = _expected_primary_tensor_structure(site, kind, target)
        if sequence.shape[1] != expected["length"]:
            raise ValueError(
                f"primary tensor timeline length differs for {site}/{kind}/{target}"
            )
        for model in ("gfs", "rap", "hrrr"):
            actual = sequence[row, :, indices[f"{model}_available"]]
            wanted = np.asarray(expected["model_masks"][model], dtype=np.float32)
            if not np.array_equal(actual, wanted):
                raise ValueError(
                    f"primary {model} structural availability mask differs for "
                    f"{site}/{kind}/{target}"
                )
            temperatures = sequence[row, :, t2ms[model]]
            if (
                not np.all(np.isfinite(temperatures[wanted == 1]))
                or not np.all(np.isnan(temperatures[wanted == 0]))
            ):
                raise ValueError(
                    f"primary {model} T2MS structural coverage differs for "
                    f"{site}/{kind}/{target}"
                )
        expected_settlement = np.asarray(
            expected["settlement_window"], dtype=np.float32,
        )
        expected_hours = np.asarray(
            expected["hours_from_settlement_start"], dtype=np.float32,
        )
        if (
            not np.array_equal(
                sequence[row, :, indices["settlement_window"]],
                expected_settlement,
            )
            or not np.array_equal(
                sequence[row, :, indices["hours_from_settlement_start"]],
                expected_hours,
            )
            or expected_settlement[-1] != 1.0
        ):
            raise ValueError(
                f"primary settlement context/timeline endpoint differs for "
                f"{site}/{kind}/{target}"
            )
        angle = 2.0 * np.pi * target.timetuple().tm_yday / 365.25
        if (
            not np.allclose(
                sequence[row, :, indices["day_sin"]], np.sin(angle), atol=1e-6,
            )
            or not np.allclose(
                sequence[row, :, indices["day_cos"]], np.cos(angle), atol=1e-6,
            )
        ):
            raise ValueError(f"primary day context differs for {site}/{kind}/{target}")


def _resume_primary_component_valid(
    db: sqlite3.Connection, *, grid_id: int, location: Location,
    target_date: date, kind: str, model: str, evidence_raw: object,
    archive: Path, model_client: ArchiveClient,
) -> bool:
    """Reauthenticate a retained component before allowing a resume skip."""

    cycles = [
        cycle for cycle in primary_bundle_for(target_date, kind).cycles
        if cycle.model == model
    ]
    if len(cycles) != 1:
        return False
    cycle = cycles[0]
    prefix = "gfs3" if model == "gfs" else model
    filename = f"{prefix}_{location.bufkit_station.lower()}.buf"
    path = (
        archive / "bufkit" / f"{cycle.initialized_at:%Y%m%d%H}"
        / model / filename
    )
    required = _required_model_lead(
        location, target_date, kind, cycle.initialized_at,
    )
    parsed_last = 36 if model == "hrrr" else required
    try:
        evidence = json.loads(str(evidence_raw))
        raw_size = path.stat().st_size
        raw_hash = sha256_file(path)
        text = path.read_bytes().decode("ascii", "replace")
        profiles = parse(text, parsed_last, location.bufkit_station)
        surfaces = parse_surface(text, cycle.initialized_at, parsed_last)
        validate_primary_model_component(
            profiles, surfaces, cycle.initialized_at,
            model=model, required_lead=required,
            target_kind=kind, site_timezone=location.timezone,
        )
        station = profiles[0].station
        if not (
            -90.0 <= station.latitude <= 90.0
            and -180.0 <= station.longitude <= 180.0
            and np.isfinite(station.elevation_m)
        ):
            return False
        distance = haversine_km(
            location.latitude, location.longitude,
            station.latitude, station.longitude,
        )
        expected_url = (
            model_client.model_url(cycle.initialized_at, model) + filename
        )
        if (
            evidence.get("schema_version")
            != "streaming_primary_model_source_v2"
            or evidence.get("site") != location.slug
            or evidence.get("target_date") != target_date.isoformat()
            or evidence.get("target_kind") != kind
            or evidence.get("model") != model
            or evidence.get("initialized_at") != cycle.initialized_at.isoformat()
            or evidence.get("expected_filename") != filename
            or evidence.get("source_url") != expected_url
            or Path(str(evidence.get("raw_path", ""))).resolve() != path.resolve()
            or evidence.get("raw_byte_count") != raw_size
            or evidence.get("raw_sha256") != raw_hash
            or evidence.get("required_last_in_window_lead") != required
            or evidence.get("parsed_last_lead") != parsed_last
            or evidence.get("profile_leads")
            != [profile.lead_hours for profile in profiles]
            or evidence.get("surface_valid_times")
            != [forecast.valid_at.isoformat() for forecast in surfaces]
            or evidence.get("station_number") != station.station_number
            or abs(float(evidence.get("actual_latitude")) - station.latitude) > 1e-9
            or abs(float(evidence.get("actual_longitude")) - station.longitude) > 1e-9
            or abs(float(evidence.get("actual_elevation_m")) - station.elevation_m)
            > 1e-9
            or abs(float(evidence.get("distance_km")) - distance) > 1e-6
            or distance
            > float(PRIMARY_STATION_POLICY["maximum_coordinate_distance_km"])
            or abs(station.elevation_m - location.elevation_m)
            > float(PRIMARY_STATION_POLICY["maximum_elevation_difference_m"])
        ):
            return False
        run_grid = db.execute(
            "SELECT rg.id,r.source_url,rg.raw_file FROM runs r JOIN run_grids rg "
            "ON rg.run_id=r.id WHERE r.model=? AND r.initialized_at=? "
            "AND rg.grid_id=?",
            (model, cycle.initialized_at.isoformat(), grid_id),
        ).fetchall()
        if len(run_grid) != 1 or (
            str(run_grid[0][1]) != model_client.model_url(cycle.initialized_at, model)
            or Path(str(run_grid[0][2])).resolve() != path.resolve()
        ):
            return False
        run_grid_id = int(run_grid[0][0])
        database_leads = [
            float(row[0]) for row in db.execute(
                "SELECT lead_hours FROM profiles WHERE run_grid_id=? "
                "ORDER BY lead_hours", (run_grid_id,),
            )
        ]
        database_surfaces = [
            str(row[0]) for row in db.execute(
                "SELECT sf.valid_at FROM surface_forecasts sf JOIN surface_values sv "
                "ON sv.surface_forecast_id=sf.id WHERE sf.run_grid_id=? "
                "AND sv.variable='T2MS' AND sv.value IS NOT NULL "
                "ORDER BY sf.valid_at", (run_grid_id,),
            )
        ]
        return (
            database_leads == [float(value) for value in range(parsed_last + 1)]
            and database_surfaces == [
                (cycle.initialized_at + timedelta(hours=value)).isoformat()
                for value in range(parsed_last + 1)
            ]
        )
    except (
        OSError, RuntimeError, ValueError, TypeError, json.JSONDecodeError,
        sqlite3.DatabaseError,
    ):
        return False


def _validated_component(
    location: Location, cycle, kind: str, data: bytes,
    *, parse_lead: int, required_lead: int,
):
    """Parse and structurally validate one fresh BUFKIT body."""

    text = data.decode("ascii", "replace")
    profiles = parse(text, parse_lead, location.bufkit_station)
    surfaces = parse_surface(text, cycle.initialized_at, parse_lead)
    validate_primary_model_component(
        profiles, surfaces, cycle.initialized_at,
        model=cycle.model, required_lead=required_lead,
        target_kind=kind, site_timezone=location.timezone,
    )
    station = profiles[0].station
    if (
        station.station_id_present
        and station.station_id.upper() != location.bufkit_station.upper()
    ):
        raise RuntimeError(
            f"primary BUFKIT header station mismatch: "
            f"{station.station_id} != {location.bufkit_station}"
        )
    if not (
        -90.0 <= station.latitude <= 90.0
        and -180.0 <= station.longitude <= 180.0
        and np.isfinite(station.elevation_m)
    ):
        raise RuntimeError(
            "primary BUFKIT station geometry is outside physical bounds"
        )
    distance_km = haversine_km(
        location.latitude, location.longitude,
        station.latitude, station.longitude,
    )
    if (
        distance_km
        > float(PRIMARY_STATION_POLICY["maximum_coordinate_distance_km"])
        or abs(station.elevation_m - location.elevation_m)
        > float(PRIMARY_STATION_POLICY["maximum_elevation_difference_m"])
    ):
        raise RuntimeError(
            f"primary BUFKIT station geometry differs: {distance_km:.3f}km, "
            f"{abs(station.elevation_m - location.elevation_m):.1f}m"
        )
    return profiles, surfaces, station, distance_km


_COMPONENT_CONTENT_ERRORS = (RuntimeError, ValueError, IndexError, KeyError)


def _lane_source_absences(
    model_client, location: Location, target_date: date, kind: str,
) -> list[dict[str, object]]:
    """Collect definite per-cycle absence evidence for one lane, else []."""

    observations = []
    for cycle in primary_bundle_for(target_date, kind).cycles:
        prefix = "gfs3" if cycle.model == "gfs" else cycle.model
        expected_filename = f"{prefix}_{location.bufkit_station.lower()}.buf"
        listing_url = model_client.model_url(cycle.initialized_at, cycle.model)
        try:
            names, listing_sha256, listing_byte_count = (
                model_client.listing_evidence(cycle.initialized_at, cycle.model)
            )
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            observations.append((cycle, expected_filename, listing_url, {
                "absence_kind": "run_listing_http_404",
                "listing_entry_count": 0,
                "listing_sha256": None,
                "listing_byte_count": 0,
            }))
            continue
        if not names:
            observations.append((cycle, expected_filename, listing_url, {
                "absence_kind": "run_listing_empty",
                "listing_entry_count": 0,
                "listing_sha256": listing_sha256,
                "listing_byte_count": listing_byte_count,
            }))
        elif expected_filename not in names:
            observations.append((cycle, expected_filename, listing_url, {
                "absence_kind": "station_file_absent_from_listing",
                "listing_entry_count": len(names),
                "listing_sha256": listing_sha256,
                "listing_byte_count": listing_byte_count,
            }))
    return [
        {
            "schema_version": SOURCE_ABSENCE_SCHEMA_VERSION,
            "site": location.slug,
            "target_date": target_date.isoformat(),
            "target_kind": kind,
            "model": cycle.model,
            "initialized_at": cycle.initialized_at.isoformat(),
            "expected_filename": expected_filename,
            "listing_url": listing_url,
            "observed_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **details,
        }
        for cycle, expected_filename, listing_url, details in observations
    ]


def _compact_lane_task(payload: dict):
    """Extract and write one lane shard in a worker process.

    Module-level for spawn pickling; every argument and the returned shard
    record are plain picklable values.  The SQLite database is opened
    read-only by the extractor, so concurrent lane workers never write shared
    state — each lane owns its distinct shard path."""

    dataset = extract_primary_site_dataset(
        Path(payload["database"]), payload["site"], payload["kind"], np,
    )
    return _write_shard(
        Path(payload["shard_path"]),
        site=payload["site"], kind=payload["kind"],
        chunk=payload["chunk"],
        dataset=dataset,
        raw_inventory_sha256=payload["raw_inventory_sha256"],
        config_identity_hash=payload["config_identity_hash"],
        corpus_policy=payload["corpus_policy"],
        expected_dates=payload["expected_dates"],
        label_available_at=payload["label_available_at"],
    )


def _acquire_primary_chunk(
    config: StreamingPrimaryConfig,
    chunk: CoreChunk,
    chunk_root: Path,
) -> tuple[Path, list[dict[str, object]]]:
    archive = chunk_root / "archive"
    database = chunk_root / "kalshiwx.sqlite3"
    label_records, labels, _query_window_id = prepare_label_cache(
        config, chunk, archive,
    )
    model_client = ArchiveClient(config.base_url, config.archive_workers)

    def download_site_date(
        location: Location, target_date: date, kinds: tuple[str, ...],
    ):
        payloads = []
        absences = []
        evaluable_kinds = []
        for kind in kinds:
            lane_absences = _lane_source_absences(
                model_client, location, target_date, kind,
            )
            if lane_absences:
                absences.extend(lane_absences)
                continue
            kind_start = len(payloads)
            defective = None
            for cycle in primary_bundle_for(target_date, kind).cycles:
                filenames = model_client.filenames(cycle.initialized_at, cycle.model)
                prefix = "gfs3" if cycle.model == "gfs" else cycle.model
                expected_filename = (
                    f"{prefix}_{location.bufkit_station.lower()}.buf"
                )
                if expected_filename not in filenames:
                    raise FileNotFoundError(
                        f"primary exact BUFKIT station file is absent: "
                        f"{cycle.model} {expected_filename}"
                    )
                path = (
                    archive / "bufkit" / f"{cycle.initialized_at:%Y%m%d%H}"
                    / cycle.model / expected_filename
                )
                required_lead = _required_model_lead(
                    location, target_date, kind, cycle.initialized_at,
                )
                parse_lead = 36 if cycle.model == "hrrr" else required_lead
                data = model_client.download(
                    cycle.initialized_at, cycle.model, expected_filename, path,
                )
                try:
                    profiles, surfaces, station, distance_km = (
                        _validated_component(
                            location, cycle, kind, data,
                            parse_lead=parse_lead, required_lead=required_lead,
                        )
                    )
                except _COMPONENT_CONTENT_ERRORS as error:
                    # Fresh bytes failing the structural contract are either a
                    # transient garble or a defective archived file.  Drop the
                    # cache and refetch once: only an identical body failing
                    # again is classified defective; different bytes must pass
                    # or the failure propagates to the ordinary retry path.
                    first_sha = hashlib.sha256(data).hexdigest()
                    first_reason = f"{type(error).__name__}: {error}"
                    path.unlink(missing_ok=True)
                    data = model_client.download(
                        cycle.initialized_at, cycle.model, expected_filename, path,
                    )
                    if hashlib.sha256(data).hexdigest() == first_sha:
                        path.unlink(missing_ok=True)
                        names, listing_sha256, listing_byte_count = (
                            model_client.listing_evidence(
                                cycle.initialized_at, cycle.model,
                            )
                        )
                        defective = {
                            "schema_version": SOURCE_ABSENCE_SCHEMA_VERSION,
                            "site": location.slug,
                            "target_date": target_date.isoformat(),
                            "target_kind": kind,
                            "model": cycle.model,
                            "initialized_at": cycle.initialized_at.isoformat(),
                            "expected_filename": expected_filename,
                            "listing_url": model_client.model_url(
                                cycle.initialized_at, cycle.model,
                            ),
                            "observed_at": datetime.now(UTC).strftime(
                                "%Y-%m-%dT%H:%M:%SZ"
                            ),
                            "absence_kind": "station_file_defective_content",
                            "listing_entry_count": len(names),
                            "listing_sha256": listing_sha256,
                            "listing_byte_count": listing_byte_count,
                            "raw_sha256": first_sha,
                            "raw_byte_count": len(data),
                            "failure_reason": first_reason[:500],
                        }
                        break
                    try:
                        profiles, surfaces, station, distance_km = (
                            _validated_component(
                                location, cycle, kind, data,
                                parse_lead=parse_lead, required_lead=required_lead,
                            )
                        )
                    except _COMPONENT_CONTENT_ERRORS:
                        path.unlink(missing_ok=True)
                        raise
                evidence = {
                    "schema_version": "streaming_primary_model_source_v2",
                    "site": location.slug,
                    "target_date": target_date.isoformat(),
                    "target_kind": kind,
                    "model": cycle.model,
                    "initialized_at": cycle.initialized_at.isoformat(),
                    "expected_filename": expected_filename,
                    "source_url": model_client.model_url(
                        cycle.initialized_at, cycle.model,
                    ) + expected_filename,
                    "raw_path": str(path),
                    "raw_byte_count": path.stat().st_size,
                    "raw_sha256": sha256_file(path),
                    "required_last_in_window_lead": required_lead,
                    "parsed_last_lead": parse_lead,
                    "profile_count": len(profiles),
                    "surface_count": len(surfaces),
                    "profile_leads": [profile.lead_hours for profile in profiles],
                    "surface_valid_times": [
                        forecast.valid_at.isoformat() for forecast in surfaces
                    ],
                    "header_station_id_present": station.station_id_present,
                    "header_station_id": (
                        station.station_id if station.station_id_present else None
                    ),
                    "station_id_inferred_from_exact_filename": (
                        None if station.station_id_present else station.station_id
                    ),
                    "station_number": station.station_number,
                    "actual_latitude": station.latitude,
                    "actual_longitude": station.longitude,
                    "actual_elevation_m": station.elevation_m,
                    "requested_latitude": location.latitude,
                    "requested_longitude": location.longitude,
                    "requested_elevation_m": location.elevation_m,
                    "distance_km": distance_km,
                    "elevation_difference_m": abs(
                        station.elevation_m - location.elevation_m
                    ),
                }
                payloads.append((
                    cycle, expected_filename, distance_km, path, profiles, surfaces,
                    evidence,
                ))
            if defective is not None:
                del payloads[kind_start:]
                absences.append(defective)
                continue
            evaluable_kinds.append(kind)
        expected_payloads = 3 * len(evaluable_kinds)
        if len(payloads) != expected_payloads:
            raise RuntimeError(
                f"expected {expected_payloads} primary cycles, found {len(payloads)}"
            )
        return payloads, absences

    with connect(database) as db:
        _ensure_primary_tables(db)
        grid_ids = {
            location.slug: upsert_grid(
                db, location.slug, location.latitude, location.longitude,
            )
            for location in config.locations
        }
        for location in config.locations:
            grid_id = grid_ids[location.slug]
            rows = []
            for target_text in chunk.dates:
                selection = labels[(location.slug, target_text)]
                for kind in ("high", "low"):
                    _record_primary_label(
                        db, grid_id, target_text, kind, selection,
                    )
                rows.append({
                    "valid": target_text,
                    "high": (
                        selection.high.value_f
                        if selection.high.status == "numeric" else None
                    ),
                    "low": (
                        selection.low.value_f
                        if selection.low.status == "numeric" else None
                    ),
                    "high_time": None,
                    "low_time": None,
                    "product": ",".join(selection.selected_product_ids) or None,
                    "link": None,
                })
            upsert_labels(db, grid_id, rows)
        db.commit()
        with ThreadPoolExecutor(max_workers=config.download_workers) as pool:
            for target_date in map(date.fromisoformat, chunk.dates):
                planned: list[tuple[Location, tuple[str, ...]]] = []
                for location in config.locations:
                    target_text = target_date.isoformat()
                    selection = labels[(location.slug, target_text)]
                    kinds = tuple(
                        kind for kind in ("high", "low")
                        if getattr(selection, kind).status == "numeric"
                    )
                    grid_id = grid_ids[location.slug]
                    if not kinds:
                        db.execute(
                            "DELETE FROM primary_model_sources WHERE grid_id=? "
                            "AND target_date=?",
                            (grid_id, target_text),
                        )
                        db.execute(
                            "DELETE FROM primary_source_absences WHERE grid_id=? "
                            "AND target_date=?",
                            (grid_id, target_text),
                        )
                        record_sample_status(
                            db, grid_id, target_text, False,
                            failure_reason="authenticated_label_quarantine",
                        )
                        continue
                    recorded_absences = db.execute(
                        "SELECT COUNT(*) FROM primary_source_absences "
                        "WHERE grid_id=? AND target_date=?",
                        (grid_id, target_text),
                    ).fetchone()[0]
                    if recorded_absences:
                        # Absence evidence never short-circuits a resume: it is
                        # deleted and re-derived from a fresh run listing on
                        # every acquisition attempt.
                        db.execute(
                            "DELETE FROM primary_source_absences "
                            "WHERE grid_id=? AND target_date=?",
                            (grid_id, target_text),
                        )
                        planned.append((location, kinds))
                        continue
                    expected_components = 3 * len(kinds)
                    sample = db.execute(
                        "SELECT status,data_flag,model_component_count "
                        "FROM dataset_samples WHERE grid_id=? AND target_date=?",
                        (grid_id, target_text),
                    ).fetchone()
                    source_evidence = {
                        (str(row[0]), str(row[1])): row[2] for row in db.execute(
                            "SELECT target_kind,model,evidence_json "
                            "FROM primary_model_sources "
                            "WHERE grid_id=? AND target_date=?",
                            (grid_id, target_text),
                        )
                    }
                    expected_keys = {
                        (kind, model) for kind in kinds
                        for model in ("gfs", "rap", "hrrr")
                    }
                    db.execute(
                        "DELETE FROM primary_model_sources WHERE grid_id=? "
                        "AND target_date=? AND target_kind NOT IN (%s)"
                        % ",".join("?" * len(kinds)),
                        (grid_id, target_text, *kinds),
                    )
                    source_evidence = {
                        key: value for key, value in source_evidence.items()
                        if key[0] in kinds
                    }
                    metadata_complete = (
                        sample is not None and sample[0] == "complete"
                        and sample[1] == "OK"
                        and int(sample[2]) == expected_components
                        and set(source_evidence) == expected_keys
                    )
                    already_complete = metadata_complete and all(
                        _resume_primary_component_valid(
                            db, grid_id=grid_id, location=location,
                            target_date=target_date, kind=kind, model=model,
                            evidence_raw=source_evidence[(kind, model)],
                            archive=archive, model_client=model_client,
                        )
                        for kind, model in sorted(expected_keys)
                    )
                    if not already_complete:
                        for kind, model in sorted(expected_keys):
                            if (kind, model) not in source_evidence:
                                continue
                            if _resume_primary_component_valid(
                                db, grid_id=grid_id, location=location,
                                target_date=target_date, kind=kind, model=model,
                                evidence_raw=source_evidence[(kind, model)],
                                archive=archive, model_client=model_client,
                            ):
                                continue
                            cycle = next(
                                item for item in primary_bundle_for(target_date, kind).cycles
                                if item.model == model
                            )
                            prefix = "gfs3" if model == "gfs" else model
                            corrupt_path = (
                                archive / "bufkit" / f"{cycle.initialized_at:%Y%m%d%H}"
                                / model / f"{prefix}_{location.bufkit_station.lower()}.buf"
                            )
                            corrupt_path.unlink(missing_ok=True)
                            db.execute(
                                "DELETE FROM primary_model_sources WHERE grid_id=? "
                                "AND target_date=? AND target_kind=? AND model=?",
                                (grid_id, target_text, kind, model),
                            )
                        planned.append((location, kinds))
                db.commit()
                futures = {
                    pool.submit(
                        download_site_date, location, target_date, kinds,
                    ): (location, kinds)
                    for location, kinds in planned
                }
                for future in as_completed(futures):
                    location, kinds = futures[future]
                    grid_id = grid_ids[location.slug]
                    try:
                        payloads, absences = future.result()
                        for (
                            cycle, expected_filename, distance_km, path,
                            profiles, surfaces, evidence,
                        ) in payloads:
                            run_id = upsert_run(
                                db, cycle.model, cycle.initialized_at.isoformat(),
                                model_client.model_url(
                                    cycle.initialized_at, cycle.model,
                                ),
                            )
                            replace_profiles(
                                db, run_id, grid_id, profiles,
                                distance_km, str(path),
                            )
                            replace_surface_forecasts(
                                db, run_id, grid_id, surfaces,
                            )
                            _record_primary_model_source(db, grid_id, evidence)
                        for item in absences:
                            _record_primary_source_absence(db, grid_id, item)
                        for kind in sorted({
                            str(item["target_kind"]) for item in absences
                        }):
                            column = "high_f" if kind == "high" else "low_f"
                            db.execute(
                                f"UPDATE climate_labels SET {column}=NULL "
                                "WHERE grid_id=? AND valid_date=?",
                                (grid_id, target_date.isoformat()),
                            )
                        if payloads:
                            record_sample_status(
                                db, grid_id, target_date.isoformat(), True,
                                model_components=len(payloads),
                            )
                        else:
                            record_sample_status(
                                db, grid_id, target_date.isoformat(), False,
                                failure_reason=SOURCE_ABSENT_SAMPLE_REASON,
                            )
                        db.commit()
                    except (OSError, RuntimeError, ValueError) as error:
                        db.rollback()
                        record_sample_status(
                            db, grid_id, target_date.isoformat(), False,
                            failure_reason=str(error)[:1000],
                        )
                        db.commit()
    return database, label_records


def _primary_completeness(
    database: Path, config: StreamingPrimaryConfig, chunk: CoreChunk,
) -> dict[str, object]:
    expected = {
        (location.slug, target)
        for location in config.locations for target in chunk.dates
    }
    with sqlite3.connect(database) as db:
        _ensure_primary_tables(db)
        sample_rows = list(db.execute(
            "SELECT g.name,s.target_date,s.status,s.data_flag,s.failure_reason,"
            "s.model_component_count FROM dataset_samples s JOIN grids g "
            "ON g.id=s.grid_id",
        ))
        label_rows = list(db.execute(
            "SELECT g.name,l.target_date,l.target_kind,l.status,l.value_f,"
            "l.available_at,l.selector_policy_sha256,l.provenance_json "
            "FROM primary_label_status l JOIN grids g ON g.id=l.grid_id",
        ))
        source_rows = list(db.execute(
            "SELECT g.name,p.target_date,p.target_kind,p.model "
            "FROM primary_model_sources p JOIN grids g ON g.id=p.grid_id",
        ))
        absence_rows = list(db.execute(
            "SELECT g.name,a.target_date,a.target_kind,a.model,a.evidence_json "
            "FROM primary_source_absences a JOIN grids g ON g.id=a.grid_id",
        ))
    samples = {(str(row[0]), str(row[1])): row for row in sample_rows}
    labels = {
        (str(row[0]), str(row[1]), str(row[2])): row for row in label_rows
    }
    sources = {
        (str(row[0]), str(row[1]), str(row[2]), str(row[3]))
        for row in source_rows
    }
    absences: dict[tuple[str, str, str], list[tuple[str, str]]] = {}
    for row in absence_rows:
        absences.setdefault(
            (str(row[0]), str(row[1]), str(row[2])), [],
        ).append((str(row[3]), str(row[4])))
    locations_by_slug = {location.slug: location for location in config.locations}
    issues = []
    lane_audit = []
    evaluable_lanes = 0
    quarantined_lanes = 0
    source_absent_lanes = 0
    for key in sorted(expected):
        numeric_kinds = []
        site_date_source_absent = False
        for kind in ("high", "low"):
            lane = labels.get((key[0], key[1], kind))
            if lane is None:
                issues.append({
                    "site": key[0], "date": key[1], "kind": kind,
                    "reason": "missing authenticated label status",
                })
                continue
            status, value, available, policy_hash, provenance_raw = (
                str(lane[3]), lane[4], lane[5], str(lane[6]), str(lane[7])
            )
            try:
                provenance = json.loads(provenance_raw)
            except json.JSONDecodeError:
                provenance = None
            lane_issue = None
            lane_source_absent = False
            lane_absences = absences.get((key[0], key[1], kind), [])
            if (
                not isinstance(provenance, dict)
                or provenance.get("policy_sha256") != policy_hash
                or provenance.get("selector_schema_version")
                != SELECTOR_SCHEMA_VERSION
                or provenance.get("selector_policy_id") != SELECTOR_POLICY_ID
                or provenance.get("contract_policy_id") != CONTRACT_POLICY_ID
                or provenance.get("source_tier") != "NWS_CLI_proxy"
                or provenance.get("exchange_exact") is not False
            ):
                lane_issue = "label provenance/policy mismatch"
            elif status == "numeric":
                lane_value = provenance.get(kind, {}).get("value_f")
                lane_available = provenance.get(kind, {}).get("available_at")
                if (
                    type(value) not in {int, float}
                    or int(value) != value or int(value) != lane_value
                    or available != lane_available
                    or not isinstance(available, str)
                    or not _is_canonical_utc_z(available)
                ):
                    lane_issue = "numeric label value/availability mismatch"
                elif lane_absences:
                    try:
                        for model, evidence_raw in lane_absences:
                            absence = json.loads(evidence_raw)
                            if absence.get("model") != model:
                                raise ValueError("absence model differs")
                            _verify_source_absence_evidence(
                                absence,
                                location=locations_by_slug[key[0]],
                                target_date=key[1], kind=kind,
                                base_url=config.base_url,
                            )
                    except (
                        RuntimeError, ValueError, KeyError, json.JSONDecodeError,
                    ):
                        lane_issue = "source absence evidence differs"
                    else:
                        lane_source_absent = True
                        site_date_source_absent = True
                        source_absent_lanes += 1
                else:
                    numeric_kinds.append(kind)
                    evaluable_lanes += 1
            elif status not in {
                "absent", "missing", "conflict", "revision_conflict",
            } or value is not None:
                lane_issue = "unknown quarantine status/value"
            elif lane_absences:
                lane_issue = "source absence recorded for a non-numeric lane"
            else:
                quarantined_lanes += 1
            audit_entry = {
                "site": key[0], "date": key[1], "kind": kind,
                "status": status, "reason": lane_issue,
            }
            if lane_source_absent:
                audit_entry["source_absent"] = True
            lane_audit.append(audit_entry)
            if lane_issue:
                issues.append({
                    "site": key[0], "date": key[1], "kind": kind,
                    "reason": lane_issue,
                })
            expected_models = (
                {"gfs", "rap", "hrrr"}
                if status == "numeric" and not lane_source_absent
                else set()
            )
            actual_models = {
                model for site, target, source_kind, model in sources
                if (site, target, source_kind) == (key[0], key[1], kind)
            }
            if actual_models != expected_models:
                issues.append({
                    "site": key[0], "date": key[1], "kind": kind,
                    "reason": "model-source coverage differs from label status",
                })
        row = samples.get(key)
        expected_components = 3 * len(numeric_kinds)
        terminal_ok = (
            row is not None
            and (
                (
                    expected_components > 0 and row[2] == "complete"
                    and row[3] == "OK" and int(row[5]) == expected_components
                )
                or (
                    expected_components == 0 and row[2] == "incomplete"
                    and row[3] == "MISSING_DATA" and int(row[5]) == 0
                    and row[4] == (
                        SOURCE_ABSENT_SAMPLE_REASON
                        if site_date_source_absent
                        else "authenticated_label_quarantine"
                    )
                )
            )
        )
        if not terminal_ok:
            issues.append({
                "site": key[0], "date": key[1],
                "reason": "site-date sample status differs from sparse lane plan",
            })
    issue_site_dates = {
        (str(item["site"]), str(item["date"])) for item in issues
    }
    return {
        "expected_site_dates": len(expected),
        "complete_site_dates": len(expected) - len(issue_site_dates),
        "missing_site_dates": issues,
        "expected_lane_dates": 2 * len(expected),
        "evaluable_lane_dates": evaluable_lanes,
        "quarantined_lane_dates": quarantined_lanes,
        "source_absent_lane_dates": source_absent_lanes,
        "lane_status_audit": lane_audit,
        "required_model_components_per_evaluable_lane": 3,
        "historical_asos_considered": False,
        "ready": not issues,
    }


def _primary_source_absence_inventory(
    database: Path, config: StreamingPrimaryConfig, chunk: CoreChunk,
) -> tuple[list[dict[str, object]], str]:
    """Export verified per-cycle absence evidence before transient cleanup."""

    with sqlite3.connect(database) as db:
        _ensure_primary_tables(db)
        rows = list(db.execute(
            "SELECT g.name,a.target_date,a.target_kind,a.model,a.initialized_at,"
            "a.evidence_json FROM primary_source_absences a "
            "JOIN grids g ON g.id=a.grid_id "
            "ORDER BY g.name,a.target_date,a.target_kind,a.model"
        ))
        numeric_lanes = {
            (str(site), str(target), str(kind))
            for site, target, kind in db.execute(
                "SELECT g.name,l.target_date,l.target_kind "
                "FROM primary_label_status l JOIN grids g ON g.id=l.grid_id "
                "WHERE l.status='numeric'"
            )
        }
    locations_by_slug = {location.slug: location for location in config.locations}
    chunk_dates = set(chunk.dates)
    records: list[dict[str, object]] = []
    for site, target_date, kind, model, initialized_at, evidence_raw in rows:
        location = locations_by_slug.get(str(site))
        if location is None or str(target_date) not in chunk_dates:
            raise RuntimeError(
                f"source absence is outside the chunk contract: "
                f"{site}/{target_date}"
            )
        if (str(site), str(target_date), str(kind)) not in numeric_lanes:
            raise RuntimeError(
                f"source absence recorded for a non-numeric lane: "
                f"{site}/{target_date}/{kind}"
            )
        try:
            record = json.loads(str(evidence_raw))
        except json.JSONDecodeError as error:
            raise RuntimeError(
                "source absence evidence is malformed"
            ) from error
        if (
            record.get("model") != str(model)
            or record.get("initialized_at") != str(initialized_at)
        ):
            raise RuntimeError(
                f"source absence row/evidence identity differs: "
                f"{site}/{target_date}/{kind}/{model}"
            )
        _verify_source_absence_evidence(
            record, location=location, target_date=str(target_date),
            kind=str(kind), base_url=config.base_url,
        )
        records.append(record)
    return records, hashlib.sha256(_canonical(records)).hexdigest()


def _primary_model_source_inventory(
    database: Path, config: StreamingPrimaryConfig, chunk: CoreChunk,
) -> tuple[list[dict[str, object]], str]:
    """Export exact BUFKIT source/station evidence before transient cleanup."""

    with sqlite3.connect(database) as db:
        _ensure_primary_tables(db)
        rows = list(db.execute(
            "SELECT g.name,p.evidence_json FROM primary_model_sources p "
            "JOIN grids g ON g.id=p.grid_id ORDER BY g.name,p.target_date," 
            "p.target_kind,p.model"
        ))
        numeric_lanes = {
            (str(site), str(target), str(kind))
            for site, target, kind in db.execute(
                "SELECT g.name,l.target_date,l.target_kind "
                "FROM primary_label_status l JOIN grids g ON g.id=l.grid_id "
                "WHERE l.status='numeric'"
            )
        } - {
            (str(site), str(target), str(kind))
            for site, target, kind in db.execute(
                "SELECT DISTINCT g.name,a.target_date,a.target_kind "
                "FROM primary_source_absences a JOIN grids g ON g.id=a.grid_id"
            )
        }
    records: list[dict[str, object]] = []
    found: dict[tuple[str, str, str, str], dict[str, object]] = {}
    for site, raw in rows:
        try:
            record = json.loads(str(raw))
        except (TypeError, json.JSONDecodeError) as error:
            raise RuntimeError("primary model source evidence is malformed") from error
        key = (
            str(site), str(record.get("target_date")),
            str(record.get("target_kind")), str(record.get("model")),
        )
        if key in found or record.get("site") != site:
            raise RuntimeError("primary model source evidence is duplicated/misbound")
        found[key] = record
    expected: dict[tuple[str, str, str, str], tuple[Location, object, int]] = {}
    for location in config.locations:
        for target_text in chunk.dates:
            target = date.fromisoformat(target_text)
            for kind in ("high", "low"):
                if (location.slug, target_text, kind) not in numeric_lanes:
                    continue
                for cycle in primary_bundle_for(target, kind).cycles:
                    key = (location.slug, target_text, kind, cycle.model)
                    expected[key] = (
                        location, cycle,
                        _required_model_lead(
                            location, target, kind, cycle.initialized_at,
                        ),
                    )
    if set(found) != set(expected):
        missing = sorted(set(expected) - set(found))
        extra = sorted(set(found) - set(expected))
        raise RuntimeError(
            f"primary model source inventory differs; missing={missing[:3]} "
            f"extra={extra[:3]}"
        )
    for key in sorted(expected):
        record = found[key]
        location, cycle, required = expected[key]
        prefix = "gfs3" if cycle.model == "gfs" else cycle.model
        expected_filename = f"{prefix}_{location.bufkit_station.lower()}.buf"
        raw_path = Path(str(record.get("raw_path", "")))
        expected_parse = 36 if cycle.model == "hrrr" else required
        if (
            record.get("schema_version") != "streaming_primary_model_source_v2"
            or record.get("initialized_at") != cycle.initialized_at.isoformat()
            or record.get("expected_filename") != expected_filename
            or record.get("required_last_in_window_lead") != required
            or record.get("parsed_last_lead") != expected_parse
            or int(record.get("profile_count", -1)) != expected_parse + 1
            or int(record.get("surface_count", -1)) != expected_parse + 1
            or not raw_path.is_file()
            or raw_path.stat().st_size != int(record.get("raw_byte_count", -1))
            or sha256_file(raw_path) != record.get("raw_sha256")
            or record.get("station_number") in {None, ""}
            or not -90.0 <= float(record.get("actual_latitude", float("inf"))) <= 90.0
            or not -180.0 <= float(record.get("actual_longitude", float("inf"))) <= 180.0
            or not np.isfinite(float(record.get("actual_elevation_m", float("nan"))))
            or float(record.get("distance_km", float("inf")))
            > float(PRIMARY_STATION_POLICY["maximum_coordinate_distance_km"])
            or float(record.get("elevation_difference_m", float("inf")))
            > float(PRIMARY_STATION_POLICY["maximum_elevation_difference_m"])
        ):
            raise RuntimeError(f"primary model source evidence differs: {key}")
        present = record.get("header_station_id_present")
        if not isinstance(present, bool) or (
            present
            and str(record.get("header_station_id", "")).upper()
            != location.bufkit_station.upper()
        ) or (
            not present
            and str(record.get("station_id_inferred_from_exact_filename", "")).upper()
            != location.bufkit_station.upper()
        ):
            raise RuntimeError(f"primary station-ID provenance differs: {key}")
        records.append(record)
    return records, hashlib.sha256(_canonical(records)).hexdigest()


def _primary_label_inventory(
    database: Path, config: StreamingPrimaryConfig, chunk: CoreChunk,
) -> tuple[list[dict[str, object]], str]:
    """Persist exact lane label/quarantine provenance past transient cleanup."""

    with sqlite3.connect(database) as db:
        _ensure_primary_tables(db)
        rows = list(db.execute(
            "SELECT g.name,l.target_date,l.target_kind,l.status,l.value_f,"
            "l.available_at,l.selector_policy_sha256,l.provenance_json "
            "FROM primary_label_status l JOIN grids g ON g.id=l.grid_id "
            "ORDER BY g.name,l.target_date,l.target_kind"
        ))
    expected = {
        (location.slug, target, kind)
        for location in config.locations for target in chunk.dates
        for kind in ("high", "low")
    }
    records = []
    found = set()
    for site, target, kind, status, value, available, policy_hash, raw in rows:
        key = (str(site), str(target), str(kind))
        if key not in expected:
            continue
        if key in found:
            raise RuntimeError(f"duplicate primary label provenance: {key}")
        found.add(key)
        try:
            provenance = json.loads(str(raw))
        except json.JSONDecodeError as error:
            raise RuntimeError("primary label provenance is malformed") from error
        if (
            not isinstance(provenance, dict)
            or provenance.get("location") != key[0]
            or provenance.get("target_date") != key[1]
            or provenance.get("policy_sha256") != str(policy_hash)
            or provenance.get("selector_schema_version")
            != SELECTOR_SCHEMA_VERSION
            or provenance.get("selector_policy_id") != SELECTOR_POLICY_ID
            or provenance.get("contract_policy_id") != CONTRACT_POLICY_ID
            or provenance.get("source_tier") != "NWS_CLI_proxy"
            or provenance.get("exchange_exact") is not False
            or provenance.get(key[2], {}).get("status") != str(status)
            or provenance.get(key[2], {}).get("available_at") != available
        ):
            raise RuntimeError(f"primary label provenance identity differs: {key}")
        records.append({
            "site": key[0], "target_date": key[1], "target_kind": key[2],
            "status": str(status),
            "value_f": None if value is None else int(value),
            "available_at": available,
            "selector_policy_sha256": str(policy_hash),
            "source_tier": "NWS_CLI_proxy", "exchange_exact": False,
            "provenance": provenance,
        })
    if found != expected:
        raise RuntimeError(
            f"primary label inventory differs; missing={sorted(expected - found)[:3]}"
        )
    return records, hashlib.sha256(_canonical(records)).hexdigest()


def _write_shard(
    path: Path,
    *,
    site: str,
    kind: str,
    chunk: CoreChunk,
    dataset,
    raw_inventory_sha256: str,
    config_identity_hash: str,
    corpus_policy: Mapping[str, object],
    expected_dates: Sequence[str],
    label_available_at: Sequence[str],
) -> dict[str, object]:
    dates = np.asarray(dataset.dates, dtype="U10")
    sequence = np.asarray(dataset.sequence, dtype=np.float32)
    target = np.asarray(dataset.target, dtype=np.float32)
    baseline = np.asarray(dataset.baseline, dtype=np.float32)
    names = np.asarray(dataset.feature_names, dtype=str)
    availability = np.asarray(label_available_at, dtype="U20")
    if tuple(names.tolist()) != PRIMARY_FEATURE_NAMES:
        raise ValueError("primary shard feature names differ from exact allowlist")
    if (
        not len(dates) or sequence.ndim != 3 or len(sequence) != len(dates)
        or len(target) != len(dates) or len(baseline) != len(dates)
        or dates.tolist() != list(expected_dates)
        or not set(dates.tolist()).issubset(set(chunk.dates))
        or len(availability) != len(dates)
        or not all(_is_canonical_utc_z(str(value)) for value in availability)
        or not np.all(np.isfinite(target))
        or not np.all(np.isfinite(baseline))
    ):
        raise ValueError(f"invalid primary compact tensor: {site}/{kind}")
    validate_primary_tensor_structure(
        site=site, kind=kind, dates=dates.tolist(), sequence=sequence,
        feature_names=names.tolist(),
    )
    feature_hash = hashlib.sha256(_canonical({
        "feature_names": names.tolist(),
        "sample_tail_shape": list(sequence.shape[1:]),
        "base_schema_version": PRIMARY_SITE_SCHEMA_VERSION,
    })).hexdigest()
    corpus_policy_hash = hashlib.sha256(_canonical(corpus_policy)).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(
        temporary,
        schema_version=np.asarray(SHARD_SCHEMA_VERSION),
        base_schema_version=np.asarray(PRIMARY_SITE_SCHEMA_VERSION),
        config_identity_hash=np.asarray(config_identity_hash),
        primary_corpus_policy_json=np.asarray(
            json.dumps(corpus_policy, sort_keys=True)
        ),
        primary_corpus_policy_sha256=np.asarray(corpus_policy_hash),
        chunk_id=np.asarray(chunk.chunk_id), site=np.asarray(site),
        kind=np.asarray(kind), dates=dates, sequence=sequence, target=target,
        baseline=baseline, label_available_at=availability, feature_names=names,
        label_source_tier=np.asarray("NWS_CLI_proxy"),
        label_exchange_exact=np.asarray(False),
        feature_schema_sha256=np.asarray(feature_hash),
        raw_inventory_sha256=np.asarray(raw_inventory_sha256),
    )
    with temporary.open("rb") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    record = {
        "path": str(path), "byte_count": path.stat().st_size,
        "sha256": sha256_file(path), "site": site, "kind": kind,
        "samples": len(dates), "first_date": str(dates[0]),
        "last_date": str(dates[-1]), "dates": dates.tolist(),
        "label_available_at": availability.tolist(),
        "feature_schema_sha256": feature_hash,
        "raw_inventory_sha256": raw_inventory_sha256,
        "chunk_id": chunk.chunk_id,
        "primary_corpus_policy_sha256": corpus_policy_hash,
        "label_source_tier": "NWS_CLI_proxy",
        "label_exchange_exact": False,
    }
    verify_shard(
        record, expected_identity_hash=config_identity_hash,
        expected_corpus_policy=corpus_policy,
        expected_chunk_id=chunk.chunk_id,
    )
    return record


def verify_shard(
    record: Mapping[str, object], *, expected_identity_hash: str,
    expected_corpus_policy: Mapping[str, object],
    expected_chunk_id: str,
) -> dict[str, object]:
    path = Path(str(record["path"]))
    if (
        not path.is_file() or path.stat().st_size != int(record["byte_count"])
        or sha256_file(path) != record["sha256"]
    ):
        raise RuntimeError(f"primary shard checksum/size mismatch: {path}")
    with np.load(path, allow_pickle=False) as values:
        names = values["feature_names"].tolist()
        dates = values["dates"].tolist()
        sequence = values["sequence"]
        target = values["target"]
        baseline = values["baseline"]
        availability = values["label_available_at"].tolist()
        feature_hash = hashlib.sha256(_canonical({
            "feature_names": list(map(str, names)),
            "sample_tail_shape": list(sequence.shape[1:]),
            "base_schema_version": PRIMARY_SITE_SCHEMA_VERSION,
        })).hexdigest()
        corpus_policy_hash = hashlib.sha256(
            _canonical(expected_corpus_policy)
        ).hexdigest()
        if (
            str(values["schema_version"]) != SHARD_SCHEMA_VERSION
            or str(values["base_schema_version"]) != PRIMARY_SITE_SCHEMA_VERSION
            or str(values["config_identity_hash"]) != expected_identity_hash
            or json.loads(str(values["primary_corpus_policy_json"]))
            != expected_corpus_policy
            or str(values["primary_corpus_policy_sha256"])
            != corpus_policy_hash
            or record.get("primary_corpus_policy_sha256") != corpus_policy_hash
            or str(values["label_source_tier"]) != "NWS_CLI_proxy"
            or bool(values["label_exchange_exact"]) is not False
            or record.get("label_source_tier") != "NWS_CLI_proxy"
            or record.get("label_exchange_exact") is not False
            or str(values["chunk_id"]) != expected_chunk_id
            or str(record.get("chunk_id")) != expected_chunk_id
            or tuple(map(str, names)) != PRIMARY_FEATURE_NAMES
            or (str(values["site"]), str(values["kind"]))
            != (str(record["site"]), str(record["kind"]))
            or str(values["raw_inventory_sha256"])
            != str(record["raw_inventory_sha256"])
            or not np.all(np.isfinite(values["target"]))
            or not np.all(np.isfinite(values["baseline"]))
            or sequence.ndim != 3
            or len(dates) != int(record["samples"])
            or len(sequence) != len(target) or len(target) != len(baseline)
            or len(availability) != len(dates)
            or not all(_is_canonical_utc_z(str(value)) for value in availability)
            or dates != sorted(dates) or len(set(dates)) != len(dates)
            or not dates
            or dates[0] != record["first_date"]
            or dates[-1] != record["last_date"]
            or dates != list(record.get("dates", ()))
            or availability != list(record.get("label_available_at", ()))
            or feature_hash != str(values["feature_schema_sha256"])
            or feature_hash != record["feature_schema_sha256"]
        ):
            raise RuntimeError(f"primary shard identity/content mismatch: {path}")
        try:
            validate_primary_tensor_structure(
                site=str(values["site"]), kind=str(values["kind"]),
                dates=list(map(str, dates)), sequence=sequence,
                feature_names=list(map(str, names)),
            )
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"primary shard structural tensor mismatch: {path}"
            ) from error
    return {"verified": True, "path": str(path)}


def verify_completed_chunk(
    entry: Mapping[str, object], *, expected_identity_hash: str,
    expected_corpus_policy: Mapping[str, object],
    expected_chunk: CoreChunk,
    expected_sites: Sequence[str],
) -> dict[str, object]:
    path = Path(str(entry["manifest_path"]))
    if (
        not path.is_file() or path.stat().st_size != int(entry["manifest_bytes"])
        or sha256_file(path) != entry["manifest_sha256"]
    ):
        raise RuntimeError(f"primary chunk checksum/size mismatch: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    corpus_policy_hash = hashlib.sha256(
        _canonical(expected_corpus_policy)
    ).hexdigest()
    if (
        payload.get("schema_version") != CHUNK_SCHEMA_VERSION
        or payload.get("config_identity_hash") != expected_identity_hash
        or payload.get("primary_corpus_policy") != expected_corpus_policy
        or payload.get("primary_corpus_policy_sha256") != corpus_policy_hash
        or payload.get("label_source_tier") != "NWS_CLI_proxy"
        or payload.get("label_exchange_exact") is not False
        or payload.get("chunk_id") != expected_chunk.chunk_id
        or payload.get("start") != expected_chunk.start.isoformat()
        or payload.get("end") != expected_chunk.end.isoformat()
        or entry.get("start") != expected_chunk.start.isoformat()
        or entry.get("end") != expected_chunk.end.isoformat()
        or not payload.get("completeness", {}).get("ready")
        or payload.get("completeness", {}).get("historical_asos_considered") is not False
    ):
        raise RuntimeError(f"primary chunk identity/readiness mismatch: {path}")
    query_window_id, selected_labels = _verify_label_cache_records(
        payload.get("label_cache"), expected_sites=expected_sites,
        expected_chunk=expected_chunk, corpus_policy=expected_corpus_policy,
        output_root=path.parent.parent,
    )
    label_inventory = payload.get("label_inventory")
    if (
        not isinstance(label_inventory, list)
        or hashlib.sha256(_canonical(label_inventory)).hexdigest()
        != payload.get("label_inventory_sha256")
    ):
        raise RuntimeError(f"primary label provenance mismatch: {path}")
    expected_label_keys = {
        (site, target, kind) for site in expected_sites
        for target in expected_chunk.dates for kind in ("high", "low")
    }
    label_by_key: dict[tuple[str, str, str], Mapping[str, object]] = {}
    for record in label_inventory:
        if not isinstance(record, dict):
            raise RuntimeError(f"primary label record is malformed: {path}")
        key = tuple(str(record.get(name)) for name in (
            "site", "target_date", "target_kind",
        ))
        provenance = record.get("provenance")
        status = str(record.get("status"))
        expected_selection = selected_labels.get((key[0], key[1]))
        expected_provenance = (
            None if expected_selection is None else expected_selection.as_dict()
        )
        if (
            key in label_by_key or not isinstance(provenance, dict)
            or provenance != expected_provenance
            or provenance.get("location") != key[0]
            or provenance.get("target_date") != key[1]
            or provenance.get(key[2], {}).get("status") != status
            or provenance.get("selector_schema_version")
            != SELECTOR_SCHEMA_VERSION
            or provenance.get("selector_policy_id") != SELECTOR_POLICY_ID
            or provenance.get("contract_policy_id") != CONTRACT_POLICY_ID
            or provenance.get("source_tier") != "NWS_CLI_proxy"
            or provenance.get("exchange_exact") is not False
            or provenance.get("policy_sha256")
            != record.get("selector_policy_sha256")
            or provenance.get("query_window_id") != query_window_id
            or provenance.get("query_window_sha256") != hashlib.sha256(
                query_window_id.encode("utf-8")
            ).hexdigest()
            or status not in {
                "numeric", "absent", "missing", "conflict", "revision_conflict",
            }
        ):
            raise RuntimeError(f"primary compact label identity differs: {key}")
        if status == "numeric":
            if (
                type(record.get("value_f")) is not int
                or not _is_canonical_utc_z(str(record.get("available_at")))
                or provenance.get(key[2], {}).get("value_f")
                != record.get("value_f")
                or provenance.get(key[2], {}).get("available_at")
                != record.get("available_at")
            ):
                raise RuntimeError(f"primary numeric label differs: {key}")
        elif record.get("value_f") is not None:
            raise RuntimeError(f"primary quarantine label has a value: {key}")
        label_by_key[key] = record
    if set(label_by_key) != expected_label_keys:
        raise RuntimeError(f"primary label lane coverage mismatch: {path}")
    numeric_dates_by_lane = {
        (site, kind): [
            target for candidate_site, target, candidate_kind in sorted(label_by_key)
            if (candidate_site, candidate_kind) == (site, kind)
            and label_by_key[(candidate_site, target, candidate_kind)]["status"]
            == "numeric"
        ]
        for site in expected_sites for kind in ("high", "low")
    }
    source_absences = payload.get("source_absences")
    if (
        not isinstance(source_absences, list)
        or hashlib.sha256(_canonical(source_absences)).hexdigest()
        != payload.get("source_absences_sha256")
    ):
        raise RuntimeError(f"primary source-absence provenance mismatch: {path}")
    expected_date_set = set(expected_chunk.dates)
    absent_lane_dates: set[tuple[str, str, str]] = set()
    absence_keys: set[tuple[str, str, str, str]] = set()
    for record in source_absences:
        if not isinstance(record, dict):
            raise RuntimeError(
                f"primary source-absence record is malformed: {path}"
            )
        key = tuple(str(record.get(name)) for name in (
            "site", "target_date", "target_kind", "model",
        ))
        if key in absence_keys:
            raise RuntimeError(
                f"primary source-absence record is duplicated: {path}"
            )
        absence_keys.add(key)
        if key[0] not in expected_sites or key[1] not in expected_date_set:
            raise RuntimeError(
                f"primary source-absence outside the chunk contract: {path}"
            )
        if label_by_key[(key[0], key[1], key[2])]["status"] != "numeric":
            raise RuntimeError(
                f"primary source-absence on a non-numeric lane: {path}"
            )
        _verify_source_absence_evidence(
            record, location=LOCATIONS[key[0]], target_date=key[1],
            kind=key[2],
            base_url=str(expected_corpus_policy["model_archive_base_url"]),
        )
        absent_lane_dates.add((key[0], key[1], key[2]))
    sparse_dates_by_lane = {
        lane: [
            target for target in dates
            if (lane[0], target, lane[1]) not in absent_lane_dates
        ]
        for lane, dates in numeric_dates_by_lane.items()
    }
    model_sources = payload.get("model_sources")
    if (
        not isinstance(model_sources, list)
        or hashlib.sha256(_canonical(model_sources)).hexdigest()
        != payload.get("model_sources_sha256")
    ):
        raise RuntimeError(f"primary model-source provenance mismatch: {path}")
    expected_source_keys: dict[
        tuple[str, str, str, str], tuple[Location, object, int]
    ] = {}
    for site in expected_sites:
        location = LOCATIONS[site]
        for target_text in expected_chunk.dates:
            target = date.fromisoformat(target_text)
            for kind in ("high", "low"):
                if label_by_key[(site, target_text, kind)]["status"] != "numeric":
                    continue
                if (site, target_text, kind) in absent_lane_dates:
                    continue
                for cycle in primary_bundle_for(target, kind).cycles:
                    expected_source_keys[(site, target_text, kind, cycle.model)] = (
                        location, cycle, _required_model_lead(
                            location, target, kind, cycle.initialized_at,
                        ),
                    )
    source_by_key: dict[tuple[str, str, str, str], Mapping[str, object]] = {}
    for record in model_sources:
        if not isinstance(record, dict):
            raise RuntimeError(f"primary model-source record is malformed: {path}")
        key = tuple(str(record.get(name)) for name in (
            "site", "target_date", "target_kind", "model",
        ))
        if len(key) != 4 or key in source_by_key:
            raise RuntimeError(f"primary model-source record is duplicated: {path}")
        source_by_key[key] = record
    if set(source_by_key) != set(expected_source_keys):
        raise RuntimeError(f"primary model-source lane coverage mismatch: {path}")
    for key, (location, cycle, required) in expected_source_keys.items():
        record = source_by_key[key]
        parsed = 36 if cycle.model == "hrrr" else required
        prefix = "gfs3" if cycle.model == "gfs" else cycle.model
        filename = f"{prefix}_{location.bufkit_station.lower()}.buf"
        expected_times = [
            (cycle.initialized_at + timedelta(hours=lead)).isoformat()
            for lead in range(parsed + 1)
        ]
        expected_source_url = (
            ArchiveClient(
                str(expected_corpus_policy["model_archive_base_url"]), 1,
            ).model_url(cycle.initialized_at, cycle.model) + filename
        )
        try:
            actual_latitude = float(record.get("actual_latitude"))
            actual_longitude = float(record.get("actual_longitude"))
            actual_elevation = float(record.get("actual_elevation_m"))
            recorded_distance = float(record.get("distance_km"))
            recorded_elevation_difference = float(
                record.get("elevation_difference_m")
            )
        except (TypeError, ValueError) as error:
            raise RuntimeError(
                f"primary compact station geometry is malformed: {key}"
            ) from error
        expected_distance = haversine_km(
            location.latitude, location.longitude,
            actual_latitude, actual_longitude,
        )
        expected_elevation_difference = abs(
            actual_elevation - location.elevation_m
        )
        if (
            record.get("schema_version") != "streaming_primary_model_source_v2"
            or record.get("initialized_at") != cycle.initialized_at.isoformat()
            or record.get("expected_filename") != filename
            or record.get("source_url") != expected_source_url
            or record.get("required_last_in_window_lead") != required
            or record.get("parsed_last_lead") != parsed
            or record.get("profile_leads") != list(range(parsed + 1))
            or record.get("surface_valid_times") != expected_times
            or not isinstance(record.get("raw_byte_count"), int)
            or int(record["raw_byte_count"]) <= 0
            or not isinstance(record.get("raw_sha256"), str)
            or len(str(record["raw_sha256"])) != 64
            or record.get("station_number") in {None, ""}
            or record.get("requested_latitude") != location.latitude
            or record.get("requested_longitude") != location.longitude
            or record.get("requested_elevation_m") != location.elevation_m
            or not -90.0 <= actual_latitude <= 90.0
            or not -180.0 <= actual_longitude <= 180.0
            or not all(np.isfinite(value) for value in (
                actual_latitude, actual_longitude, actual_elevation,
                recorded_distance, recorded_elevation_difference,
            ))
            or abs(recorded_distance - expected_distance) > 1e-6
            or abs(
                recorded_elevation_difference - expected_elevation_difference
            ) > 1e-6
            or recorded_distance
            > float(PRIMARY_STATION_POLICY["maximum_coordinate_distance_km"])
            or recorded_elevation_difference
            > float(PRIMARY_STATION_POLICY["maximum_elevation_difference_m"])
        ):
            raise RuntimeError(f"primary compact model-source identity differs: {key}")
        present = record.get("header_station_id_present")
        if not isinstance(present, bool) or (
            present and str(record.get("header_station_id", "")).upper()
            != location.bufkit_station.upper()
        ) or (
            not present
            and str(record.get("station_id_inferred_from_exact_filename", "")).upper()
            != location.bufkit_station.upper()
        ):
            raise RuntimeError(f"primary compact station provenance differs: {key}")
    sites = tuple(map(str, payload.get("sites", ())))
    expected_lanes = {
        lane for lane, dates in sparse_dates_by_lane.items() if dates
    }
    actual_lanes = [
        (str(record.get("site")), str(record.get("kind")))
        for record in payload.get("shards", ())
    ]
    if (
        sites != tuple(expected_sites)
        or len(actual_lanes) != len(set(actual_lanes))
        or set(actual_lanes) != expected_lanes
    ):
        raise RuntimeError(f"primary chunk lane coverage mismatch: {path}")
    for record in payload.get("shards", ()):
        verify_shard(
            record, expected_identity_hash=expected_identity_hash,
            expected_corpus_policy=expected_corpus_policy,
            expected_chunk_id=expected_chunk.chunk_id,
        )
        lane = (str(record["site"]), str(record["kind"]))
        if list(record.get("dates", ())) != sparse_dates_by_lane[lane]:
            raise RuntimeError(f"primary sparse shard dates differ: {lane}")
        expected_availability = [
            str(label_by_key[(lane[0], target, lane[1])]["available_at"])
            for target in sparse_dates_by_lane[lane]
        ]
        if list(record.get("label_available_at", ())) != expected_availability:
            raise RuntimeError(f"primary sparse shard availability differs: {lane}")
    return payload


def build_streaming_primary(
    config: StreamingPrimaryConfig, *, progress=None,
) -> dict[str, object]:
    progress = progress or (lambda _message: None)
    config.output_root.mkdir(parents=True, exist_ok=True)
    config.transient_root.mkdir(parents=True, exist_ok=True)
    manifest = _load_or_create_manifest(config)
    manifest["status"] = "running"
    _save_manifest(config, manifest)
    selected = config.chunks()[:config.max_chunks] if config.max_chunks else config.chunks()
    for index, chunk in enumerate(selected, 1):
        progress(f"[primary-chunk] {chunk.chunk_id} ({index}/{len(selected)})")
        chunk_root = config.transient_root / chunk.chunk_id
        existing = manifest["chunks"].get(chunk.chunk_id)
        if existing and existing.get("status") in {"verified", "cleaned"}:
            verify_completed_chunk(
                existing, expected_identity_hash=config.identity_hash,
                expected_corpus_policy=config.corpus_policy(),
                expected_chunk=chunk,
                expected_sites=tuple(item.slug for item in config.locations),
            )
            if not config.keep_transient:
                safe_cleanup_transient(
                    chunk_root, config.transient_root,
                    identity_hash=config.identity_hash, chunk_id=chunk.chunk_id,
                )
            existing["status"] = "verified" if config.keep_transient else "cleaned"
            _save_manifest(config, manifest)
            progress(f"[primary-skip] {chunk.chunk_id}: checksum-verified")
            continue
        _write_marker(chunk_root, config, chunk)
        manifest["chunks"][chunk.chunk_id] = {
            "status": "running", "start": chunk.start.isoformat(),
            "end": chunk.end.isoformat(), "transient_root": str(chunk_root),
            "started_at": datetime.now(UTC).isoformat(),
        }
        _save_manifest(config, manifest)
        try:
            manifest["chunks"][chunk.chunk_id]["storage_guard"] = _require_storage(
                config, chunk,
            )
            _save_manifest(config, manifest)
            database, label_records = _acquire_primary_chunk(config, chunk, chunk_root)
            completeness = _primary_completeness(database, config, chunk)
            retry_audit = []
            for attempt in range(1, config.retry_incomplete_attempts + 1):
                if completeness["ready"]:
                    break
                delay = min(
                    30.0, config.retry_backoff_seconds * (2 ** (attempt - 1)),
                )
                progress(
                    f"[primary-retry] {chunk.chunk_id} attempt {attempt}/"
                    f"{config.retry_incomplete_attempts} after {delay:g}s"
                )
                if delay:
                    time.sleep(delay)
                before = list(completeness["missing_site_dates"])
                database, label_records = _acquire_primary_chunk(
                    config, chunk, chunk_root,
                )
                completeness = _primary_completeness(database, config, chunk)
                retry_audit.append({
                    "attempt": attempt,
                    "delay_seconds": delay,
                    "missing_before": before,
                    "missing_after": list(completeness["missing_site_dates"]),
                })
            if not completeness["ready"]:
                raise RuntimeError(
                    f"{chunk.chunk_id} has {len(completeness['missing_site_dates'])} "
                    "incomplete primary site-dates"
                )
            model_sources, model_sources_hash = _primary_model_source_inventory(
                database, config, chunk,
            )
            source_absences, source_absences_hash = (
                _primary_source_absence_inventory(database, config, chunk)
            )
            absent_dates_by_lane: dict[tuple[str, str], set[str]] = {}
            for absence_record in source_absences:
                absent_dates_by_lane.setdefault(
                    (
                        str(absence_record["site"]),
                        str(absence_record["target_kind"]),
                    ),
                    set(),
                ).add(str(absence_record["target_date"]))
            label_inventory, label_inventory_hash = _primary_label_inventory(
                database, config, chunk,
            )
            _quiesce_sqlite(database)
            raw_files, raw_hash = _raw_inventory(chunk_root)
            forbidden = [
                item["path"] for item in raw_files
                if "observation" in item["path"].lower()
                or "asos" in item["path"].lower()
            ]
            if forbidden:
                raise RuntimeError(
                    "primary raw inventory contains forbidden ASOS/observation paths: "
                    + ", ".join(forbidden[:10])
                )
            lane_plan = []
            for location in config.locations:
                for kind in ("high", "low"):
                    absent_dates = absent_dates_by_lane.get(
                        (location.slug, kind), set(),
                    )
                    lane_records = [
                        item for item in label_inventory
                        if item["site"] == location.slug
                        and item["target_kind"] == kind
                        and item["status"] == "numeric"
                        and str(item["target_date"]) not in absent_dates
                    ]
                    expected_dates = [
                        str(item["target_date"]) for item in lane_records
                    ]
                    if not expected_dates:
                        progress(
                            f"[primary-quarantine] {location.slug}/{kind}: "
                            "no evaluable dates in chunk"
                        )
                        continue
                    lane_plan.append({
                        "database": str(database),
                        "site": location.slug,
                        "kind": kind,
                        "shard_path": str(
                            config.output_root / "shards" / location.slug
                            / kind / f"{chunk.chunk_id}.npz"
                        ),
                        "chunk": chunk,
                        "raw_inventory_sha256": raw_hash,
                        "config_identity_hash": config.identity_hash,
                        "corpus_policy": config.corpus_policy(),
                        "expected_dates": expected_dates,
                        "label_available_at": [
                            str(item["available_at"]) for item in lane_records
                        ],
                    })
            if config.compact_workers > 1 and len(lane_plan) > 1:
                from concurrent.futures import ProcessPoolExecutor
                with ProcessPoolExecutor(
                    max_workers=min(config.compact_workers, len(lane_plan)),
                ) as compact_pool:
                    # Ordered map keeps the manifest's shard order identical
                    # to the serial path.
                    shards = []
                    for payload, record in zip(
                        lane_plan,
                        compact_pool.map(_compact_lane_task, lane_plan),
                    ):
                        progress(
                            f"[primary-compact] {payload['site']}/{payload['kind']}"
                        )
                        shards.append(record)
            else:
                shards = []
                for payload in lane_plan:
                    progress(
                        f"[primary-compact] {payload['site']}/{payload['kind']}"
                    )
                    shards.append(_compact_lane_task(payload))
            _quiesce_sqlite(database)
            after_files, after_hash = _raw_inventory(chunk_root)
            if after_files != raw_files or after_hash != raw_hash:
                raise RuntimeError("primary transient changed during compaction")
            payload = {
                "schema_version": CHUNK_SCHEMA_VERSION,
                "config_identity_hash": config.identity_hash,
                "primary_corpus_policy": config.corpus_policy(),
                "primary_corpus_policy_sha256": hashlib.sha256(
                    _canonical(config.corpus_policy())
                ).hexdigest(),
                "label_source_tier": "NWS_CLI_proxy",
                "label_exchange_exact": False,
                "sites": [location.slug for location in config.locations],
                "chunk_id": chunk.chunk_id, "start": chunk.start.isoformat(),
                "end": chunk.end.isoformat(),
                "created_at": datetime.now(UTC).isoformat(),
                "completeness": completeness,
                "incomplete_retry": retry_audit,
                "raw_inventory": raw_files,
                "raw_inventory_sha256": raw_hash,
                "model_sources": model_sources,
                "model_sources_sha256": model_sources_hash,
                "source_absences": source_absences,
                "source_absences_sha256": source_absences_hash,
                "label_inventory": label_inventory,
                "label_inventory_sha256": label_inventory_hash,
                "label_cache": label_records,
                "shards": shards,
            }
            chunk_path = config.output_root / "chunks" / f"{chunk.chunk_id}.json"
            _atomic_json(chunk_path, payload)
            entry = {
                "status": "verified", "start": chunk.start.isoformat(),
                "end": chunk.end.isoformat(), "manifest_path": str(chunk_path),
                "manifest_bytes": chunk_path.stat().st_size,
                "manifest_sha256": sha256_file(chunk_path),
                "shards": len(shards),
                "samples": sum(int(item["samples"]) for item in shards),
                "transient_root": str(chunk_root),
                "verified_at": datetime.now(UTC).isoformat(),
            }
            verify_completed_chunk(
                entry, expected_identity_hash=config.identity_hash,
                expected_corpus_policy=config.corpus_policy(),
                expected_chunk=chunk,
                expected_sites=tuple(item.slug for item in config.locations),
            )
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
            progress(f"[primary-ready] {chunk.chunk_id}")
        except Exception as error:
            manifest["chunks"][chunk.chunk_id].update({
                "status": "failed", "error_type": type(error).__name__,
                "error": str(error), "failed_at": datetime.now(UTC).isoformat(),
                "transient_retained": chunk_root.exists(),
            })
            manifest["status"] = "failed"
            _save_manifest(config, manifest)
            raise
    completed = sum(
        entry.get("status") in {"verified", "cleaned"}
        for entry in manifest["chunks"].values()
    )
    manifest["status"] = "complete" if completed == len(config.chunks()) else "partial"
    _save_manifest(config, manifest)
    return manifest


def materialize_streaming_primary(
    streaming_manifest: Path,
    output_dir: Path,
    *,
    sites: Iterable[str] | None = None,
    kinds: Iterable[str] = ("high", "low"),
    require_complete: bool = True,
) -> dict[str, object]:
    streaming_manifest = Path(streaming_manifest)
    source_bytes = streaming_manifest.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    root = json.loads(source_bytes.decode("utf-8"))
    source_config, corpus_policy = verify_primary_root_identity(root)
    if require_complete and root.get("status") != "complete":
        raise RuntimeError("primary streaming archive is not complete")
    identity_hash = str(root["identity_hash"])
    configured_sites = tuple(map(str, root["config"]["sites"]))
    selected_sites = tuple(dict.fromkeys(sites or configured_sites))
    selected_kinds = tuple(dict.fromkeys(kinds))
    if set(selected_sites) - set(configured_sites):
        raise ValueError("materialized sites are outside primary archive")
    if set(selected_kinds) - {"high", "low"}:
        raise ValueError("target kinds must be high and/or low")
    chunks = []
    planned_chunks = {item.chunk_id: item for item in source_config.chunks()}
    stored_chunks = root.get("chunks")
    if not isinstance(stored_chunks, dict):
        raise RuntimeError("primary root chunk map is absent or malformed")
    if require_complete and set(stored_chunks) != set(planned_chunks):
        raise RuntimeError(
            "complete primary archive chunk coverage differs from its plan"
        )
    for chunk_id, entry in sorted(stored_chunks.items()):
        if entry.get("status") not in {"verified", "cleaned"}:
            if require_complete:
                raise RuntimeError(f"primary chunk is not verified: {chunk_id}")
            continue
        if chunk_id not in planned_chunks:
            raise RuntimeError(f"primary manifest has an unplanned chunk: {chunk_id}")
        chunks.append(verify_completed_chunk(
            entry, expected_identity_hash=identity_hash,
            expected_corpus_policy=corpus_policy,
            expected_chunk=planned_chunks[chunk_id],
            expected_sites=configured_sites,
        ))
    if not chunks:
        raise RuntimeError("primary archive contains no verified chunks")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot = output_dir / "streaming-primary-source-manifest.snapshot.json"
    _atomic_bytes(snapshot, source_bytes)
    result: dict[str, object] = {
        "schema_version": MATERIALIZATION_SCHEMA_VERSION,
        "streaming_manifest": str(snapshot),
        "streaming_manifest_sha256": source_hash,
        "streaming_live_manifest_path": str(streaming_manifest),
        "streaming_live_manifest_sha256_at_materialization": source_hash,
        "streaming_manifest_snapshot_immutable": True,
        "config_identity_hash": identity_hash,
        "primary_corpus_policy": corpus_policy,
        "primary_corpus_policy_sha256": hashlib.sha256(
            _canonical(corpus_policy)
        ).hexdigest(),
        "label_source_tier": "NWS_CLI_proxy",
        "label_exchange_exact": False,
        "created_at": datetime.now(UTC).isoformat(),
        "partial_archive": not require_complete,
        "datasets": {},
    }
    for site in selected_sites:
        for kind in selected_kinds:
            records = [
                item for chunk in chunks for item in chunk["shards"]
                if item["site"] == site and item["kind"] == kind
            ]
            dates_parts = []
            sequence_parts = []
            target_parts = []
            baseline_parts = []
            availability_parts = []
            names = None
            for record in records:
                verify_shard(
                    record, expected_identity_hash=identity_hash,
                    expected_corpus_policy=corpus_policy,
                    expected_chunk_id=str(record["chunk_id"]),
                )
                with np.load(record["path"], allow_pickle=False) as values:
                    candidate_names = values["feature_names"].copy()
                    if names is None:
                        names = candidate_names
                    elif not np.array_equal(names, candidate_names):
                        raise RuntimeError("primary feature schema changed across chunks")
                    dates_parts.append(values["dates"].copy())
                    sequence_parts.append(values["sequence"].copy())
                    target_parts.append(values["target"].copy())
                    baseline_parts.append(values["baseline"].copy())
                    availability_parts.append(
                        values["label_available_at"].copy()
                    )
            if records:
                dates = np.concatenate(dates_parts)
                sequence = np.concatenate(sequence_parts)
                target = np.concatenate(target_parts)
                baseline = np.concatenate(baseline_parts)
                label_available_at = np.concatenate(availability_parts).astype("U20")
            else:
                names = np.asarray(PRIMARY_FEATURE_NAMES, dtype=str)
                length = int(_expected_primary_tensor_structure(
                    site, kind, source_config.start_date,
                )["length"])
                dates = np.empty((0,), dtype="U10")
                sequence = np.empty(
                    (0, length, len(PRIMARY_FEATURE_NAMES)), dtype=np.float32,
                )
                target = np.empty((0,), dtype=np.float32)
                baseline = np.empty((0,), dtype=np.float32)
                label_available_at = np.empty((0,), dtype="U20")
            if (
                dates.tolist() != sorted(dates.tolist())
                or len(set(dates.tolist())) != len(dates)
                or tuple(map(str, names.tolist())) != PRIMARY_FEATURE_NAMES
                or len(label_available_at) != len(dates)
                or not all(
                    _is_canonical_utc_z(str(value))
                    for value in label_available_at
                )
            ):
                raise RuntimeError("primary materialization identity/order failure")
            destination = output_dir / f"{site}_{kind}_primary_dataset_v2.npz"
            temporary = destination.with_name(destination.stem + ".part.npz")
            np.savez_compressed(
                temporary, dates=dates, sequence=sequence, target=target,
                baseline=baseline, label_available_at=label_available_at,
                feature_names=names,
                schema_version=np.asarray(PRIMARY_SITE_SCHEMA_VERSION),
                streaming_dataset_schema_version=np.asarray(
                    MATERIALIZED_DATASET_SCHEMA_VERSION
                ),
                primary_corpus_policy_json=np.asarray(
                    json.dumps(corpus_policy, sort_keys=True)
                ),
                primary_corpus_policy_sha256=np.asarray(hashlib.sha256(
                    _canonical(corpus_policy)
                ).hexdigest()),
                label_source_tier=np.asarray("NWS_CLI_proxy"),
                label_exchange_exact=np.asarray(False),
                site=np.asarray(site), target_kind=np.asarray(kind),
                streaming_config_identity_hash=np.asarray(identity_hash),
            )
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
            result["datasets"][f"{site}/{kind}"] = {
                "path": str(destination),
                "byte_count": destination.stat().st_size,
                "sha256": sha256_file(destination),
                "samples": len(dates),
                "first_date": None if not len(dates) else str(dates[0]),
                "last_date": None if not len(dates) else str(dates[-1]),
                "input_shards": len(records),
                "status": "ready" if len(dates) else "no_evaluable_samples",
            }
    manifest_path = output_dir / "streaming-primary-materialization-manifest.json"
    _atomic_json(manifest_path, result)
    result["manifest_path"] = str(manifest_path)
    result["manifest_sha256"] = sha256_file(manifest_path)
    return result


__all__ = [
    "AVAILABILITY_POLICY", "CHUNK_SCHEMA_VERSION", "MARKER_SCHEMA_VERSION",
    "MATERIALIZATION_SCHEMA_VERSION", "MATERIALIZED_DATASET_SCHEMA_VERSION",
    "PRIMARY_FEATURE_NAMES", "PRIMARY_FEATURE_SCHEMA_SHA256", "PRIMARY_POLICY",
    "SHARD_SCHEMA_VERSION", "STREAM_SCHEMA_VERSION",
    "StreamingPrimaryConfig", "build_streaming_primary",
    "materialize_streaming_primary", "safe_cleanup_transient",
    "validate_primary_tensor_structure", "verify_completed_chunk",
    "verify_primary_corpus_policy", "verify_primary_root_identity", "verify_shard",
]
