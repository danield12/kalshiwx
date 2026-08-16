#!/usr/bin/env python3
"""Reassess one retained streaming chunk without compacting or deleting it."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import json
from pathlib import Path

from kalshiwx.locations import LOCATIONS
from kalshiwx.streaming_core import (
    MARKER_SCHEMA_VERSION,
    OBSERVATION_TEMPERATURE_SOURCE_POLICY,
    CoreChunk,
    StreamingCoreConfig,
    _atomic_json,
    _completeness,
    _retry_incomplete_site_dates,
    sha256_file,
)


UTC = timezone.utc
SQLITE_NAMES = {
    "kalshiwx.sqlite3", "kalshiwx.sqlite3-wal", "kalshiwx.sqlite3-shm",
    "kalshiwx.sqlite3-journal",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-start", required=True, type=date.fromisoformat)
    parser.add_argument("--corpus-end", required=True, type=date.fromisoformat)
    parser.add_argument("--chunk-start", required=True, type=date.fromisoformat)
    parser.add_argument("--chunk-end", required=True, type=date.fromisoformat)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--transient-root", required=True, type=Path)
    parser.add_argument("--audit-output", required=True, type=Path)
    parser.add_argument("--site", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--chunk-days", type=int, default=7)
    parser.add_argument("--download-workers", type=int, default=1)
    parser.add_argument("--archive-workers", type=int, default=4)
    parser.add_argument("--retry-attempts", type=int, default=3)
    parser.add_argument("--retry-backoff-seconds", type=float, default=2.0)
    return parser.parse_args()


def immutable_raw_inventory(root: Path) -> dict[str, dict[str, object]]:
    """Hash pre-existing non-SQLite inputs; recovery may add but not alter them."""

    inventory: dict[str, dict[str, object]] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name in SQLITE_NAMES:
            continue
        if path.name == ".kalshiwx-streaming-core-transient.json":
            continue
        inventory[path.relative_to(root).as_posix()] = {
            "byte_count": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    return inventory


def completeness_summary(value: dict[str, object]) -> dict[str, object]:
    missingness = value["observation_missingness"]
    sources = value["observation_temperature_sources"]
    return {
        "expected_site_dates": value["expected_site_dates"],
        "complete_site_dates": value["complete_site_dates"],
        "missing_site_dates": value["missing_site_dates"],
        "missingness_ready": missingness["ready"],
        "masked_windows_count": missingness["masked_windows_count"],
        "missingness_quality_issues": missingness["quality_issues"],
        "invalid_site_dates": missingness["invalid_site_dates"],
        "source_expected_windows": sources["expected_windows"],
        "source_audited_windows": sources["audited_windows"],
        "source_counts": sources["source_counts"],
        "source_ready": sources["ready"],
    }


def main() -> int:
    args = parse_args()
    locations = tuple(LOCATIONS[name] for name in (args.site or LOCATIONS))
    config = StreamingCoreConfig(
        args.corpus_start,
        args.corpus_end,
        output_root=args.output_root,
        transient_root=args.transient_root,
        locations=locations,
        chunk_days=args.chunk_days,
        retry_incomplete_attempts=args.retry_attempts,
        retry_backoff_seconds=args.retry_backoff_seconds,
        retry_download_workers=args.download_workers,
        retry_archive_workers=args.archive_workers,
    )
    root_manifest = json.loads(config.manifest_path.read_text(encoding="utf-8"))
    if (
        root_manifest.get("schema_version") != config.identity()["schema_version"]
        or root_manifest.get("identity_hash") != config.identity_hash
        or root_manifest.get("config") != config.identity()
    ):
        raise RuntimeError("streaming root does not match the exact recovery identity")
    chunk = CoreChunk(args.chunk_start, args.chunk_end)
    if chunk not in config.chunks():
        raise RuntimeError("recovery chunk is not an exact configured chunk")
    chunk_root = config.transient_root / chunk.chunk_id
    marker_path = chunk_root / ".kalshiwx-streaming-core-transient.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    if (
        marker.get("schema_version"), marker.get("identity_hash"),
        marker.get("chunk_id"),
    ) != (MARKER_SCHEMA_VERSION, config.identity_hash, chunk.chunk_id):
        raise RuntimeError("retained transient marker does not match V3 identity")
    database = chunk_root / "kalshiwx.sqlite3"
    archive = chunk_root / "archive"
    if not database.is_file() or not archive.is_dir():
        raise RuntimeError("retained chunk lacks its SQLite database or raw archive")

    initial_inventory = immutable_raw_inventory(chunk_root)
    initial = _completeness(database, config.locations, chunk)
    final, retry = _retry_incomplete_site_dates(
        config,
        chunk,
        database,
        archive,
        initial,
        progress=lambda message: print(message, flush=True),
    )
    final_inventory = immutable_raw_inventory(chunk_root)
    altered = {
        path: {"before": record, "after": final_inventory.get(path)}
        for path, record in initial_inventory.items()
        if final_inventory.get(path) != record
    }
    if altered:
        raise RuntimeError(
            "recovery altered pre-existing authentic input bytes: "
            + ", ".join(sorted(altered)[:10])
        )

    missingness = final["observation_missingness"]
    sources = final["observation_temperature_sources"]
    expected = len(config.locations) * len(chunk.dates)
    if (
        final["expected_site_dates"] != expected
        or final["complete_site_dates"] != expected
        or final["missing_site_dates"]
        or not missingness["ready"]
        or missingness["invalid_site_dates"]
        or not sources["ready"]
        or sources["audited_windows"] != sources["expected_windows"]
    ):
        raise RuntimeError("retained chunk is not fully V3-ready after bounded recovery")

    # The motivating IEM decoder gap was exactly these seven high-lane 08/09Z
    # bins. Prove they came from same-report MADISHF T groups, not interpolation.
    expected_sites = {
        "atlanta", "austin", "dc", "denver", "las-vegas",
        "new-orleans", "oklahoma-city",
    }
    recovered_bins: list[dict[str, object]] = []
    for window in sources["windows"]:
        if (
            window["site"] not in expected_sites
            or window["date"] != "2019-09-18"
            or window["kind"] != "high"
        ):
            continue
        for source, report_time in zip(
            window["temperature_sources"], window["report_valid_times"],
        ):
            if report_time is None:
                continue
            valid = datetime.fromisoformat(report_time).astimezone(UTC)
            if valid.hour not in {8, 9}:
                continue
            recovered_bins.append({
                "site": window["site"],
                "date": window["date"],
                "kind": window["kind"],
                "hour_utc": valid.hour,
                "report_valid_time": report_time,
                "temperature_source": source,
            })
    recovered_keys = {
        (item["site"], item["hour_utc"]) for item in recovered_bins
    }
    expected_keys = {(site, hour) for site in expected_sites for hour in (8, 9)}
    if recovered_keys != expected_keys or any(
        item["temperature_source"] != "madishf_metar_t_whole_c"
        for item in recovered_bins
    ):
        raise RuntimeError("the exact 14 historical decoder-gap bins lack V3 provenance")

    report = {
        "schema_version": "streaming_core_retained_recovery_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "live_orders": False,
        "chunk_id": chunk.chunk_id,
        "config_identity_hash": config.identity_hash,
        "temperature_source_policy": OBSERVATION_TEMPERATURE_SOURCE_POLICY,
        "initial": completeness_summary(initial),
        "retry": retry,
        "final": completeness_summary(final),
        "recovered_decoder_gap_bins": sorted(
            recovered_bins, key=lambda item: (item["site"], item["hour_utc"]),
        ),
        "preexisting_raw_files": len(initial_inventory),
        "final_raw_files": len(final_inventory),
        "preexisting_raw_bytes_changed": altered,
        "new_raw_files": sorted(set(final_inventory) - set(initial_inventory)),
        "transient_retained": True,
    }
    _atomic_json(args.audit_output, report)
    print(json.dumps({
        "audit_output": str(args.audit_output),
        "audit_sha256": sha256_file(args.audit_output),
        "final": report["final"],
        "recovered_decoder_gap_bins": len(recovered_bins),
        "preexisting_raw_bytes_changed": len(altered),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
