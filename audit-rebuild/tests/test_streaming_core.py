import csv
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import errno
import json
import sqlite3
import unittest
from unittest.mock import patch

import numpy as np

from kalshiwx.chicago_features import ChicagoDataset
from kalshiwx.bundles import bundle_for
from kalshiwx.completeness import (
    OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION,
    assess_observation_window,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.streaming_core import (
    AVAILABILITY_POLICY, CHUNK_SCHEMA_VERSION, LEGACY_CHUNK_SCHEMA_VERSION,
    LEGACY_MARKER_SCHEMA_VERSION, LEGACY_SHARD_SCHEMA_VERSION,
    LEGACY_STREAM_SCHEMA_VERSION, MARKER_SCHEMA_VERSION,
    OBSERVATION_MISSINGNESS_POLICY, OBSERVATION_TEMPERATURE_SOURCE_POLICY,
    SHARD_SCHEMA_VERSION, STREAM_SCHEMA_VERSION,
    V2_CHUNK_SCHEMA_VERSION, V2_MARKER_SCHEMA_VERSION,
    V2_OBSERVATION_MISSINGNESS_POLICY, V2_SHARD_SCHEMA_VERSION,
    V2_SITE_SCHEMA_VERSION, V2_STREAM_SCHEMA_VERSION,
    CoreChunk, StreamingCoreConfig,
    _archive_observation_readiness, _classify_incomplete_reason, _completeness,
    _link_or_copy,
    _load_or_create_manifest,
    _quiesce_sqlite, _raw_inventory, _require_chunk_storage, _save_manifest,
    _retry_incomplete_site_dates, _source_inventory, _write_shard,
    build_streaming_core, empirical_storage_plan,
    materialize_streaming_core,
    safe_cleanup_transient, sha256_file, verify_shard,
)
from kalshiwx.storage_budget import StorageLimitError


def _write_observation_window(
    path: Path,
    target_date: date,
    kind: str,
    *,
    missing_offset: int | None,
) -> None:
    bundle = bundle_for(target_date, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["station", "valid", "tmpf"])
        writer.writeheader()
        for offset in range(8):
            if offset == missing_offset:
                continue
            valid = bundle.observation_start + timedelta(hours=offset)
            writer.writerow({
                "station": "ORD",
                "valid": valid.strftime("%Y-%m-%d %H:%M"),
                "tmpf": str(40 + offset),
            })


def _insert_observation_audit(
    db: sqlite3.Connection,
    grid_id: int,
    target_date: date,
    kind: str,
    path: Path,
) -> None:
    bundle = bundle_for(target_date, kind)
    with path.open(encoding="utf-8", newline="") as stream:
        assessment = assess_observation_window(
            list(csv.DictReader(stream)),
            bundle.observation_start,
            bundle.observation_end,
            cutoff=bundle.observation_end + timedelta(hours=1),
        )
    db.execute(
        "INSERT OR REPLACE INTO observation_window_quality VALUES(?,?,?,?,?,?,?,?,?,?,?)",
        (
            grid_id, target_date.isoformat(), kind,
            OBSERVATION_MISSINGNESS_POLICY["version"], 8,
            assessment.numeric_hours,
            json.dumps([item.isoformat() for item in assessment.missing_bins]),
            OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION,
            json.dumps(list(assessment.temperature_sources)),
            json.dumps([
                item.isoformat() if item is not None else None
                for item in assessment.report_valid_times
            ]),
            1,
        ),
    )
    db.execute(
        "INSERT OR REPLACE INTO observation_files VALUES(?,?,?,?,?,?)",
        (
            grid_id, kind, bundle.observation_start.isoformat(),
            bundle.observation_end.isoformat(), str(path),
            assessment.numeric_hours,
        ),
    )


def _clean_temperature_source_audit(expected_windows: int) -> dict[str, object]:
    return {
        "policy": OBSERVATION_TEMPERATURE_SOURCE_POLICY,
        "expected_windows": expected_windows,
        "audited_windows": expected_windows,
        "source_counts": {"tmpf": expected_windows * 8},
        "windows": [],
        "ready": True,
    }


class StreamingCorePlanTests(unittest.TestCase):
    def test_chunks_are_bounded_and_cover_range_once(self):
        config = StreamingCoreConfig(
            date(2024, 1, 1), date(2024, 1, 8),
            locations=(LOCATIONS["chicago"],), chunk_days=3,
        )
        self.assertEqual(
            [(item.start, item.end) for item in config.chunks()],
            [
                (date(2024, 1, 1), date(2024, 1, 3)),
                (date(2024, 1, 4), date(2024, 1, 6)),
                (date(2024, 1, 7), date(2024, 1, 8)),
            ],
        )

    def test_operational_flags_do_not_change_data_identity(self):
        base = StreamingCoreConfig(
            date(2024, 1, 1), date(2024, 1, 2),
            locations=(LOCATIONS["chicago"],),
        )
        resumed = StreamingCoreConfig(
            date(2024, 1, 1), date(2024, 1, 2),
            locations=(LOCATIONS["chicago"],),
            max_chunks=1, keep_transient=True, download_workers=1,
            max_storage_gb=500, reserve_free_gb=20,
            retry_incomplete_attempts=7, retry_backoff_seconds=0.25,
            retry_download_workers=2, retry_archive_workers=2,
        )
        self.assertEqual(base.identity_hash, resumed.identity_hash)

    def test_storage_plan_scales_with_chunk_not_full_transient_range(self):
        short = StreamingCoreConfig(
            date(2024, 1, 1), date(2024, 1, 30),
            locations=(LOCATIONS["chicago"],), chunk_days=2,
        )
        long = StreamingCoreConfig(
            date(2024, 1, 1), date(2024, 1, 30),
            locations=(LOCATIONS["chicago"],), chunk_days=10,
        )
        self.assertGreater(
            empirical_storage_plan(long)["estimated_peak_transient_bytes"],
            empirical_storage_plan(short)["estimated_peak_transient_bytes"],
        )
        self.assertEqual(
            empirical_storage_plan(long)["estimated_final_compact_bytes"],
            empirical_storage_plan(short)["estimated_final_compact_bytes"],
        )

    def test_resume_repairs_progress_counters_on_each_manifest_commit(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingCoreConfig(
                date(2024, 1, 1), date(2024, 1, 3),
                output_root=root / "output", transient_root=root / "transient",
                locations=(LOCATIONS["chicago"],), chunk_days=1,
                max_chunks=2, keep_transient=True,
            )
            first, second, _third = config.chunks()
            manifest = {
                "schema_version": STREAM_SCHEMA_VERSION,
                "identity_hash": config.identity_hash,
                "config": config.identity(),
                "status": "failed",
                # Simulate a crash after chunk two committed but before the old
                # implementation's loop-end progress update.
                "completed_chunks": 1,
                "planned_chunks": 3,
                "chunks": {
                    first.chunk_id: {"status": "cleaned"},
                    second.chunk_id: {"status": "cleaned"},
                },
            }
            states = []

            def save(_config, value):
                _save_manifest(_config, value)
                states.append(copy.deepcopy(value))

            with (
                patch(
                    "kalshiwx.streaming_core._load_or_create_manifest",
                    return_value=manifest,
                ),
                patch(
                    "kalshiwx.streaming_core.verify_completed_chunk",
                    return_value={"verified": True},
                ),
                patch(
                    "kalshiwx.streaming_core._save_manifest",
                    side_effect=save,
                ),
            ):
                result = build_streaming_core(config)

            self.assertGreaterEqual(len(states), 4)
            self.assertTrue(all(item["completed_chunks"] == 2 for item in states))
            self.assertTrue(all(item["planned_chunks"] == 3 for item in states))
            self.assertTrue(all(item["remaining_chunks"] == 1 for item in states))
            self.assertEqual(states[0]["status"], "running")
            self.assertEqual(result["status"], "partial")
            self.assertEqual(
                result["chunk_status_counts"]["cleaned"]
                + result["chunk_status_counts"]["verified"],
                2,
            )


class StreamingCoreShardTests(unittest.TestCase):
    def test_checksum_verified_shard_round_trip_and_tamper_detection(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "shard.npz"
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01"]),
                sequence=np.ones((1, 8, 2), dtype=np.float32),
                target=np.asarray([40.0], dtype=np.float32),
                baseline=np.asarray([39.5], dtype=np.float32),
                feature_names=["asos_tmpf", "asos_available"],
            )
            record = _write_shard(
                path,
                site="chicago",
                kind="high",
                chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                dataset=dataset,
                raw_inventory_sha256="a" * 64,
                config_identity_hash="b" * 64,
            )
            self.assertTrue(verify_shard(record, expected_identity_hash="b" * 64)["verified"])
            with path.open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(RuntimeError, "size mismatch"):
                verify_shard(record, expected_identity_hash="b" * 64)

    def test_shard_rejects_duplicate_dates(self):
        with TemporaryDirectory() as temporary:
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01", "2024-01-01"]),
                sequence=np.ones((2, 8, 2), dtype=np.float32),
                target=np.asarray([40.0, 40.0], dtype=np.float32),
                baseline=np.asarray([39.5, 39.5], dtype=np.float32),
                feature_names=["asos_tmpf", "asos_available"],
            )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                _write_shard(
                    Path(temporary) / "shard.npz",
                    site="chicago", kind="high",
                    chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                    dataset=dataset, raw_inventory_sha256="a" * 64,
                    config_identity_hash="b" * 64,
                )

    def test_shard_rejects_temperature_decoder_policy_tampering(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "shard.npz"
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01"]),
                sequence=np.ones((1, 8, 2), dtype=np.float32),
                target=np.asarray([40.0], dtype=np.float32),
                baseline=np.asarray([39.5], dtype=np.float32),
                feature_names=["asos_tmpf", "asos_available"],
            )
            record = _write_shard(
                path, site="chicago", kind="high",
                chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                dataset=dataset, raw_inventory_sha256="a" * 64,
                config_identity_hash="b" * 64,
            )
            with np.load(path, allow_pickle=False) as values:
                payload = {key: values[key].copy() for key in values.files}
            payload["observation_temperature_source_policy_json"] = np.asarray(
                json.dumps({"version": "tampered"})
            )
            np.savez_compressed(path, **payload)
            tampered = {
                **record,
                "byte_count": path.stat().st_size,
                "sha256": sha256_file(path),
            }
            with self.assertRaisesRegex(RuntimeError, "temperature-source policy"):
                verify_shard(tampered, expected_identity_hash="b" * 64)

    def test_shard_records_exact_masked_date_and_rejects_audit_tampering(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "masked.npz"
            sequence = np.ones((1, 8, 2), dtype=np.float32)
            sequence[0, 3, 0] = np.nan
            sequence[0, 3, 1] = 0.0
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01"]),
                sequence=sequence,
                target=np.asarray([40.0], dtype=np.float32),
                baseline=np.asarray([39.5], dtype=np.float32),
                feature_names=["asos_tmpf", "asos_available"],
            )
            record = _write_shard(
                path,
                site="chicago",
                kind="high",
                chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                dataset=dataset,
                raw_inventory_sha256="a" * 64,
                config_identity_hash="b" * 64,
            )
            self.assertEqual(record["masked_observation_dates"], ["2024-01-01"])
            tampered = {**record, "masked_observation_dates": []}
            with self.assertRaisesRegex(RuntimeError, "masked-date audit mismatch"):
                verify_shard(tampered, expected_identity_hash="b" * 64)


class StreamingCoreCleanupTests(unittest.TestCase):
    def test_chunk_guard_fails_before_exceeding_storage_cap(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output, transient = root / "output", root / "transient"
            output.mkdir()
            transient.mkdir()
            config = StreamingCoreConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                output_root=output, transient_root=transient,
                locations=(LOCATIONS["chicago"],),
                max_storage_gb=0.000001, reserve_free_gb=0,
            )
            with self.assertRaises(StorageLimitError):
                _require_chunk_storage(
                    config, CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                )

    def test_label_cache_copy_falls_back_across_filesystems(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "source", root / "destination"
            source.write_bytes(b"authentic-cli-cache")
            with patch(
                "kalshiwx.streaming_core.os.link",
                side_effect=OSError(errno.EXDEV, "EXDEV"),
            ):
                _link_or_copy(source, destination)
            self.assertEqual(destination.read_bytes(), source.read_bytes())

    def test_cleanup_requires_exact_marker_and_direct_child(self):
        with TemporaryDirectory() as temporary:
            parent = Path(temporary) / "transient"
            child = parent / "chunk"
            child.mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "unmarked"):
                safe_cleanup_transient(
                    child, parent, identity_hash="abc", chunk_id="chunk",
                )
            marker = child / ".kalshiwx-streaming-core-transient.json"
            marker.write_text(json.dumps({
                "schema_version": MARKER_SCHEMA_VERSION,
                "identity_hash": "abc",
                "chunk_id": "chunk",
            }))
            (child / "raw").write_text("data")
            safe_cleanup_transient(
                child, parent, identity_hash="abc", chunk_id="chunk",
            )
            self.assertFalse(child.exists())

    def test_cleanup_refuses_parent_itself(self):
        with TemporaryDirectory() as temporary:
            parent = Path(temporary) / "transient"
            parent.mkdir()
            (parent / ".kalshiwx-streaming-core-transient.json").write_text(json.dumps({
                "schema_version": MARKER_SCHEMA_VERSION,
                "identity_hash": "abc", "chunk_id": "chunk",
            }))
            with self.assertRaisesRegex(RuntimeError, "outside transient root"):
                safe_cleanup_transient(
                    parent, parent, identity_hash="abc", chunk_id="chunk",
                )


class StreamingCoreInventoryTests(unittest.TestCase):
    def test_inventory_checkpoints_db_and_excludes_ephemeral_sqlite_sidecars(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "kalshiwx.sqlite3"
            with sqlite3.connect(database) as db:
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("CREATE TABLE stable(value TEXT)")
                db.execute("INSERT INTO stable VALUES('authentic')")
            _quiesce_sqlite(database)
            (root / "kalshiwx.sqlite3-shm").write_bytes(b"ephemeral")
            (root / "kalshiwx.sqlite3-wal").write_bytes(b"ephemeral")
            (root / "raw.buf").write_bytes(b"weather")
            records, _digest = _raw_inventory(root)
            paths = [item["path"] for item in records]
            self.assertIn("kalshiwx.sqlite3", paths)
            self.assertIn("raw.buf", paths)
            self.assertNotIn("kalshiwx.sqlite3-shm", paths)
            self.assertNotIn("kalshiwx.sqlite3-wal", paths)

    def test_inventory_reports_non_sqlite_file_disappearance_as_controlled_error(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "vanishing.buf"
            path.write_bytes(b"weather")

            def disappear(value):
                value.unlink()
                raise FileNotFoundError(value)

            with (
                patch("kalshiwx.streaming_core.sha256_file", side_effect=disappear),
                self.assertRaisesRegex(RuntimeError, "disappeared during inventory"),
            ):
                _raw_inventory(Path(temporary))

    def test_incomplete_reason_classification_distinguishes_absence(self):
        self.assertEqual(
            _classify_incomplete_reason(
                "<urlopen error [Errno 61] Connection refused>"
            ),
            "transient_network",
        )
        self.assertEqual(
            _classify_incomplete_reason("HTTP Error 404: Not Found"),
            "definite_source_absence",
        )

    def test_chunk_readiness_allows_one_isolated_mask_but_rejects_two(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "quality.sqlite3"
            target_date = date(2024, 1, 1)
            high_bundle = bundle_for(target_date, "high")
            high_path = root / "high.csv"
            _write_observation_window(
                high_path, target_date, "high", missing_offset=3,
            )
            with sqlite3.connect(database) as db:
                db.executescript("""
                    CREATE TABLE grids(id INTEGER PRIMARY KEY, name TEXT);
                    CREATE TABLE dataset_samples(
                        grid_id INTEGER, target_date TEXT, status TEXT, data_flag TEXT,
                        failure_reason TEXT, high_observation_hours INTEGER,
                        low_observation_hours INTEGER
                    );
                    CREATE TABLE observation_window_quality(
                        grid_id INTEGER, target_date TEXT, window_kind TEXT,
                        policy_version TEXT, required_hour_count INTEGER,
                        numeric_hour_count INTEGER, missing_bins_json TEXT,
                        temperature_source_policy_version TEXT,
                        temperature_sources_json TEXT,
                        report_valid_times_json TEXT, accepted INTEGER,
                        UNIQUE(grid_id, target_date, window_kind)
                    );
                    CREATE TABLE observation_files(
                        grid_id INTEGER, window_kind TEXT, start_at TEXT,
                        end_at TEXT, raw_file TEXT, row_count INTEGER,
                        UNIQUE(grid_id, window_kind, start_at, end_at)
                    );
                    INSERT INTO grids VALUES(1, 'chicago');
                    INSERT INTO dataset_samples VALUES
                        (1, '2024-01-01', 'complete', 'OK', NULL, 7, 8);
                """)
                _insert_observation_audit(
                    db, 1, target_date, "high", high_path,
                )
                low_bundle = bundle_for(target_date, "low")
                low_path = root / "low.csv"
                _write_observation_window(
                    low_path, target_date, "low", missing_offset=None,
                )
                _insert_observation_audit(
                    db, 1, target_date, "low", low_path,
                )
            chunk = CoreChunk(date(2024, 1, 1), date(2024, 1, 1))
            audit = _completeness(database, (LOCATIONS["chicago"],), chunk)
            self.assertTrue(audit["observation_missingness"]["ready"])
            self.assertEqual(
                audit["observation_missingness"]["masked_windows_allowance"], 1,
            )
            _write_observation_window(
                low_path, target_date, "low", missing_offset=3,
            )
            with sqlite3.connect(database) as db:
                db.execute(
                    "UPDATE dataset_samples SET low_observation_hours=7"
                )
                _insert_observation_audit(
                    db, 1, target_date, "low", low_path,
                )
            audit = _completeness(database, (LOCATIONS["chicago"],), chunk)
            self.assertFalse(audit["observation_missingness"]["ready"])
            self.assertRegex(
                audit["observation_missingness"]["quality_issues"][0],
                "exceed chunk allowance",
            )

    def test_retry_reassesses_and_redownloads_audit_disagreeing_masked_window(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "quality-repair.sqlite3"
            archive = root / "archive"
            target_date = date(2024, 1, 1)
            bundle = bundle_for(target_date, "high")
            raw_path = archive / "observations" / "KORD" / "high.csv"
            # The retained CSV is missing 10Z, but the persisted audit claims 09Z.
            _write_observation_window(
                raw_path, target_date, "high", missing_offset=4,
            )
            with sqlite3.connect(database) as db:
                db.executescript("""
                    CREATE TABLE grids(id INTEGER PRIMARY KEY, name TEXT);
                    CREATE TABLE dataset_samples(
                        grid_id INTEGER, target_date TEXT, status TEXT, data_flag TEXT,
                        failure_reason TEXT, high_observation_hours INTEGER,
                        low_observation_hours INTEGER, UNIQUE(grid_id, target_date)
                    );
                    CREATE TABLE observation_window_quality(
                        grid_id INTEGER, target_date TEXT, window_kind TEXT,
                        policy_version TEXT, required_hour_count INTEGER,
                        numeric_hour_count INTEGER, missing_bins_json TEXT,
                        temperature_source_policy_version TEXT,
                        temperature_sources_json TEXT,
                        report_valid_times_json TEXT, accepted INTEGER,
                        UNIQUE(grid_id, target_date, window_kind)
                    );
                    CREATE TABLE observation_files(
                        grid_id INTEGER, window_kind TEXT, start_at TEXT,
                        end_at TEXT, raw_file TEXT, row_count INTEGER,
                        UNIQUE(grid_id, window_kind, start_at, end_at)
                    );
                    INSERT INTO grids VALUES(1, 'chicago');
                    INSERT INTO dataset_samples VALUES
                        (1, '2024-01-01', 'complete', 'OK', NULL, 7, 8);
                """)
                claimed_sources = [
                    "tmpf" if offset != 3 else None for offset in range(8)
                ]
                claimed_times = [
                    (bundle.observation_start + timedelta(hours=offset)).isoformat()
                    if offset != 3 else None
                    for offset in range(8)
                ]
                db.execute(
                    "INSERT INTO observation_window_quality VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        1, "2024-01-01", "high",
                        OBSERVATION_MISSINGNESS_POLICY["version"], 8, 7,
                        json.dumps(["2024-01-01T09:00:00+00:00"]),
                        OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION,
                        json.dumps(claimed_sources), json.dumps(claimed_times), 1,
                    ),
                )
                db.execute(
                    "INSERT INTO observation_files VALUES(?,?,?,?,?,?)",
                    (
                        1, "high", bundle.observation_start.isoformat(),
                        bundle.observation_end.isoformat(), str(raw_path), 7,
                    ),
                )
                low_path = archive / "observations" / "KORD" / "low.csv"
                _write_observation_window(
                    low_path, target_date, "low", missing_offset=None,
                )
                _insert_observation_audit(
                    db, 1, target_date, "low", low_path,
                )
            chunk = CoreChunk(target_date, target_date)
            config = StreamingCoreConfig(
                target_date, target_date,
                output_root=root / "output", transient_root=root / "transient",
                locations=(LOCATIONS["chicago"],),
                retry_incomplete_attempts=1, retry_backoff_seconds=0,
            )
            initial = _completeness(database, config.locations, chunk)
            invalid = initial["observation_missingness"]["invalid_windows"]
            self.assertEqual(len(invalid), 1)
            self.assertTrue(invalid[0]["requires_raw_refresh"])

            def runner(args):
                with sqlite3.connect(args.database) as db:
                    status = db.execute(
                        "SELECT status FROM dataset_samples WHERE grid_id=1"
                    ).fetchone()[0]
                    self.assertEqual(status, "incomplete")
                    quarantines = list(raw_path.parent.glob(
                        "high.csv.quality-invalid.*"
                    ))
                    self.assertEqual(len(quarantines), 1)
                    self.assertFalse(raw_path.exists())
                    _write_observation_window(
                        raw_path, target_date, "high", missing_offset=3,
                    )
                    db.execute(
                        "UPDATE dataset_samples SET status='complete',data_flag='OK',"
                        "failure_reason=NULL WHERE grid_id=1"
                    )
                return 0

            final, retry = _retry_incomplete_site_dates(
                config, chunk, database, archive, initial,
                runner=runner, sleeper=lambda _delay: None,
            )
            self.assertEqual(final["missing_site_dates"], [])
            self.assertTrue(final["observation_missingness"]["ready"])
            quarantine = retry["attempts"][0]["quarantined_observation_files"]
            self.assertEqual(quarantine[0]["action"], "quarantined_for_redownload")
            self.assertEqual(
                quarantine[0]["sha256"],
                sha256_file(Path(quarantine[0]["quarantine_path"])),
            )

    def test_targeted_retry_reuses_db_and_only_reruns_incomplete_site_date(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            database = root / "retry.sqlite3"
            with sqlite3.connect(database) as db:
                db.executescript("""
                    CREATE TABLE grids(id INTEGER PRIMARY KEY, name TEXT);
                    CREATE TABLE dataset_samples(
                        grid_id INTEGER, target_date TEXT, status TEXT, data_flag TEXT,
                        failure_reason TEXT, high_observation_hours INTEGER,
                        low_observation_hours INTEGER, UNIQUE(grid_id, target_date)
                    );
                    CREATE TABLE observation_window_quality(
                        grid_id INTEGER, target_date TEXT, window_kind TEXT,
                        policy_version TEXT, required_hour_count INTEGER,
                        numeric_hour_count INTEGER, missing_bins_json TEXT,
                        temperature_source_policy_version TEXT,
                        temperature_sources_json TEXT,
                        report_valid_times_json TEXT, accepted INTEGER,
                        UNIQUE(grid_id, target_date, window_kind)
                    );
                    CREATE TABLE observation_files(
                        grid_id INTEGER, window_kind TEXT, start_at TEXT,
                        end_at TEXT, raw_file TEXT, row_count INTEGER,
                        UNIQUE(grid_id, window_kind, start_at, end_at)
                    );
                    INSERT INTO grids VALUES(1, 'chicago');
                    INSERT INTO grids VALUES(2, 'philadelphia');
                    INSERT INTO dataset_samples VALUES
                        (1, '2024-01-02', 'complete', 'OK', NULL, 8, 8),
                        (2, '2024-01-02', 'incomplete', 'MISSING_DATA',
                        '<urlopen error [Errno 61] Connection refused>', 0, 0);
                """)
                for kind in ("high", "low"):
                    path = root / "archive" / "chicago" / f"{kind}.csv"
                    _write_observation_window(
                        path, date(2024, 1, 2), kind, missing_offset=None,
                    )
                    _insert_observation_audit(
                        db, 1, date(2024, 1, 2), kind, path,
                    )
            chunk = CoreChunk(date(2024, 1, 2), date(2024, 1, 2))
            config = StreamingCoreConfig(
                chunk.start, chunk.end,
                output_root=root / "output", transient_root=root / "transient",
                locations=(LOCATIONS["chicago"], LOCATIONS["philadelphia"]),
                retry_incomplete_attempts=2, retry_backoff_seconds=0.25,
                retry_download_workers=1, retry_archive_workers=2,
            )
            calls = []

            def runner(args):
                calls.append(args)
                with sqlite3.connect(args.database) as db:
                    db.execute(
                        "UPDATE dataset_samples SET status='complete', data_flag='OK', "
                        "failure_reason=NULL, high_observation_hours=8, "
                        "low_observation_hours=8 WHERE grid_id=2 "
                        "AND target_date='2024-01-02'"
                    )
                    for kind in ("high", "low"):
                        path = root / "archive" / "philadelphia" / f"{kind}.csv"
                        _write_observation_window(
                            path, date(2024, 1, 2), kind, missing_offset=None,
                        )
                        _insert_observation_audit(
                            db, 2, date(2024, 1, 2), kind, path,
                        )
                return 0

            delays = []
            initial = _completeness(database, config.locations, chunk)
            final, audit = _retry_incomplete_site_dates(
                config,
                chunk,
                database,
                root / "archive",
                initial,
                runner=runner,
                sleeper=delays.append,
            )
            self.assertEqual(final["missing_site_dates"], [])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].location, ["philadelphia"])
            self.assertEqual((calls[0].start_date, calls[0].end_date), (chunk.start, chunk.end))
            self.assertEqual(calls[0].download_workers, 1)
            self.assertEqual(delays, [0.25])
            self.assertEqual(
                audit["attempts"][0]["recovered_site_dates"],
                [{"site": "philadelphia", "date": "2024-01-02"}],
            )

    def test_source_inventory_keeps_only_labels_inside_chunk(self):
        with TemporaryDirectory() as temporary:
            database = Path(temporary) / "inventory.sqlite3"
            with sqlite3.connect(database) as db:
                db.executescript("""
                    CREATE TABLE grids(id INTEGER PRIMARY KEY, name TEXT);
                    CREATE TABLE runs(
                        id INTEGER PRIMARY KEY, model TEXT, initialized_at TEXT, source_url TEXT
                    );
                    CREATE TABLE run_grids(
                        run_id INTEGER, grid_id INTEGER, station_id TEXT,
                        actual_lat REAL, actual_lon REAL, distance_km REAL, raw_file TEXT
                    );
                    CREATE TABLE observation_files(
                        grid_id INTEGER, window_kind TEXT, start_at TEXT, end_at TEXT,
                        raw_file TEXT, row_count INTEGER
                    );
                    CREATE TABLE climate_labels(
                        grid_id INTEGER, valid_date TEXT, high_f REAL, low_f REAL,
                        high_time TEXT, low_time TEXT, product_id TEXT, raw_link TEXT
                    );
                    INSERT INTO grids VALUES(1, 'chicago');
                    INSERT INTO climate_labels VALUES
                        (1, '2024-01-01', 40, 20, NULL, NULL, 'before', 'before'),
                        (1, '2024-01-02', 41, 21, NULL, NULL, 'inside', 'inside'),
                        (1, '2024-01-03', 42, 22, NULL, NULL, 'inside2', 'inside2'),
                        (1, '2024-01-04', 43, 23, NULL, NULL, 'after', 'after');
                """)
            payload = _source_inventory(
                database, CoreChunk(date(2024, 1, 2), date(2024, 1, 3)),
            )
            self.assertEqual(
                [row["valid_date"] for row in payload["labels"]],
                ["2024-01-02", "2024-01-03"],
            )


class StreamingCoreMaterializationTests(unittest.TestCase):
    def test_verified_shards_materialize_to_canonical_base_dataset(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "stream"
            output.mkdir()
            identity = "b" * 64
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01"]),
                sequence=np.ones((1, 8, 2), dtype=np.float32),
                target=np.asarray([40.0], dtype=np.float32),
                baseline=np.asarray([39.5], dtype=np.float32),
                feature_names=["asos_tmpf", "asos_available"],
            )
            records = []
            for kind in ("high", "low"):
                records.append(_write_shard(
                    output / "shards" / "chicago" / kind / "chunk.npz",
                    site="chicago", kind=kind,
                    chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                    dataset=dataset, raw_inventory_sha256="a" * 64,
                    config_identity_hash=identity,
                ))
            chunk_payload = {
                "schema_version": CHUNK_SCHEMA_VERSION,
                "config_identity_hash": identity,
                "observation_temperature_source_policy": (
                    OBSERVATION_TEMPERATURE_SOURCE_POLICY
                ),
                "chunk_id": "20240101-20240101",
                "completeness": {
                    "expected_site_dates": 1,
                    "missing_site_dates": [],
                    "observation_missingness": {
                        "policy": OBSERVATION_MISSINGNESS_POLICY,
                        "expected_windows": 2,
                        "masked_windows_count": 0,
                        "masked_windows_fraction": 0.0,
                        "masked_windows": [],
                        "quality_issues": [],
                        "ready": True,
                    },
                    "observation_temperature_sources": (
                        _clean_temperature_source_audit(2)
                    ),
                },
                "missing_lanes": [],
                "shards": records,
            }
            chunk_path = output / "chunks" / "chunk.json"
            chunk_path.parent.mkdir()
            chunk_path.write_text(json.dumps(chunk_payload))
            stream_manifest = output / "manifest.json"
            stream_manifest.write_text(json.dumps({
                "schema_version": STREAM_SCHEMA_VERSION,
                "identity_hash": identity,
                "status": "complete",
                "config": {"sites": ["chicago"]},
                "chunks": {"chunk": {
                    "status": "cleaned",
                    "manifest_path": str(chunk_path),
                    "manifest_bytes": chunk_path.stat().st_size,
                    "manifest_sha256": sha256_file(chunk_path),
                }},
            }))
            result = materialize_streaming_core(
                stream_manifest, root / "base",
            )
            self.assertEqual(set(result["datasets"]), {"chicago/high", "chicago/low"})
            snapshot = Path(result["streaming_manifest"])
            self.assertTrue(snapshot.is_file())
            self.assertEqual(
                sha256_file(snapshot), result["streaming_manifest_sha256"],
            )
            self.assertEqual(result["streaming_live_manifest_path"], str(stream_manifest))
            original_snapshot = snapshot.read_bytes()
            stream_manifest.write_text("{}", encoding="utf-8")
            self.assertEqual(snapshot.read_bytes(), original_snapshot)
            path = root / "base" / "chicago_high_surface_profile_site_v3_dataset.npz"
            with np.load(path, allow_pickle=False) as values:
                self.assertEqual(values["sequence"].shape, (1, 8, 2))
                self.assertEqual(values["dates"].tolist(), ["2024-01-01"])
                self.assertEqual(str(values["target_kind"]), "high")
            snapshot.write_bytes(original_snapshot + b"tamper")
            self.assertNotEqual(
                sha256_file(snapshot), result["streaming_manifest_sha256"],
            )

    def test_partial_materialization_reports_archive_quality_failure(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "stream"
            output.mkdir()
            identity = "c" * 64
            chunk = CoreChunk(date(2024, 1, 1), date(2024, 1, 1))
            records = []
            for kind in ("high", "low"):
                sequence = np.ones((1, 8, 2), dtype=np.float32)
                if kind == "high":
                    sequence[0, 3, 0] = np.nan
                    sequence[0, 3, 1] = 0.0
                dataset = ChicagoDataset(
                    dates=np.asarray(["2024-01-01"]),
                    sequence=sequence,
                    target=np.asarray([40.0], dtype=np.float32),
                    baseline=np.asarray([39.5], dtype=np.float32),
                    feature_names=["asos_tmpf", "asos_available"],
                )
                records.append(_write_shard(
                    output / "shards" / "chicago" / kind / "chunk.npz",
                    site="chicago", kind=kind, chunk=chunk, dataset=dataset,
                    raw_inventory_sha256="a" * 64,
                    config_identity_hash=identity,
                ))
            masked = [{
                "site": "chicago",
                "date": "2024-01-01",
                "kind": "high",
                "policy_version": OBSERVATION_MISSINGNESS_POLICY["version"],
                "required_hours": 8,
                "numeric_hours": 7,
                "missing_bins": ["2024-01-01T09:00:00+00:00"],
                "accepted": True,
            }]
            chunk_payload = {
                "schema_version": CHUNK_SCHEMA_VERSION,
                "config_identity_hash": identity,
                "observation_temperature_source_policy": (
                    OBSERVATION_TEMPERATURE_SOURCE_POLICY
                ),
                "chunk_id": chunk.chunk_id,
                "completeness": {
                    "expected_site_dates": 1,
                    "missing_site_dates": [],
                    "observation_missingness": {
                        "policy": OBSERVATION_MISSINGNESS_POLICY,
                        "expected_windows": 2,
                        "masked_windows_count": 1,
                        "masked_windows_fraction": 0.5,
                        "masked_windows": masked,
                        "quality_issues": [],
                        "ready": True,
                    },
                    "observation_temperature_sources": (
                        _clean_temperature_source_audit(2)
                    ),
                },
                "missing_lanes": [],
                "shards": records,
            }
            chunk_path = output / "chunks" / "chunk.json"
            chunk_path.parent.mkdir()
            chunk_path.write_text(json.dumps(chunk_payload))
            stream_manifest = output / "manifest.json"
            stream_manifest.write_text(json.dumps({
                "schema_version": STREAM_SCHEMA_VERSION,
                "identity_hash": identity,
                "status": "partial",
                "config": {"sites": ["chicago"]},
                "chunks": {"chunk": {
                    "status": "cleaned",
                    "manifest_path": str(chunk_path),
                    "manifest_bytes": chunk_path.stat().st_size,
                    "manifest_sha256": sha256_file(chunk_path),
                }},
            }))
            result = materialize_streaming_core(
                stream_manifest, root / "base", require_complete=False,
            )
            audit = result["observation_missingness"]
            self.assertFalse(audit["ready"])
            self.assertTrue(audit["partial_archive"])
            self.assertEqual(audit["masked_windows_count"], 1)
            self.assertTrue(any(
                "archive masked fraction" in issue
                for issue in audit["quality_issues"]
            ))
            self.assertTrue(any(
                "chicago/high masked fraction" in issue
                for issue in audit["quality_issues"]
            ))

    def test_complete_chunks_with_archive_quality_failure_are_not_complete(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingCoreConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                output_root=root / "output", transient_root=root / "transient",
                locations=(LOCATIONS["chicago"],), keep_transient=True,
            )
            chunk = config.chunks()[0]
            payload = {
                "completeness": {
                    "observation_missingness": {
                        "masked_windows": [{
                            "site": "chicago", "kind": "high",
                            "date": "2024-01-01",
                            "missing_bins": ["2024-01-01T09:00:00+00:00"],
                        }],
                    },
                },
            }
            manifest = {
                "schema_version": STREAM_SCHEMA_VERSION,
                "identity_hash": config.identity_hash,
                "config": config.identity(),
                "status": "running",
                "chunks": {chunk.chunk_id: {"status": "verified"}},
            }
            with (
                patch(
                    "kalshiwx.streaming_core._load_or_create_manifest",
                    return_value=manifest,
                ),
                patch(
                    "kalshiwx.streaming_core.verify_completed_chunk",
                    return_value=payload,
                ),
            ):
                result = build_streaming_core(config)
            self.assertEqual(result["status"], "quality_failed")
            self.assertFalse(result["observation_archive_readiness"]["ready"])
            self.assertTrue(result["observation_archive_readiness"]["quality_issues"])


class StreamingCoreMigrationTests(unittest.TestCase):
    def test_v2_upgrade_preserves_outputs_but_requires_authentic_reacquisition(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "stream"
            transient = root / "transient"
            config = StreamingCoreConfig(
                date(2024, 1, 1), date(2024, 1, 2),
                output_root=output,
                transient_root=transient,
                locations=(LOCATIONS["chicago"],),
                chunk_days=1,
                upgrade_legacy_v2=True,
            )
            completed = CoreChunk(date(2024, 1, 1), date(2024, 1, 1))
            records = []
            for kind in ("high", "low"):
                path = output / "shards-v2" / "chicago" / kind / f"{completed.chunk_id}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                feature_names = np.asarray(["asos_tmpf", "asos_available"])
                sequence = np.empty((1, 8, 2), dtype=np.float32)
                sequence[:, :, 0] = 70.0
                sequence[:, :, 1] = 1.0
                np.savez_compressed(
                    path,
                    schema_version=np.asarray(V2_SHARD_SCHEMA_VERSION),
                    base_schema_version=np.asarray(V2_SITE_SCHEMA_VERSION),
                    config_identity_hash=np.asarray(config.legacy_v2_identity_hash),
                    chunk_id=np.asarray(completed.chunk_id),
                    site=np.asarray("chicago"),
                    kind=np.asarray(kind),
                    dates=np.asarray(completed.dates),
                    sequence=sequence,
                    target=np.asarray([40.0], dtype=np.float32),
                    baseline=np.asarray([39.5], dtype=np.float32),
                    feature_names=feature_names,
                    raw_inventory_sha256=np.asarray("a" * 64),
                    availability_policy_json=np.asarray(
                        json.dumps(AVAILABILITY_POLICY, sort_keys=True)
                    ),
                    observation_missingness_policy_json=np.asarray(
                        json.dumps(V2_OBSERVATION_MISSINGNESS_POLICY, sort_keys=True)
                    ),
                )
                records.append({
                    "path": str(path),
                    "byte_count": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "site": "chicago",
                    "kind": kind,
                    "samples": 1,
                    "first_date": "2024-01-01",
                    "last_date": "2024-01-01",
                    "raw_inventory_sha256": "a" * 64,
                })
            chunk_payload = {
                "schema_version": V2_CHUNK_SCHEMA_VERSION,
                "config_identity_hash": config.legacy_v2_identity_hash,
                "chunk_id": completed.chunk_id,
                "start": completed.start.isoformat(),
                "end": completed.end.isoformat(),
                "completeness": {
                    "expected_site_dates": 1,
                    "complete_site_dates": 1,
                    "missing_site_dates": [],
                    "observation_missingness": {
                        "policy": V2_OBSERVATION_MISSINGNESS_POLICY,
                        "expected_windows": 2,
                        "masked_windows_count": 0,
                        "masked_windows": [],
                        "quality_issues": [],
                        "ready": True,
                    },
                },
                "missing_lanes": [],
                "shards": records,
            }
            chunk_path = output / "chunks-v2" / f"{completed.chunk_id}.json"
            chunk_path.parent.mkdir(parents=True)
            chunk_path.write_text(json.dumps(chunk_payload), encoding="utf-8")
            failed = CoreChunk(date(2024, 1, 2), date(2024, 1, 2))
            failed_root = transient / failed.chunk_id
            failed_root.mkdir(parents=True)
            marker = failed_root / ".kalshiwx-streaming-core-transient.json"
            marker.write_text(json.dumps({
                "schema_version": V2_MARKER_SCHEMA_VERSION,
                "identity_hash": config.legacy_v2_identity_hash,
                "chunk_id": failed.chunk_id,
                "created_at": "2024-01-03T00:00:00+00:00",
            }), encoding="utf-8")
            retained = failed_root / "authentic.buf"
            retained.write_bytes(b"retained authentic input")
            output.mkdir(exist_ok=True)
            config.manifest_path.write_text(json.dumps({
                "schema_version": V2_STREAM_SCHEMA_VERSION,
                "identity_hash": config.legacy_v2_identity_hash,
                "config": config.legacy_v2_identity(),
                "status": "failed",
                "chunks": {
                    completed.chunk_id: {
                        "status": "cleaned",
                        "manifest_path": str(chunk_path),
                        "manifest_bytes": chunk_path.stat().st_size,
                        "manifest_sha256": sha256_file(chunk_path),
                    },
                    failed.chunk_id: {"status": "failed"},
                },
            }), encoding="utf-8")

            upgraded = _load_or_create_manifest(config)

            self.assertEqual(upgraded["schema_version"], STREAM_SCHEMA_VERSION)
            self.assertEqual(upgraded["identity_hash"], config.identity_hash)
            self.assertEqual(retained.read_bytes(), b"retained authentic input")
            self.assertEqual(
                json.loads(marker.read_text())["schema_version"], MARKER_SCHEMA_VERSION,
            )
            backup = output / "legacy-v2-backup"
            self.assertTrue((backup / "manifest.json").is_file())
            self.assertTrue((backup / "chunks-v2" / chunk_path.name).is_file())
            self.assertTrue(
                (backup / "transient-markers" / f"{failed.chunk_id}.json").is_file()
            )
            for record in records:
                with np.load(record["path"], allow_pickle=False) as values:
                    self.assertEqual(
                        str(values["schema_version"]), V2_SHARD_SCHEMA_VERSION,
                    )
                original = Path(record["path"])
                backup_shard = backup / original.resolve().relative_to(output.resolve())
                self.assertEqual(sha256_file(original), sha256_file(backup_shard))
            completed_entry = upgraded["chunks"][completed.chunk_id]
            self.assertEqual(completed_entry["status"], "reacquire_required")
            self.assertNotIn("manifest_path", completed_entry)
            self.assertFalse(
                completed_entry["legacy_v2_artifacts"]["eligible_for_v3_reuse"]
            )
            self.assertEqual(
                upgraded["schema_migration"]["compact_shards_reused"], [],
            )
            self.assertFalse((output / "shards-v3").exists())

            # Marker adoption is resumable after the root commit.
            marker.write_bytes(
                (backup / "transient-markers" / f"{failed.chunk_id}.json")
                .read_bytes()
            )
            resumed = _load_or_create_manifest(config)
            self.assertEqual(resumed["identity_hash"], config.identity_hash)
            self.assertEqual(
                json.loads(marker.read_text())["schema_version"], MARKER_SCHEMA_VERSION,
            )

    def test_direct_v1_to_v3_promotion_is_forbidden(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingCoreConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                output_root=root / "stream", transient_root=root / "transient",
                locations=(LOCATIONS["chicago"],), upgrade_legacy_v1=True,
            )
            config.output_root.mkdir(parents=True)
            config.manifest_path.write_text(json.dumps({
                "schema_version": LEGACY_STREAM_SCHEMA_VERSION,
                "identity_hash": config.legacy_v1_identity_hash,
                "config": config.legacy_v1_identity(),
                "chunks": {},
            }), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "V1-to-V3 promotion is forbidden"):
                _load_or_create_manifest(config)


if __name__ == "__main__":
    unittest.main()
