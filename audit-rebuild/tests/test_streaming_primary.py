from datetime import date, datetime, timedelta, timezone
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

import numpy as np

from kalshiwx.final_cli_labels import (
    CONTRACT_POLICY_ID, SELECTOR_POLICY_ID, SELECTOR_SCHEMA_VERSION,
    CliProductInput, identity_for, select_final_cli_label,
)
from kalshiwx.bufkit import Profile, Station, SurfaceForecast
from kalshiwx.chicago_features import (
    ChicagoDataset,
    PRIMARY_SITE_SCHEMA_VERSION,
    primary_feature_names,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.cli_archive import AfosBulkClient
from kalshiwx.streaming_primary import (
    CHUNK_SCHEMA_VERSION,
    PRIMARY_POLICY,
    SHARD_SCHEMA_VERSION,
    STREAM_SCHEMA_VERSION,
    CoreChunk,
    StreamingPrimaryConfig,
    _acquire_primary_chunk,
    _expected_primary_tensor_structure,
    _primary_completeness,
    _write_shard,
    prepare_label_cache,
    verify_shard,
)


UTC = timezone.utc


def cli_raw(*, high="40", low="20", period="YESTERDAY"):
    return (
        "001\nCDUS43 KLOT 021200\nCLIMDW\n\nCLIMATE REPORT\n"
        "NATIONAL WEATHER SERVICE CHICAGO IL\n"
        "600 AM CST TUE JAN 2 2024\n\n"
        "...THE CHICAGO-MIDWAY AIRPORT IL CLIMATE SUMMARY FOR "
        "JANUARY 1 2024...\nTEMPERATURE (F)\n"
        f" {period}\n  MAXIMUM         {high}    300 PM\n"
        f"  MINIMUM         {low}    600 AM\n\nPRECIPITATION (IN)\n"
    ).encode()


def cli_zip(raw=None):
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_STORED) as archive:
        archive.writestr("CLIMDW_202401021200.txt", raw or cli_raw())
    return stream.getvalue()


def cli_selection(*, high="40", low="20"):
    raw = cli_raw(high=high, low=low)
    product = CliProductInput(
        product_id="202401021200-KLOT-CDUS43-CLIMDW",
        entered_at="2024-01-02T12:00:00Z", pil="CLIMDW", cccc="KLOT",
        raw_bytes=raw, archive_count=1, source_url="https://archive.test/query",
    )
    return select_final_cli_label(
        identity_for("chicago", date(2024, 1, 1)), (product,),
        query_window_id="test-checksum-complete-window",
    )


def primary_sequence(site, kind, dates):
    names = primary_feature_names()
    rows = []
    for target_text in dates:
        expected = _expected_primary_tensor_structure(
            site, kind, date.fromisoformat(target_text),
        )
        row = np.full((expected["length"], len(names)), np.nan, dtype=np.float32)
        for model in ("gfs", "rap", "hrrr"):
            mask = np.asarray(expected["model_masks"][model], dtype=np.float32)
            row[:, names.index(f"{model}_available")] = mask
            row[mask == 1, names.index(f"{model}_surface_T2MS")] = 280.0
        row[:, names.index("settlement_window")] = expected["settlement_window"]
        row[:, names.index("hours_from_settlement_start")] = expected[
            "hours_from_settlement_start"
        ]
        angle = 2.0 * np.pi * date.fromisoformat(target_text).timetuple().tm_yday / 365.25
        row[:, names.index("day_sin")] = np.sin(angle)
        row[:, names.index("day_cos")] = np.cos(angle)
        rows.append(row)
    return np.stack(rows)


class StreamingPrimaryTests(unittest.TestCase):
    def test_identity_and_features_contain_no_asos(self):
        config = StreamingPrimaryConfig(
            date(2024, 1, 1), date(2024, 1, 1),
            locations=(LOCATIONS["chicago"],),
        )
        self.assertEqual(config.identity()["schema_version"], STREAM_SCHEMA_VERSION)
        self.assertNotIn("observation", json.dumps(config.identity()).lower())
        self.assertTrue(PRIMARY_POLICY["historical_asos"].startswith("excluded"))
        self.assertFalse(any(
            name.startswith("asos_") for name in primary_feature_names()
        ))

    def test_future_incomplete_afos_annual_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "checksum-complete AFOS annual"):
            StreamingPrimaryConfig(
                date(2026, 1, 1), date(2026, 1, 1),
                locations=(LOCATIONS["chicago"],),
            )

    def test_raw_afos_cache_selects_lane_and_authenticates_query(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingPrimaryConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                output_root=root / "output", transient_root=root / "transient",
                locations=(LOCATIONS["chicago"],),
                afos_base_url="https://archive.example.test",
            )
            calls = []
            client = AfosBulkClient(
                config.afos_base_url,
                transport=lambda url: calls.append(url) or cli_zip(),
            )
            records, labels, query_window_id = prepare_label_cache(
                config, config.chunks()[0], root / "archive", client=client,
            )
            selection = labels[("chicago", "2024-01-01")]
            self.assertEqual((selection.high.status, selection.high.value_f), (
                "numeric", 40,
            ))
            self.assertEqual((selection.low.status, selection.low.value_f), (
                "numeric", 20,
            ))
            self.assertEqual(
                selection.high.available_at,
                datetime(2024, 1, 2, 12, tzinfo=UTC),
            )
            self.assertTrue(query_window_id.startswith(
                "afos_target_year_through_next_jan15_expiration_proxy_v1:"
            ))
            self.assertEqual(len(calls), 1)
            self.assertTrue(records[0]["query_complete"])

    def test_overlapping_year_queries_deduplicate_authenticated_product(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingPrimaryConfig(
                date(2023, 12, 31), date(2024, 1, 1),
                output_root=root / "output", transient_root=root / "transient",
                locations=(LOCATIONS["chicago"],),
                afos_base_url="https://archive.example.test",
            )
            client = AfosBulkClient(
                config.afos_base_url, transport=lambda _url: cli_zip(),
            )
            with patch("kalshiwx.cli_archive.time.sleep"):
                records, labels, _query = prepare_label_cache(
                    config, config.chunks()[0], root / "archive", client=client,
                )
            self.assertEqual(len(records), 2)
            self.assertEqual(
                labels[("chicago", "2024-01-01")].high.value_f, 40,
            )
            self.assertEqual(
                labels[("chicago", "2023-12-31")].status,
                "quarantined_absent",
            )

    def test_sparse_lane_quarantine_downloads_only_numeric_lane_cycles(self):
        class FakeArchive:
            calls = []

            def __init__(self, base_url, workers):
                self.base_url = base_url

            def filenames(self, initialized_at, model):
                return [f"{'gfs3' if model == 'gfs' else model}_kmdw.buf"]

            def listing_evidence(self, initialized_at, model):
                return self.filenames(initialized_at, model), "a" * 64, 100

            def model_url(self, initialized_at, model):
                return f"https://models.test/{initialized_at:%Y%m%d%H}/{model}/"

            def download(self, initialized_at, model, filename, destination):
                self.calls.append((initialized_at, model, filename))
                destination.parent.mkdir(parents=True, exist_ok=True)
                value = initialized_at.isoformat().encode()
                destination.write_bytes(value)
                return value

        location = LOCATIONS["chicago"]

        def fake_parse(text, max_lead, station_hint):
            initialized = datetime.fromisoformat(text)
            station = Station(
                station_hint, "725340", location.latitude, location.longitude,
                location.elevation_m, True,
            )
            return [
                Profile(
                    station, initialized, initialized + timedelta(hours=lead),
                    float(lead), ("PRES", "TMPC"),
                    ({"PRES": 1000.0, "TMPC": 20.0},),
                )
                for lead in range(int(max_lead) + 1)
            ]

        def fake_surface(_text, initialized, max_lead):
            return [
                SurfaceForecast(
                    initialized + timedelta(hours=lead), {"T2MS": 280.0},
                )
                for lead in range(int(max_lead) + 1)
            ]

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingPrimaryConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                output_root=root / "output", transient_root=root / "transient",
                locations=(location,), download_workers=1,
            )
            selection = cli_selection(high="40", low="M")
            self.assertEqual(selection.high.status, "numeric")
            self.assertEqual(selection.low.status, "missing")
            FakeArchive.calls = []
            with (
                patch(
                    "kalshiwx.streaming_primary.prepare_label_cache",
                    return_value=([], {("chicago", "2024-01-01"): selection}, "q"),
                ),
                patch("kalshiwx.streaming_primary.ArchiveClient", FakeArchive),
                patch("kalshiwx.streaming_primary.parse", fake_parse),
                patch("kalshiwx.streaming_primary.parse_surface", fake_surface),
                patch("kalshiwx.streaming_primary.validate_primary_model_component"),
            ):
                database, _records = _acquire_primary_chunk(
                    config, config.chunks()[0], root / "chunk",
                )
            self.assertEqual(len(FakeArchive.calls), 3)
            self.assertEqual(
                {model for _initialized, model, _filename in FakeArchive.calls},
                {"gfs", "rap", "hrrr"},
            )
            import sqlite3
            with sqlite3.connect(database) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT target_kind,status FROM primary_label_status "
                        "ORDER BY target_kind"
                    ).fetchall(),
                    [("high", "numeric"), ("low", "missing")],
                )
                self.assertEqual(
                    db.execute(
                        "SELECT DISTINCT target_kind FROM primary_model_sources"
                    ).fetchall(),
                    [("high",)],
                )
                self.assertEqual(
                    db.execute(
                        "SELECT status,model_component_count FROM dataset_samples"
                    ).fetchone(),
                    ("complete", 3),
                )
            corrupt = (
                root / "chunk/archive/bufkit/2024010106/gfs/gfs3_kmdw.buf"
            )
            corrupt.write_bytes(b"corrupt")
            with (
                patch(
                    "kalshiwx.streaming_primary.prepare_label_cache",
                    return_value=([], {("chicago", "2024-01-01"): selection}, "q"),
                ),
                patch("kalshiwx.streaming_primary.ArchiveClient", FakeArchive),
                patch("kalshiwx.streaming_primary.parse", fake_parse),
                patch("kalshiwx.streaming_primary.parse_surface", fake_surface),
                patch("kalshiwx.streaming_primary.validate_primary_model_component"),
            ):
                _acquire_primary_chunk(
                    config, config.chunks()[0], root / "chunk",
                )
            self.assertEqual(len(FakeArchive.calls), 6)
            self.assertNotEqual(corrupt.read_bytes(), b"corrupt")

    def test_verified_absent_cycle_quarantines_only_that_lane(self):
        import sqlite3
        import urllib.error

        from kalshiwx.streaming_primary import (
            _primary_model_source_inventory,
            _primary_source_absence_inventory,
        )

        location = LOCATIONS["chicago"]

        class FakeArchive:
            calls = []
            absent = ("rap", 9)

            def __init__(self, base_url, workers):
                self.base_url = base_url

            def listing_evidence(self, initialized_at, model):
                names = [f"{'gfs3' if model == 'gfs' else model}_kmdw.buf"]
                if (model, initialized_at.hour) == FakeArchive.absent:
                    names = [f"{model}_kaaa.buf"]
                return names, "a" * 64, 100

            def filenames(self, initialized_at, model):
                return self.listing_evidence(initialized_at, model)[0]

            def model_url(self, initialized_at, model):
                return (
                    f"{self.base_url}/{initialized_at:%Y/%m/%d}/bufkit/"
                    f"{initialized_at:%H}/{model}/"
                )

            def download(self, initialized_at, model, filename, destination):
                FakeArchive.calls.append((initialized_at, model, filename))
                destination.parent.mkdir(parents=True, exist_ok=True)
                value = initialized_at.isoformat().encode()
                destination.write_bytes(value)
                return value

        def fake_parse(text, max_lead, station_hint):
            initialized = datetime.fromisoformat(text)
            station = Station(
                station_hint, "725340", location.latitude, location.longitude,
                location.elevation_m, True,
            )
            return [
                Profile(
                    station, initialized, initialized + timedelta(hours=lead),
                    float(lead), ("PRES", "TMPC"),
                    ({"PRES": 1000.0, "TMPC": 20.0},),
                )
                for lead in range(int(max_lead) + 1)
            ]

        def fake_surface(_text, initialized, max_lead):
            return [
                SurfaceForecast(
                    initialized + timedelta(hours=lead), {"T2MS": 280.0},
                )
                for lead in range(int(max_lead) + 1)
            ]

        def acquire(root):
            selection = cli_selection(high="40", low="20")
            with (
                patch(
                    "kalshiwx.streaming_primary.prepare_label_cache",
                    return_value=(
                        [], {("chicago", "2024-01-01"): selection}, "q",
                    ),
                ),
                patch("kalshiwx.streaming_primary.ArchiveClient", FakeArchive),
                patch("kalshiwx.streaming_primary.parse", fake_parse),
                patch("kalshiwx.streaming_primary.parse_surface", fake_surface),
                patch(
                    "kalshiwx.streaming_primary.validate_primary_model_component"
                ),
            ):
                config = StreamingPrimaryConfig(
                    date(2024, 1, 1), date(2024, 1, 1),
                    output_root=root / "output",
                    transient_root=root / "transient",
                    locations=(location,), download_workers=1,
                )
                database, _records = _acquire_primary_chunk(
                    config, config.chunks()[0], root / "chunk",
                )
                return config, database

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            FakeArchive.calls = []
            config, database = acquire(root)
            # The 09Z RAP station file is absent: the high lane quarantines
            # with retained evidence while the low lane stays evaluable.
            self.assertEqual(len(FakeArchive.calls), 3)
            self.assertTrue(all(
                initialized.hour in {18, 21}
                for initialized, _model, _filename in FakeArchive.calls
            ))
            with sqlite3.connect(database) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT status,data_flag,model_component_count,"
                        "failure_reason FROM dataset_samples"
                    ).fetchone(),
                    ("complete", "OK", 3, None),
                )
                self.assertEqual(
                    db.execute(
                        "SELECT target_kind,model FROM primary_source_absences"
                    ).fetchall(),
                    [("high", "rap")],
                )
                self.assertEqual(
                    db.execute(
                        "SELECT DISTINCT target_kind FROM primary_model_sources"
                    ).fetchall(),
                    [("low",)],
                )
                self.assertEqual(
                    db.execute(
                        "SELECT high_f,low_f FROM climate_labels"
                    ).fetchone(),
                    (None, 20.0),
                )
                evidence = json.loads(db.execute(
                    "SELECT evidence_json FROM primary_source_absences"
                ).fetchone()[0])
            self.assertEqual(
                evidence["absence_kind"], "station_file_absent_from_listing",
            )
            self.assertEqual(evidence["listing_entry_count"], 1)
            completeness = _primary_completeness(
                database, config, config.chunks()[0],
            )
            self.assertTrue(completeness["ready"])
            self.assertEqual(completeness["evaluable_lane_dates"], 1)
            self.assertEqual(completeness["source_absent_lane_dates"], 1)
            absence_records, absence_hash = _primary_source_absence_inventory(
                database, config, config.chunks()[0],
            )
            self.assertEqual(len(absence_records), 1)
            self.assertEqual(len(absence_hash), 64)
            source_records, _hash = _primary_model_source_inventory(
                database, config, config.chunks()[0],
            )
            self.assertEqual(len(source_records), 3)
            # A rerun re-derives the absence from a fresh listing instead of
            # trusting the stored row.
            FakeArchive.calls = []
            config, database = acquire(root)
            completeness = _primary_completeness(
                database, config, config.chunks()[0],
            )
            self.assertTrue(completeness["ready"])
            self.assertEqual(completeness["source_absent_lane_dates"], 1)

    def test_corrupt_cached_bufkit_is_dropped_and_retried(self):
        import sqlite3

        location = LOCATIONS["chicago"]

        class FakeArchive:
            calls = []
            poisoned = {("gfs", 6): 1}

            def __init__(self, base_url, workers):
                self.base_url = base_url

            def listing_evidence(self, initialized_at, model):
                return (
                    [f"{'gfs3' if model == 'gfs' else model}_kmdw.buf"],
                    "a" * 64, 100,
                )

            def filenames(self, initialized_at, model):
                return self.listing_evidence(initialized_at, model)[0]

            def model_url(self, initialized_at, model):
                return (
                    f"{self.base_url}/{initialized_at:%Y/%m/%d}/bufkit/"
                    f"{initialized_at:%H}/{model}/"
                )

            def download(self, initialized_at, model, filename, destination):
                if destination.exists() and destination.stat().st_size:
                    return destination.read_bytes()
                FakeArchive.calls.append((initialized_at, model))
                key = (model, initialized_at.hour)
                remaining = FakeArchive.poisoned.get(key, 0)
                if remaining:
                    FakeArchive.poisoned[key] = remaining - 1
                    value = b"corrupt-not-a-timestamp"
                else:
                    value = initialized_at.isoformat().encode()
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(value)
                return value

        def fake_parse(text, max_lead, station_hint):
            initialized = datetime.fromisoformat(text)
            station = Station(
                station_hint, "725340", location.latitude, location.longitude,
                location.elevation_m, True,
            )
            return [
                Profile(
                    station, initialized, initialized + timedelta(hours=lead),
                    float(lead), ("PRES", "TMPC"),
                    ({"PRES": 1000.0, "TMPC": 20.0},),
                )
                for lead in range(int(max_lead) + 1)
            ]

        def fake_surface(text, initialized, max_lead):
            return [
                SurfaceForecast(
                    initialized + timedelta(hours=lead), {"T2MS": 280.0},
                )
                for lead in range(int(max_lead) + 1)
            ]

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingPrimaryConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                output_root=root / "output", transient_root=root / "transient",
                locations=(location,), download_workers=1,
            )
            selection = cli_selection(high="40", low="20")
            patches = (
                patch(
                    "kalshiwx.streaming_primary.prepare_label_cache",
                    return_value=([], {("chicago", "2024-01-01"): selection}, "q"),
                ),
                patch("kalshiwx.streaming_primary.ArchiveClient", FakeArchive),
                patch("kalshiwx.streaming_primary.parse", fake_parse),
                patch("kalshiwx.streaming_primary.parse_surface", fake_surface),
                patch("kalshiwx.streaming_primary.validate_primary_model_component"),
            )
            FakeArchive.calls = []
            FakeArchive.poisoned = {("gfs", 6): 1}
            with patches[0], patches[1], patches[2], patches[3], patches[4]:
                database, _records = _acquire_primary_chunk(
                    config, config.chunks()[0], root / "chunk",
                )
            # A one-shot transfer garble heals inside the same acquisition:
            # the poisoned bytes are dropped and the immediate refetch passes.
            with sqlite3.connect(database) as db:
                status, components = db.execute(
                    "SELECT status,model_component_count FROM dataset_samples"
                ).fetchone()
                absences = db.execute(
                    "SELECT COUNT(*) FROM primary_source_absences"
                ).fetchone()[0]
            self.assertEqual((status, components), ("complete", 6))
            self.assertEqual(absences, 0)
            self.assertTrue(
                (root / "chunk/archive/bufkit/2024010106/gfs/gfs3_kmdw.buf").exists()
            )
            gfs_downloads = [
                key for key in FakeArchive.calls if key[1] == "gfs"
            ]
            self.assertEqual(len(gfs_downloads), 3)

    def test_persistently_defective_content_quarantines_lane(self):
        import sqlite3

        location = LOCATIONS["chicago"]

        class FakeArchive:
            def __init__(self, base_url, workers):
                self.base_url = base_url

            def listing_evidence(self, initialized_at, model):
                return (
                    [f"{'gfs3' if model == 'gfs' else model}_kmdw.buf"],
                    "a" * 64, 100,
                )

            def filenames(self, initialized_at, model):
                return self.listing_evidence(initialized_at, model)[0]

            def model_url(self, initialized_at, model):
                return (
                    f"{self.base_url}/{initialized_at:%Y/%m/%d}/bufkit/"
                    f"{initialized_at:%H}/{model}/"
                )

            def download(self, initialized_at, model, filename, destination):
                if destination.exists() and destination.stat().st_size:
                    return destination.read_bytes()
                if (model, initialized_at.hour) == ("gfs", 6):
                    value = b"permanently-defective-archive-file"
                else:
                    value = initialized_at.isoformat().encode()
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(value)
                return value

        def fake_parse(text, max_lead, station_hint):
            initialized = datetime.fromisoformat(text)
            station = Station(
                station_hint, "725340", location.latitude, location.longitude,
                location.elevation_m, True,
            )
            return [
                Profile(
                    station, initialized, initialized + timedelta(hours=lead),
                    float(lead), ("PRES", "TMPC"),
                    ({"PRES": 1000.0, "TMPC": 20.0},),
                )
                for lead in range(int(max_lead) + 1)
            ]

        def fake_surface(text, initialized, max_lead):
            return [
                SurfaceForecast(
                    initialized + timedelta(hours=lead), {"T2MS": 280.0},
                )
                for lead in range(int(max_lead) + 1)
            ]

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = StreamingPrimaryConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                output_root=root / "output", transient_root=root / "transient",
                locations=(location,), download_workers=1,
            )
            selection = cli_selection(high="40", low="20")
            with (
                patch(
                    "kalshiwx.streaming_primary.prepare_label_cache",
                    return_value=(
                        [], {("chicago", "2024-01-01"): selection}, "q",
                    ),
                ),
                patch("kalshiwx.streaming_primary.ArchiveClient", FakeArchive),
                patch("kalshiwx.streaming_primary.parse", fake_parse),
                patch("kalshiwx.streaming_primary.parse_surface", fake_surface),
                patch(
                    "kalshiwx.streaming_primary.validate_primary_model_component"
                ),
            ):
                database, _records = _acquire_primary_chunk(
                    config, config.chunks()[0], root / "chunk",
                )
            with sqlite3.connect(database) as db:
                status, components = db.execute(
                    "SELECT status,model_component_count FROM dataset_samples"
                ).fetchone()
                rows = db.execute(
                    "SELECT target_kind,model,evidence_json "
                    "FROM primary_source_absences"
                ).fetchall()
            self.assertEqual((status, components), ("complete", 3))
            self.assertEqual([(row[0], row[1]) for row in rows], [("high", "gfs")])
            evidence = json.loads(rows[0][2])
            self.assertEqual(
                evidence["absence_kind"], "station_file_defective_content",
            )
            self.assertEqual(len(evidence["raw_sha256"]), 64)
            self.assertIn("failure_reason", evidence)
            completeness = _primary_completeness(
                database, config, config.chunks()[0],
            )
            self.assertTrue(completeness["ready"])
            self.assertEqual(completeness["source_absent_lane_dates"], 1)

    def test_run_listing_http_404_quarantines_every_lane_cycle(self):
        import sqlite3
        import urllib.error

        location = LOCATIONS["chicago"]

        class FakeArchive:
            def __init__(self, base_url, workers):
                self.base_url = base_url

            def listing_evidence(self, initialized_at, model):
                raise urllib.error.HTTPError(
                    self.model_url(initialized_at, model), 404,
                    "Not Found", None, None,
                )

            def model_url(self, initialized_at, model):
                return (
                    f"{self.base_url}/{initialized_at:%Y/%m/%d}/bufkit/"
                    f"{initialized_at:%H}/{model}/"
                )

            def download(self, initialized_at, model, filename, destination):
                raise AssertionError("absent runs must never download")

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection = cli_selection(high="40", low="20")
            with (
                patch(
                    "kalshiwx.streaming_primary.prepare_label_cache",
                    return_value=(
                        [], {("chicago", "2024-01-01"): selection}, "q",
                    ),
                ),
                patch("kalshiwx.streaming_primary.ArchiveClient", FakeArchive),
                patch(
                    "kalshiwx.streaming_primary.validate_primary_model_component"
                ),
            ):
                config = StreamingPrimaryConfig(
                    date(2024, 1, 1), date(2024, 1, 1),
                    output_root=root / "output",
                    transient_root=root / "transient",
                    locations=(location,), download_workers=1,
                )
                database, _records = _acquire_primary_chunk(
                    config, config.chunks()[0], root / "chunk",
                )
            with sqlite3.connect(database) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT status,data_flag,model_component_count,"
                        "failure_reason FROM dataset_samples"
                    ).fetchone(),
                    ("incomplete", "MISSING_DATA", 0, "primary_source_absent"),
                )
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM primary_source_absences"
                    ).fetchone()[0],
                    6,
                )
                self.assertEqual(
                    db.execute(
                        "SELECT high_f,low_f FROM climate_labels"
                    ).fetchone(),
                    (None, None),
                )
            completeness = _primary_completeness(
                database, config, config.chunks()[0],
            )
            self.assertTrue(completeness["ready"])
            self.assertEqual(completeness["evaluable_lane_dates"], 0)
            self.assertEqual(completeness["source_absent_lane_dates"], 2)

    def test_transient_listing_failure_remains_fail_closed(self):
        import sqlite3
        import urllib.error

        location = LOCATIONS["chicago"]

        class FakeArchive:
            def __init__(self, base_url, workers):
                self.base_url = base_url

            def listing_evidence(self, initialized_at, model):
                raise urllib.error.URLError("temporary failure")

            def model_url(self, initialized_at, model):
                return (
                    f"{self.base_url}/{initialized_at:%Y/%m/%d}/bufkit/"
                    f"{initialized_at:%H}/{model}/"
                )

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            selection = cli_selection(high="40", low="20")
            with (
                patch(
                    "kalshiwx.streaming_primary.prepare_label_cache",
                    return_value=(
                        [], {("chicago", "2024-01-01"): selection}, "q",
                    ),
                ),
                patch("kalshiwx.streaming_primary.ArchiveClient", FakeArchive),
            ):
                config = StreamingPrimaryConfig(
                    date(2024, 1, 1), date(2024, 1, 1),
                    output_root=root / "output",
                    transient_root=root / "transient",
                    locations=(location,), download_workers=1,
                )
                database, _records = _acquire_primary_chunk(
                    config, config.chunks()[0], root / "chunk",
                )
            with sqlite3.connect(database) as db:
                status, reason = db.execute(
                    "SELECT status,failure_reason FROM dataset_samples"
                ).fetchone()
                absence_count = db.execute(
                    "SELECT COUNT(*) FROM primary_source_absences"
                ).fetchone()[0]
            self.assertEqual(status, "incomplete")
            self.assertIn("temporary failure", reason)
            self.assertEqual(absence_count, 0)
            completeness = _primary_completeness(
                database, config, config.chunks()[0],
            )
            self.assertFalse(completeness["ready"])

    def test_primary_shard_rejects_asos_channel(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01"]),
                sequence=np.ones((1, 2, 2), dtype=np.float32),
                target=np.asarray([40.0], dtype=np.float32),
                baseline=np.asarray([39.0], dtype=np.float32),
                feature_names=["gfs_available", "asos_tmpf"],
            )
            with self.assertRaisesRegex(ValueError, "exact allowlist"):
                config = StreamingPrimaryConfig(
                    date(2024, 1, 1), date(2024, 1, 1),
                    locations=(LOCATIONS["chicago"],),
                )
                _write_shard(
                    root / "bad.npz", site="chicago", kind="high",
                    chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                    dataset=dataset, raw_inventory_sha256="a" * 64,
                    config_identity_hash="b" * 64,
                    corpus_policy=config.corpus_policy(),
                    expected_dates=["2024-01-01"],
                    label_available_at=["2024-01-02T12:00:00Z"],
                )

    def test_primary_shard_round_trip_has_explicit_identity(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = primary_feature_names()
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01"]),
                sequence=primary_sequence("chicago", "high", ["2024-01-01"]),
                target=np.asarray([40.0], dtype=np.float32),
                baseline=np.asarray([39.0], dtype=np.float32),
                feature_names=names,
            )
            config = StreamingPrimaryConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                locations=(LOCATIONS["chicago"],),
            )
            record = _write_shard(
                root / "good.npz", site="chicago", kind="high",
                chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                dataset=dataset, raw_inventory_sha256="a" * 64,
                config_identity_hash="b" * 64,
                corpus_policy=config.corpus_policy(),
                expected_dates=["2024-01-01"],
                label_available_at=["2024-01-02T12:00:00Z"],
            )
            self.assertTrue(verify_shard(
                record, expected_identity_hash="b" * 64,
                expected_corpus_policy=config.corpus_policy(),
                expected_chunk_id="20240101-20240101",
            )["verified"])
            with np.load(record["path"], allow_pickle=False) as values:
                self.assertEqual(str(values["schema_version"]), SHARD_SCHEMA_VERSION)
                self.assertEqual(
                    str(values["base_schema_version"]), PRIMARY_SITE_SCHEMA_VERSION,
                )
                self.assertTrue(set(values["feature_names"].tolist()).isdisjoint(
                    {"asos_tmpf", "asos_available"},
                ))

    def test_primary_shard_rejects_structural_mask_tamper(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            names = primary_feature_names()
            sequence = primary_sequence("san-francisco", "low", ["2024-01-01"])
            mask_index = names.index("hrrr_available")
            self.assertEqual(sequence[0, -1, mask_index], 0.0)
            sequence[0, -1, mask_index] = 1.0
            dataset = ChicagoDataset(
                dates=np.asarray(["2024-01-01"]), sequence=sequence,
                target=np.asarray([40.0], dtype=np.float32),
                baseline=np.asarray([39.0], dtype=np.float32),
                feature_names=names,
            )
            config = StreamingPrimaryConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                locations=(LOCATIONS["san-francisco"],),
            )
            with self.assertRaisesRegex(ValueError, "structural availability"):
                _write_shard(
                    root / "bad-mask.npz", site="san-francisco", kind="low",
                    chunk=config.chunks()[0], dataset=dataset,
                    raw_inventory_sha256="a" * 64,
                    config_identity_hash="b" * 64,
                    corpus_policy=config.corpus_policy(),
                    expected_dates=["2024-01-01"],
                    label_available_at=["2024-01-02T12:00:00Z"],
                )

    def test_primary_shard_rejects_new_observation_or_missing_channel(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for label, names in (
                ("extra", [*primary_feature_names(), "nearby_asos_station_00_tmpf"]),
                ("missing", primary_feature_names()[:-1]),
            ):
                dataset = ChicagoDataset(
                    dates=np.asarray(["2024-01-01"]),
                    sequence=np.ones((1, 2, len(names)), dtype=np.float32),
                    target=np.asarray([40.0], dtype=np.float32),
                    baseline=np.asarray([39.0], dtype=np.float32),
                    feature_names=names,
                )
                with self.subTest(label=label), self.assertRaisesRegex(
                    ValueError, "exact allowlist",
                ):
                    config = StreamingPrimaryConfig(
                        date(2024, 1, 1), date(2024, 1, 1),
                        locations=(LOCATIONS["chicago"],),
                    )
                    _write_shard(
                        root / f"{label}.npz", site="chicago", kind="high",
                        chunk=CoreChunk(date(2024, 1, 1), date(2024, 1, 1)),
                        dataset=dataset, raw_inventory_sha256="a" * 64,
                        config_identity_hash="b" * 64,
                        corpus_policy=config.corpus_policy(),
                        expected_dates=["2024-01-01"],
                        label_available_at=["2024-01-02T12:00:00Z"],
                    )

    def test_primary_completeness_does_not_read_observation_tables(self):
        with TemporaryDirectory() as temporary:
            database = Path(temporary) / "primary.sqlite3"
            import sqlite3
            with sqlite3.connect(database) as db:
                provenance = {
                    "policy_sha256": "a" * 64,
                    "selector_schema_version": SELECTOR_SCHEMA_VERSION,
                    "selector_policy_id": SELECTOR_POLICY_ID,
                    "contract_policy_id": CONTRACT_POLICY_ID,
                    "source_tier": "NWS_CLI_proxy",
                    "exchange_exact": False,
                    "high": {
                        "value_f": 40,
                        "available_at": "2024-01-02T12:00:00Z",
                    },
                    "low": {
                        "value_f": 20,
                        "available_at": "2024-01-02T12:00:00Z",
                    },
                }
                db.executescript("""
                    CREATE TABLE grids(id INTEGER PRIMARY KEY,name TEXT);
                    CREATE TABLE dataset_samples(
                      grid_id INTEGER,target_date TEXT,status TEXT,data_flag TEXT,
                      failure_reason TEXT,model_component_count INTEGER
                    );
                    CREATE TABLE climate_labels(
                      grid_id INTEGER,valid_date TEXT,high_f REAL,low_f REAL
                    );
                    CREATE TABLE primary_label_status(
                      grid_id INTEGER,target_date TEXT,target_kind TEXT,status TEXT,
                      value_f INTEGER,available_at TEXT,selector_policy_sha256 TEXT,
                      provenance_json TEXT
                    );
                    CREATE TABLE primary_model_sources(
                      grid_id INTEGER,target_date TEXT,target_kind TEXT,model TEXT,
                      initialized_at TEXT,evidence_json TEXT
                    );
                    INSERT INTO grids VALUES(1,'chicago');
                    INSERT INTO dataset_samples VALUES(1,'2024-01-01','complete','OK',NULL,6);
                    INSERT INTO climate_labels VALUES(1,'2024-01-01',40,20);
                """)
                for kind, value in (("high", 40), ("low", 20)):
                    db.execute(
                        "INSERT INTO primary_label_status VALUES(?,?,?,?,?,?,?,?)",
                        (1, "2024-01-01", kind, "numeric", value,
                         "2024-01-02T12:00:00Z", "a" * 64,
                         json.dumps(provenance)),
                    )
                    for model in ("gfs", "rap", "hrrr"):
                        db.execute(
                            "INSERT INTO primary_model_sources VALUES(?,?,?,?,?,?)",
                            (1, "2024-01-01", kind, model, "x", "{}"),
                        )
            config = StreamingPrimaryConfig(
                date(2024, 1, 1), date(2024, 1, 1),
                locations=(LOCATIONS["chicago"],),
            )
            audit = _primary_completeness(database, config, config.chunks()[0])
            self.assertTrue(audit["ready"])
            self.assertFalse(audit["historical_asos_considered"])


if __name__ == "__main__":
    unittest.main()
