from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from threading import Barrier
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kalshiwx.locations import get_location
from kalshiwx.nbm_patch_cycle import (
    NBM_PATCH_FIELDS,
    _parallel_downloads,
    NbmPatchCycleConfig,
    cycle_provenance,
    default_feature_block,
    fixed_forecast_hours,
    run_nbm_patch_cycle,
    selected_grib_path,
)
from kalshiwx.patches import FINE_PATCH_SPEC
from kalshiwx.supplemental import DownloadedAsset


UTC = timezone.utc


class NbmPatchCycleHelpersTests(unittest.TestCase):
    def test_default_field_schema_is_exact_and_safely_centred(self):
        self.assertEqual(
            [field.selector.short_name for field in NBM_PATCH_FIELDS],
            ["2d", "2r", "tcc", "2t", "10wdir", "i10fg", "10si"],
        )
        self.assertEqual([field.scale for field in NBM_PATCH_FIELDS], [0.01] * 7)
        self.assertEqual(NBM_PATCH_FIELDS[0].offset, 273.15)
        self.assertEqual(NBM_PATCH_FIELDS[1].offset, 50.0)
        self.assertEqual(NBM_PATCH_FIELDS[4].offset, 180.0)

    def test_fixed_forecast_hours_rejects_gaps(self):
        self.assertEqual(fixed_forecast_hours([3, 1, 2, 2]), (1, 2, 3))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            fixed_forecast_hours([1, 3])
        with self.assertRaisesRegex(ValueError, "negative"):
            fixed_forecast_hours([-1, 0])

    def test_path_and_default_feature_block_are_stable(self):
        initialized = datetime(2026, 7, 15, 12, tzinfo=UTC)
        self.assertEqual(
            selected_grib_path(Path("selected"), initialized, 7),
            Path("selected/blend.20260715/12/core/blend.t12z.core.f007.co.selected.grib2"),
        )
        self.assertEqual(
            default_feature_block("core", "co", (1, 2, 3)),
            "core-co-surface-f001-f003-v1",
        )

    def test_config_keeps_init_separate_from_decision_cutoff(self):
        initialized = datetime(2026, 7, 15, 12, tzinfo=UTC)
        cutoff = datetime(2026, 7, 15, 14, tzinfo=UTC)
        config = NbmPatchCycleConfig(
            initialized, (1, 2), locations=(get_location("chicago"),),
            patch_specs=(FINE_PATCH_SPEC,), decision_cutoff=cutoff,
        )
        self.assertEqual(config.initialized_at, initialized)
        self.assertEqual(config.decision_cutoff, cutoff)
        self.assertEqual(config.identity()["decision_cutoff"], cutoff.isoformat())
        self.assertIn(config.identity_hash[:16], config.manifest_path.name)

    def test_download_workers_are_validated_and_do_not_change_artifact_identity(self):
        initialized = datetime(2026, 7, 15, 12, tzinfo=UTC)
        common = {
            "initialized_at": initialized,
            "forecast_hours": (1, 2),
            "locations": (get_location("chicago"),),
            "patch_specs": (FINE_PATCH_SPEC,),
        }
        serial = NbmPatchCycleConfig(**common, download_workers=1)
        parallel = NbmPatchCycleConfig(**common, download_workers=6)
        self.assertEqual(serial.identity_hash, parallel.identity_hash)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            NbmPatchCycleConfig(**common, download_workers=0)

    def test_parallel_downloads_preserve_forecast_hour_order(self):
        barrier = Barrier(3)
        updates = []

        def worker(hour):
            barrier.wait(timeout=2)
            return DownloadedAsset(
                source="test", url=f"https://example.test/{hour}",
                local_path=f"{hour}.grib2", fetched_at="2026-07-15T12:00:00+00:00",
                byte_count=hour, sha256=str(hour), metadata={"hour": hour},
            )

        assets = _parallel_downloads(
            (1, 2, 3), worker, max_workers=3,
            progress=lambda completed, total: updates.append((completed, total)),
        )
        self.assertEqual([asset.metadata["hour"] for asset in assets], [1, 2, 3])
        self.assertEqual(updates, [(1, 3), (2, 3), (3, 3)])

    def test_provenance_preserves_asset_times_and_enforces_public_cutoff(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "selected.grib2"
            path.write_bytes(b"GRIB7777")
            sidecar = path.with_suffix(path.suffix + ".metadata.json")
            metadata = {
                "source": "test", "url": "https://example.test/a.grib2",
                "local_path": str(path), "fetched_at": "2026-07-15T13:45:03+00:00",
                "byte_count": 8, "sha256": hashlib.sha256(b"GRIB7777").hexdigest(),
                "upstream_last_modified": "Wed, 15 Jul 2026 13:40:00 GMT",
                "upstream_etag": "etag", "metadata": {"forecast_hour": 1},
            }
            sidecar.write_text(json.dumps(metadata), encoding="utf-8")
            asset = DownloadedAsset(**metadata)
            provenance = cycle_provenance(
                [asset], decision_cutoff=datetime(2026, 7, 15, 14, tzinfo=UTC),
            )
            self.assertEqual(provenance.available_at.minute, 40)
            self.assertEqual(provenance.ingested_at.second, 3)
            self.assertEqual(provenance.per_asset[0][2], metadata["sha256"])
            with self.assertRaisesRegex(ValueError, "publicly available"):
                cycle_provenance(
                    [asset], decision_cutoff=datetime(2026, 7, 15, 13, 39, tzinfo=UTC),
                )
            with self.assertRaisesRegex(ValueError, "ingested"):
                cycle_provenance(
                    [asset], decision_cutoff=datetime(2026, 7, 15, 13, 42, tzinfo=UTC),
                    require_ingested_by_cutoff=True,
                )

    def test_cleanup_happens_only_after_verification_and_manifest_keeps_provenance(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected_path = root / "selected.grib2"
            selected_path.write_bytes(b"GRIB7777")
            selected_sidecar = selected_path.with_suffix(selected_path.suffix + ".metadata.json")
            selected_metadata = {
                "source": "selected", "url": "https://example.test/data.grib2",
                "local_path": str(selected_path), "fetched_at": "2026-07-15T13:45:03+00:00",
                "byte_count": 8, "sha256": hashlib.sha256(b"GRIB7777").hexdigest(),
                "upstream_last_modified": "Wed, 15 Jul 2026 13:40:00 GMT",
                "upstream_etag": "etag", "metadata": {"selected_messages": [1, 2, 3, 4, 5, 6, 7]},
            }
            selected_sidecar.write_text(json.dumps(selected_metadata), encoding="utf-8")
            selected = DownloadedAsset(**selected_metadata)
            index = DownloadedAsset(
                source="index", url="https://example.test/data.grib2.idx",
                local_path=str(root / "data.grib2.idx"),
                fetched_at="2026-07-15T13:39:00+00:00", byte_count=1,
                sha256="index-sha", metadata={},
            )
            config = NbmPatchCycleConfig(
                datetime(2026, 7, 15, 12, tzinfo=UTC), (1,),
                locations=(get_location("chicago"),), patch_specs=(FINE_PATCH_SPEC,),
                output_root=root / "patches", manifest_root=root / "manifests",
                delete_transient_gribs=True,
            )
            extraction = [{
                "site": "chicago", "patch": FINE_PATCH_SPEC.identifier,
                "shard": str(root / "fake.zarr"), "row": 0, "record_id": "record",
            }]

            def verify_while_source_exists(results, *, expected):
                self.assertTrue(selected_path.exists())
                self.assertTrue(selected_sidecar.exists())
                self.assertEqual(expected, 1)
                return {"rows": 1, "shards": 1, "verified_at": "2026-07-15T13:46:00+00:00"}

            with (
                patch("kalshiwx.nbm_patch_cycle.download_nbm", return_value=[index]),
                patch("kalshiwx.nbm_patch_cycle.download_indexed_grib", return_value=selected),
                patch("kalshiwx.nbm_patch_cycle.extract_grib_sequence", return_value=extraction),
                patch("kalshiwx.nbm_patch_cycle.verify_patch_results", side_effect=verify_while_source_exists),
            ):
                manifest = run_nbm_patch_cycle(config)
            self.assertFalse(selected_path.exists())
            self.assertFalse(selected_sidecar.exists())
            persisted = json.loads(config.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["selected_assets"][0]["sha256"], selected.sha256)
            self.assertIsNotNone(persisted["transient_gribs_deleted_at"])
            self.assertEqual(manifest["manifest_path"], str(config.manifest_path))


if __name__ == "__main__":
    unittest.main()
