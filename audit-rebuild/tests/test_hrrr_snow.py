from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kalshiwx.hrrr_snow import (
    HRRR_SNOW_FIELDS,
    HRRR_SNOW_INDEX_PATTERNS,
    HRRR_SNOW_PATCH_SPECS,
    HrrrSnowBackfillConfig,
    HrrrSnowCycleConfig,
    estimated_compact_bytes,
    hrrr_snow_feature_block,
    run_hrrr_snow_backfill,
    run_hrrr_snow_cycle,
    selected_grib_path,
)
from kalshiwx.locations import get_location
from kalshiwx.supplemental import DownloadedAsset


UTC = timezone.utc


class HrrrSnowHelpersTests(unittest.TestCase):
    def test_snow_schema_paths_and_packing_are_stable(self):
        self.assertEqual(len(HRRR_SNOW_FIELDS), 1)
        field = HRRR_SNOW_FIELDS[0]
        self.assertEqual(field.name, "snow_depth")
        self.assertEqual(field.selector.short_name, "sde")
        self.assertEqual(field.selector.type_of_level, "surface")
        self.assertEqual(field.scale, 0.001)
        self.assertEqual(field.offset, 32.0)
        self.assertEqual(HRRR_SNOW_INDEX_PATTERNS, (r":SNOD:surface:[^:]+:$",))
        self.assertEqual(
            [item.identifier for item in HRRR_SNOW_PATCH_SPECS],
            [
                "snow-fine-v1-24x24-4km",
                "snow-context-v1-24x24-16km",
            ],
        )
        initialized = datetime(2019, 8, 24, 0, tzinfo=UTC)
        self.assertEqual(
            selected_grib_path(Path("selected"), initialized, 7),
            Path(
                "selected/hrrr.20190824/conus/"
                "hrrr.t00z.wrfsfcf07.snow-depth.selected.grib2"
            ),
        )
        self.assertEqual(
            hrrr_snow_feature_block((0, 1, 2)),
            "snow-depth-conus-f000-f002-v2",
        )

    def test_latency_policy_must_fit_the_lane_decision_cutoff(self):
        initialized = datetime(2026, 7, 15, 12, tzinfo=UTC)
        config = HrrrSnowCycleConfig(
            initialized,
            forecast_hours=(0,),
            locations=(get_location("chicago"),),
            patch_specs=(HRRR_SNOW_PATCH_SPECS[0],),
            decision_cutoff=initialized + timedelta(hours=2),
        )
        self.assertEqual(
            config.assumed_available_at,
            initialized + timedelta(minutes=105),
        )
        self.assertEqual(
            config.identity()["availability_policy"]["kind"],
            "initialized_at_plus_fixed_latency",
        )
        with self.assertRaisesRegex(ValueError, "after decision_cutoff"):
            HrrrSnowCycleConfig(
                initialized,
                forecast_hours=(0,),
                locations=(get_location("chicago"),),
                patch_specs=(HRRR_SNOW_PATCH_SPECS[0],),
                decision_cutoff=initialized + timedelta(hours=2),
                availability_lag_minutes=121,
            )

    def test_execution_controls_do_not_change_backfill_identity(self):
        common = {
            "start_date": date(2019, 8, 24),
            "end_date": date(2019, 8, 25),
            "locations": (get_location("chicago"),),
            "patch_specs": (HRRR_SNOW_PATCH_SPECS[0],),
        }
        baseline = HrrrSnowBackfillConfig(**common)
        tuned = HrrrSnowBackfillConfig(
            **common,
            download_workers=12,
            max_days=1,
            resume_from_date=date(2019, 8, 25),
            max_storage_gb=5000,
            reserve_free_gb=0,
        )
        self.assertEqual(baseline.identity_hash, tuned.identity_hash)
        self.assertGreater(estimated_compact_bytes(baseline), 0)


class HrrrSnowPipelineTests(unittest.TestCase):
    def test_cleanup_occurs_after_verified_extraction(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            selected_path = root / "selected.grib2"
            selected_path.write_bytes(b"GRIB7777")
            selected_sidecar = selected_path.with_suffix(
                selected_path.suffix + ".metadata.json"
            )
            selected = DownloadedAsset(
                source="selected",
                url="https://example.test/data.grib2",
                local_path=str(selected_path),
                fetched_at="2026-07-26T02:00:00+00:00",
                byte_count=8,
                sha256=hashlib.sha256(b"GRIB7777").hexdigest(),
                upstream_last_modified="archive-migration-time",
                metadata={"selected_messages": [65]},
            )
            selected_sidecar.write_text(
                json.dumps(selected.__dict__),
                encoding="utf-8",
            )
            index_path = root / "data.grib2.idx"
            index_path.write_text("65:0:d=x:SNOD:surface:anl:\n", encoding="utf-8")
            index = DownloadedAsset(
                source="index",
                url="https://example.test/data.grib2.idx",
                local_path=str(index_path),
                fetched_at="2026-07-26T01:59:00+00:00",
                byte_count=index_path.stat().st_size,
                sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
                metadata={},
            )
            initialized = datetime(2019, 8, 24, 0, tzinfo=UTC)
            config = HrrrSnowCycleConfig(
                initialized,
                forecast_hours=(0,),
                locations=(get_location("chicago"),),
                patch_specs=(HRRR_SNOW_PATCH_SPECS[0],),
                output_root=root / "patches",
                manifest_root=root / "manifests",
                decision_cutoff=initialized + timedelta(hours=2),
                delete_transient_gribs=True,
            )
            extraction = [{
                "site": "chicago",
                "patch": "snow-fine",
                "shard": str(root / "fake.zarr"),
                "row": 0,
                "record_id": "record",
            }]

            def verify_while_source_exists(results, *, expected):
                self.assertEqual(results, extraction)
                self.assertEqual(expected, 1)
                self.assertTrue(selected_path.exists())
                self.assertTrue(index_path.exists())
                return {
                    "rows": 1,
                    "shards": 1,
                    "verified_at": "2026-07-26T02:01:00+00:00",
                }

            with (
                patch(
                    "kalshiwx.hrrr_snow.download_hrrr",
                    return_value=[index],
                ),
                patch(
                    "kalshiwx.hrrr_snow.download_indexed_grib",
                    return_value=selected,
                ),
                patch(
                    "kalshiwx.hrrr_snow.extract_grib_sequence",
                    return_value=extraction,
                ) as extract,
                patch(
                    "kalshiwx.hrrr_snow.verify_patch_results",
                    side_effect=verify_while_source_exists,
                ),
            ):
                manifest = run_hrrr_snow_cycle(config)

            self.assertFalse(selected_path.exists())
            self.assertFalse(selected_sidecar.exists())
            self.assertFalse(index_path.exists())
            extract_config = extract.call_args.kwargs
            self.assertEqual(extract_config["source"], "hrrr")
            self.assertEqual(extract_config["available_at"], initialized + timedelta(minutes=105))
            persisted = json.loads(
                config.manifest_path.read_text(encoding="utf-8")
            )
            self.assertEqual(
                persisted["selected_assets"][0]["sha256"],
                selected.sha256,
            )
            self.assertIsNotNone(persisted["transient_gribs_deleted_at"])
            self.assertEqual(
                manifest["manifest_path"],
                str(config.manifest_path),
            )

    def test_backfill_builds_lane_specific_cycles_and_resumes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = HrrrSnowBackfillConfig(
                date(2019, 8, 24),
                date(2019, 8, 24),
                data_root=root,
                locations=(get_location("chicago"),),
                forecast_hours=(0,),
                patch_specs=(HRRR_SNOW_PATCH_SPECS[0],),
                max_storage_gb=10_000,
                reserve_free_gb=0,
                stop_on_error=True,
            )

            def result(cycle, *, progress):
                return {
                    "manifest_path": str(cycle.manifest_path),
                    "verification": {"rows": 1},
                    "assumed_available_at": (
                        cycle.assumed_available_at.isoformat()
                    ),
                }

            with patch(
                "kalshiwx.hrrr_snow.run_hrrr_snow_cycle",
                side_effect=result,
            ) as run:
                state = run_hrrr_snow_backfill(config)
                resumed = run_hrrr_snow_backfill(config)

            self.assertEqual(state["status"], "complete")
            self.assertEqual(len(state["tasks"]), 2)
            self.assertEqual(run.call_count, 2)
            cycles = [call.args[0] for call in run.call_args_list]
            self.assertEqual(
                [cycle.initialized_at.hour for cycle in cycles],
                [0, 12],
            )
            self.assertTrue(all(
                cycle.decision_cutoff
                == cycle.initialized_at + timedelta(hours=2)
                for cycle in cycles
            ))
            self.assertEqual(resumed["status"], "complete")

    def test_limited_invocation_is_partial_not_complete(self):
        with TemporaryDirectory() as temporary:
            config = HrrrSnowBackfillConfig(
                date(2019, 8, 24),
                date(2019, 8, 25),
                data_root=Path(temporary),
                lanes=("low",),
                locations=(get_location("chicago"),),
                forecast_hours=(0,),
                patch_specs=(HRRR_SNOW_PATCH_SPECS[0],),
                max_storage_gb=10_000,
                reserve_free_gb=0,
                max_days=1,
                stop_on_error=True,
            )
            with patch(
                "kalshiwx.hrrr_snow.run_hrrr_snow_cycle",
                side_effect=lambda cycle, *, progress: {
                    "manifest_path": str(cycle.manifest_path),
                    "verification": {"rows": 1},
                    "assumed_available_at": (
                        cycle.assumed_available_at.isoformat()
                    ),
                },
            ):
                state = run_hrrr_snow_backfill(config)
            self.assertEqual(state["status"], "partial")
            self.assertEqual(state["missing_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
