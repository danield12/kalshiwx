from datetime import date, datetime, timezone
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np


from kalshiwx.asos_backfill import (
    AsosStation, parse_network_geojson, select_nearby_stations, settlement_station_id,
)
from kalshiwx.goes_backfill import (
    assign_scans_to_slots, fixed_slots, operational_goes_pair, route_locations,
    run_goes_backfill_window,
)
from kalshiwx.historical_backfill import (
    HistoricalBackfillConfig, estimated_compact_upper_bytes, run_historical_backfill,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.ndfd_backfill import (
    _ncei_catalog_products, select_ncei_wmo_product, select_wmo_object,
    target_valid_time, wmo_product_time,
)
from kalshiwx.patches import PatchSpec
from kalshiwx.storage_budget import StorageBudget, StorageLimitError
from kalshiwx.supplemental import DownloadedAsset, S3Object


class StorageBudgetTests(unittest.TestCase):
    @staticmethod
    def filesystem(total_gb, used_gb, free_gb):
        block = 1_000_000_000
        return SimpleNamespace(
            f_frsize=block, f_blocks=total_gb,
            f_bfree=total_gb - used_gb, f_bavail=free_gb,
        )

    def test_absolute_cap_and_reserve_are_both_enforced(self):
        with TemporaryDirectory() as temporary:
            budget = StorageBudget(Path(temporary), 900, 50)
            with patch("kalshiwx.storage_budget.os.statvfs") as statvfs:
                statvfs.return_value = self.filesystem(950, 850, 90)
                snapshot = budget.snapshot()
                self.assertEqual(snapshot.allowed_growth_bytes, 40_000_000_000)
                budget.require(30_000_000_000, "safe", overhead_fraction=0)
                with self.assertRaisesRegex(StorageLimitError, "only 40.00 GB"):
                    budget.require(41_000_000_000, "too large", overhead_fraction=0)


class AsosCatalogTests(unittest.TestCase):
    def test_geojson_coordinate_order_and_archive_dates(self):
        payload = json.dumps({"features": [{
            "geometry": {"type": "Point", "coordinates": [-87.75, 41.78]},
            "properties": {
                "sid": "MDW", "network": "IL_ASOS", "sname": "Chicago Midway",
                "elevation": 186, "archive_begin": "1996-01-01",
                "archive_end": None, "online": True, "GHCNH_ID": "USW00014819",
            },
        }]})
        [station] = parse_network_geojson(payload, "IL_ASOS")
        self.assertEqual((station.longitude, station.latitude), (-87.75, 41.78))
        self.assertTrue(station.active_on(date(2019, 8, 24)))
        self.assertEqual(station.key, "IL_ASOS:MDW")

    def test_new_orleans_settlement_station_transition(self):
        location = LOCATIONS["new-orleans"]
        self.assertEqual(settlement_station_id(location, date(2022, 9, 30)), "NEW")
        self.assertEqual(settlement_station_id(location, date(2022, 10, 1)), "MSY")


    def test_selection_is_date_aware_and_includes_settlement_station(self):
        chicago = LOCATIONS["chicago"]
        stations = [
            AsosStation(
                f"X{index}", "IL_ASOS", f"test {index}",
                chicago.latitude + index * 0.01,
                chicago.longitude, 180, date(2000, 1, 1), None, True,
            )
            for index in range(5)
        ]
        settlement = AsosStation(
            "MDW", "IL_ASOS", "settlement",
            chicago.latitude + 0.2, chicago.longitude, 186,
            date(2000, 1, 1), None, True,
        )
        expired = AsosStation(
            "OLD", "IL_ASOS", "expired", chicago.latitude, chicago.longitude,
            180, date(2000, 1, 1), date(2010, 1, 1), False,
        )
        by_site, selected = select_nearby_stations(
            [chicago], [*stations, settlement, expired], date(2020, 1, 1),
            stations_per_site=3, radius_km=100,
        )
        self.assertIn("IL_ASOS:MDW", by_site["chicago"])
        self.assertNotIn("IL_ASOS:OLD", selected)

    def test_missing_settlement_station_fails_closed(self):
        chicago = LOCATIONS["chicago"]
        neighbor = AsosStation(
            "AAA", "IL_ASOS", "neighbor", chicago.latitude, chicago.longitude,
            180, date(2000, 1, 1), None, True,
        )
        with self.assertRaisesRegex(ValueError, "settlement station IL_ASOS:MDW"):
            select_nearby_stations(
                [chicago], [neighbor], date(2020, 1, 1),
                stations_per_site=1, radius_km=100,
            )


class GoesRoutingTests(unittest.TestCase):
    def test_operational_eras_and_all_twenty_sites_route_once(self):
        self.assertEqual(
            operational_goes_pair(datetime(2022, 1, 1, tzinfo=timezone.utc)),
            (16, 17),
        )
        self.assertEqual(
            operational_goes_pair(datetime(2024, 1, 1, tzinfo=timezone.utc)),
            (16, 18),
        )
        self.assertEqual(
            operational_goes_pair(datetime(2026, 1, 1, tzinfo=timezone.utc)),
            (19, 18),
        )
        routes = route_locations(
            tuple(LOCATIONS.values()), datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(sum(map(len, routes.values())), 20)
        self.assertEqual(len({item.slug for group in routes.values() for item in group}), 20)

    def test_fixed_slots_keep_missing_scans_explicit(self):
        start = datetime(2026, 1, 1, 6, tzinfo=timezone.utc)
        slots = fixed_slots(start, start.replace(hour=7), 15)
        item_a, item_b = SimpleNamespace(key="a"), SimpleNamespace(key="b")
        assigned = assign_scans_to_slots([
            *slots,
        ], [(start.replace(minute=1), item_a), (start.replace(minute=31), item_b)])
        self.assertEqual(len(assigned), 4)
        self.assertIsNotNone(assigned[0])
        self.assertIsNone(assigned[1])
        self.assertIsNotNone(assigned[2])
        self.assertIsNone(assigned[3])

    def test_goes_granules_run_concurrently_and_manifest_stays_in_slot_order(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            start = datetime(2026, 1, 1, 6, tzinfo=timezone.utc)
            end = start.replace(minute=45)
            items = [
                S3Object("bucket", f"slot-{index}.nc", "", "", 100)
                for index in range(3)
            ]
            barrier = Barrier(3)
            spec = PatchSpec("test-goes", rows=2, columns=2, spacing_km=10)

            def assign(slots, _scans):
                return [(slot, item) for slot, item in zip(slots, items, strict=True)]

            def download(item, path, **_kwargs):
                barrier.wait(timeout=2)
                return DownloadedAsset(
                    source="test", url=item.url, local_path=str(path),
                    fetched_at="2026-01-01T06:45:00+00:00", byte_count=item.size,
                    sha256=item.key, upstream_last_modified="2026-01-01T06:40:00+00:00",
                    metadata={},
                )

            def extract(_path, targets, _plans):
                return {
                    (location.slug, patch_spec.identifier): (
                        np.ones((3, *patch_spec.shape), dtype=np.float32),
                        np.ones((3, *patch_spec.shape), dtype=bool),
                    )
                    for location, patch_spec in targets
                }

            with (
                patch("kalshiwx.goes_backfill.list_goes_scans", return_value=items),
                patch("kalshiwx.goes_backfill.assign_scans_to_slots", side_effect=assign),
                patch("kalshiwx.goes_backfill.download_s3_object", side_effect=download),
                patch("kalshiwx.goes_backfill.extract_cloud_mask", side_effect=extract),
                patch("kalshiwx.goes_backfill.PatchStore.append", return_value=(root / "x", 0, "id")),
            ):
                result = run_goes_backfill_window(
                    start, end, (LOCATIONS["chicago"],),
                    output_root=root / "patches", transient_root=root / "transient",
                    manifest_root=root / "manifests",
                    budget=StorageBudget(root, max_storage_gb=900, reserve_free_gb=0),
                    every_minutes=15, download_workers=3, patch_specs=(spec,),
                )
            slots = result["satellites"]["19"]["slots"]
            self.assertEqual(
                [entry["asset"]["sha256"] for entry in slots],
                [item.key for item in items],
            )


class NdfdArchiveTests(unittest.TestCase):
    def test_wmo_timestamp_valid_times_and_latest_pre_cutoff_selection(self):
        from kalshiwx.supplemental import S3Object

        items = [
            S3Object("bucket", "wmo/maxt/2020/04/17/YGUZ88_KWBN_202004171200", "", "", 1),
            S3Object("bucket", "wmo/maxt/2020/04/17/YGUZ88_KWBN_202004171359", "", "", 2),
            S3Object("bucket", "wmo/maxt/2020/04/17/YGUZ88_KWBN_202004171401", "", "", 3),
            S3Object("bucket", "wmo/maxt/2020/04/17/YGRZ88_KWBN_202004171359", "", "", 4),
        ]
        with patch("kalshiwx.ndfd_backfill.list_s3_objects", return_value=items):
            selected = select_wmo_object(date(2020, 4, 17), "high")
        self.assertEqual(selected.size, 2)
        self.assertEqual(
            wmo_product_time(selected.key),
            datetime(2020, 4, 17, 13, 59, tzinfo=timezone.utc),
        )
        self.assertEqual(
            target_valid_time(date(2020, 4, 17), "high"),
            datetime(2020, 4, 18, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(
            target_valid_time(date(2020, 4, 17), "low"),
            datetime(2020, 4, 17, 12, tzinfo=timezone.utc),
        )

    def test_ncei_catalog_handles_historical_designator_and_provider(self):
        xml = b'''<?xml version="1.0"?>
        <catalog xmlns="http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0">
          <dataset name="root">
            <dataset name="old" urlPath="model-ndfd-file_kwbn-old/201908/20190824/YGUZ98_KWBN_201908241346">
              <dataSize units="Mbytes">3.164</dataSize>
              <date type="modified">2019-08-27T00:50:00Z</date>
            </dataset>
            <dataset name="too late" urlPath="model-ndfd-file_kwbn-old/201908/20190824/YGUZ98_KWBN_201908241446">
              <dataSize units="Kbytes">900</dataSize>
            </dataset>
            <dataset name="other region" urlPath="model-ndfd-file_kwbn-old/201908/20190824/YGAZ98_KWBN_201908241346">
              <dataSize units="Kbytes">100</dataSize>
            </dataset>
          </dataset>
        </catalog>'''
        _ncei_catalog_products.cache_clear()
        with patch("kalshiwx.ndfd_backfill._read_url", return_value=xml):
            selected = select_ncei_wmo_product(date(2019, 8, 24), "high")
        _ncei_catalog_products.cache_clear()
        self.assertEqual(selected.provider, "ncei_thredds")
        self.assertEqual(selected.size, 3_164_000)
        self.assertTrue(selected.key.endswith("201908241346"))


class HistoricalOrchestratorTests(unittest.TestCase):
    def test_full_range_upper_bound_and_dry_run(self):
        with TemporaryDirectory() as temporary:
            config = HistoricalBackfillConfig(
                date(2019, 8, 24), date(2026, 7, 12),
                data_root=Path(temporary), dry_run=True,
            )
            self.assertLess(estimated_compact_upper_bytes(config), 435_000_000_000)
            state = run_historical_backfill(config)
            self.assertEqual(state["status"], "dry_run")
            self.assertEqual(state["config"]["sites"], list(LOCATIONS))
            self.assertEqual(len(state["config"]["sites"]), 20)
            self.assertEqual(state["source_limitations"]["nbm_mslp_conus_grid"]["status"], "not_published_for_conus_grid")
            self.assertEqual(state["config"]["nbm_text_products"], ["nbh", "nbs", "nbe", "nbx", "nbp"])
            self.assertEqual(state["config"]["lamp_cycle_hhmms"], ["0130", "1230", "1330"])
            self.assertEqual(state["config"]["nbm_text_cycle_hours"], [0, 1, 12, 13])

    def test_old_aws_only_unavailable_tasks_are_reopened(self):
        with TemporaryDirectory() as temporary:
            config = HistoricalBackfillConfig(
                date(2019, 8, 24), date(2019, 8, 24),
                data_root=Path(temporary), dry_run=True,
            )
            state = run_historical_backfill(config)
            key = "2019-08-24/ndfd-high"
            state["tasks"][key] = {
                "status": "unavailable",
                "reason": "NDFD public AWS WMO history begins 2020-04-16",
            }
            Path(config.state_path).write_text(json.dumps(state), encoding="utf-8")
            resumed = run_historical_backfill(config)
            self.assertNotIn(key, resumed["tasks"])
            self.assertEqual(
                resumed["estimated_compact_upper_bytes"],
                estimated_compact_upper_bytes(config),
            )

    def test_guidance_task_inventory_uses_all_products_and_decision_cycles(self):
        with TemporaryDirectory() as temporary:
            config = HistoricalBackfillConfig(
                date(2026, 7, 14), date(2026, 7, 14),
                data_root=Path(temporary),
                sources=("nbm", "lamp"),
                download_workers=4,
                guidance_download_workers=4,
                stop_on_error=True,
            )
            result = {"manifest_path": "test.json"}
            guidance_barrier = Barrier(4)

            def guidance_result(_config):
                guidance_barrier.wait(timeout=2)
                return result

            with (
                patch("kalshiwx.historical_backfill.run_lmp_monthly_backfill", return_value=result) as lmp,
                patch("kalshiwx.historical_backfill.run_nbm_patch_cycle", return_value=result) as spatial,
                patch("kalshiwx.historical_backfill.run_nbm_text_backfill", side_effect=guidance_result) as text,
            ):
                state = run_historical_backfill(config)
            self.assertEqual(state["status"], "complete")
            self.assertEqual(lmp.call_count, 3)
            self.assertEqual(spatial.call_count, 8)
            self.assertTrue(all(call.args[0].download_workers == 4 for call in spatial.call_args_list))
            self.assertEqual(text.call_count, 20)
            hours = [
                call.args[0].initialized_at.hour
                for call in text.call_args_list
            ]
            self.assertEqual(
                sorted(hours),
                [0] * 5 + [1] * 5 + [12] * 5 + [13] * 5,
            )

    def test_ndfd_lanes_run_concurrently_with_main_thread_checkpoints(self):
        with TemporaryDirectory() as temporary:
            config = HistoricalBackfillConfig(
                date(2020, 4, 17), date(2020, 4, 17),
                data_root=Path(temporary), sources=("ndfd",),
                ndfd_download_workers=2, stop_on_error=True,
            )
            barrier = Barrier(2)

            def ndfd_result(_config, *, progress):
                barrier.wait(timeout=2)
                return {"manifest_path": f"{_config.lane}.json"}

            with patch(
                "kalshiwx.historical_backfill.run_ndfd_backfill",
                side_effect=ndfd_result,
            ) as ndfd:
                state = run_historical_backfill(config)
            self.assertEqual(ndfd.call_count, 2)
            self.assertEqual(state["tasks"]["2020-04-17/ndfd-high"]["status"], "verified")
            self.assertEqual(state["tasks"]["2020-04-17/ndfd-low"]["status"], "verified")

    def test_nbm_core_and_aux_tasks_run_concurrently(self):
        with TemporaryDirectory() as temporary:
            config = HistoricalBackfillConfig(
                date(2023, 2, 1), date(2023, 2, 1),
                data_root=Path(temporary), sources=("nbm",),
                nbm_task_workers=4, stop_on_error=True,
            )
            barrier = Barrier(4)
            barrier_lock = Lock()
            barrier_calls = 0
            result = {"manifest_path": "test.json"}

            def spatial_result(_config, *, progress=None):
                nonlocal barrier_calls
                with barrier_lock:
                    call_index = barrier_calls
                    barrier_calls += 1
                if call_index < barrier.parties:
                    barrier.wait(timeout=2)
                return result

            def thread_executor(*, max_workers, mp_context):
                return ThreadPoolExecutor(max_workers=max_workers)

            with (
                patch(
                    "kalshiwx.historical_backfill.ProcessPoolExecutor",
                    side_effect=thread_executor,
                ),
                patch(
                    "kalshiwx.historical_backfill.run_nbm_patch_cycle",
                    side_effect=spatial_result,
                ) as spatial,
                patch(
                    "kalshiwx.historical_backfill.run_nbm_text_backfill",
                    return_value=result,
                ),
            ):
                state = run_historical_backfill(config)
            self.assertEqual(spatial.call_count, 6)
            self.assertTrue(all(
                state["tasks"][key]["status"] == "verified"
                for key in state["tasks"]
            ))

    def test_resume_from_date_skips_earlier_dates_without_changing_identity(self):
        with TemporaryDirectory() as temporary:
            config = HistoricalBackfillConfig(
                date(2023, 1, 1), date(2023, 1, 2),
                data_root=Path(temporary), sources=("ndfd",),
                resume_from_date=date(2023, 1, 2), stop_on_error=True,
            )
            result = {"manifest_path": "test.json"}
            with patch(
                "kalshiwx.historical_backfill.run_ndfd_backfill",
                return_value=result,
            ):
                state = run_historical_backfill(config)
            self.assertNotIn("2023-01-01/ndfd-high", state["tasks"])
            self.assertEqual(state["tasks"]["2023-01-02/ndfd-high"]["status"], "verified")
            baseline = HistoricalBackfillConfig(
                date(2023, 1, 1), date(2023, 1, 2),
                data_root=Path(temporary), sources=("ndfd",),
            )
            self.assertEqual(config.identity_hash, baseline.identity_hash)

    def test_execution_worker_counts_do_not_change_checkpoint_identity(self):
        baseline = HistoricalBackfillConfig(date(2026, 1, 1), date(2026, 1, 1))
        tuned = HistoricalBackfillConfig(
            date(2026, 1, 1), date(2026, 1, 1),
            download_workers=8, nbm_task_workers=4, guidance_download_workers=6,
            goes_download_workers=4, ndfd_download_workers=1,
        )
        self.assertEqual(baseline.identity_hash, tuned.identity_hash)

    def test_production_config_rejects_a_site_subset(self):
        with self.assertRaisesRegex(ValueError, "all 20"):
            HistoricalBackfillConfig(
                date(2026, 1, 1), date(2026, 1, 1),
                locations=(LOCATIONS["chicago"],),
            )


if __name__ == "__main__":
    unittest.main()
