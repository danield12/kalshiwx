from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kalshiwx.feature_store import PatchRecord, PatchStore, PatchStoreSchema
from kalshiwx.patch_dataset import (
    CompositePatchReader,
    DecisionSchedule,
    IssueSchedule,
    PatchDatasetError,
    PatchShardReader,
    assemble_patch_fusion_dataset,
    select_patch_references,
    write_patch_fusion_dataset,
)
from kalshiwx.patches import Int16Packing, PatchSpec
from kalshiwx.multi_patch_dataset import LazyPatchArray, PatchBlock
from kalshiwx.pooled_cnn import attach_pooled_contiguous_cache


UTC = timezone.utc


class PatchDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "patches"
        common = {
            "source": "nbm",
            "feature_block": "surface",
            "channels": ("temperature", "wind"),
            "time_count": 2,
            "packing": Int16Packing((0.01, 0.01), (273.15, 0.0)),
            "extractor_version": "test-v1",
        }
        self.fine_schema = PatchStoreSchema(
            patch=PatchSpec("fine", 2, 3, 3.0), **common,
        )
        self.context_schema = PatchStoreSchema(
            patch=PatchSpec("context", 3, 4, 12.0), **common,
        )
        self.fine_store = PatchStore(self.root, self.fine_schema)
        self.context_store = PatchStore(self.root, self.context_schema)

    def geometry_path(self, schema):
        return self.root / schema.source / schema.feature_block / schema.patch.identifier

    def append_pair(
        self, target: date, *, available_hour=13, ingested_hour=13,
        checksum=None, add_fine=True, add_context=True, delta=0.0,
    ):
        issued = datetime(target.year, target.month, target.day, 12, tzinfo=UTC)
        available = datetime(target.year, target.month, target.day, available_hour, tzinfo=UTC)
        ingested = datetime(target.year, target.month, target.day, ingested_hour, 30, tzinfo=UTC)
        checksum = checksum or f"source-{target.isoformat()}"
        valid_times = (issued + timedelta(hours=1), issued + timedelta(hours=2))
        for store, schema, enabled in (
            (self.fine_store, self.fine_schema, add_fine),
            (self.context_store, self.context_schema, add_context),
        ):
            if not enabled:
                continue
            values = np.empty((2, 2, *schema.patch.shape), dtype=np.float32)
            values[:, 0] = 290.0 + delta
            values[:, 1] = 5.0 + delta
            mask = np.ones_like(values, dtype=bool)
            mask[0, 1, 0, 0] = False
            store.append(PatchRecord(
                site="chicago", issued_at=issued, available_at=available,
                ingested_at=ingested, valid_times=valid_times, values=values,
                available=mask, source_checksum=checksum,
            ))

    @staticmethod
    def base(*dates):
        count = len(dates)
        return {
            "dates": np.asarray([item.isoformat() for item in dates]),
            "sequence": np.arange(count * 3 * 2, dtype=np.float32).reshape(count, 3, 2),
            "target": np.arange(count, dtype=np.float32) + 80,
            "baseline": np.arange(count, dtype=np.float32) + 79,
            "feature_names": np.asarray(["a", "b"]),
            "schema_version": np.asarray("base-test-v1"),
        }

    def readers(self):
        return (
            PatchShardReader(self.geometry_path(self.fine_schema)),
            PatchShardReader(self.geometry_path(self.context_schema)),
        )

    def assemble(self, base, **kwargs):
        fine, context = self.readers()
        return assemble_patch_fusion_dataset(
            base, fine, context, site="chicago", target_kind="high",
            issue_schedule=IssueSchedule(12), **kwargs,
        )

    def test_usable_and_late_rows_preserve_alignment_and_provenance(self):
        first, second = date(2026, 7, 14), date(2026, 7, 15)
        self.append_pair(first)
        self.append_pair(second, available_hour=15, ingested_hour=16)
        arrays = self.assemble(self.base(first, second))

        self.assertEqual(arrays["fine"].shape, (2, 2, 2, 2, 3))
        self.assertEqual(arrays["context"].shape, (2, 2, 2, 3, 4))
        np.testing.assert_array_equal(arrays["fine_present"], [True, False])
        np.testing.assert_array_equal(arrays["context_present"], [True, False])
        np.testing.assert_array_equal(
            arrays["fine_status"], ["usable", "available_after_decision"],
        )
        self.assertTrue(np.isnan(arrays["fine"][1]).all())
        self.assertFalse(arrays["fine_mask"][1].any())
        self.assertFalse(arrays["fine_mask"][0, 0, 1, 0, 0])
        self.assertTrue(np.isnan(arrays["fine"][0, 0, 1, 0, 0]))
        self.assertNotEqual(arrays["fine_record_id"][1], "")
        self.assertEqual(arrays["fine_available_at"][1], "2026-07-15T15:00:00Z")
        np.testing.assert_array_equal(arrays["base_sequence"], self.base(first, second)["sequence"])

    def test_exact_issuance_does_not_fallback_to_previous_day(self):
        first, second = date(2026, 7, 14), date(2026, 7, 15)
        self.append_pair(first)
        arrays = self.assemble(self.base(first, second))
        np.testing.assert_array_equal(arrays["fine_present"], [True, False])
        self.assertEqual(arrays["fine_status"][1], "missing")
        self.assertEqual(arrays["fine_record_id"][1], "")

    def test_optional_ingestion_replay_masks_locally_late_rows(self):
        target = date(2026, 7, 14)
        self.append_pair(target, available_hour=13, ingested_hour=16)
        public_replay = self.assemble(self.base(target))
        local_replay = self.assemble(
            self.base(target), require_ingested_by_decision=True,
        )
        self.assertTrue(public_replay["fine_present"][0])
        self.assertFalse(local_replay["fine_present"][0])
        self.assertEqual(local_replay["fine_status"][0], "ingested_after_decision")

    def test_fixed_decision_lane_can_override_existing_chicago_lane(self):
        target = date(2026, 7, 14)
        self.append_pair(target, available_hour=13, ingested_hour=13)
        arrays = self.assemble(
            self.base(target), decision_schedule=DecisionSchedule(13, 30),
        )
        self.assertTrue(arrays["fine_present"][0])
        self.assertEqual(arrays["decision_times"][0], "2026-07-14T13:30:00Z")

    def test_metadata_selection_does_not_materialize_values(self):
        target = date(2026, 7, 14)
        self.append_pair(target, available_hour=15, ingested_hour=16)
        fine, _context = self.readers()
        selections = select_patch_references(
            fine, [target], [datetime(2026, 7, 14, 14, tzinfo=UTC)],
            "chicago", IssueSchedule(12),
        )
        self.assertEqual(selections[0].status, "available_after_decision")
        self.assertIsNotNone(selections[0].reference)
        self.assertEqual(selections[0].expected_issued_at.hour, 12)

    def test_batched_reader_matches_individual_reads_across_shards(self):
        first = date(2026, 7, 14)
        second = date(2026, 8, 14)
        self.append_pair(first, delta=0.0)
        self.append_pair(second, delta=1.0)
        fine, _context = self.readers()
        references = [
            fine.select(
                "chicago",
                datetime(day.year, day.month, day.day, 12, tzinfo=UTC),
            )
            for day in (second, first)
        ]
        self.assertTrue(all(reference is not None for reference in references))
        batched_values, batched_masks = fine.read_many(references)
        for index, reference in enumerate(references):
            values, masks = fine.read(reference)
            np.testing.assert_array_equal(batched_values[index], values)
            np.testing.assert_array_equal(batched_masks[index], masks)

    def test_composite_reader_batches_packed_rows_across_archives(self):
        first, second = date(2026, 7, 14), date(2026, 8, 14)
        self.append_pair(first)
        archive_store = PatchStore(self.root / "archive", self.fine_schema)
        issued = datetime(2026, 8, 14, 12, tzinfo=UTC)
        values = np.empty((2, 2, *self.fine_schema.patch.shape), dtype=np.float32)
        values[:, 0] = 291.0
        values[:, 1] = 6.0
        archive_store.append(PatchRecord(
            site="chicago",
            issued_at=issued,
            available_at=issued + timedelta(hours=1),
            ingested_at=issued + timedelta(hours=1, minutes=30),
            valid_times=(issued + timedelta(hours=1), issued + timedelta(hours=2)),
            values=values,
            available=np.ones_like(values, dtype=bool),
            source_checksum="archive-source",
        ))
        primary, _context = self.readers()
        archive = PatchShardReader(
            self.root / "archive" / self.fine_schema.source
            / self.fine_schema.feature_block / self.fine_schema.patch.identifier
        )
        references = (
            archive.select("chicago", issued),
            primary.select("chicago", datetime(2026, 7, 14, 12, tzinfo=UTC)),
        )
        composite = CompositePatchReader((primary, archive))
        packed = composite.read_packed_many(references)
        np.testing.assert_array_equal(packed[0], archive.read_packed_many(references[:1])[0])
        np.testing.assert_array_equal(packed[1], primary.read_packed_many(references[1:])[0])

    def test_contiguous_cache_builds_and_reuses_packed_rows(self):
        days = (date(2026, 7, 14), date(2026, 8, 14))
        for index, day in enumerate(days):
            self.append_pair(day, delta=float(index))
        fine, _context = self.readers()
        block = PatchBlock("core", fine, issue_schedule=IssueSchedule(12))

        def lane():
            values = LazyPatchArray(
                block,
                days,
                [
                    datetime(day.year, day.month, day.day, 14, tzinfo=UTC)
                    for day in days
                ],
                "chicago",
                False,
            )
            return {
                "site": np.asarray("chicago"),
                "target_kind": np.asarray("high"),
                "target": np.asarray([1.0, 2.0], dtype=np.float32),
                "core": values,
                "core_mask": LazyPatchArray(
                    block,
                    days,
                    [
                        datetime(day.year, day.month, day.day, 14, tzinfo=UTC)
                        for day in days
                    ],
                    "chicago",
                    False,
                    masks=True,
                ),
            }

        expected_values, expected_masks = lane()["core"].read_pair(slice(None))
        cache_root = Path(self.temporary.name) / "cache"
        first_lane = lane()
        first = attach_pooled_contiguous_cache(
            [first_lane], ("core",), cache_root, max_chunk_bytes=128,
        )
        actual_values, actual_masks = first_lane["core"].read_pair(slice(None))
        np.testing.assert_array_equal(actual_values, expected_values)
        np.testing.assert_array_equal(actual_masks, expected_masks)
        second_lane = lane()
        second = attach_pooled_contiguous_cache(
            [second_lane], ("core",), cache_root, max_chunk_bytes=128,
        )
        self.assertEqual(first["blocks"]["core"]["path"], second["blocks"]["core"]["path"])

    def test_memory_guard_fails_before_large_allocation(self):
        target = date(2026, 7, 14)
        self.append_pair(target)
        with self.assertRaisesRegex(PatchDatasetError, "estimated at"):
            self.assemble(self.base(target), max_output_bytes=1)

    def test_fine_and_context_provenance_must_match(self):
        target = date(2026, 7, 14)
        self.append_pair(target, add_context=False, checksum="fine-source")
        self.append_pair(target, add_fine=False, checksum="context-source")
        with self.assertRaisesRegex(PatchDatasetError, "provenance differs"):
            self.assemble(self.base(target))

    def test_ambiguous_reextraction_is_rejected(self):
        target = date(2026, 7, 14)
        self.append_pair(target)
        self.append_pair(target, checksum="changed-source", delta=1.0)
        with self.assertRaisesRegex(PatchDatasetError, "ambiguous"):
            self.assemble(self.base(target))

    def test_byte_identical_reingestion_uses_earliest_provenance(self):
        target = date(2026, 7, 14)
        self.append_pair(target, ingested_hour=13)
        self.append_pair(target, ingested_hour=14)
        arrays = self.assemble(self.base(target))
        self.assertTrue(arrays["fine_present"][0])
        self.assertEqual(arrays["fine_ingested_at"][0], "2026-07-14T13:30:00Z")

    def test_corrupt_schema_hash_is_rejected(self):
        import pyarrow as arrow
        import pyarrow.parquet as parquet

        target = date(2026, 7, 14)
        self.append_pair(target)
        directory = self.geometry_path(self.fine_schema)
        index_path = directory / "2026-07.parquet"
        rows = parquet.read_table(index_path).to_pylist()
        rows[0]["schema_hash"] = "corrupt"
        parquet.write_table(arrow.Table.from_pylist(rows), index_path)
        with self.assertRaisesRegex(PatchDatasetError, "schema_hash mismatch"):
            PatchShardReader(directory)

    def test_atomic_npz_round_trip_is_pickle_free(self):
        target = date(2026, 7, 14)
        self.append_pair(target)
        arrays = self.assemble(self.base(target))
        output = Path(self.temporary.name) / "artifacts" / "joined.npz"
        write_patch_fusion_dataset(output, arrays)
        self.assertTrue(output.exists())
        self.assertFalse(output.with_name(output.name + ".part").exists())
        with np.load(output, allow_pickle=False) as loaded:
            self.assertEqual(str(loaded["dataset_schema_version"]), "patch_fusion_v1")
            np.testing.assert_array_equal(loaded["fine_present"], [True])

    def test_writer_rejects_object_arrays(self):
        output = Path(self.temporary.name) / "joined.npz"
        with self.assertRaisesRegex(PatchDatasetError, "require pickle"):
            write_patch_fusion_dataset(
                output, {"unsafe": np.asarray([object()], dtype=object)},
            )
        self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
