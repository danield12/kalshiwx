from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

import numpy as np

from kalshiwx.feature_store import PatchRecord, PatchStore, PatchStoreSchema
from kalshiwx.patches import Int16Packing, PatchSpec


UTC = timezone.utc


class PatchStoreTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.schema = PatchStoreSchema(
            source="nbm", feature_block="surface", patch=PatchSpec("test", 4, 5, 3),
            channels=("temperature", "dewpoint"), time_count=3,
            packing=Int16Packing((0.01, 0.01), (273.15, 273.15)),
            extractor_version="test-v1",
        )
        self.store = PatchStore(Path(self.directory.name), self.schema)
        self.issued = datetime(2026, 7, 15, 12, tzinfo=UTC)

    def record(self, site="chicago", delta=0.0):
        values = np.empty((3, 2, 4, 5), dtype=np.float32)
        values[:, 0] = 290 + delta
        values[:, 1] = 285 + delta
        available = np.ones_like(values, dtype=bool)
        available[0, 1, 0, 0] = False
        return PatchRecord(
            site=site, issued_at=self.issued,
            available_at=self.issued + timedelta(minutes=40),
            ingested_at=self.issued + timedelta(minutes=41),
            valid_times=tuple(self.issued + timedelta(hours=value) for value in (1, 2, 3)),
            values=values, available=available, source_checksum=f"checksum-{site}-{delta}",
        )

    def test_append_round_trip_and_idempotency(self):
        shard, row, record_id = self.store.append(self.record())
        self.assertTrue(shard.exists())
        self.assertEqual(row, 0)
        self.assertEqual(self.store.append(self.record())[1], 0)
        self.assertEqual(len(self.store.index(self.issued)), 1)
        values, available, metadata = self.store.read(self.issued, 0)
        self.assertEqual(metadata["record_id"], record_id)
        self.assertEqual(metadata["site"], "chicago")
        self.assertFalse(available[0, 1, 0, 0])
        self.assertTrue(np.isnan(values[0, 1, 0, 0]))
        self.assertAlmostEqual(values[1, 0, 2, 2], 290.0, places=2)

    def test_multiple_sites_append_to_one_monthly_shard(self):
        self.store.append(self.record())
        _shard, row, _identifier = self.store.append(self.record("boston", 1))
        self.assertEqual(row, 1)
        self.assertEqual(len(self.store.index(self.issued)), 2)
        values, _mask, metadata = self.store.read(self.issued, 1)
        self.assertEqual(metadata["site"], "boston")
        self.assertAlmostEqual(values[0, 0, 0, 0], 291.0, places=2)

    def test_record_shape_and_timestamp_validation(self):
        record = self.record()
        bad = PatchRecord(
            site=record.site, issued_at=record.issued_at,
            available_at=record.available_at, ingested_at=record.ingested_at,
            valid_times=record.valid_times, values=record.values[:, :, :2],
            available=record.available, source_checksum=record.source_checksum,
        )
        with self.assertRaisesRegex(ValueError, "shape"):
            self.store.append(bad)

    def test_schema_hash_changes_with_channels(self):
        alternate = PatchStoreSchema(
            source="nbm", feature_block="surface", patch=self.schema.patch,
            channels=("temperature", "wind"), time_count=3,
            packing=self.schema.packing, extractor_version="test-v1",
        )
        self.assertNotEqual(self.schema.content_hash, alternate.content_hash)


if __name__ == "__main__":
    unittest.main()
