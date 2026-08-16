from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from kalshiwx.feature_store import PatchRecord, PatchStore, PatchStoreSchema
from kalshiwx.multi_patch_dataset import (
    PatchBlock, ValidTimeSchedule, assemble_multi_patch_dataset,
    discover_patch_blocks,
)
from kalshiwx.multi_patch_training import (
    fit_multi_input_normalization, normalize_multi_torch_batch,
)
from kalshiwx.multi_spatial_model import MultiPatchFusionRegressor
from kalshiwx.patch_dataset import IssueSchedule, PatchShardReader
from kalshiwx.patches import Int16Packing, PatchSpec

UTC = timezone.utc


class MultiPatchDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def store(self, source, feature, patch, channels=("temperature",), time_count=1):
        schema = PatchStoreSchema(
            source=source, feature_block=feature, patch=patch, channels=channels,
            time_count=time_count, packing=Int16Packing((0.01,) * len(channels), (273.15,) * len(channels)),
            extractor_version="test-v1",
        )
        return schema, PatchStore(self.root, schema)

    def reader(self, schema):
        return PatchShardReader(self.root / schema.source / schema.feature_block / schema.patch.identifier)

    def test_exact_and_target_valid_time_blocks_join_together(self):
        target = date(2026, 7, 14)
        core_schema, core = self.store("nbm", "core", PatchSpec("fine", 2, 2, 3.0))
        ndfd_schema, ndfd = self.store("ndfd", "high", PatchSpec("context", 3, 3, 12.0))
        core_issue = datetime(2026, 7, 14, 12, tzinfo=UTC)
        ndfd_issue = datetime(2026, 7, 14, 10, tzinfo=UTC)
        core.append(PatchRecord(
            site="chicago", issued_at=core_issue, available_at=core_issue + timedelta(minutes=30),
            ingested_at=core_issue + timedelta(minutes=35), valid_times=(core_issue + timedelta(hours=1),),
            values=np.full((1, 1, 2, 2), 290.0, dtype=np.float32),
            available=np.ones((1, 1, 2, 2), dtype=bool), source_checksum="core",
        ))
        ndfd.append(PatchRecord(
            site="chicago", issued_at=ndfd_issue, available_at=ndfd_issue + timedelta(minutes=15),
            ingested_at=ndfd_issue + timedelta(minutes=20),
            valid_times=(datetime(2026, 7, 15, 0, tzinfo=UTC),),
            values=np.full((1, 1, 3, 3), 295.0, dtype=np.float32),
            available=np.ones((1, 1, 3, 3), dtype=bool), source_checksum="ndfd",
        ))
        base = {
            "dates": np.asarray([target.isoformat()]),
            "sequence": np.ones((1, 25, 2), dtype=np.float32),
            "target": np.asarray([85.0], dtype=np.float32),
            "baseline": np.asarray([84.0], dtype=np.float32),
            "feature_names": np.asarray(["a", "b"]),
        }
        arrays = assemble_multi_patch_dataset(base, (
            PatchBlock("nbm_core_fine", self.reader(core_schema), issue_schedule=IssueSchedule(12)),
            PatchBlock("ndfd_high_context", self.reader(ndfd_schema), valid_time_schedule=ValidTimeSchedule(0, day_offset=1)),
        ), site="chicago", target_kind="high")
        self.assertEqual(str(arrays["dataset_schema_version"]), "patch_fusion_v2")
        self.assertEqual(arrays["patch_block_names"].tolist(), ["nbm_core_fine", "ndfd_high_context"])
        self.assertTrue(arrays["nbm_core_fine_present"][0])
        self.assertTrue(arrays["ndfd_high_context_present"][0])
        self.assertEqual(arrays["ndfd_high_context_issued_at"][0], "2026-07-14T10:00:00Z")

    def test_discovery_lane_matches_hrrr_snow_cycles(self):
        patch = PatchSpec("snow-fine", 2, 2, 4.0)
        schema = PatchStoreSchema(
            source="hrrr",
            feature_block="snow-depth-conus-f000-f018-v2",
            patch=patch,
            channels=("snow_depth",),
            time_count=19,
            packing=Int16Packing((0.001,), (32.0,)),
            extractor_version="test-v1",
        )
        store = PatchStore(self.root / "patches", schema)
        issued = datetime(2026, 7, 15, 12, tzinfo=UTC)
        store.append(PatchRecord(
            site="chicago",
            issued_at=issued,
            available_at=issued + timedelta(minutes=105),
            ingested_at=issued + timedelta(minutes=106),
            valid_times=tuple(
                issued + timedelta(hours=hour)
                for hour in range(19)
            ),
            values=np.ones((19, 1, 2, 2), dtype=np.float32),
            available=np.ones((19, 1, 2, 2), dtype=bool),
            source_checksum="hrrr-snow",
        ))
        high = discover_patch_blocks(self.root, target_kind="high")
        low = discover_patch_blocks(self.root, target_kind="low")
        self.assertEqual(len(high), 1)
        self.assertEqual(len(low), 1)
        self.assertEqual(high[0].reader.schema.canonical_json, schema.canonical_json)
        target = date(2026, 7, 15)
        self.assertEqual(
            high[0].issue_schedule.for_target(target).hour,
            12,
        )
        self.assertEqual(
            low[0].issue_schedule.for_target(target).hour,
            0,
        )


class MultiPatchModelTests(unittest.TestCase):
    def test_normalization_and_model_accept_different_tensor_shapes(self):
        samples = 4
        arrays = {
            "base_sequence": np.arange(samples * 3 * 2, dtype=np.float32).reshape(samples, 3, 2),
            "target": np.asarray([70, 71, 72, 90], dtype=np.float32),
            "patch_block_names": np.asarray(["core", "aux"]),
            "core": np.ones((samples, 2, 2, 8, 8), dtype=np.float32),
            "core_mask": np.ones((samples, 2, 2, 8, 8), dtype=bool),
            "core_channels": np.asarray(["temperature", "wind_direction"]),
            "aux": np.ones((samples, 1, 1, 5, 7), dtype=np.float32),
            "aux_mask": np.ones((samples, 1, 1, 5, 7), dtype=bool),
            "aux_channels": np.asarray(["mixing_height"]),
        }
        arrays["core"][:, :, 1] *= 90.0
        train = np.asarray([True, True, True, False])
        normalization = fit_multi_input_normalization(arrays, train)
        self.assertEqual(len(normalization.patches["core"].channels), 3)
        base = torch.from_numpy(arrays["base_sequence"][:2])
        patches = {name: torch.from_numpy(arrays[name][:2]) for name in ("core", "aux")}
        masks = {name: torch.from_numpy(arrays[f"{name}_mask"][:2]) for name in ("core", "aux")}
        prepared = normalize_multi_torch_batch(base, patches, masks, normalization)
        model = MultiPatchFusionRegressor(
            base_features=2, patch_channels={"core": 3, "aux": 1},
            temporal_width=8, patch_width=8, fusion_width=16, dropout=0.0,
        )
        mean, log_scale = model(*prepared)
        self.assertEqual(mean.shape, (2,))
        self.assertTrue(torch.isfinite(mean).all())
        self.assertTrue(torch.isfinite(log_scale).all())


if __name__ == "__main__":
    unittest.main()
