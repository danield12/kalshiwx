from datetime import datetime, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from kalshiwx.multi_patch_training import normalize_multi_torch_batch
from kalshiwx.multi_spatial_model import MultiPatchFusionRegressor
from kalshiwx.multi_patch_dataset import _valid_time_reference
from kalshiwx.patch_dataset import PatchRecordRef
from kalshiwx.pooled_cnn import (
    ContiguousPackedPatchArray,
    PooledMultiArrayDataset,
    TrainingLossEarlyStopper,
    fit_pooled_input_normalization,
    retarget_pooled_input_normalization,
)
from kalshiwx.patches import Int16Packing
from scripts.train_pooled_cnn import (
    TRAINING_CHECKPOINT_SCHEMA_VERSION,
    data_loader_kwargs,
    date_bounds,
    load_training_checkpoint,
    normalization_from_dict,
    write_torch_atomic,
)


class PooledCnnTests(unittest.TestCase):
    def test_contiguous_packed_array_decodes_lane_offsets_and_masks(self):
        packing = Int16Packing((0.5,), (250.0,))
        values = np.asarray([
            np.full((2, 1, 2, 2), 270.0 + index, dtype=np.float32)
            for index in range(4)
        ])
        available = np.ones_like(values, dtype=bool)
        available[2, 0, 0, 0, 0] = False
        packed = packing.encode(values, available=available, channel_axis=2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "packed.npy"
            storage = np.lib.format.open_memmap(
                path, mode="w+", dtype=np.int16, shape=packed.shape,
            )
            storage[:] = packed
            storage.flush()
            lane = ContiguousPackedPatchArray(
                storage, packing, offset=2, length=2,
            )
            decoded, mask = lane.read_pair([0, 1])
            np.testing.assert_array_equal(mask, available[2:])
            np.testing.assert_allclose(
                decoded[mask], values[2:][available[2:]], atol=0.25,
            )
            self.assertTrue(np.isnan(decoded[0, 0, 0, 0, 0]))

    def lanes(self):
        result = []
        for lane, time_count in enumerate((2, 3)):
            samples = 3
            base = np.arange(
                samples * time_count * 2, dtype=np.float32,
            ).reshape(samples, time_count, 2)
            patch = np.full(
                (samples, 2, 1, 8, 8), 270.0 + lane, dtype=np.float32,
            )
            result.append({
                "base_sequence": base,
                "target": np.asarray([60, 61, 62], dtype=np.float32) + lane,
                "baseline": np.asarray([59, 60, 61], dtype=np.float32) + lane,
                "core": patch,
                "core_mask": np.ones_like(patch, dtype=bool),
                "core_channels": np.asarray(["temperature"]),
            })
        return result

    def test_dataset_pads_variable_station_sequences(self):
        lanes = self.lanes()
        selections = [
            np.asarray([True, False, False]),
            np.asarray([True, False, False]),
        ]
        dataset = PooledMultiArrayDataset(
            lanes, ("core",), selections, (0, 1),
        )
        first, second = dataset[0], dataset[1]
        self.assertEqual(first["base"].shape, (3, 2))
        self.assertTrue(np.isnan(first["base"][2]).all())
        self.assertTrue(np.isfinite(second["base"]).all())
        self.assertEqual(second["location_index"], 1)

    def test_dataset_batched_fetch_matches_scalar_fetch(self):
        lanes = self.lanes()
        selections = [
            np.asarray([True, True, False]),
            np.asarray([True, True, False]),
        ]
        dataset = PooledMultiArrayDataset(
            lanes, ("core",), selections, (0, 1),
        )
        batched = dataset.__getitems__([3, 0, 2])
        scalar = [dataset[index] for index in (3, 0, 2)]
        for left, right in zip(batched, scalar, strict=True):
            np.testing.assert_array_equal(left["base"], right["base"])
            np.testing.assert_array_equal(
                left["patches"]["core"], right["patches"]["core"],
            )
            np.testing.assert_array_equal(
                left["masks"]["core"], right["masks"]["core"],
            )
            self.assertEqual(left["row_index"], right["row_index"])

    def test_location_embedding_trains_with_pooled_normalization(self):
        lanes = self.lanes()
        train = [
            np.asarray([True, True, False]),
            np.asarray([True, True, False]),
        ]
        normalization = fit_pooled_input_normalization(
            lanes, train, ("core",),
        )
        dataset = PooledMultiArrayDataset(
            lanes, ("core",), train, (0, 1),
        )
        batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=4)))
        prepared = normalize_multi_torch_batch(
            batch["base"].float(),
            {"core": batch["patches"]["core"].float()},
            {"core": batch["masks"]["core"].bool()},
            normalization,
        )
        model = MultiPatchFusionRegressor(
            base_features=2,
            patch_channels={"core": 1},
            temporal_width=8,
            patch_width=8,
            fusion_width=16,
            dropout=0.0,
            location_count=2,
            location_embedding_dim=4,
        )
        mean, log_scale = model(
            *prepared, batch["location_index"].long(),
        )
        loss = (mean + log_scale).mean()
        loss.backward()
        self.assertEqual(mean.shape, (4,))
        self.assertIsNotNone(model.location_embedding.weight.grad)
        self.assertTrue(torch.isfinite(model.location_embedding.weight.grad).all())

    def test_retargeted_normalization_reuses_inputs_and_refits_target(self):
        lanes = self.lanes()
        train = [
            np.asarray([True, True, False]),
            np.asarray([True, True, False]),
        ]
        original = fit_pooled_input_normalization(lanes, train, ("core",))
        for arrays in lanes:
            arrays["target"] = arrays["target"] - arrays["baseline"]
        residual = retarget_pooled_input_normalization(original, lanes, train)
        self.assertIs(residual.patches, original.patches)
        self.assertIs(residual.base_mean, original.base_mean)
        self.assertAlmostEqual(residual.target_mean, 1.0)
        self.assertAlmostEqual(residual.target_scale, 0.001)

    def test_pooled_model_requires_location_indices(self):
        model = MultiPatchFusionRegressor(
            base_features=2,
            patch_channels={"core": 1},
            temporal_width=8,
            patch_width=8,
            fusion_width=16,
            location_count=2,
            location_embedding_dim=4,
        )
        base = torch.ones(1, 2, 2)
        patch = {"core": torch.ones(1, 2, 1, 8, 8)}
        mask = {"core": torch.ones(1, 2, 1, 8, 8, dtype=torch.bool)}
        with self.assertRaisesRegex(ValueError, "requires location"):
            model(base, patch, mask)

    def test_valid_time_lookup_uses_site_index_and_decision_cutoff(self):
        valid = datetime(2025, 1, 2, tzinfo=timezone.utc)

        def reference(hour):
            issued = datetime(2025, 1, 1, hour, tzinfo=timezone.utc)
            return PatchRecordRef(
                shard=Path("2025-01.zarr"), row_index=hour,
                record_id=str(hour), site="chicago", issued_at=issued,
                available_at=issued, ingested_at=issued,
                valid_times=(valid,), source_checksum="checksum",
                snapshot_hash=None,
            )

        early, late = reference(10), reference(11)
        reader = SimpleNamespace(
            valid_time_records={("chicago", valid): [early, late]},
        )
        selected = _valid_time_reference(
            reader, site="chicago", expected_valid_at=valid,
            decision_time=datetime(2025, 1, 1, 10, 30, tzinfo=timezone.utc),
        )
        self.assertEqual(selected, early)

    def test_training_loss_plateau_stops_after_floor_and_restores_best_epoch(self):
        stopper = TrainingLossEarlyStopper(
            patience=2, min_delta=0.01, min_epochs=4,
        )
        outcomes = [
            stopper.update(epoch, loss)
            for epoch, loss in enumerate((1.0, 0.98, 0.975, 0.974), start=1)
        ]
        self.assertEqual(outcomes[-1], (False, True))
        self.assertEqual(stopper.best_epoch, 2)
        self.assertAlmostEqual(stopper.best_loss, 0.98)
        self.assertEqual(stopper.stale_epochs, 2)

    def test_training_loss_plateau_can_be_disabled(self):
        stopper = TrainingLossEarlyStopper(
            patience=0, min_delta=0.01, min_epochs=1,
        )
        self.assertEqual(stopper.update(1, 1.0), (True, False))
        self.assertEqual(stopper.update(2, 1.0), (False, False))

    def test_date_bounds_support_numpy_unicode_arrays(self):
        self.assertEqual(
            date_bounds(np.asarray(["2026-01-03", "2025-12-31", "2026-01-01"])),
            ("2025-12-31", "2026-01-03"),
        )

    def test_cuda_loader_prefetches_with_persistent_workers(self):
        args = SimpleNamespace(loader_workers=2, prefetch_factor=2)
        self.assertEqual(data_loader_kwargs(args, torch.device("cuda")), {
            "num_workers": 2,
            "pin_memory": True,
            "persistent_workers": True,
            "prefetch_factor": 2,
        })

    def test_single_process_loader_omits_worker_only_options(self):
        args = SimpleNamespace(loader_workers=0, prefetch_factor=2)
        self.assertEqual(data_loader_kwargs(args, torch.device("cpu")), {
            "num_workers": 0,
            "pin_memory": False,
        })

    def test_training_checkpoint_round_trip_and_identity_validation(self):
        lanes = self.lanes()
        normalization = fit_pooled_input_normalization(
            lanes,
            [np.asarray([True, True, False])] * 2,
            ("core",),
        )
        identity = {"epochs": 50, "target": "high"}
        payload = {
            "schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
            "training_identity": identity,
            "completed_epoch": 3,
            "normalization": normalization.to_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "training.pt"
            write_torch_atomic(path, payload, torch)
            loaded = load_training_checkpoint(path, identity, torch)
            restored = normalization_from_dict(loaded["normalization"])
            np.testing.assert_allclose(restored.base_mean, normalization.base_mean)
            self.assertEqual(tuple(restored.patches), ("core",))
            with self.assertRaisesRegex(ValueError, "settings differ"):
                load_training_checkpoint(
                    path, {"epochs": 50, "target": "low"}, torch,
                )

    def test_initialized_epoch_zero_checkpoint_is_resumable(self):
        lanes = self.lanes()
        normalization = fit_pooled_input_normalization(
            lanes,
            [np.asarray([True, True, False])] * 2,
            ("core",),
        )
        identity = {"epochs": 50, "target": "high"}
        payload = {
            "schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
            "training_identity": identity,
            "completed_epoch": 0,
            "normalization": normalization.to_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "initialized.pt"
            write_torch_atomic(path, payload, torch)
            loaded = load_training_checkpoint(path, identity, torch)
            self.assertEqual(loaded["completed_epoch"], 0)


if __name__ == "__main__":
    unittest.main()
