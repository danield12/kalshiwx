import unittest

import numpy as np
import torch

from kalshiwx.patch_training import (
    chronological_splits,
    fit_input_normalization,
    normalize_torch_batch,
    transform_patch_channels_numpy,
    transform_patch_channels_torch,
    transformed_patch_channel_names,
)


class PatchTrainingTests(unittest.TestCase):
    def test_chronological_splits_apply_eligibility(self):
        dates = np.asarray([
            "2021-01-01", "2022-01-01", "2023-01-01",
            "2024-01-01", "2024-02-01", "2025-01-01",
        ])
        eligible = np.asarray([True, False, True, True, False, True])
        train, validation, test = chronological_splits(
            dates, "2023-12-31", "2024-12-31", eligible=eligible,
        )
        np.testing.assert_array_equal(np.flatnonzero(train), [0, 2])
        np.testing.assert_array_equal(np.flatnonzero(validation), [3])
        np.testing.assert_array_equal(np.flatnonzero(test), [5])
        with self.assertRaisesRegex(ValueError, "empty chronological split"):
            chronological_splits(dates, "2023-12-31", "2024-12-31", eligible=np.zeros(6))

    def test_wind_direction_is_encoded_circularly(self):
        values = np.asarray([0.0, 360.0, 90.0], dtype=np.float32).reshape(3, 1, 1, 1, 1)
        mask = np.ones_like(values, dtype=bool)
        transformed, transformed_mask = transform_patch_channels_numpy(
            values, mask, ("wind_direction",),
        )
        self.assertEqual(transformed.shape, (3, 1, 2, 1, 1))
        np.testing.assert_allclose(transformed[0], transformed[1], atol=2e-7)
        np.testing.assert_allclose(transformed[2, 0, :, 0, 0], [1.0, 0.0], atol=1e-6)
        self.assertTrue(transformed_mask.all())
        torch_values, torch_mask = transform_patch_channels_torch(
            torch.from_numpy(values), torch.from_numpy(mask), ("wind_direction",),
        )
        np.testing.assert_allclose(torch_values.numpy(), transformed, atol=1e-7)
        np.testing.assert_array_equal(torch_mask.numpy(), transformed_mask)
        self.assertEqual(
            transformed_patch_channel_names(("temperature", "wind_direction")),
            ("temperature", "wind_direction_sin", "wind_direction_cos"),
        )

    def test_normalization_is_fit_on_train_only_and_batch_is_finite(self):
        samples = 6
        base = np.arange(samples * 2 * 2, dtype=np.float32).reshape(samples, 2, 2)
        fine = np.ones((samples, 1, 2, 3, 3), dtype=np.float32)
        fine[:, :, 0] *= np.arange(samples, dtype=np.float32)[:, None, None, None] + 270.0
        fine[:, :, 1] *= np.asarray([0, 90, 180, 270, 45, 225], dtype=np.float32)[:, None, None, None]
        context = fine.copy()
        fine_mask = np.ones_like(fine, dtype=bool)
        context_mask = np.ones_like(context, dtype=bool)
        fine_mask[0, :, 0] = False
        fine[0, :, 0] = np.nan
        target = np.asarray([60, 61, 62, 200, 300, 400], dtype=np.float32)
        arrays = {
            "base_sequence": base,
            "target": target,
            "fine": fine,
            "fine_mask": fine_mask,
            "fine_channels": np.asarray(["temperature", "wind_direction"]),
            "context": context,
            "context_mask": context_mask,
            "context_channels": np.asarray(["temperature", "wind_direction"]),
        }
        train = np.asarray([True, True, True, False, False, False])
        normalization = fit_input_normalization(arrays, train)
        self.assertAlmostEqual(normalization.target_mean, 61.0)
        self.assertEqual(len(normalization.fine_mean), 3)
        self.assertLess(float(normalization.base_mean.max()), 12.0)
        prepared = normalize_torch_batch(
            torch.from_numpy(base[:2]), torch.from_numpy(fine[:2]), torch.from_numpy(fine_mask[:2]),
            torch.from_numpy(context[:2]), torch.from_numpy(context_mask[:2]), normalization,
        )
        self.assertEqual(prepared[1].shape[2], 3)
        self.assertTrue(all(torch.isfinite(value).all() for value in (prepared[0], prepared[1], prepared[3])))
        self.assertTrue(torch.all(prepared[1][0, :, 0] == 0))


if __name__ == "__main__":
    unittest.main()
