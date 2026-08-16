import unittest

import numpy as np
import torch

from kalshiwx.spatial_model import (
    PATCH_SUMMARY_STATISTICS,
    PatchFusionRegressor,
    gaussian_integer_pmf,
    gaussian_nll,
    patch_summary_features,
)


def _inputs(batch_size=3):
    generator = torch.Generator().manual_seed(42)
    base = torch.randn(batch_size, 5, 4, generator=generator)
    fine = torch.randn(batch_size, 4, 2, 9, 11, generator=generator)
    context = torch.randn(batch_size, 2, 3, 8, 10, generator=generator)
    fine_mask = torch.ones_like(fine, dtype=torch.bool)
    context_mask = torch.ones_like(context, dtype=torch.bool)
    return base, fine, fine_mask, context, context_mask


def _model(dropout=0.0):
    torch.manual_seed(7)
    return PatchFusionRegressor(
        base_features=4,
        fine_channels=2,
        context_channels=3,
        temporal_width=8,
        patch_width=8,
        fusion_width=16,
        dropout=dropout,
    )


class PatchFusionRegressorTests(unittest.TestCase):
    def test_output_shapes_and_log_scale_bounds(self):
        model = _model()
        mean, log_scale = model(*_inputs())
        self.assertEqual(mean.shape, (3,))
        self.assertEqual(log_scale.shape, (3,))
        self.assertTrue(torch.all(torch.isfinite(mean)))
        self.assertTrue(torch.all(log_scale > model.minimum_log_scale))
        self.assertTrue(torch.all(log_scale < model.maximum_log_scale))

    def test_masked_values_do_not_affect_prediction(self):
        model = _model().eval()
        base, fine, fine_mask, context, context_mask = _inputs(batch_size=2)
        fine_mask[:, :, :, :, 5:] = False
        context_mask[:] = False
        changed_fine = fine.clone()
        changed_fine[~fine_mask] = 50_000.0
        changed_context = torch.full_like(context, -50_000.0)
        with torch.no_grad():
            expected = model(base, fine, fine_mask, context, context_mask)
            actual = model(
                base, changed_fine, fine_mask, changed_context, context_mask
            )
        torch.testing.assert_close(actual[0], expected[0])
        torch.testing.assert_close(actual[1], expected[1])

    def test_completely_missing_patches_and_nonfinite_base_are_finite(self):
        model = _model().eval()
        base, fine, fine_mask, context, context_mask = _inputs(batch_size=2)
        base[0, 0, 0] = torch.nan
        fine[:] = torch.nan
        context[:] = torch.inf
        fine_mask[:] = False
        context_mask[:] = False
        mean, log_scale = model(base, fine, fine_mask, context, context_mask)
        self.assertTrue(torch.all(torch.isfinite(mean)))
        self.assertTrue(torch.all(torch.isfinite(log_scale)))

    def test_gaussian_loss_is_finite_and_backpropagates(self):
        model = _model(dropout=0.1)
        mean, log_scale = model(*_inputs())
        target = torch.tensor([68.0, 70.0, 73.0])
        loss = gaussian_nll(mean, log_scale, target)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        gradients = [
            parameter.grad for parameter in model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.all(torch.isfinite(gradient)) for gradient in gradients))

    def test_model_pmf_has_expected_shape(self):
        model = _model().eval()
        buckets = torch.arange(-10, 11)
        with torch.no_grad():
            probabilities = model.predict_pmf(*_inputs(batch_size=2), buckets)
        self.assertEqual(probabilities.shape, (2, 21))
        torch.testing.assert_close(
            probabilities.sum(dim=1), torch.ones(2), atol=1e-6, rtol=1e-6
        )


class ProbabilisticUtilityTests(unittest.TestCase):
    def test_integer_pmf_normalizes_and_handles_extreme_tail(self):
        mean = torch.tensor([70.0, 1_000.0])
        log_scale = torch.log(torch.tensor([1.5, 0.8]))
        probabilities = gaussian_integer_pmf(mean, log_scale, range(20, 81))
        self.assertEqual(probabilities.shape, (2, 61))
        self.assertTrue(torch.all(probabilities >= 0))
        torch.testing.assert_close(
            probabilities.sum(dim=1), torch.ones(2), atol=1e-6, rtol=1e-6
        )

    def test_gaussian_nll_reductions_and_validation(self):
        mean = torch.tensor([1.0, 2.0])
        log_scale = torch.zeros(2)
        target = torch.tensor([1.5, 2.5])
        individual = gaussian_nll(mean, log_scale, target, reduction="none")
        self.assertEqual(individual.shape, (2,))
        torch.testing.assert_close(
            gaussian_nll(mean, log_scale, target, reduction="sum"),
            individual.sum(),
        )
        with self.assertRaises(ValueError):
            gaussian_nll(mean, log_scale, target, reduction="median")
        with self.assertRaises(ValueError):
            gaussian_integer_pmf(mean, log_scale, [60, 62])


class PatchSummaryFeatureTests(unittest.TestCase):
    def test_shape_names_and_order_are_deterministic(self):
        values = np.arange(2 * 2 * 3 * 5 * 7, dtype=float).reshape(2, 2, 3, 5, 7)
        features, names = patch_summary_features(
            values,
            prefix="fine",
            channel_names=("temperature", "dewpoint", "wind"),
            time_labels=("f001", "f002"),
        )
        expected_features = 2 * 3 * len(PATCH_SUMMARY_STATISTICS)
        self.assertEqual(features.shape, (2, expected_features))
        self.assertEqual(len(names), expected_features)
        self.assertEqual(names[0], "fine_f001_temperature_coverage")
        self.assertEqual(names[-1], "fine_f002_wind_outer")
        second_features, second_names = patch_summary_features(
            values,
            prefix="fine",
            channel_names=("temperature", "dewpoint", "wind"),
            time_labels=("f001", "f002"),
        )
        np.testing.assert_array_equal(second_features, features)
        self.assertEqual(second_names, names)

    def test_masked_values_are_ignored_and_missing_fields_use_fill(self):
        values = np.arange(2 * 1 * 1 * 4 * 4, dtype=float).reshape(2, 1, 1, 4, 4)
        mask = np.ones_like(values, dtype=bool)
        mask[0, 0, 0, :, 2:] = False
        mask[1] = False
        changed = values.copy()
        changed[~mask] = 1_000_000.0
        expected, names = patch_summary_features(values, mask, fill_value=-9.0)
        actual, _ = patch_summary_features(changed, mask, fill_value=-9.0)
        np.testing.assert_array_equal(actual, expected)
        coverage_index = names.index("patch_t000_c000_coverage")
        self.assertEqual(actual[0, coverage_index], 0.5)
        self.assertEqual(actual[1, coverage_index], 0.0)
        missing = np.delete(actual[1], coverage_index)
        np.testing.assert_array_equal(missing, np.full_like(missing, -9.0))

    def test_spatial_direction_features_have_documented_sign(self):
        values = np.zeros((1, 1, 1, 4, 4), dtype=float)
        values[..., :2, :] = 10.0
        values[..., 2:, :] = 2.0
        values[..., :, 2:] += 4.0
        features, names = patch_summary_features(values)
        north_south = names.index("patch_t000_c000_north_minus_south")
        east_west = names.index("patch_t000_c000_east_minus_west")
        self.assertGreater(features[0, north_south], 0.0)
        self.assertGreater(features[0, east_west], 0.0)


if __name__ == "__main__":
    unittest.main()
