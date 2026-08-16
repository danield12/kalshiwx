import unittest

from kalshiwx.cnn_benchmark import (
    CnnWorkload,
    project_cnn_runtime,
    runtime_band,
)


class CnnBenchmarkProjectionTests(unittest.TestCase):
    def test_projection_accounts_for_every_phase_and_trial(self):
        workload = CnnWorkload(
            model_count=2,
            normalization_samples=4,
            training_batches_per_epoch=10,
            validation_batches_per_epoch=3,
            prediction_batches=4,
        )
        result = project_cnn_runtime(
            workload,
            dataset_initialization_seconds=5.0,
            normalization_seconds_per_sample=0.5,
            training_seconds_per_batch=2.0,
            evaluation_seconds_per_batch=1.0,
            epoch_counts=(2,),
            trials=2,
        )["2"]
        # 10 initialization + 2 normalization + 92 train/validation + 4 predict.
        self.assertAlmostEqual(result["total_hours"] * 3600.0, 108.0)
        self.assertEqual(result["runtime_band"], "overnight")

    def test_runtime_bands_have_explicit_boundaries(self):
        self.assertEqual(runtime_band(12.0), "overnight")
        self.assertEqual(runtime_band(12.01), "one_to_three_days")
        self.assertEqual(runtime_band(72.0), "one_to_three_days")
        self.assertEqual(runtime_band(72.01), "multi_day")

    def test_invalid_workload_and_rates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "model_count"):
            CnnWorkload(0, 0, 0, 0, 0)
        with self.assertRaisesRegex(ValueError, "training_seconds"):
            project_cnn_runtime(
                CnnWorkload(1, 1, 1, 1, 1),
                dataset_initialization_seconds=0,
                normalization_seconds_per_sample=0,
                training_seconds_per_batch=-1,
                evaluation_seconds_per_batch=0,
            )


if __name__ == "__main__":
    unittest.main()
