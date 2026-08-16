import unittest

import numpy as np

from kalshiwx.experiment_calibration import (
    GaussianResidualCalibrator,
    LearnedSigmaCalibrator,
    Prediction,
    contract_probability,
    geometric_market_blend,
    shrink_to_market,
)


class ExperimentCalibrationTests(unittest.TestCase):
    def rows(self):
        result = []
        for index in range(1, 16):
            actual = 70.0 + index % 3
            result.append(Prediction(
                date=f"2023-01-{index:02d}",
                actual=actual,
                prediction=actual + (index % 3 - 1),
                baseline=actual - 0.5,
                sigma=2.0,
            ))
        return result

    def test_gaussian_pmf_normalizes(self):
        calibrator = GaussianResidualCalibrator().fit(self.rows())
        grid = np.arange(40.0, 101.0)
        pmf = calibrator.pmf(self.rows()[0], grid)
        self.assertAlmostEqual(float(pmf.sum()), 1.0)
        self.assertTrue(np.isfinite(calibrator.bias))

    def test_learned_sigma_uses_row_uncertainty(self):
        calibrator = LearnedSigmaCalibrator().fit(self.rows())
        grid = np.arange(40.0, 101.0)
        narrow = calibrator.pmf(self.rows()[0], grid)
        wide_row = Prediction(**{**self.rows()[0].__dict__, "sigma": 5.0})
        wide = calibrator.pmf(wide_row, grid)
        self.assertGreater(np.sum(wide > 0.01), np.sum(narrow > 0.01))

    def test_contract_probability_uses_integer_bucket(self):
        grid = np.arange(68.0, 74.0)
        pmf = np.asarray([0.05, 0.10, 0.20, 0.30, 0.25, 0.10])
        market = {
            "strike_type": "between",
            "floor_strike": 70,
            "cap_strike": 71,
        }
        self.assertAlmostEqual(contract_probability(market, grid, pmf), 0.50)

    def test_market_blend_and_shrinkage_normalize(self):
        model = {"a": 0.8, "b": 0.2}
        market = {"a": 0.4, "b": 0.6}
        blend = geometric_market_blend(model, market, 0.5)
        shrink = shrink_to_market(model, market, 0.5)
        self.assertAlmostEqual(sum(blend.values()), 1.0)
        self.assertAlmostEqual(sum(shrink.values()), 1.0)
        self.assertGreater(shrink["a"], market["a"])
        self.assertLess(shrink["a"], model["a"])


if __name__ == "__main__":
    unittest.main()
