import unittest

import numpy as np

from kalshiwx.stacking import nonnegative_stacking_weights, stacked_prediction


class StackingTests(unittest.TestCase):
    def test_weights_are_nonnegative_and_normalized(self):
        values = np.asarray([
            [1.0, 3.0],
            [2.0, 2.0],
            [3.0, 1.0],
        ])
        weights = nonnegative_stacking_weights(values, np.asarray([1.0, 2.0, 3.0]))
        self.assertAlmostEqual(float(weights.sum()), 1.0)
        self.assertTrue(np.all(weights >= 0))
        prediction = stacked_prediction(values, weights)
        self.assertEqual(prediction.shape, (3,))


if __name__ == "__main__":
    unittest.main()
