import unittest

import numpy as np

from kalshiwx.pooled_features import (
    canonical_feature_name,
    canonical_feature_union,
    summarize_sequence,
)


class PooledFeatureTests(unittest.TestCase):
    def test_lane_cycles_canonicalize(self):
        self.assertEqual(
            canonical_feature_name("nbm_text_12z_nbh_TMP"),
            "nbm_text_primary_nbh_TMP",
        )
        self.assertEqual(
            canonical_feature_name("nbm_text_00z_nbh_TMP"),
            "nbm_text_primary_nbh_TMP",
        )

    def test_summary_preserves_missingness(self):
        names = ["gfs_surface_T2MS", "unused"]
        canonical = canonical_feature_union([names])
        values = np.asarray([
            [[1.0, 9.0], [3.0, 8.0]],
            [[np.nan, 7.0], [np.nan, 6.0]],
        ])
        summary = summarize_sequence(values, names, canonical)
        self.assertEqual(summary.shape, (2, 5))
        self.assertAlmostEqual(summary[0, 0], 2.0)
        self.assertAlmostEqual(summary[0, 4], 1.0)
        self.assertTrue(np.isnan(summary[1, 0]))
        self.assertEqual(summary[1, 4], 0.0)


if __name__ == "__main__":
    unittest.main()
