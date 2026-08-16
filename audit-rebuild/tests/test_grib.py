from pathlib import Path
import tempfile
import unittest

import numpy as np

from kalshiwx.grib import (
    CurvilinearSamplingPlan,
    GribSelector,
    inventory_grib,
    normalize_longitudes,
    read_grib_messages,
    sample_curvilinear,
)


class CurvilinearSamplingTests(unittest.TestCase):
    def setUp(self):
        self.latitudes = np.asarray([[40.0, 40.0, 40.0], [41.0, 41.0, 41.0]])
        self.longitudes = np.asarray([[-89.0, -88.0, -87.0], [-89.0, -88.0, -87.0]])
        self.values = self.latitudes * 100 + self.longitudes

    def test_nearest_samples_exact_points_and_masks_remote_targets(self):
        target_latitudes = np.asarray([[40.0, 41.0], [10.0, np.nan]])
        target_longitudes = np.asarray([[-89.0, -87.0], [10.0, -88.0]])
        values, mask = sample_curvilinear(
            self.latitudes, self.longitudes, self.values,
            target_latitudes, target_longitudes, max_distance_km=10,
        )
        self.assertAlmostEqual(values[0, 0], self.values[0, 0])
        self.assertAlmostEqual(values[0, 1], self.values[1, 2])
        np.testing.assert_array_equal(mask, [[True, True], [False, False]])
        self.assertTrue(np.isnan(values[1]).all())

    def test_idw_interpolates_center(self):
        values, mask = sample_curvilinear(
            self.latitudes, self.longitudes, self.values,
            np.asarray([[40.5]]), np.asarray([[-88.0]]),
            method="idw", max_distance_km=100,
        )
        self.assertTrue(mask[0, 0])
        self.assertAlmostEqual(values[0, 0], 3962.0, places=1)

    def test_sampling_plan_reuses_geometry(self):
        plan = CurvilinearSamplingPlan.build(
            self.latitudes, self.longitudes,
            np.asarray([[40.0, 41.0]]), np.asarray([[-89.0, -87.0]]),
            max_distance_km=10,
        )
        first, first_mask = plan.sample(self.values)
        second, second_mask = plan.sample(self.values + 10)
        np.testing.assert_allclose(second, first + 10)
        np.testing.assert_array_equal(first_mask, second_mask)

    def test_longitude_normalization_handles_dateline(self):
        np.testing.assert_allclose(
            normalize_longitudes(np.asarray([0, 180, 181, 359, 360])),
            [0, -180, -179, -1, 0],
        )


class GribRoundTripTests(unittest.TestCase):
    def test_inventory_and_selected_read(self):
        try:
            import eccodes
        except ImportError:
            self.skipTest("eccodes is not installed")
        handle = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2")
        try:
            eccodes.codes_set(handle, "Ni", 3)
            eccodes.codes_set(handle, "Nj", 2)
            eccodes.codes_set(handle, "latitudeOfFirstGridPointInDegrees", 41.0)
            eccodes.codes_set(handle, "longitudeOfFirstGridPointInDegrees", 271.0)
            eccodes.codes_set(handle, "latitudeOfLastGridPointInDegrees", 40.0)
            eccodes.codes_set(handle, "longitudeOfLastGridPointInDegrees", 273.0)
            eccodes.codes_set(handle, "iDirectionIncrementInDegrees", 1.0)
            eccodes.codes_set(handle, "jDirectionIncrementInDegrees", 1.0)
            eccodes.codes_set(handle, "shortName", "2t")
            eccodes.codes_set(handle, "level", 2)
            eccodes.codes_set(handle, "bitmapPresent", 1)
            eccodes.codes_set(handle, "missingValue", 9999)
            eccodes.codes_set_values(handle, [270, 271, 9999, 273, 274, 275])
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "sample.grib2"
                with path.open("wb") as stream:
                    eccodes.codes_write(handle, stream)
                inventory = inventory_grib(path)
                self.assertEqual(len(inventory), 1)
                self.assertEqual(inventory[0].short_name, "2t")
                result = read_grib_messages(path, [GribSelector("2t", level=2, output_name="temperature")])
                self.assertEqual(len(result), 1)
                selector, message = result[0]
                self.assertEqual(selector.name, "temperature")
                self.assertEqual(message.values.shape, (2, 3))
                self.assertTrue((message.longitudes < 0).all())
                self.assertTrue(np.isnan(message.values[0, 2]))
        finally:
            eccodes.codes_release(handle)


if __name__ == "__main__":
    unittest.main()
