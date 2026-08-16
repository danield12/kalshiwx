from dataclasses import FrozenInstanceError
import unittest

import numpy as np

from kalshiwx.locations import LOCATIONS
from kalshiwx.patches import (
    CONTEXT_PATCH_SPEC,
    DEFAULT_PATCH_SPECS,
    FINE_PATCH_SPEC,
    INT16_MISSING,
    Int16Packing,
    PatchSpec,
    decode_scaled_int16,
    encode_scaled_int16,
    extract_patch,
    extract_regular_latlon,
    grid_for_location,
    make_patch_grid,
    normalize_longitudes,
)


class PatchSpecTests(unittest.TestCase):
    def test_defaults_are_versioned_and_immutable(self):
        self.assertEqual(DEFAULT_PATCH_SPECS, (FINE_PATCH_SPEC, CONTEXT_PATCH_SPEC))
        self.assertEqual(FINE_PATCH_SPEC.shape, (64, 64))
        self.assertEqual(FINE_PATCH_SPEC.spacing_km, 3.0)
        self.assertEqual(CONTEXT_PATCH_SPEC.spacing_km, 12.0)
        self.assertEqual(FINE_PATCH_SPEC.identifier, "fine-v1-64x64-3km")
        with self.assertRaises(FrozenInstanceError):
            FINE_PATCH_SPEC.rows = 32

    def test_invalid_specs_are_rejected(self):
        for arguments in (
            dict(name="Fine Patch", rows=4, columns=4, spacing_km=3),
            dict(name="fine", rows=0, columns=4, spacing_km=3),
            dict(name="fine", rows=4, columns=4, spacing_km=0),
            dict(name="fine", rows=4, columns=4, spacing_km=3, version=0),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                PatchSpec(**arguments)


class PatchGridTests(unittest.TestCase):
    def test_even_grid_is_symmetric_and_north_up(self):
        spec = PatchSpec("test", rows=4, columns=6, spacing_km=10)
        grid = make_patch_grid(40.0, -88.0, spec)
        self.assertEqual(grid.shape, (4, 6))
        np.testing.assert_allclose(grid.northing_km[:, 0], [15, 5, -5, -15])
        np.testing.assert_allclose(grid.easting_km[0], [-25, -15, -5, 5, 15, 25])
        self.assertTrue(np.all(np.diff(grid.latitude[:, 0]) < 0))
        # Longitude is west-to-east in every row.
        self.assertTrue(np.all(np.diff(grid.longitude, axis=1) > 0))
        self.assertAlmostEqual(float(np.mean(grid.latitude)), 40.0, places=10)
        central_longitudes = grid.longitude[1:3, 2:4]
        self.assertAlmostEqual(float(np.mean(central_longitudes)), -88.0, places=8)

    def test_grid_for_every_kalshi_location(self):
        for location in LOCATIONS.values():
            with self.subTest(location=location.slug):
                grid = grid_for_location(location, FINE_PATCH_SPEC)
                self.assertEqual(grid.shape, FINE_PATCH_SPEC.shape)
                self.assertTrue(np.all(np.isfinite(grid.latitude)))
                self.assertTrue(np.all((-180 <= grid.longitude) & (grid.longitude < 180)))

    def test_longitudes_normalize_across_dateline(self):
        np.testing.assert_allclose(
            normalize_longitudes([-181, -180, 180, 181, 540]),
            [179, -180, -180, -179, -180],
        )
        grid = make_patch_grid(20, 179.99, PatchSpec("seam", 3, 5, 5))
        self.assertTrue(np.any(grid.longitude < -179.9))
        self.assertTrue(np.any(grid.longitude > 179.9))


class RegularGridExtractionTests(unittest.TestCase):
    def test_nearest_accepts_descending_latitude_and_360_longitudes(self):
        latitudes = np.array([42.0, 41.0, 40.0])
        longitudes = np.array([270.0, 271.0, 272.0])
        values = np.arange(9, dtype=float).reshape(3, 3)
        result, available = extract_regular_latlon(
            values, latitudes, longitudes, [41.1, 39.0], [-89.1, -89.0], method="nearest"
        )
        self.assertEqual(result[0], 4.0)
        self.assertTrue(available[0])
        self.assertTrue(np.isnan(result[1]))
        self.assertFalse(available[1])

    def test_bilinear_recovers_a_plane_and_preserves_channels(self):
        latitudes = np.array([40.0, 41.0, 42.0])
        longitudes = np.array([-90.0, -89.0, -88.0])
        longitude_grid, latitude_grid = np.meshgrid(longitudes, latitudes)
        plane = 2 * latitude_grid + 3 * longitude_grid
        source = np.stack((plane, 10 + 0.5 * plane))
        target_latitudes = np.array([[40.25, 41.5]])
        target_longitudes = np.array([[-89.75, -88.5]])
        result, available = extract_regular_latlon(
            source, latitudes, longitudes, target_latitudes, target_longitudes
        )
        expected_plane = 2 * target_latitudes + 3 * target_longitudes
        np.testing.assert_allclose(result[0], expected_plane)
        np.testing.assert_allclose(result[1], 10 + 0.5 * expected_plane)
        self.assertEqual(result.shape, (2, 1, 2))
        self.assertTrue(np.all(available))

    def test_bilinear_missing_corner_and_exact_point_semantics(self):
        values = np.array([[1.0, np.nan], [3.0, 4.0]])
        targets_latitude = np.array([0.0, 0.5])
        targets_longitude = np.array([0.0, 0.5])
        result, available = extract_regular_latlon(
            values, [0, 1], [0, 1], targets_latitude, targets_longitude
        )
        # At an exact source point only its non-zero-weight corner is required.
        self.assertEqual(result[0], 1.0)
        self.assertTrue(available[0])
        self.assertTrue(np.isnan(result[1]))
        self.assertFalse(available[1])

    def test_explicit_source_mask_broadcasts_over_channels(self):
        values = np.stack((np.arange(4).reshape(2, 2), np.arange(4, 8).reshape(2, 2)))
        source_available = np.array([[True, False], [True, True]])
        result, available = extract_regular_latlon(
            values,
            [0, 1],
            [10, 11],
            [[0, 0]],
            [[10, 11]],
            method="nearest",
            source_available=source_available,
            fill_value=-999,
        )
        np.testing.assert_array_equal(result[:, 0, 0], [0, 4])
        np.testing.assert_array_equal(result[:, 0, 1], [-999, -999])
        np.testing.assert_array_equal(available[:, 0], [[True, False], [True, False]])

    def test_global_grid_interpolates_cyclically_across_seam(self):
        latitudes = np.array([0.0, 1.0])
        longitudes = np.array([0.0, 90.0, 180.0, 270.0])
        # Make the seam columns 0 and 30, so 315 degrees is exactly halfway.
        values = np.array([[0.0, 10.0, 20.0, 30.0], [0.0, 10.0, 20.0, 30.0]])
        result, available = extract_regular_latlon(
            values, latitudes, longitudes, [0.5], [-45.0], method="bilinear"
        )
        self.assertTrue(available[0])
        self.assertAlmostEqual(result[0], 15.0)

    def test_invalid_grids_and_targets_are_rejected_or_masked(self):
        with self.assertRaisesRegex(ValueError, "regularly spaced"):
            extract_regular_latlon(np.zeros((3, 2)), [0, 1, 3], [0, 1], [0], [0])
        with self.assertRaisesRegex(ValueError, "same shape"):
            extract_regular_latlon(np.zeros((2, 2)), [0, 1], [0, 1], [0, 1], [0])
        result, available = extract_regular_latlon(
            np.zeros((2, 2)), [0, 1], [0, 1], [np.nan], [0], method="nearest"
        )
        self.assertTrue(np.isnan(result[0]))
        self.assertFalse(available[0])

    def test_extract_patch_returns_coordinates_values_and_mask(self):
        spec = PatchSpec("tiny", rows=3, columns=3, spacing_km=1)
        latitudes = np.linspace(40, 42, 21)
        longitudes = np.linspace(-89, -87, 21)
        values = np.add.outer(latitudes, longitudes)
        patch = extract_patch(values, latitudes, longitudes, 41, -88, spec)
        self.assertIs(patch.spec, spec)
        self.assertEqual(patch.values.shape, spec.shape)
        self.assertTrue(np.all(patch.available))
        np.testing.assert_allclose(patch.values, patch.latitude + patch.longitude, atol=1e-12)


class Int16PackingTests(unittest.TestCase):
    def test_round_trip_uses_channel_specific_scale_and_offset(self):
        values = np.array(
            [
                [[270.02, 280.04], [290.06, 300.08]],
                [[0.04, 1.14], [2.26, 3.34]],
            ]
        )
        packing = Int16Packing(scales=(0.1, 0.01), offsets=(250.0, 1.0))
        encoded = packing.encode(values)
        decoded, available = packing.decode(encoded)
        self.assertEqual(encoded.dtype, np.int16)
        self.assertTrue(np.all(available))
        np.testing.assert_allclose(decoded, values, atol=0.05)

    def test_missing_values_and_mask_use_reserved_sentinel(self):
        values = np.array([[[1.0, np.nan, 3.0]]])
        encoded = encode_scaled_int16(
            values,
            scales=[0.1],
            offsets=[0],
            available=np.array([[[True, True, False]]]),
        )
        np.testing.assert_array_equal(encoded, [[[10, INT16_MISSING, INT16_MISSING]]])
        decoded, available = decode_scaled_int16(encoded, [0.1], [0], fill_value=-999)
        np.testing.assert_allclose(decoded, [[[1.0, -999, -999]]])
        np.testing.assert_array_equal(available, [[[True, False, False]]])

    def test_nonzero_channel_axis(self):
        values = np.array([[[10.0], [100.0]], [[20.0], [200.0]]])
        packing = Int16Packing((1.0, 10.0), (0.0, 0.0))
        encoded = packing.encode(values, channel_axis=1)
        decoded, available = packing.decode(encoded, channel_axis=1)
        np.testing.assert_allclose(decoded, values)
        self.assertTrue(np.all(available))

    def test_overflow_is_explicit_or_clipped_without_using_sentinel(self):
        packing = Int16Packing((1.0,), (0.0,))
        with self.assertRaises(OverflowError):
            packing.encode(np.array([[[-40_000.0, 40_000.0]]]))
        encoded = packing.encode(np.array([[[-40_000.0, 40_000.0]]]), clip=True)
        np.testing.assert_array_equal(encoded, [[[_INT16_MIN_FOR_TEST, 32767]]])
        self.assertFalse(np.any(encoded == INT16_MISSING))

    def test_invalid_packing_metadata_and_dtype_are_rejected(self):
        with self.assertRaises(TypeError):
            Int16Packing([1.0], (0.0,))
        with self.assertRaises(ValueError):
            Int16Packing((0.0,), (0.0,))
        with self.assertRaises(TypeError):
            Int16Packing((1.0,), (0.0,)).decode(np.array([[[1]]], dtype=np.int32))


_INT16_MIN_FOR_TEST = -32767


if __name__ == "__main__":
    unittest.main()
