"""Versioned, station-centred weather patches.

The functions in this module intentionally depend only on NumPy.  They form a
small boundary between source-specific GRIB/NetCDF readers and the persistent
feature store: readers supply a regular latitude/longitude field, and this
module produces a consistently oriented patch plus an explicit availability
mask.

Patch rows run from north to south and columns run from west to east.  This is
important enough to make explicit because many meteorological grids store
latitude in the opposite order.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray


EARTH_RADIUS_KM = 6_371.0088
INT16_MISSING = np.int16(np.iinfo(np.int16).min)
_INT16_VALID_MIN = int(INT16_MISSING) + 1
_INT16_VALID_MAX = int(np.iinfo(np.int16).max)


@dataclass(frozen=True, slots=True)
class PatchSpec:
    """Immutable description of one station-centred patch geometry.

    Even-sized patches are symmetric around the station: the station lies at
    the intersection of the four central cells rather than on a single cell.
    This avoids an arbitrary half-grid displacement while retaining efficient
    power-of-two tensor dimensions.
    """

    name: str
    rows: int
    columns: int
    spacing_km: float
    version: int = 1

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", self.name):
            raise ValueError("patch name must be a lowercase storage-safe identifier")
        if isinstance(self.rows, bool) or not isinstance(self.rows, int) or self.rows < 1:
            raise ValueError("patch rows must be a positive integer")
        if isinstance(self.columns, bool) or not isinstance(self.columns, int) or self.columns < 1:
            raise ValueError("patch columns must be a positive integer")
        if not math.isfinite(self.spacing_km) or self.spacing_km <= 0:
            raise ValueError("patch spacing_km must be finite and positive")
        if isinstance(self.version, bool) or not isinstance(self.version, int) or self.version < 1:
            raise ValueError("patch version must be a positive integer")

    @property
    def shape(self) -> tuple[int, int]:
        return self.rows, self.columns

    @property
    def identifier(self) -> str:
        """Stable identifier suitable for manifests and storage paths."""
        spacing = f"{self.spacing_km:g}".replace(".", "p")
        return f"{self.name}-v{self.version}-{self.rows}x{self.columns}-{spacing}km"

    @property
    def north_south_extent_km(self) -> float:
        return self.rows * self.spacing_km

    @property
    def east_west_extent_km(self) -> float:
        return self.columns * self.spacing_km


FINE_PATCH_SPEC = PatchSpec("fine", rows=64, columns=64, spacing_km=3.0)
CONTEXT_PATCH_SPEC = PatchSpec("context", rows=64, columns=64, spacing_km=12.0)
DEFAULT_PATCH_SPECS = (FINE_PATCH_SPEC, CONTEXT_PATCH_SPEC)


@dataclass(frozen=True, slots=True)
class PatchGrid:
    """Coordinates for a local north-up patch grid."""

    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    northing_km: NDArray[np.float64]
    easting_km: NDArray[np.float64]

    @property
    def shape(self) -> tuple[int, int]:
        return self.latitude.shape

    @property
    def latitudes(self) -> NDArray[np.float64]:
        return self.latitude

    @property
    def longitudes(self) -> NDArray[np.float64]:
        return self.longitude


@dataclass(frozen=True, slots=True)
class ExtractedPatch:
    """A patch field and the mask that says which values are usable."""

    spec: PatchSpec
    center_latitude: float
    center_longitude: float
    latitude: NDArray[np.float64]
    longitude: NDArray[np.float64]
    values: NDArray[np.float64]
    available: NDArray[np.bool_]

    @property
    def availability_mask(self) -> NDArray[np.bool_]:
        return self.available


def normalize_longitudes(longitudes: ArrayLike) -> NDArray[np.float64]:
    """Normalize longitudes to the half-open interval ``[-180, 180)``."""
    values = np.asarray(longitudes, dtype=np.float64)
    return (values + 180.0) % 360.0 - 180.0


def make_patch_grid(
    center_latitude: float,
    center_longitude: float,
    spec: PatchSpec,
) -> PatchGrid:
    """Construct station-centred latitude/longitude coordinates.

    Coordinates use a local spherical tangent approximation.  At the largest
    default extent this is more than adequate for selecting and interpolating
    source pixels; it is not intended to replace a map projection for dynamical
    calculations.
    """
    if not math.isfinite(center_latitude) or not -90.0 < center_latitude < 90.0:
        raise ValueError("center latitude must be finite and strictly between -90 and 90")
    if not math.isfinite(center_longitude):
        raise ValueError("center longitude must be finite")

    east = (np.arange(spec.columns, dtype=np.float64) - (spec.columns - 1) / 2.0) * spec.spacing_km
    # Positive local northing is at the top of the array.
    north = ((spec.rows - 1) / 2.0 - np.arange(spec.rows, dtype=np.float64)) * spec.spacing_km
    northing, easting = np.meshgrid(north, east, indexing="ij")

    latitude = center_latitude + np.rad2deg(northing / EARTH_RADIUS_KM)
    cosine = np.cos(np.deg2rad(latitude))
    if np.any(np.abs(cosine) < 1e-8):
        raise ValueError("patch reaches too close to a pole for a longitude grid")
    longitude = normalize_longitudes(
        center_longitude + np.rad2deg(easting / (EARTH_RADIUS_KM * cosine))
    )

    return PatchGrid(
        latitude=latitude,
        longitude=longitude,
        northing_km=northing,
        easting_km=easting,
    )


def grid_for_location(location: object, spec: PatchSpec) -> PatchGrid:
    """Create a grid for a :class:`kalshiwx.locations.Location`-like object."""
    try:
        latitude = float(getattr(location, "latitude"))
        longitude = float(getattr(location, "longitude"))
    except (AttributeError, TypeError, ValueError) as error:
        raise TypeError("location must expose numeric latitude and longitude attributes") from error
    return make_patch_grid(latitude, longitude, spec)


def _regular_axis(values: ArrayLike, name: str) -> tuple[NDArray[np.float64], bool]:
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"source {name} must be a one-dimensional axis with at least two points")
    if not np.all(np.isfinite(axis)):
        raise ValueError(f"source {name} contains non-finite coordinates")
    if name == "longitude":
        axis = np.rad2deg(np.unwrap(np.deg2rad(axis)))
    differences = np.diff(axis)
    if np.all(differences > 0):
        reversed_axis = False
    elif np.all(differences < 0):
        reversed_axis = True
        axis = axis[::-1]
        differences = -differences[::-1]
    else:
        raise ValueError(f"source {name} must be strictly monotonic (dateline wrapping is allowed)")
    step = float(np.mean(differences))
    tolerance = max(1e-10, abs(step) * 1e-5)
    if not np.allclose(differences, step, rtol=1e-5, atol=tolerance):
        raise ValueError(f"source {name} must be regularly spaced")
    return axis, reversed_axis


def _nearest_indices(axis: NDArray[np.float64], targets: NDArray[np.float64]) -> NDArray[np.int64]:
    right = np.searchsorted(axis, targets, side="left")
    right = np.clip(right, 0, axis.size - 1)
    left = np.clip(right - 1, 0, axis.size - 1)
    choose_right = np.abs(axis[right] - targets) < np.abs(targets - axis[left])
    return np.where(choose_right, right, left).astype(np.int64, copy=False)


def _lower_indices_and_fraction(
    axis: NDArray[np.float64], targets: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    lower = np.searchsorted(axis, targets, side="right") - 1
    lower = np.clip(lower, 0, axis.size - 2).astype(np.int64, copy=False)
    fraction = (targets - axis[lower]) / (axis[lower + 1] - axis[lower])
    return lower, np.clip(fraction, 0.0, 1.0)


def extract_regular_latlon(
    source_values: ArrayLike,
    source_latitudes: ArrayLike,
    source_longitudes: ArrayLike,
    target_latitudes: ArrayLike,
    target_longitudes: ArrayLike,
    *,
    method: Literal["nearest", "bilinear"] = "bilinear",
    source_available: ArrayLike | None = None,
    fill_value: float = np.nan,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Interpolate a regular latitude/longitude field onto target coordinates.

    ``source_values`` uses its final two dimensions for latitude and longitude;
    any leading dimensions (usually channels) are preserved.  The returned
    values and availability mask have those leading dimensions followed by the
    common target shape.

    Longitudes may use either the ``[-180, 180)`` or ``[0, 360)`` convention,
    and axes may be ascending or descending.  A complete global longitude axis
    is treated as cyclic.  Bilinear values are available only when every corner
    with non-zero weight is available and finite.
    """
    if method not in {"nearest", "bilinear"}:
        raise ValueError("method must be 'nearest' or 'bilinear'")
    if not math.isfinite(fill_value) and not math.isnan(fill_value):
        raise ValueError("fill_value must be finite or NaN")

    latitudes, reverse_latitude = _regular_axis(source_latitudes, "latitude")
    longitudes, reverse_longitude = _regular_axis(source_longitudes, "longitude")
    source = np.asarray(source_values)
    expected_shape = (len(latitudes), len(longitudes))
    if source.ndim < 2 or source.shape[-2:] != expected_shape:
        raise ValueError(
            "source_values final dimensions must match latitude/longitude axes; "
            f"expected {expected_shape}, got {source.shape[-2:]}"
        )
    try:
        availability = np.broadcast_to(
            True if source_available is None else np.asarray(source_available, dtype=bool),
            source.shape,
        ).copy()
    except ValueError as error:
        raise ValueError("source_available is not broadcastable to source_values") from error
    availability &= np.isfinite(source)

    if reverse_latitude:
        source = np.flip(source, axis=-2)
        availability = np.flip(availability, axis=-2)
    if reverse_longitude:
        source = np.flip(source, axis=-1)
        availability = np.flip(availability, axis=-1)

    longitude_step = longitudes[1] - longitudes[0]
    cyclic = math.isclose(
        (longitudes[-1] - longitudes[0]) + longitude_step,
        360.0,
        rel_tol=1e-5,
        abs_tol=max(1e-8, abs(longitude_step) * 1e-5),
    )
    if cyclic:
        longitudes = np.concatenate((longitudes, [longitudes[-1] + longitude_step]))
        source = np.concatenate((source, source[..., :1]), axis=-1)
        availability = np.concatenate((availability, availability[..., :1]), axis=-1)

    target_latitude = np.asarray(target_latitudes, dtype=np.float64)
    target_longitude = np.asarray(target_longitudes, dtype=np.float64)
    if target_latitude.shape != target_longitude.shape:
        raise ValueError("target latitude and longitude arrays must have the same shape")
    target_shape = target_latitude.shape
    flat_latitude = target_latitude.ravel()
    flat_longitude = target_longitude.ravel()

    longitude_midpoint = (longitudes[0] + longitudes[-1]) / 2.0
    flat_longitude = flat_longitude + 360.0 * np.round(
        (longitude_midpoint - flat_longitude) / 360.0
    )
    finite_target = np.isfinite(flat_latitude) & np.isfinite(flat_longitude)
    latitude_tolerance = abs(latitudes[1] - latitudes[0]) * 1e-7
    longitude_tolerance = abs(longitudes[1] - longitudes[0]) * 1e-7
    inside = (
        finite_target
        & (flat_latitude >= latitudes[0] - latitude_tolerance)
        & (flat_latitude <= latitudes[-1] + latitude_tolerance)
        & (flat_longitude >= longitudes[0] - longitude_tolerance)
        & (flat_longitude <= longitudes[-1] + longitude_tolerance)
    )

    leading_shape = source.shape[:-2]
    source_3d = source.astype(np.float64, copy=False).reshape((-1,) + source.shape[-2:])
    available_3d = availability.reshape((-1,) + availability.shape[-2:])

    # Search operations require finite targets, but their eventual availability
    # remains false through ``inside``.
    safe_latitude = np.where(finite_target, flat_latitude, latitudes[0])
    safe_longitude = np.where(finite_target, flat_longitude, longitudes[0])

    if method == "nearest":
        latitude_index = _nearest_indices(latitudes, safe_latitude)
        longitude_index = _nearest_indices(longitudes, safe_longitude)
        result = source_3d[:, latitude_index, longitude_index]
        result_available = available_3d[:, latitude_index, longitude_index] & inside[None, :]
    else:
        lat0, lat_fraction = _lower_indices_and_fraction(latitudes, safe_latitude)
        lon0, lon_fraction = _lower_indices_and_fraction(longitudes, safe_longitude)
        lat1 = lat0 + 1
        lon1 = lon0 + 1
        weights = (
            (1.0 - lat_fraction) * (1.0 - lon_fraction),
            (1.0 - lat_fraction) * lon_fraction,
            lat_fraction * (1.0 - lon_fraction),
            lat_fraction * lon_fraction,
        )
        indices = ((lat0, lon0), (lat0, lon1), (lat1, lon0), (lat1, lon1))
        result = np.zeros((source_3d.shape[0], flat_latitude.size), dtype=np.float64)
        result_available = np.broadcast_to(inside, result.shape).copy()
        for weight, (latitude_index, longitude_index) in zip(weights, indices, strict=True):
            corner = source_3d[:, latitude_index, longitude_index]
            corner_available = available_3d[:, latitude_index, longitude_index]
            needed = np.abs(weight) > 1e-12
            result_available &= corner_available | ~needed[None, :]
            result += np.where(corner_available, corner, 0.0) * weight[None, :]

    result = np.where(result_available, result, fill_value)
    output_shape = leading_shape + target_shape
    return result.reshape(output_shape), result_available.reshape(output_shape)


def extract_patch(
    source_values: ArrayLike,
    source_latitudes: ArrayLike,
    source_longitudes: ArrayLike,
    center_latitude: float,
    center_longitude: float,
    spec: PatchSpec,
    *,
    method: Literal["nearest", "bilinear"] = "bilinear",
    source_available: ArrayLike | None = None,
    fill_value: float = np.nan,
) -> ExtractedPatch:
    """Build and extract one versioned station-centred patch."""
    grid = make_patch_grid(center_latitude, center_longitude, spec)
    values, available = extract_regular_latlon(
        source_values,
        source_latitudes,
        source_longitudes,
        grid.latitude,
        grid.longitude,
        method=method,
        source_available=source_available,
        fill_value=fill_value,
    )
    return ExtractedPatch(
        spec=spec,
        center_latitude=float(center_latitude),
        center_longitude=float(normalize_longitudes(center_longitude)),
        latitude=grid.latitude,
        longitude=grid.longitude,
        values=values,
        available=available,
    )


@dataclass(frozen=True, slots=True)
class Int16Packing:
    """Per-channel linear packing metadata for compact patch storage.

    Decoding follows ``value = integer * scale + offset``.  ``-32768`` is
    permanently reserved for unavailable values, leaving ``[-32767, 32767]``
    for data.
    """

    scales: tuple[float, ...]
    offsets: tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.scales, tuple) or not isinstance(self.offsets, tuple):
            raise TypeError("scales and offsets must be immutable tuples")
        if not self.scales or len(self.scales) != len(self.offsets):
            raise ValueError("scales and offsets must have the same non-zero length")
        if any(not math.isfinite(scale) or scale <= 0 for scale in self.scales):
            raise ValueError("every channel scale must be finite and positive")
        if any(not math.isfinite(offset) for offset in self.offsets):
            raise ValueError("every channel offset must be finite")

    @property
    def channel_count(self) -> int:
        return len(self.scales)

    def _parameters(
        self, ndim: int, channel_axis: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
        if ndim < 1:
            raise ValueError("packed data must have a channel dimension")
        if isinstance(channel_axis, bool) or not isinstance(channel_axis, (int, np.integer)):
            raise TypeError("channel_axis must be an integer")
        if not -ndim <= channel_axis < ndim:
            raise ValueError(f"channel_axis {channel_axis} is outside an array with {ndim} dimensions")
        axis = int(channel_axis) % ndim
        shape = [1] * ndim
        shape[axis] = self.channel_count
        return (
            np.asarray(self.scales, dtype=np.float64).reshape(shape),
            np.asarray(self.offsets, dtype=np.float64).reshape(shape),
            axis,
        )

    def encode(
        self,
        values: ArrayLike,
        *,
        available: ArrayLike | None = None,
        channel_axis: int = 0,
        clip: bool = False,
    ) -> NDArray[np.int16]:
        """Encode floating fields, using the reserved sentinel for missing data."""
        array = np.asarray(values, dtype=np.float64)
        scales, offsets, axis = self._parameters(array.ndim, channel_axis)
        if array.shape[axis] != self.channel_count:
            raise ValueError(
                f"channel dimension has {array.shape[axis]} values; expected {self.channel_count}"
            )
        try:
            mask = np.broadcast_to(
                True if available is None else np.asarray(available, dtype=bool), array.shape
            ).copy()
        except ValueError as error:
            raise ValueError("available is not broadcastable to values") from error
        mask &= np.isfinite(array)
        quantized = np.rint((array - offsets) / scales)
        if np.any(mask):
            valid_quantized = quantized[mask]
            outside = (valid_quantized < _INT16_VALID_MIN) | (valid_quantized > _INT16_VALID_MAX)
            if np.any(outside) and not clip:
                minimum = float(np.min(valid_quantized))
                maximum = float(np.max(valid_quantized))
                raise OverflowError(
                    "values exceed the scaled int16 range "
                    f"[{_INT16_VALID_MIN}, {_INT16_VALID_MAX}]: [{minimum}, {maximum}]"
                )
        if clip:
            quantized = np.clip(quantized, _INT16_VALID_MIN, _INT16_VALID_MAX)
        encoded = np.full(array.shape, INT16_MISSING, dtype=np.int16)
        encoded[mask] = quantized[mask].astype(np.int16)
        return encoded

    def decode(
        self,
        encoded: ArrayLike,
        *,
        channel_axis: int = 0,
        fill_value: float = np.nan,
    ) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """Decode packed fields and return their explicit availability mask."""
        packed = np.asarray(encoded)
        if packed.dtype != np.dtype(np.int16):
            raise TypeError("encoded values must have dtype int16")
        scales, offsets, axis = self._parameters(packed.ndim, channel_axis)
        if packed.shape[axis] != self.channel_count:
            raise ValueError(
                f"channel dimension has {packed.shape[axis]} values; expected {self.channel_count}"
            )
        available = packed != INT16_MISSING
        values = packed.astype(np.float64) * scales + offsets
        values = np.where(available, values, fill_value)
        return values, available


def encode_scaled_int16(
    values: ArrayLike,
    scales: Sequence[float],
    offsets: Sequence[float],
    *,
    available: ArrayLike | None = None,
    channel_axis: int = 0,
    clip: bool = False,
) -> NDArray[np.int16]:
    """Convenience wrapper around :class:`Int16Packing.encode`."""
    packing = Int16Packing(tuple(scales), tuple(offsets))
    return packing.encode(values, available=available, channel_axis=channel_axis, clip=clip)


def decode_scaled_int16(
    encoded: ArrayLike,
    scales: Sequence[float],
    offsets: Sequence[float],
    *,
    channel_axis: int = 0,
    fill_value: float = np.nan,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Convenience wrapper around :class:`Int16Packing.decode`."""
    packing = Int16Packing(tuple(scales), tuple(offsets))
    return packing.decode(encoded, channel_axis=channel_axis, fill_value=fill_value)


__all__ = [
    "CONTEXT_PATCH_SPEC",
    "DEFAULT_PATCH_SPECS",
    "EARTH_RADIUS_KM",
    "ExtractedPatch",
    "FINE_PATCH_SPEC",
    "INT16_MISSING",
    "Int16Packing",
    "PatchGrid",
    "PatchSpec",
    "decode_scaled_int16",
    "encode_scaled_int16",
    "extract_patch",
    "extract_regular_latlon",
    "grid_for_location",
    "make_patch_grid",
    "normalize_longitudes",
]
