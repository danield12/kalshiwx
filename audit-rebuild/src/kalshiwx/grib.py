"""Small, auditable GRIB2 reader and station-patch sampler.

The acquisition layer may temporarily receive a regional or CONUS GRIB2
message.  This module reads only requested messages and samples them onto a
pre-computed station patch.  The original GRIB file can then be removed after
the extracted feature block and its provenance manifest are committed.

ecCodes is intentionally used directly instead of relying on xarray's
hypercube grouping: NOAA products often place fields with different levels and
step encodings in the same file, while a feature extractor needs to identify
each message unambiguously.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.spatial import cKDTree


EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class GribSelector:
    """Identify one family of GRIB messages.

    ``level`` is deliberately optional because products do not use identical
    level encodings.  Call :func:`inventory_grib` first, then freeze the exact
    selector in the feature schema.
    """

    short_name: str
    type_of_level: str | None = None
    level: float | None = None
    output_name: str | None = None
    type_of_first_fixed_surface: str | None = None

    def matches(self, metadata: dict[str, object]) -> bool:
        if metadata.get("short_name") != self.short_name:
            return False
        if self.type_of_level is not None and metadata.get("type_of_level") != self.type_of_level:
            return False
        if self.level is not None:
            value = metadata.get("level")
            if value is None or abs(float(value) - self.level) > 1e-6:
                return False
        if (
            self.type_of_first_fixed_surface is not None
            and metadata.get("type_of_first_fixed_surface")
            != self.type_of_first_fixed_surface
        ):
            return False
        return True

    @property
    def name(self) -> str:
        return self.output_name or self.short_name


@dataclass(frozen=True)
class GribInventoryItem:
    message: int
    short_name: str
    name: str
    type_of_level: str
    level: float | None
    units: str
    step_range: str
    valid_at: str | None
    grid_type: str
    ni: int | None
    nj: int | None
    type_of_first_fixed_surface: str | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GribMessage:
    inventory: GribInventoryItem
    values: np.ndarray
    latitudes: np.ndarray
    longitudes: np.ndarray


def _eccodes():
    try:
        import eccodes
    except ImportError as error:  # pragma: no cover - exercised in deployment environments
        raise RuntimeError(
            "GRIB extraction requires eccodes; install requirements-spatial.txt"
        ) from error
    return eccodes


def _get(eccodes, handle, key: str, default=None):
    try:
        return eccodes.codes_get(handle, key)
    except eccodes.CodesInternalError:
        return default


def _valid_at(eccodes, handle) -> str | None:
    day = _get(eccodes, handle, "validityDate")
    clock = _get(eccodes, handle, "validityTime")
    if day is None or clock is None:
        return None
    try:
        parsed = datetime.strptime(f"{int(day):08d}{int(clock):04d}", "%Y%m%d%H%M")
    except ValueError:
        return None
    return parsed.replace(tzinfo=timezone.utc).isoformat()


def _inventory_item(eccodes, handle, message: int) -> GribInventoryItem:
    level = _get(eccodes, handle, "level")
    return GribInventoryItem(
        message=message,
        short_name=str(_get(eccodes, handle, "shortName", "")),
        name=str(_get(eccodes, handle, "name", "")),
        type_of_level=str(_get(eccodes, handle, "typeOfLevel", "")),
        level=float(level) if level is not None else None,
        units=str(_get(eccodes, handle, "units", "")),
        step_range=str(_get(eccodes, handle, "stepRange", "")),
        valid_at=_valid_at(eccodes, handle),
        grid_type=str(_get(eccodes, handle, "gridType", "")),
        ni=int(value) if (value := _get(eccodes, handle, "Ni")) is not None else None,
        nj=int(value) if (value := _get(eccodes, handle, "Nj")) is not None else None,
        type_of_first_fixed_surface=(
            str(value)
            if (value := _get(eccodes, handle, "typeOfFirstFixedSurface")) is not None
            else None
        ),
    )


def inventory_grib(path: Path) -> list[GribInventoryItem]:
    """Return message metadata without decoding the field arrays."""

    eccodes = _eccodes()
    result: list[GribInventoryItem] = []
    with path.open("rb") as stream:
        message = 0
        while handle := eccodes.codes_grib_new_from_file(stream):
            message += 1
            try:
                result.append(_inventory_item(eccodes, handle, message))
            finally:
                eccodes.codes_release(handle)
    if not result:
        raise ValueError(f"no GRIB messages found in {path}")
    return result


def read_grib_messages(path: Path, selectors: Iterable[GribSelector]) -> list[tuple[GribSelector, GribMessage]]:
    """Decode messages matching ``selectors`` in their source-file order."""

    requested = tuple(selectors)
    if not requested:
        raise ValueError("at least one GRIB selector is required")
    eccodes = _eccodes()
    result: list[tuple[GribSelector, GribMessage]] = []
    with path.open("rb") as stream:
        message = 0
        while handle := eccodes.codes_grib_new_from_file(stream):
            message += 1
            try:
                item = _inventory_item(eccodes, handle, message)
                metadata = {
                    "short_name": item.short_name,
                    "type_of_level": item.type_of_level,
                    "level": item.level,
                    "type_of_first_fixed_surface": item.type_of_first_fixed_surface,
                }
                matches = [selector for selector in requested if selector.matches(metadata)]
                if not matches:
                    continue
                ni, nj = item.ni, item.nj
                values = np.asarray(eccodes.codes_get_values(handle), dtype=np.float32)
                missing_count = int(_get(eccodes, handle, "numberOfMissing", 0) or 0)
                missing_value = _get(eccodes, handle, "missingValue")
                if missing_count and missing_value is not None:
                    values[
                        values == np.float32(missing_value)
                    ] = np.nan
                latitudes = np.asarray(eccodes.codes_get_array(handle, "latitudes"), dtype=np.float64)
                longitudes = np.asarray(eccodes.codes_get_array(handle, "longitudes"), dtype=np.float64)
                if ni is None or nj is None or ni * nj != values.size:
                    raise ValueError(
                        f"message {message} in {path} is not a rectangular grid "
                        f"(Ni={ni}, Nj={nj}, values={values.size})"
                    )
                shape = (nj, ni)
                decoded = GribMessage(
                    item,
                    values.reshape(shape),
                    latitudes.reshape(shape),
                    normalize_longitudes(longitudes.reshape(shape)),
                )
                result.extend((selector, decoded) for selector in matches)
            finally:
                eccodes.codes_release(handle)
    return result


def normalize_longitudes(values: np.ndarray) -> np.ndarray:
    """Normalize degrees longitude into the half-open ``[-180, 180)`` range."""

    return (np.asarray(values, dtype=np.float64) + 180.0) % 360.0 - 180.0


def _sphere_xyz(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    latitude = np.deg2rad(np.asarray(latitudes, dtype=np.float64))
    longitude = np.deg2rad(normalize_longitudes(longitudes))
    cosine = np.cos(latitude)
    return np.column_stack(
        (cosine.ravel() * np.cos(longitude).ravel(),
         cosine.ravel() * np.sin(longitude).ravel(),
         np.sin(latitude).ravel())
    )


@dataclass(frozen=True)
class CurvilinearSamplingPlan:
    """Reusable neighbor geometry for many fields on one projected grid."""

    coordinate_mask: np.ndarray
    neighbor_indices: np.ndarray
    distances_km: np.ndarray
    target_mask: np.ndarray
    target_shape: tuple[int, ...]
    method: str
    max_distance_km: float

    @classmethod
    def build(
        cls, source_latitudes, source_longitudes, target_latitudes, target_longitudes,
        *, method: str = "nearest", max_distance_km: float = 50.0,
    ):
        source_latitudes = np.asarray(source_latitudes)
        source_longitudes = np.asarray(source_longitudes)
        target_latitudes = np.asarray(target_latitudes)
        target_longitudes = np.asarray(target_longitudes)
        if source_latitudes.shape != source_longitudes.shape or source_latitudes.ndim != 2:
            raise ValueError("source coordinates must share a two-dimensional shape")
        if target_latitudes.shape != target_longitudes.shape:
            raise ValueError("target coordinates must share a shape")
        if method not in {"nearest", "idw"}:
            raise ValueError("method must be 'nearest' or 'idw'")
        if max_distance_km <= 0:
            raise ValueError("max_distance_km must be positive")
        coordinate_mask = np.isfinite(source_latitudes) & np.isfinite(source_longitudes)
        if not coordinate_mask.any():
            raise ValueError("source grid has no finite coordinates")
        source_xyz = _sphere_xyz(source_latitudes[coordinate_mask], source_longitudes[coordinate_mask])
        target_mask = np.isfinite(target_latitudes) & np.isfinite(target_longitudes)
        target_xyz = _sphere_xyz(target_latitudes[target_mask], target_longitudes[target_mask])
        k = 1 if method == "nearest" else min(8, len(source_xyz))
        distances, indices = cKDTree(source_xyz).query(target_xyz, k=k)
        distances, indices = np.asarray(distances), np.asarray(indices)
        if k == 1:
            distances, indices = distances[:, None], indices[:, None]
        kilometers = 2 * EARTH_RADIUS_KM * np.arcsin(np.clip(distances / 2, 0, 1))
        return cls(coordinate_mask, indices, kilometers, target_mask,
                   target_latitudes.shape, method, float(max_distance_km))

    def sample(self, source_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        source_values = np.asarray(source_values)
        if source_values.shape != self.coordinate_mask.shape:
            raise ValueError("source field shape does not match sampling plan")
        source_flat = source_values[self.coordinate_mask].astype(np.float64, copy=False)
        neighbors = source_flat[self.neighbor_indices]
        usable = np.isfinite(neighbors) & (self.distances_km <= self.max_distance_km)
        if self.method == "nearest":
            sampled, valid = neighbors[:, 0], usable[:, 0]
        else:
            weights = np.where(usable, 1 / np.maximum(self.distances_km, 1e-6) ** 2, 0)
            weight_sum = weights.sum(axis=1)
            sampled = np.zeros(len(weights), dtype=np.float64)
            np.divide((np.where(usable, neighbors, 0) * weights).sum(axis=1), weight_sum,
                      out=sampled, where=weight_sum > 0)
            valid = weight_sum > 0
        output = np.full(self.target_shape, np.nan, dtype=np.float32)
        available = np.zeros(self.target_shape, dtype=bool)
        target_indices = np.flatnonzero(self.target_mask.ravel())
        output.ravel()[target_indices[valid]] = sampled[valid]
        available.ravel()[target_indices[valid]] = True
        return output, available


def sample_curvilinear(
    source_latitudes: np.ndarray,
    source_longitudes: np.ndarray,
    source_values: np.ndarray,
    target_latitudes: np.ndarray,
    target_longitudes: np.ndarray,
    *,
    method: str = "nearest",
    max_distance_km: float = 50.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 2-D projected/curvilinear field onto arbitrary target points.

    ``nearest`` preserves sharp boundaries. ``idw`` uses the four closest
    finite source values and is useful for smoother guidance fields.  Targets
    farther than ``max_distance_km`` from source coverage are explicitly
    masked instead of receiving a misleading edge value.
    """

    source_latitudes = np.asarray(source_latitudes)
    source_longitudes = np.asarray(source_longitudes)
    source_values = np.asarray(source_values)
    target_latitudes = np.asarray(target_latitudes)
    target_longitudes = np.asarray(target_longitudes)
    if source_latitudes.shape != source_longitudes.shape or source_latitudes.shape != source_values.shape:
        raise ValueError("source latitude, longitude, and value arrays must share a 2-D shape")
    if source_values.ndim != 2:
        raise ValueError("source field must be two-dimensional")
    if target_latitudes.shape != target_longitudes.shape:
        raise ValueError("target latitude and longitude arrays must share a shape")
    if method not in {"nearest", "idw"}:
        raise ValueError("method must be 'nearest' or 'idw'")
    if max_distance_km <= 0:
        raise ValueError("max_distance_km must be positive")

    coordinates_ok = np.isfinite(source_latitudes) & np.isfinite(source_longitudes)
    if not coordinates_ok.any():
        raise ValueError("source grid has no finite coordinates")
    source_xyz = _sphere_xyz(source_latitudes[coordinates_ok], source_longitudes[coordinates_ok])
    source_flat = source_values[coordinates_ok].astype(np.float64, copy=False)
    tree = cKDTree(source_xyz)
    target_ok = np.isfinite(target_latitudes) & np.isfinite(target_longitudes)
    output = np.full(target_latitudes.shape, np.nan, dtype=np.float32)
    available = np.zeros(target_latitudes.shape, dtype=bool)
    if not target_ok.any():
        return output, available
    targets = _sphere_xyz(target_latitudes[target_ok], target_longitudes[target_ok])
    k = 1 if method == "nearest" else min(8, len(source_flat))
    distance, index = tree.query(targets, k=k)
    distance = np.asarray(distance)
    index = np.asarray(index)
    if k == 1:
        distance = distance[:, None]
        index = index[:, None]
    # Chord length on a unit sphere -> great-circle distance.
    kilometers = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(distance / 2.0, 0.0, 1.0))
    neighbors = source_flat[index]
    valid_neighbors = np.isfinite(neighbors) & (kilometers <= max_distance_km)
    if method == "nearest":
        sampled = neighbors[:, 0]
        valid = valid_neighbors[:, 0]
    else:
        weights = np.where(valid_neighbors, 1.0 / np.maximum(kilometers, 1e-6) ** 2, 0.0)
        weight_sum = weights.sum(axis=1)
        sampled = np.divide(
            np.where(valid_neighbors, neighbors, 0.0).sum(axis=1, where=valid_neighbors),
            np.maximum(valid_neighbors.sum(axis=1), 1),
        )
        # Use true inverse-distance weighting when distances differ. The
        # finite-count mean above is overwritten for every usable row.
        sampled = np.divide((np.where(valid_neighbors, neighbors, 0.0) * weights).sum(axis=1),
                            weight_sum, out=sampled, where=weight_sum > 0)
        valid = weight_sum > 0
    output_flat = output.ravel()
    available_flat = available.ravel()
    target_indices = np.flatnonzero(target_ok.ravel())
    output_flat[target_indices[valid]] = sampled[valid].astype(np.float32)
    available_flat[target_indices[valid]] = True
    return output, available
