"""Training-only normalization for an arbitrary set of spatial inputs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from .patch_training import (
    _base_moments, _finish_moments, _patch_moments,
    transform_patch_channels_numpy, transform_patch_channels_torch,
    transformed_patch_channel_names,
)


@dataclass(frozen=True, slots=True)
class PatchNormalization:
    mean: np.ndarray
    scale: np.ndarray
    raw_channels: tuple[str, ...]
    channels: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "raw_channels": list(self.raw_channels), "channels": list(self.channels),
        }


@dataclass(frozen=True, slots=True)
class MultiInputNormalization:
    base_mean: np.ndarray
    base_scale: np.ndarray
    base_observed: np.ndarray
    target_mean: float
    target_scale: float
    patches: Mapping[str, PatchNormalization]

    def to_dict(self) -> dict[str, object]:
        return {
            "base_mean": self.base_mean.tolist(), "base_scale": self.base_scale.tolist(),
            "base_observed": self.base_observed.tolist(),
            "target_mean": self.target_mean, "target_scale": self.target_scale,
            "patches": {name: value.to_dict() for name, value in self.patches.items()},
        }


def patch_block_names(arrays: Mapping[str, np.ndarray]) -> tuple[str, ...]:
    if "patch_block_names" in arrays:
        return tuple(str(value) for value in arrays["patch_block_names"])
    return ("fine", "context")


def _streaming_patch_moments(values, masks, channels, train):
    names = transformed_patch_channel_names(channels)
    total = np.zeros(len(names), dtype=np.float64)
    squared = np.zeros(len(names), dtype=np.float64)
    count = np.zeros(len(names), dtype=np.int64)
    for index in np.flatnonzero(train):
        raw_values, raw_masks = values.read_pair(index)
        sample, available = transform_patch_channels_numpy(
            raw_values[None, ...], raw_masks[None, ...], channels,
        )
        clean = np.where(available, sample, 0.0)
        axes = (0, 1, 3, 4)
        total += clean.sum(axis=axes, dtype=np.float64)
        squared += (clean * clean).sum(axis=axes, dtype=np.float64)
        count += available.sum(axis=axes, dtype=np.int64)
    mean, scale = _finish_moments(total, squared, count)
    return mean, scale, names


def fit_multi_input_normalization(
    arrays: Mapping[str, np.ndarray], train: np.ndarray,
    blocks: Sequence[str] | None = None,
) -> MultiInputNormalization:
    train = np.asarray(train, dtype=bool)
    if not train.any():
        raise ValueError("train must select at least one sample")
    base_values = np.asarray(arrays["base_sequence"])
    base_mean, base_scale = _base_moments(base_values, train)
    base_observed = np.any(np.isfinite(base_values[train]), axis=(0, 1))
    target = np.asarray(arrays["target"], dtype=np.float64)
    target_mean = float(target[train].mean())
    target_scale = float(target[train].std())
    if not np.isfinite(target_scale) or target_scale < 1e-6:
        target_scale = 1.0
    result: dict[str, PatchNormalization] = {}
    for name in blocks or patch_block_names(arrays):
        channels = tuple(str(value) for value in arrays[f"{name}_channels"])
        values = arrays[name]
        if hasattr(values, "read_pair"):
            mean, scale, transformed = _streaming_patch_moments(
                values, arrays[f"{name}_mask"], channels, train,
            )
        else:
            mean, scale, transformed = _patch_moments(
                values, arrays[f"{name}_mask"], channels, train,
            )
        result[name] = PatchNormalization(mean, scale, channels, transformed)
    return MultiInputNormalization(
        base_mean, base_scale, base_observed, target_mean, target_scale, result,
    )


def normalize_multi_torch_batch(base, patches, masks, normalization: MultiInputNormalization):
    import torch

    device, dtype = base.device, base.dtype

    def tensor(value, shape):
        return torch.as_tensor(value, dtype=dtype, device=device).reshape(shape)

    base_mean = tensor(normalization.base_mean, (1, 1, -1))
    base_scale = tensor(normalization.base_scale, (1, 1, -1))
    base_observed = torch.as_tensor(
        normalization.base_observed, dtype=torch.bool, device=device,
    ).reshape(1, 1, -1)
    available_base = torch.isfinite(base) & base_observed
    normalized_base = (base - base_mean) / base_scale
    clean_base = torch.where(
        available_base, normalized_base, torch.full_like(base, float("nan")),
    )
    clean_patches, clean_masks = {}, {}
    for name, spec in normalization.patches.items():
        values, available = transform_patch_channels_torch(
            patches[name], masks[name], spec.raw_channels,
        )
        mean = tensor(spec.mean, (1, 1, -1, 1, 1))
        scale = tensor(spec.scale, (1, 1, -1, 1, 1))
        clean_patches[name] = torch.where(
            available, (values - mean) / scale, torch.zeros_like(values),
        )
        clean_masks[name] = available
    return clean_base, clean_patches, clean_masks


__all__ = [
    "MultiInputNormalization", "PatchNormalization", "fit_multi_input_normalization",
    "normalize_multi_torch_batch", "patch_block_names",
]
