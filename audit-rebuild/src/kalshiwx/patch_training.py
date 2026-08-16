"""Leakage-safe preprocessing utilities for patch-fusion temperature models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


def chronological_splits(
    dates: np.ndarray,
    train_end: str,
    validation_end: str,
    *,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return disjoint train/validation/test masks on ISO calendar dates."""

    dates = np.asarray(dates)
    if dates.ndim != 1 or dates.size == 0:
        raise ValueError("dates must be a non-empty one-dimensional array")
    if train_end >= validation_end:
        raise ValueError("train_end must precede validation_end")
    allowed = np.ones(dates.shape, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    if allowed.shape != dates.shape:
        raise ValueError("eligible must have the same shape as dates")
    train = allowed & (dates <= train_end)
    validation = allowed & (dates > train_end) & (dates <= validation_end)
    test = allowed & (dates > validation_end)
    if min(int(train.sum()), int(validation.sum()), int(test.sum())) == 0:
        raise ValueError(
            "empty chronological split after patch eligibility filtering: "
            f"train={int(train.sum())}, validation={int(validation.sum())}, test={int(test.sum())}"
        )
    return train, validation, test


def transformed_patch_channel_names(channels: Sequence[str]) -> tuple[str, ...]:
    """Expand degree-valued wind direction into continuous sine/cosine channels."""

    result: list[str] = []
    for channel in channels:
        if channel == "wind_direction":
            result.extend(("wind_direction_sin", "wind_direction_cos"))
        else:
            result.append(str(channel))
    return tuple(result)


def transform_patch_channels_numpy(
    values: np.ndarray,
    available: np.ndarray,
    channels: Sequence[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply channel transforms to ``[N,T,C,H,W]`` arrays.

    Wind direction is circular: 0 and 360 degrees must be identical to a
    learner.  It is therefore replaced with sine and cosine components.  The
    operation is intended for one mini-batch or summary chunk at a time.
    """

    values = np.asarray(values, dtype=np.float32)
    mask = np.asarray(available, dtype=bool)
    if values.ndim != 5 or values.shape[2] != len(channels):
        raise ValueError("patch values must have shape [sample,time,channel,y,x]")
    try:
        mask = np.broadcast_to(mask, values.shape)
    except ValueError as error:
        raise ValueError("patch availability is not broadcastable to values") from error
    output_values: list[np.ndarray] = []
    output_masks: list[np.ndarray] = []
    for index, channel in enumerate(channels):
        field = values[:, :, index:index + 1]
        field_mask = mask[:, :, index:index + 1] & np.isfinite(field)
        if channel == "wind_direction":
            radians = np.deg2rad(np.where(field_mask, field, 0.0))
            output_values.extend((np.sin(radians), np.cos(radians)))
            output_masks.extend((field_mask, field_mask))
        else:
            output_values.append(field)
            output_masks.append(field_mask)
    return (
        np.concatenate(output_values, axis=2).astype(np.float32, copy=False),
        np.concatenate(output_masks, axis=2),
    )


def transform_patch_channels_torch(values, available, channels: Sequence[str]):
    """Torch equivalent of :func:`transform_patch_channels_numpy`."""

    import torch

    if values.ndim != 5 or values.shape[2] != len(channels):
        raise ValueError("patch values must have shape [sample,time,channel,y,x]")
    if available.ndim == 4:
        available = available.unsqueeze(2)
    try:
        available = torch.broadcast_to(available, values.shape)
    except RuntimeError as error:
        raise ValueError("patch availability is not broadcastable to values") from error
    output_values, output_masks = [], []
    for index, channel in enumerate(channels):
        field = values[:, :, index:index + 1]
        field_mask = available[:, :, index:index + 1].bool() & torch.isfinite(field)
        if channel == "wind_direction":
            radians = torch.deg2rad(torch.where(field_mask, field, torch.zeros_like(field)))
            output_values.extend((torch.sin(radians), torch.cos(radians)))
            output_masks.extend((field_mask, field_mask))
        else:
            output_values.append(field)
            output_masks.append(field_mask)
    return torch.cat(output_values, dim=2), torch.cat(output_masks, dim=2)


@dataclass(frozen=True, slots=True)
class InputNormalization:
    base_mean: np.ndarray
    base_scale: np.ndarray
    fine_mean: np.ndarray
    fine_scale: np.ndarray
    context_mean: np.ndarray
    context_scale: np.ndarray
    target_mean: float
    target_scale: float
    raw_fine_channels: tuple[str, ...]
    raw_context_channels: tuple[str, ...]
    fine_channels: tuple[str, ...]
    context_channels: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "base_mean": self.base_mean.tolist(),
            "base_scale": self.base_scale.tolist(),
            "fine_mean": self.fine_mean.tolist(),
            "fine_scale": self.fine_scale.tolist(),
            "context_mean": self.context_mean.tolist(),
            "context_scale": self.context_scale.tolist(),
            "target_mean": self.target_mean,
            "target_scale": self.target_scale,
            "raw_fine_channels": list(self.raw_fine_channels),
            "raw_context_channels": list(self.raw_context_channels),
            "fine_channels": list(self.fine_channels),
            "context_channels": list(self.context_channels),
        }


def _finish_moments(total: np.ndarray, squared: np.ndarray, count: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    variance = np.divide(squared, count, out=np.ones_like(total), where=count > 0) - mean * mean
    scale = np.sqrt(np.maximum(variance, 1e-6))
    scale[(count == 0) | ~np.isfinite(scale)] = 1.0
    mean[~np.isfinite(mean)] = 0.0
    return mean.astype(np.float32), scale.astype(np.float32)


def _base_moments(values: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    features = values.shape[2]
    total = np.zeros(features, dtype=np.float64)
    squared = np.zeros(features, dtype=np.float64)
    count = np.zeros(features, dtype=np.int64)
    for index in np.flatnonzero(train):
        sample = np.asarray(values[index], dtype=np.float32)
        mask = np.isfinite(sample)
        clean = np.where(mask, sample, 0.0)
        total += clean.sum(axis=0, dtype=np.float64)
        squared += (clean * clean).sum(axis=0, dtype=np.float64)
        count += mask.sum(axis=0, dtype=np.int64)
    return _finish_moments(total, squared, count)


def _patch_moments(
    values: np.ndarray,
    available: np.ndarray,
    channels: Sequence[str],
    train: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    names = transformed_patch_channel_names(channels)
    total = np.zeros(len(names), dtype=np.float64)
    squared = np.zeros(len(names), dtype=np.float64)
    count = np.zeros(len(names), dtype=np.int64)
    for index in np.flatnonzero(train):
        sample, mask = transform_patch_channels_numpy(
            values[index:index + 1], available[index:index + 1], channels,
        )
        clean = np.where(mask, sample, 0.0)
        axes = (0, 1, 3, 4)
        total += clean.sum(axis=axes, dtype=np.float64)
        squared += (clean * clean).sum(axis=axes, dtype=np.float64)
        count += mask.sum(axis=axes, dtype=np.int64)
    mean, scale = _finish_moments(total, squared, count)
    return mean, scale, names


def fit_input_normalization(arrays: Mapping[str, np.ndarray], train: np.ndarray) -> InputNormalization:
    """Fit every preprocessing statistic using only the chronological train split."""

    train = np.asarray(train, dtype=bool)
    if train.ndim != 1 or not train.any():
        raise ValueError("train must select at least one sample")
    base = np.asarray(arrays["base_sequence"])
    if base.ndim != 3 or base.shape[0] != train.size:
        raise ValueError("base_sequence must have shape [sample,time,feature]")
    target = np.asarray(arrays["target"], dtype=np.float64)
    if target.shape != train.shape or not np.all(np.isfinite(target[train])):
        raise ValueError("training targets must be finite and match train")
    fine_channels = tuple(str(value) for value in arrays["fine_channels"])
    context_channels = tuple(str(value) for value in arrays["context_channels"])
    base_mean, base_scale = _base_moments(base, train)
    fine_mean, fine_scale, transformed_fine = _patch_moments(
        arrays["fine"], arrays["fine_mask"], fine_channels, train,
    )
    context_mean, context_scale, transformed_context = _patch_moments(
        arrays["context"], arrays["context_mask"], context_channels, train,
    )
    target_mean = float(target[train].mean())
    target_scale = float(target[train].std())
    if not np.isfinite(target_scale) or target_scale < 1e-6:
        target_scale = 1.0
    return InputNormalization(
        base_mean, base_scale, fine_mean, fine_scale, context_mean, context_scale,
        target_mean, target_scale, fine_channels, context_channels,
        transformed_fine, transformed_context,
    )


def normalize_torch_batch(base, fine, fine_mask, context, context_mask, normalization: InputNormalization):
    """Transform and normalize one mini-batch without copying the full archive."""

    import torch

    device, dtype = base.device, base.dtype
    fine, fine_mask = transform_patch_channels_torch(
        fine, fine_mask, normalization.raw_fine_channels,
    )
    context, context_mask = transform_patch_channels_torch(
        context, context_mask, normalization.raw_context_channels,
    )

    def tensor(value, shape):
        return torch.as_tensor(value, dtype=dtype, device=device).reshape(shape)

    base_mean = tensor(normalization.base_mean, (1, 1, -1))
    base_scale = tensor(normalization.base_scale, (1, 1, -1))
    clean_base = torch.where(torch.isfinite(base), (base - base_mean) / base_scale, torch.zeros_like(base))
    fine_mean = tensor(normalization.fine_mean, (1, 1, -1, 1, 1))
    fine_scale = tensor(normalization.fine_scale, (1, 1, -1, 1, 1))
    context_mean = tensor(normalization.context_mean, (1, 1, -1, 1, 1))
    context_scale = tensor(normalization.context_scale, (1, 1, -1, 1, 1))
    fine = torch.where(fine_mask, (fine - fine_mean) / fine_scale, torch.zeros_like(fine))
    context = torch.where(context_mask, (context - context_mean) / context_scale, torch.zeros_like(context))
    return clean_base, fine, fine_mask, context, context_mask


__all__ = [
    "InputNormalization", "chronological_splits",
    "fit_input_normalization", "normalize_torch_batch", "transform_patch_channels_numpy",
    "transform_patch_channels_torch", "transformed_patch_channel_names",
]
