"""Patch-aware probabilistic temperature models.

The neural model in this module fuses three complementary inputs:

* a station/model time series with shape (batch, time, feature);
* a fine station-centred patch with shape (batch, time, channel, y, x);
* a wider context patch with the same axis convention.

Patch masks are part of the model input. Masked and non-finite values are
replaced before convolution, and availability indicators are supplied to the
network, so a missing product does not silently look like zero weather.
Inputs should be standardized using statistics fitted on the training split.

The module also exposes deterministic spatial summaries for tree-model
benchmarks. Those summaries intentionally use the same explicit mask
semantics as the neural model.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
from torch import Tensor, nn


PATCH_SUMMARY_STATISTICS = (
    "coverage",
    "mean",
    "std",
    "minimum",
    "maximum",
    "p10",
    "median",
    "p90",
    "center",
    "north",
    "south",
    "west",
    "east",
    "north_minus_south",
    "east_minus_west",
    "inner",
    "outer",
)


def _normalization_groups(channels: int) -> int:
    """Choose the largest small GroupNorm divisor."""

    for groups in (8, 4, 2):
        if channels % groups == 0 and channels // groups >= 2:
            return groups
    return 1


def _bounded_log_scale(raw: Tensor, minimum: float, maximum: float) -> Tensor:
    # Unlike clamp, this transformation retains a gradient at both limits.
    return minimum + (maximum - minimum) * torch.sigmoid(raw)


class _TemporalEncoder(nn.Module):
    def __init__(self, features: int, width: int) -> None:
        super().__init__()
        self.features = features
        self.network = nn.Sequential(
            nn.Conv1d(2 * features, width, kernel_size=3, padding=1),
            nn.GroupNorm(_normalization_groups(width), width),
            nn.SiLU(),
            nn.Conv1d(width, width, kernel_size=3, padding=1),
            nn.GroupNorm(_normalization_groups(width), width),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1),
        )

    @property
    def output_features(self) -> int:
        # Per-input-feature coverage is retained after temporal pooling.
        return self.network[0].out_channels + self.features

    def forward(self, values: Tensor) -> Tensor:
        if values.ndim != 3:
            raise ValueError("base features must have shape (batch, time, feature)")
        if values.shape[-1] != self.features:
            raise ValueError(
                f"expected {self.features} base features, got {values.shape[-1]}"
            )
        if not values.is_floating_point():
            raise TypeError("base features must be floating point")

        available = torch.isfinite(values)
        clean = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        clean = clean * available.to(clean.dtype)
        network_input = torch.cat((clean, available.to(clean.dtype)), dim=-1)
        encoded = self.network(network_input.transpose(1, 2)).squeeze(-1)
        coverage = available.to(clean.dtype).mean(dim=1)
        return torch.cat((encoded, coverage), dim=1)


def _broadcast_patch_mask(values: Tensor, available: Tensor | None) -> Tensor:
    finite = torch.isfinite(values)
    if available is None:
        return finite
    if available.device != values.device:
        available = available.to(values.device)
    if available.ndim == 4:
        # Convenient shorthand for a mask shared by all channels.
        available = available.unsqueeze(2)
    try:
        available = torch.broadcast_to(available, values.shape)
    except RuntimeError as exc:
        raise ValueError(
            "patch mask must be broadcastable to (batch, time, channel, y, x)"
        ) from exc
    return available.to(torch.bool) & finite


class _PatchEncoder(nn.Module):
    def __init__(self, channels: int, width: int) -> None:
        super().__init__()
        self.channels = channels
        first_width = max(8, width // 2)
        self.network = nn.Sequential(
            # Early spatial downsampling keeps 64x64 forecast patches practical.
            nn.Conv3d(
                2 * channels,
                first_width,
                kernel_size=(3, 5, 5),
                stride=(1, 2, 2),
                padding=(1, 2, 2),
            ),
            nn.GroupNorm(_normalization_groups(first_width), first_width),
            nn.SiLU(),
            nn.Conv3d(
                first_width,
                width,
                kernel_size=3,
                stride=(1, 2, 2),
                padding=1,
            ),
            nn.GroupNorm(_normalization_groups(width), width),
            nn.SiLU(),
            nn.AdaptiveAvgPool3d(1),
        )

    @property
    def output_features(self) -> int:
        return self.network[3].out_channels + self.channels

    def forward(self, values: Tensor, available: Tensor | None) -> Tensor:
        if values.ndim != 5:
            raise ValueError(
                "patches must have shape (batch, time, channel, y, x)"
            )
        if values.shape[2] != self.channels:
            raise ValueError(
                f"expected {self.channels} patch channels, got {values.shape[2]}"
            )
        if values.shape[-2] < 1 or values.shape[-1] < 1:
            raise ValueError("patch spatial dimensions must be non-empty")
        if not values.is_floating_point():
            raise TypeError("patch values must be floating point")

        mask = _broadcast_patch_mask(values, available)
        clean = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
        clean = clean * mask.to(clean.dtype)
        # Conv3d uses (batch, channel, time, y, x).
        network_input = torch.cat((clean, mask.to(clean.dtype)), dim=2)
        network_input = network_input.permute(0, 2, 1, 3, 4)
        encoded = self.network(network_input).flatten(1)
        coverage = mask.to(clean.dtype).mean(dim=(1, 3, 4))
        return torch.cat((encoded, coverage), dim=1)


class PatchFusionRegressor(nn.Module):
    """Fuse temporal station features and two scales of spatial guidance.

    forward returns (mean, log_scale) in target-temperature units.
    A separate instance should be fit for the daily high and daily low.

    Patch masks use True for available pixels. They may match the full
    (batch, time, channel, y, x) patch shape or omit the channel dimension to
    share one mask across channels. Non-finite values are always unavailable,
    even when the explicit mask is True. An entirely missing patch is encoded
    as zero-filled values plus zero availability, so it remains a valid sample
    and is distinguishable from a real, standardized zero field.
    """

    def __init__(
        self,
        *,
        base_features: int,
        fine_channels: int,
        context_channels: int,
        temporal_width: int = 32,
        patch_width: int = 32,
        fusion_width: int = 96,
        dropout: float = 0.1,
        minimum_log_scale: float = -3.0,
        maximum_log_scale: float = 3.0,
    ) -> None:
        super().__init__()
        for name, value in (
            ("base_features", base_features),
            ("fine_channels", fine_channels),
            ("context_channels", context_channels),
            ("temporal_width", temporal_width),
            ("patch_width", patch_width),
            ("fusion_width", fusion_width),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not minimum_log_scale < maximum_log_scale:
            raise ValueError("minimum_log_scale must be less than maximum_log_scale")

        self.minimum_log_scale = float(minimum_log_scale)
        self.maximum_log_scale = float(maximum_log_scale)
        self.temporal_encoder = _TemporalEncoder(base_features, temporal_width)
        self.fine_encoder = _PatchEncoder(fine_channels, patch_width)
        self.context_encoder = _PatchEncoder(context_channels, patch_width)
        fused_features = (
            self.temporal_encoder.output_features
            + self.fine_encoder.output_features
            + self.context_encoder.output_features
        )
        second_width = max(1, fusion_width // 2)
        self.head = nn.Sequential(
            nn.Linear(fused_features, fusion_width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_width, second_width),
            nn.SiLU(),
            nn.Linear(second_width, 2),
        )

    def forward(
        self,
        base: Tensor,
        fine: Tensor,
        fine_available: Tensor | None,
        context: Tensor,
        context_available: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        batch_size = base.shape[0]
        if fine.shape[0] != batch_size or context.shape[0] != batch_size:
            raise ValueError("base, fine, and context batch dimensions must agree")
        encoded = torch.cat(
            (
                self.temporal_encoder(base),
                self.fine_encoder(fine, fine_available),
                self.context_encoder(context, context_available),
            ),
            dim=1,
        )
        output = self.head(encoded)
        mean = output[:, 0]
        log_scale = _bounded_log_scale(
            output[:, 1], self.minimum_log_scale, self.maximum_log_scale
        )
        return mean, log_scale

    def predict_pmf(
        self,
        base: Tensor,
        fine: Tensor,
        fine_available: Tensor | None,
        context: Tensor,
        context_available: Tensor | None,
        buckets: Tensor | Sequence[int],
    ) -> Tensor:
        """Return normalized probabilities for rounded-integer buckets."""

        mean, log_scale = self(
            base, fine, fine_available, context, context_available
        )
        return gaussian_integer_pmf(mean, log_scale, buckets)


def gaussian_nll(
    mean: Tensor,
    log_scale: Tensor,
    target: Tensor,
    *,
    reduction: str = "mean",
) -> Tensor:
    """Gaussian negative log likelihood parameterized by log standard deviation."""

    if mean.shape != log_scale.shape or mean.shape != target.shape:
        raise ValueError("mean, log_scale, and target must have identical shapes")
    variance_term = ((target - mean) * torch.exp(-log_scale)).square()
    loss = 0.5 * (math.log(2.0 * math.pi) + 2.0 * log_scale + variance_term)
    if reduction == "none":
        return loss
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    raise ValueError("reduction must be 'none', 'mean', or 'sum'")


def gaussian_integer_pmf(
    mean: Tensor,
    log_scale: Tensor,
    buckets: Tensor | Sequence[int],
) -> Tensor:
    """Discretize Gaussian predictions into rounded-integer temperature bins.

    Each integer k represents the interval [k - 0.5, k + 0.5).
    Probabilities are normalized over the supplied consecutive bucket range.
    """

    if mean.shape != log_scale.shape:
        raise ValueError("mean and log_scale must have identical shapes")
    if mean.ndim != 1:
        raise ValueError("mean and log_scale must be one-dimensional")
    bucket_tensor = torch.as_tensor(buckets, device=mean.device)
    if bucket_tensor.ndim != 1 or bucket_tensor.numel() == 0:
        raise ValueError("buckets must be a non-empty one-dimensional sequence")
    if bucket_tensor.numel() > 1:
        differences = bucket_tensor[1:] - bucket_tensor[:-1]
        if not bool(torch.all(differences == 1)):
            raise ValueError("buckets must be strictly increasing consecutive integers")

    # Double precision prevents most tail bins from underflowing during CDF
    # subtraction. A log-density softmax is a stable last-resort fallback when
    # the requested range lies far outside the distribution.
    working_mean = mean.to(torch.float64)[:, None]
    working_scale = torch.exp(log_scale.to(torch.float64))[:, None]
    centers = bucket_tensor.to(torch.float64)[None, :]
    root_two = math.sqrt(2.0)
    upper = 0.5 * (
        1.0 + torch.erf((centers + 0.5 - working_mean) / working_scale / root_two)
    )
    lower = 0.5 * (
        1.0 + torch.erf((centers - 0.5 - working_mean) / working_scale / root_two)
    )
    masses = torch.clamp(upper - lower, min=0.0)
    totals = masses.sum(dim=1, keepdim=True)
    normalized = masses / totals.clamp_min(torch.finfo(masses.dtype).tiny)
    fallback_logits = -0.5 * ((centers - working_mean) / working_scale).square()
    fallback = torch.softmax(fallback_logits, dim=1)
    normalized = torch.where(totals > torch.finfo(masses.dtype).tiny, normalized, fallback)
    return normalized.to(mean.dtype)


def _numpy_patch_mask(values: np.ndarray, available: np.ndarray | None) -> np.ndarray:
    finite = np.isfinite(values)
    if available is None:
        return finite
    mask = np.asarray(available, dtype=bool)
    if mask.ndim == 4:
        mask = np.expand_dims(mask, axis=2)
    try:
        mask = np.broadcast_to(mask, values.shape)
    except ValueError as exc:
        raise ValueError(
            "patch mask must be broadcastable to (sample, time, channel, y, x)"
        ) from exc
    return mask & finite


def _masked_mean(values: np.ndarray, mask: np.ndarray, fill_value: float) -> float:
    selected = values[mask]
    return float(selected.mean()) if selected.size else fill_value


def patch_summary_features(
    values: np.ndarray,
    available: np.ndarray | None = None,
    *,
    prefix: str = "patch",
    channel_names: Sequence[str] | None = None,
    time_labels: Sequence[str] | None = None,
    fill_value: float = 0.0,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Turn patches into fixed, mask-aware features for RF/XGBoost models.

    Returns a two-dimensional (sample, feature) matrix and matching names.
    Features are ordered by time, then channel, then the fixed summary-statistic
    schema, making the output deterministic. Completely missing fields have
    zero coverage and use fill_value for their remaining summaries.
    """

    array = np.asarray(values)
    if array.ndim != 5:
        raise ValueError(
            "values must have shape (sample, time, channel, y, x)"
        )
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError("patch values must be numeric")
    if not np.isfinite(fill_value):
        raise ValueError("fill_value must be finite")
    samples, times, channels, rows, columns = array.shape
    if rows < 1 or columns < 1:
        raise ValueError("patch spatial dimensions must be non-empty")
    if channel_names is None:
        channel_names = tuple(f"c{index:03d}" for index in range(channels))
    if time_labels is None:
        time_labels = tuple(f"t{index:03d}" for index in range(times))
    if len(channel_names) != channels:
        raise ValueError("channel_names length must equal the channel dimension")
    if len(time_labels) != times:
        raise ValueError("time_labels length must equal the time dimension")

    mask = _numpy_patch_mask(array, available)
    array = np.asarray(array, dtype=np.float64)
    summary_count = len(PATCH_SUMMARY_STATISTICS)
    result = np.empty((samples, times * channels * summary_count), dtype=np.float64)

    row_mid = rows // 2
    column_mid = columns // 2
    center_rows = slice((rows - 1) // 2, rows // 2 + 1)
    center_columns = slice((columns - 1) // 2, columns // 2 + 1)
    north_region = np.zeros((rows, columns), dtype=bool)
    north_region[: (rows + 1) // 2, :] = True
    south_region = np.zeros((rows, columns), dtype=bool)
    south_region[row_mid:, :] = True
    west_region = np.zeros((rows, columns), dtype=bool)
    west_region[:, : (columns + 1) // 2] = True
    east_region = np.zeros((rows, columns), dtype=bool)
    east_region[:, column_mid:] = True

    y = np.arange(rows, dtype=float) - (rows - 1) / 2.0
    x = np.arange(columns, dtype=float) - (columns - 1) / 2.0
    y_scale = max(rows / 2.0, 1.0)
    x_scale = max(columns / 2.0, 1.0)
    radius = np.sqrt((y[:, None] / y_scale) ** 2 + (x[None, :] / x_scale) ** 2)
    inner_region = radius <= 0.5
    outer_region = ~inner_region

    for sample_index in range(samples):
        output_index = 0
        for time_index in range(times):
            for channel_index in range(channels):
                field = array[sample_index, time_index, channel_index]
                field_mask = mask[sample_index, time_index, channel_index]
                selected = field[field_mask]
                coverage = float(field_mask.mean())
                if selected.size:
                    mean = float(selected.mean())
                    std = float(selected.std())
                    minimum = float(selected.min())
                    maximum = float(selected.max())
                    p10, median, p90 = (
                        float(value) for value in np.quantile(selected, (0.1, 0.5, 0.9))
                    )
                else:
                    mean = std = minimum = maximum = p10 = median = p90 = fill_value

                center = _masked_mean(
                    field[center_rows, center_columns],
                    field_mask[center_rows, center_columns],
                    fill_value,
                )
                north = _masked_mean(field, field_mask & north_region, fill_value)
                south = _masked_mean(field, field_mask & south_region, fill_value)
                west = _masked_mean(field, field_mask & west_region, fill_value)
                east = _masked_mean(field, field_mask & east_region, fill_value)
                inner = _masked_mean(field, field_mask & inner_region, fill_value)
                outer = _masked_mean(field, field_mask & outer_region, fill_value)
                summaries = (
                    coverage,
                    mean,
                    std,
                    minimum,
                    maximum,
                    p10,
                    median,
                    p90,
                    center,
                    north,
                    south,
                    west,
                    east,
                    north - south if selected.size else fill_value,
                    east - west if selected.size else fill_value,
                    inner,
                    outer,
                )
                stop = output_index + summary_count
                result[sample_index, output_index:stop] = summaries
                output_index = stop

    names = tuple(
        f"{prefix}_{time_labels[time_index]}_{channel_names[channel_index]}_{statistic}"
        for time_index in range(times)
        for channel_index in range(channels)
        for statistic in PATCH_SUMMARY_STATISTICS
    )
    return result, names


# Compatibility name retained for callers that adopted the descriptive name
# during the initial patch-store work.
engineered_patch_summary_features = patch_summary_features


__all__ = [
    "PATCH_SUMMARY_STATISTICS",
    "PatchFusionRegressor",
    "engineered_patch_summary_features",
    "gaussian_integer_pmf",
    "gaussian_nll",
    "patch_summary_features",
]
