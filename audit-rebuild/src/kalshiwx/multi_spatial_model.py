"""Probabilistic fusion model for any number of named spatial products."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor, nn

from .spatial_model import _PatchEncoder, _TemporalEncoder, _bounded_log_scale


class MultiPatchFusionRegressor(nn.Module):
    """Fuse a station sequence with independently encoded spatial blocks.

    ``location_count`` and ``location_embedding_dim`` enable a pooled model.
    The learned location vector is appended after the temporal/spatial
    encoders and before the fusion head. Omitting both preserves the original
    lane-specific architecture and call signature.
    """

    def __init__(
        self, *, base_features: int, patch_channels: Mapping[str, int],
        temporal_width: int = 32, patch_width: int = 32, fusion_width: int = 96,
        dropout: float = 0.1, minimum_log_scale: float = -3.0,
        maximum_log_scale: float = 3.0, location_count: int | None = None,
        location_embedding_dim: int = 0,
    ) -> None:
        super().__init__()
        if not patch_channels:
            raise ValueError("at least one patch block is required")
        if (location_count is None) != (location_embedding_dim == 0):
            raise ValueError(
                "location_count and a positive location_embedding_dim must be "
                "provided together"
            )
        if location_count is not None and (
            not isinstance(location_count, int)
            or isinstance(location_count, bool)
            or location_count <= 0
        ):
            raise ValueError("location_count must be a positive integer")
        if not isinstance(location_embedding_dim, int) or isinstance(
            location_embedding_dim, bool,
        ) or location_embedding_dim < 0:
            raise ValueError("location_embedding_dim must be a nonnegative integer")
        self.minimum_log_scale = float(minimum_log_scale)
        self.maximum_log_scale = float(maximum_log_scale)
        self.temporal_encoder = _TemporalEncoder(base_features, temporal_width)
        self.patch_encoders = nn.ModuleDict({
            name: _PatchEncoder(int(channels), patch_width)
            for name, channels in patch_channels.items()
        })
        fused_features = self.temporal_encoder.output_features + sum(
            encoder.output_features for encoder in self.patch_encoders.values()
        )
        self.location_embedding = (
            nn.Embedding(location_count, location_embedding_dim)
            if location_count is not None
            else None
        )
        fused_features += location_embedding_dim
        second_width = max(1, fusion_width // 2)
        self.head = nn.Sequential(
            nn.Linear(fused_features, fusion_width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(fusion_width, second_width), nn.SiLU(), nn.Linear(second_width, 2),
        )

    def forward(
        self, base: Tensor, patches: Mapping[str, Tensor],
        masks: Mapping[str, Tensor | None], location_indices: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        expected = set(self.patch_encoders)
        if set(patches) != expected or set(masks) != expected:
            raise ValueError("patch and mask names must match the configured blocks")
        batch_size = base.shape[0]
        encoded = [self.temporal_encoder(base)]
        for name, encoder in self.patch_encoders.items():
            if patches[name].shape[0] != batch_size:
                raise ValueError(f"batch dimension differs for patch block {name}")
            encoded.append(encoder(patches[name], masks[name]))
        if self.location_embedding is None:
            if location_indices is not None:
                raise ValueError("location indices were supplied to a non-pooled model")
        else:
            if location_indices is None:
                raise ValueError("pooled model requires location indices")
            if location_indices.ndim != 1 or location_indices.shape[0] != batch_size:
                raise ValueError("location indices must have shape (batch,)")
            encoded.append(self.location_embedding(location_indices.to(torch.long)))
        output = self.head(torch.cat(encoded, dim=1))
        return output[:, 0], _bounded_log_scale(
            output[:, 1], self.minimum_log_scale, self.maximum_log_scale,
        )

    def predict_pmf(self, base, patches, masks, buckets):
        from .spatial_model import gaussian_integer_pmf

        mean, log_scale = self(base, patches, masks)
        return gaussian_integer_pmf(mean, log_scale, buckets)


__all__ = ["MultiPatchFusionRegressor"]
