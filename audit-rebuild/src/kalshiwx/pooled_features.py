"""Compact, canonical point-weather features for pooled all-site models."""

from __future__ import annotations

import re

import numpy as np


def canonical_feature_name(name: str) -> str:
    value = re.sub(r"nbm_text_(00|12)z_", "nbm_text_primary_", name)
    value = re.sub(r"nbm_text_(01|13)z_", "nbm_text_latest_", value)
    value = re.sub(r"lmp_(0130|1230)z_", "lmp_primary_", value)
    value = re.sub(r"lmp_1330z_", "lmp_latest_", value)
    return value


def selected_pooled_feature(name: str) -> bool:
    if "_surface_" in name or name.startswith(
        ("asos_", "day_", "settlement_", "hours_"),
    ):
        return True
    if name.startswith(("nbm_", "lmp_")):
        return any(
            f"_{element}" in name
            for element in ("TMP", "TMAX", "TMIN", "DPT", "WSP", "WDR", "SKY")
        )
    if name.startswith("nearby_"):
        return name.rsplit("_", 1)[-1] in {
            "tmpf", "dwpf", "relh", "sknt", "gust", "alti", "mslp", "vsby",
        }
    return False


def canonical_feature_union(feature_name_groups) -> tuple[str, ...]:
    return tuple(sorted({
        canonical_feature_name(str(name))
        for names in feature_name_groups
        for name in names
        if selected_pooled_feature(str(name))
    }))


def summarize_sequence(
    sequence: np.ndarray,
    feature_names,
    canonical_names: tuple[str, ...],
) -> np.ndarray:
    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim != 3 or values.shape[2] != len(feature_names):
        raise ValueError("sequence and feature-name shapes are incompatible")
    selected = [
        (index, canonical_feature_name(str(name)))
        for index, name in enumerate(feature_names)
        if selected_pooled_feature(str(name))
    ]
    lookup = {name: index for index, name in enumerate(canonical_names)}
    output = np.full(
        (len(values), len(canonical_names), 5),
        np.nan,
        dtype=np.float32,
    )
    for source_index, name in selected:
        block = values[:, :, source_index]
        finite = np.isfinite(block)
        count = finite.sum(axis=1)
        safe = np.where(finite, block, 0.0)
        mean = safe.sum(axis=1) / np.maximum(count, 1)
        minimum = np.where(finite, block, np.inf).min(axis=1)
        maximum = np.where(finite, block, -np.inf).max(axis=1)
        reverse_index = np.argmax(finite[:, ::-1], axis=1)
        last_index = block.shape[1] - 1 - reverse_index
        last = block[np.arange(len(block)), last_index]
        present = count > 0
        for statistic in (mean, minimum, maximum, last):
            statistic[~present] = np.nan
        target = lookup[name]
        output[:, target, 0] = mean
        output[:, target, 1] = minimum
        output[:, target, 2] = maximum
        output[:, target, 3] = last
        output[:, target, 4] = count / block.shape[1]
    return output.reshape(len(values), -1)
