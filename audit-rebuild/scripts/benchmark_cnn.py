#!/usr/bin/env python3
"""Benchmark the production multi-patch CNN and project walk-forward runtime."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import resource
import shutil
import statistics
import time

import numpy as np

from kalshiwx.cnn_benchmark import CnnWorkload, project_cnn_runtime
from kalshiwx.locations import LOCATIONS, get_location
from kalshiwx.multi_patch_dataset import load_multi_patch_dataset
from kalshiwx.multi_patch_training import (
    fit_multi_input_normalization,
    normalize_multi_torch_batch,
    patch_block_names,
)
from kalshiwx.multi_spatial_model import MultiPatchFusionRegressor
from kalshiwx.patch_training import chronological_splits
from kalshiwx.seasonality import append_seasonality
from kalshiwx.settlement_audit import conflict_dates_for
from kalshiwx.spatial_model import gaussian_nll


FOLDS = (
    ("fold-2022", "2021-12-31", "2022-12-31"),
    ("fold-2023", "2022-12-31", "2023-12-31"),
    ("fold-2024", "2023-12-31", "2024-12-31"),
)
FOLD_DATES = {
    name: (train_end, validation_end)
    for name, train_end, validation_end in FOLDS
}


class BenchmarkDataset:
    """The same lazy mini-batch interface used by the production trainer."""

    def __init__(self, arrays, blocks, selection):
        self.arrays = arrays
        self.blocks = tuple(blocks)
        self.indices = np.flatnonzero(selection)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        patches, masks = {}, {}
        for name in self.blocks:
            values = self.arrays[name]
            if hasattr(values, "read_pair"):
                patches[name], masks[name] = values.read_pair(index)
            else:
                patches[name] = values[index]
                masks[name] = self.arrays[f"{name}_mask"][index]
        return {
            "base": self.arrays["base_sequence"][index],
            "patches": patches,
            "masks": masks,
            "target": self.arrays["target"][index],
            "index": index,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument("--location", choices=tuple(LOCATIONS), default="atlanta")
    parser.add_argument("--target", choices=("high", "low"), default="high")
    parser.add_argument("--fold", choices=tuple(FOLD_DATES), default="fold-2024")
    parser.add_argument(
        "--settlement-audit",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument("--required-block", action="append")
    parser.add_argument("--exclude-date", action="append", default=[])
    parser.add_argument("--min-samples-per-split", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--normalization-samples", type=int, default=4)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--train-steps", type=int, default=3)
    parser.add_argument("--evaluation-steps", type=int, default=3)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cnn-tune-trials", type=int, default=0)
    parser.add_argument(
        "--projection-epochs",
        type=int,
        nargs="+",
        default=(10, 20, 60),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/benchmarks/cnn-feasibility.json"),
    )
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="count the exact walk-forward work without loading patch payloads",
    )
    return parser.parse_args()


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _positive_arguments(args: argparse.Namespace) -> None:
    for name in (
        "batch_size",
        "normalization_samples",
        "train_steps",
        "evaluation_steps",
        "torch_threads",
    ):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.warmup_steps < 0:
        raise ValueError("--warmup-steps must be nonnegative")
    if args.cnn_tune_trials < 0:
        raise ValueError("--cnn-tune-trials must be nonnegative")
    if any(value < 1 for value in args.projection_epochs):
        raise ValueError("--projection-epochs values must be positive")


def _memory_info() -> dict[str, int]:
    result = {}
    path = Path("/proc/meminfo")
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, value = line.split(":", 1)
            if name in {"MemTotal", "MemAvailable"}:
                result[f"{name.lower()}_bytes"] = int(value.split()[0]) * 1024
    return result


def _cpu_model() -> str | None:
    path = Path("/proc/cpuinfo")
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("model name"):
            return line.split(":", 1)[1].strip()
    return None


def system_info(dataset_dir: Path) -> dict[str, object]:
    disk = shutil.disk_usage(dataset_dir)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpu_count": os.cpu_count(),
        "cpu_model": _cpu_model(),
        **_memory_info(),
        "dataset_filesystem_total_bytes": disk.total,
        "dataset_filesystem_free_bytes": disk.free,
    }


def compact_metadata(path: Path) -> dict[str, object]:
    """Read split/coverage metadata without opening the referenced Zarr stores."""

    with np.load(path, allow_pickle=False) as loaded:
        blocks = tuple(str(value) for value in loaded["patch_block_names"])
        metadata: dict[str, object] = {
            "path": str(path),
            "site": str(loaded["site"]),
            "target_kind": str(loaded["target_kind"]),
            "dates": np.asarray(loaded["dates"], dtype=str),
            "blocks": blocks,
        }
        for name in blocks:
            metadata[f"{name}_present"] = np.asarray(
                loaded[f"{name}_present"], dtype=bool,
            )
    return metadata


def split_metadata(
    metadata: dict[str, object],
    *,
    train_end: str,
    validation_end: str,
    settlement_audit: Path,
    required_blocks: tuple[str, ...] | None,
    excluded_dates: tuple[str, ...],
    min_samples: int,
) -> dict[str, object]:
    blocks = tuple(metadata["blocks"])
    required = required_blocks or tuple(
        name for name in blocks if name.startswith("nbm_core_co_surface")
    )
    if not required:
        required = blocks
    unknown = set(required) - set(blocks)
    if unknown:
        raise ValueError(
            f"{metadata['path']} has unknown required blocks: {sorted(unknown)}"
        )
    eligible = np.logical_and.reduce([
        np.asarray(metadata[f"{name}_present"], dtype=bool)
        for name in required
    ])
    site = str(metadata["site"])
    kind = str(metadata["target_kind"])
    excluded = set(excluded_dates)
    excluded.update(conflict_dates_for(settlement_audit, site, kind))
    dates = np.asarray(metadata["dates"], dtype=str)
    if excluded:
        eligible &= ~np.isin(dates, sorted(excluded))
    train, validation, test = chronological_splits(
        dates,
        train_end,
        validation_end,
        eligible=eligible,
    )
    counts = {
        "train": int(train.sum()),
        "validation": int(validation.sum()),
        "test": int(test.sum()),
    }
    if min(counts.values()) < min_samples:
        raise ValueError(
            f"{metadata['path']} has insufficient patch coverage for "
            f"{train_end}/{validation_end}: {counts}"
        )
    active = tuple(
        name for name in blocks
        if np.any(np.asarray(metadata[f"{name}_present"], dtype=bool) & train)
    )
    if not active:
        raise ValueError(f"{metadata['path']} has no training-period patch blocks")
    return {
        "train": train,
        "validation": validation,
        "test": test,
        "counts": counts,
        "active_blocks": active,
        "required_blocks": required,
        "excluded_dates": tuple(sorted(excluded)),
    }


def inventory_workload(args: argparse.Namespace) -> tuple[CnnWorkload, dict[str, object]]:
    expected = [
        args.dataset_dir / f"{site}_{kind}_patch_fusion_v1.npz"
        for site in LOCATIONS
        for kind in ("high", "low")
    ]
    missing = [str(path) for path in expected if not path.exists()]
    if missing:
        raise ValueError(
            f"walk-forward inventory is missing {len(missing)} datasets; "
            f"first missing path: {missing[0]}"
        )
    totals = {
        "model_count": 0,
        "normalization_samples": 0,
        "training_batches_per_epoch": 0,
        "validation_batches_per_epoch": 0,
        "prediction_batches": 0,
    }
    folds = []
    lane_counts = {}
    for path in expected:
        metadata = compact_metadata(path)
        lane = f"{metadata['site']}/{metadata['target_kind']}"
        lane_counts[lane] = {}
        for fold, train_end, validation_end in FOLDS:
            split = split_metadata(
                metadata,
                train_end=train_end,
                validation_end=validation_end,
                settlement_audit=args.settlement_audit,
                required_blocks=(
                    tuple(args.required_block) if args.required_block else None
                ),
                excluded_dates=tuple(args.exclude_date),
                min_samples=args.min_samples_per_split,
            )
            counts = split["counts"]
            train_batches = math.ceil(counts["train"] / args.batch_size)
            validation_batches = math.ceil(
                counts["validation"] / args.batch_size,
            )
            prediction_batches = validation_batches + math.ceil(
                counts["test"] / args.batch_size,
            )
            totals["model_count"] += 1
            totals["normalization_samples"] += counts["train"]
            totals["training_batches_per_epoch"] += train_batches
            totals["validation_batches_per_epoch"] += validation_batches
            totals["prediction_batches"] += prediction_batches
            lane_counts[lane][fold] = counts
    for fold, train_end, validation_end in FOLDS:
        folds.append({
            "name": fold,
            "train_end": train_end,
            "validation_end": validation_end,
            "models": len(expected),
        })
    workload = CnnWorkload(**totals)
    return workload, {
        "dataset_count": len(expected),
        "lane_count": len(expected),
        "fold_count": len(FOLDS),
        "folds": folds,
        "workload": workload.to_dict(),
        "sample_counts_by_lane_and_fold": lane_counts,
    }


def device_for(value: str, torch):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return result


def sampled_selection(selection: np.ndarray, count: int) -> np.ndarray:
    indices = np.flatnonzero(selection)
    positions = np.linspace(
        0,
        len(indices) - 1,
        min(count, len(indices)),
        dtype=int,
    )
    result = np.zeros(selection.shape, dtype=bool)
    result[indices[np.unique(positions)]] = True
    return result


def peak_rss_bytes() -> int:
    # Linux reports KiB; macOS reports bytes.
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def benchmark_model(args: argparse.Namespace) -> dict[str, object]:
    import torch

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    device = device_for(args.device, torch)
    dataset = (
        args.dataset_dir
        / f"{args.location}_{args.target}_patch_fusion_v1.npz"
    )
    print(f"[benchmark] opening production lazy dataset: {dataset}", flush=True)
    started = time.perf_counter()
    arrays = load_multi_patch_dataset(dataset)
    load_seconds = time.perf_counter() - started
    print(f"[benchmark] dataset opened in {load_seconds:.2f}s", flush=True)

    preprocess_started = time.perf_counter()
    location = get_location(str(arrays["site"]))
    arrays["base_sequence"], seasonality_names = append_seasonality(
        arrays["base_sequence"],
        arrays["dates"],
        latitude=location.latitude,
        longitude=location.longitude,
        mode="solar",
        timestamps=arrays.get("decision_times"),
    )
    metadata = {
        "path": str(dataset),
        "site": str(arrays["site"]),
        "target_kind": str(arrays["target_kind"]),
        "dates": np.asarray(arrays["dates"], dtype=str),
        "blocks": patch_block_names(arrays),
    }
    for name in metadata["blocks"]:
        metadata[f"{name}_present"] = arrays[f"{name}_present"]
    train_end, validation_end = FOLD_DATES[args.fold]
    split = split_metadata(
        metadata,
        train_end=train_end,
        validation_end=validation_end,
        settlement_audit=args.settlement_audit,
        required_blocks=(
            tuple(args.required_block) if args.required_block else None
        ),
        excluded_dates=tuple(args.exclude_date),
        min_samples=args.min_samples_per_split,
    )
    preprocess_seconds = time.perf_counter() - preprocess_started
    blocks = split["active_blocks"]
    sample_mask = sampled_selection(
        split["train"],
        args.normalization_samples,
    )
    sampled_count = int(sample_mask.sum())
    print(
        f"[benchmark] fitting normalization on {sampled_count} spread-out "
        f"training samples across {len(blocks)} active blocks",
        flush=True,
    )
    normalization_started = time.perf_counter()
    normalization = fit_multi_input_normalization(
        arrays,
        sample_mask,
        blocks,
    )
    normalization_seconds = time.perf_counter() - normalization_started
    print(
        f"[benchmark] normalization sample completed in "
        f"{normalization_seconds:.2f}s",
        flush=True,
    )

    patch_channels = {
        name: len(normalization.patches[name].channels)
        for name in blocks
    }
    model = MultiPatchFusionRegressor(
        base_features=arrays["base_sequence"].shape[2],
        patch_channels=patch_channels,
        temporal_width=32,
        patch_width=32,
        fusion_width=96,
        dropout=0.1,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5,
    )

    def loader(selection, shuffle):
        generator = torch.Generator().manual_seed(args.seed)
        return torch.utils.data.DataLoader(
            BenchmarkDataset(arrays, blocks, selection),
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=device.type == "cuda",
            generator=generator,
        )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def forward(batch):
        base = batch["base"].to(device=device, dtype=torch.float32)
        patches = {
            name: batch["patches"][name].to(
                device=device,
                dtype=torch.float32,
            )
            for name in blocks
        }
        masks = {
            name: batch["masks"][name].to(device=device, dtype=torch.bool)
            for name in blocks
        }
        target = batch["target"].to(device=device, dtype=torch.float32)
        prepared = normalize_multi_torch_batch(
            base,
            patches,
            masks,
            normalization,
        )
        mean, log_scale = model(*prepared)
        normalized_target = (
            target - normalization.target_mean
        ) / normalization.target_scale
        loss = gaussian_nll(mean, log_scale, normalized_target)
        return mean, log_scale, loss, target

    def train_steps(count: int) -> tuple[list[float], int]:
        data = loader(split["train"], True)
        iterator = iter(data)
        elapsed, samples = [], 0
        model.train()
        for _ in range(count):
            started = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(data)
                batch = next(iterator)
            optimizer.zero_grad(set_to_none=True)
            _mean, _log_scale, loss, target = forward(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            synchronize()
            elapsed.append(time.perf_counter() - started)
            samples += int(target.shape[0])
        return elapsed, samples

    def evaluation_steps(count: int) -> tuple[list[float], int]:
        data = loader(split["validation"], False)
        iterator = iter(data)
        elapsed, samples = [], 0
        model.eval()
        with torch.no_grad():
            for _ in range(count):
                started = time.perf_counter()
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(data)
                    batch = next(iterator)
                mean, _log_scale, _loss, target = forward(batch)
                # Production validation/prediction transfers every result to CPU.
                mean.detach().cpu().numpy()
                target.detach().cpu().numpy()
                synchronize()
                elapsed.append(time.perf_counter() - started)
                samples += int(target.shape[0])
        return elapsed, samples

    print(
        f"[benchmark] warmup={args.warmup_steps}, train={args.train_steps}, "
        f"evaluation={args.evaluation_steps} steps on {device}",
        flush=True,
    )
    warmup_times, _warmup_samples = train_steps(args.warmup_steps)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    training_times, training_samples = train_steps(args.train_steps)
    evaluation_times, evaluation_samples = evaluation_steps(
        args.evaluation_steps,
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    block_shapes = {
        name: list(arrays[name].shape[1:])
        for name in blocks
    }
    result = {
        "lane": f"{args.location}/{args.target}",
        "fold": args.fold,
        "dataset": str(dataset),
        "split_dates": {
            "train_end": train_end,
            "validation_end": validation_end,
        },
        "samples": split["counts"],
        "required_blocks": list(split["required_blocks"]),
        "active_blocks": list(blocks),
        "active_block_count": len(blocks),
        "patch_shapes_without_batch": block_shapes,
        "transformed_patch_channels": patch_channels,
        "base_features": int(arrays["base_sequence"].shape[2]),
        "seasonality_features": list(seasonality_names),
        "model_parameters": int(parameter_count),
        "device": {
            "requested": args.device,
            "selected": str(device),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_device_name": (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else None
            ),
        },
        "settings": {
            "batch_size": args.batch_size,
            "torch_threads": args.torch_threads,
            "normalization_samples": sampled_count,
            "warmup_steps": args.warmup_steps,
            "train_steps": args.train_steps,
            "evaluation_steps": args.evaluation_steps,
            "temporal_width": 32,
            "patch_width": 32,
            "fusion_width": 96,
            "dropout": 0.1,
        },
        "timings": {
            "dataset_load_seconds": load_seconds,
            "preprocessing_seconds": preprocess_seconds,
            "initialization_seconds": load_seconds + preprocess_seconds,
            "normalization_seconds": normalization_seconds,
            "normalization_seconds_per_sample": (
                normalization_seconds / sampled_count
            ),
            "warmup_batch_seconds": warmup_times,
            "training_batch_seconds": training_times,
            "training_median_seconds_per_batch": statistics.median(
                training_times,
            ),
            "training_samples_per_second": (
                training_samples / sum(training_times)
            ),
            "evaluation_batch_seconds": evaluation_times,
            "evaluation_median_seconds_per_batch": statistics.median(
                evaluation_times,
            ),
            "evaluation_samples_per_second": (
                evaluation_samples / sum(evaluation_times)
            ),
        },
        "memory": {
            "process_peak_rss_bytes": peak_rss_bytes(),
            "cuda_peak_allocated_bytes": (
                torch.cuda.max_memory_allocated(device)
                if device.type == "cuda"
                else None
            ),
            "cuda_peak_reserved_bytes": (
                torch.cuda.max_memory_reserved(device)
                if device.type == "cuda"
                else None
            ),
        },
    }
    return result


def recommendation(
    model_result: dict[str, object],
    projections: dict[str, object],
) -> dict[str, object]:
    device = model_result["device"]["selected"]
    longest = projections[str(max(int(key) for key in projections))]
    hours = longest["total_hours"]
    if hours <= 12:
        message = (
            "The production batch passed and even the longest projected "
            "sequential run fits an overnight window."
        )
    elif hours <= 72:
        message = (
            "The production batch passed. A full sequential run is feasible "
            "here, but the longest projection is a one-to-three-day job."
        )
    elif device == "cpu":
        message = (
            "The production batch fits in memory, but the full CPU walk-forward "
            "projection is multi-day. Use this host for a lane/fold smoke run; "
            "use CUDA or fewer epochs for the full 120-model experiment."
        )
    else:
        message = (
            "The production batch fits in memory, but the longest full "
            "walk-forward projection is multi-day even on the selected device."
        )
    return {
        "can_execute_production_batch": True,
        "longest_projected_epochs": longest["epochs"],
        "longest_projected_hours": hours,
        "message": message,
    }


def main() -> int:
    args = parse_args()
    report: dict[str, object] = {
        "schema_version": "kalshiwx_cnn_feasibility_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "system": {},
    }
    try:
        _positive_arguments(args)
        if not args.settlement_audit.exists():
            raise ValueError(
                f"settlement audit is missing: {args.settlement_audit}"
            )
        report["system"] = system_info(args.dataset_dir)
        print("[benchmark] counting exact 40-lane x 3-fold workload", flush=True)
        workload, inventory = inventory_workload(args)
        report["inventory"] = inventory
        print(
            f"[benchmark] inventory: {workload.model_count} CNN fits, "
            f"{workload.training_batches_per_epoch} training batches/epoch",
            flush=True,
        )
        if args.inventory_only:
            report["status"] = "inventory_only"
            write_json_atomic(args.output, report)
            print(f"[benchmark] report: {args.output}", flush=True)
            return 0
        model_result = benchmark_model(args)
        report["representative_benchmark"] = model_result
        timings = model_result["timings"]
        projections = project_cnn_runtime(
            workload,
            dataset_initialization_seconds=timings["initialization_seconds"],
            normalization_seconds_per_sample=(
                timings["normalization_seconds_per_sample"]
            ),
            training_seconds_per_batch=(
                timings["training_median_seconds_per_batch"]
            ),
            evaluation_seconds_per_batch=(
                timings["evaluation_median_seconds_per_batch"]
            ),
            epoch_counts=tuple(args.projection_epochs),
            trials=1 + args.cnn_tune_trials,
        )
        report["projection"] = {
            "assumptions": {
                "sequential_execution": True,
                "early_stopping_credit": False,
                "representative_lane": model_result["lane"],
                "representative_fold": model_result["fold"],
                "representative_batch_rate_applied_to_all_lanes": True,
                "dataset_initialization_repeated_per_model": True,
                "normalization_rate_applied_to_all_training_samples": True,
                "cnn_trials_per_model": 1 + args.cnn_tune_trials,
                "warning": (
                    "This is an empirical planning estimate, not a guarantee. "
                    "Storage cache state, block coverage, thermal throttling, "
                    "and lane-specific tensor shapes can change runtime."
                ),
            },
            "by_epoch_count": projections,
        }
        report["recommendation"] = recommendation(model_result, projections)
        report["status"] = "completed"
        write_json_atomic(args.output, report)
        print(
            f"[benchmark] production batch passed; peak RSS "
            f"{model_result['memory']['process_peak_rss_bytes'] / 1024**3:.2f} GiB",
            flush=True,
        )
        for epochs, projection in projections.items():
            print(
                f"[projection] {epochs} epochs: "
                f"{projection['total_hours']:.1f}h "
                f"({projection['runtime_band']})",
                flush=True,
            )
        print(f"[benchmark] report: {args.output}", flush=True)
        return 0
    except Exception as error:
        report["status"] = "failed"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }
        report["recommendation"] = {
            "can_execute_production_batch": False,
            "message": (
                "The benchmark did not complete a production batch with these "
                "settings. Inspect the recorded error, then retry with a "
                "smaller batch or a different device."
            ),
        }
        write_json_atomic(args.output, report)
        print(
            f"[benchmark] failed: {type(error).__name__}: {error}",
            flush=True,
        )
        print(f"[benchmark] report: {args.output}", flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
