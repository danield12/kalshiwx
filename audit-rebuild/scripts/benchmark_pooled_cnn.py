#!/usr/bin/env python3
"""Benchmark the pooled location-embedding CNN on real all-site batches."""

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
import zipfile

import numpy as np

from kalshiwx.cnn_benchmark import CnnWorkload, project_cnn_runtime
from kalshiwx.locations import LOCATIONS
from kalshiwx.multi_patch_training import normalize_multi_torch_batch
from kalshiwx.multi_spatial_model import MultiPatchFusionRegressor
from kalshiwx.pooled_cnn import (
    PooledMultiArrayDataset,
    fit_pooled_input_normalization,
)
from kalshiwx.spatial_model import gaussian_nll
from kalshiwx.patch_training import transformed_patch_channel_names
from kalshiwx.settlement_audit import conflict_dates_for
from train_pooled_cnn import device_for, prepare_pooled_target, write_json_atomic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument("--target", choices=("high", "low"), default="high")
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--refit-end", default="2024-12-31")
    parser.add_argument(
        "--target-transform",
        choices=("absolute_temperature", "baseline_residual"),
        default="absolute_temperature",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temporal-width", type=int, default=32)
    parser.add_argument("--patch-width", type=int, default=32)
    parser.add_argument("--fusion-width", type=int, default=96)
    parser.add_argument("--location-embedding-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--normalization-samples-per-site", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--train-steps", type=int, default=3)
    parser.add_argument("--evaluation-steps", type=int, default=3)
    parser.add_argument("--projection-epochs", type=int, nargs="+", default=(50, 75, 100))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--min-samples-per-site", type=int, default=30)
    parser.add_argument(
        "--settlement-audit", type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument("--exclude-date", action="append", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--compute-only",
        action="store_true",
        help="benchmark exact production tensor shapes without opening patch stores",
    )
    parser.add_argument(
        "--observed-cold-start-lower-bound-seconds",
        type=float,
        default=0.0,
        help="record a separately observed lower bound for exact-data initialization",
    )
    return parser.parse_args()


def peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def sampled_masks(selections, count_per_site):
    result = []
    for selection in selections:
        indices = np.flatnonzero(selection)
        positions = np.linspace(
            0, len(indices) - 1, min(count_per_site, len(indices)), dtype=int,
        )
        mask = np.zeros_like(selection, dtype=bool)
        mask[indices[np.unique(positions)]] = True
        result.append(mask)
    return result


def system_info(path: Path) -> dict[str, object]:
    disk = shutil.disk_usage(path)
    memory = {}
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            name, value = line.split(":", 1)
            if name in {"MemTotal", "MemAvailable"}:
                memory[f"{name.lower()}_bytes"] = int(value.split()[0]) * 1024
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpu_count": os.cpu_count(),
        "dataset_filesystem_free_bytes": disk.free,
        **memory,
    }


def _npy_shape(path: Path, member: str) -> tuple[int, ...]:
    from numpy.lib import format

    with zipfile.ZipFile(path) as archive, archive.open(f"{member}.npy") as stream:
        version = format.read_magic(stream)
        shape, _fortran, _dtype = getattr(
            format, f"read_array_header_{version[0]}_{version[1]}",
        )(stream)
    return tuple(int(value) for value in shape)


def compute_only_benchmark(args, output: Path, report: dict[str, object]) -> int:
    """Measure CNN math on exact saved schemas and exact pooled row counts."""

    import torch

    sites = tuple(args.location or LOCATIONS)
    paths = [
        args.dataset_dir / f"{site}_{args.target}_patch_fusion_v1.npz"
        for site in sites
    ]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise ValueError(f"prepared dataset is missing: {missing[0]}")
    training_rows = 0
    evaluation_rows = 0
    max_time = 0
    base_features = None
    block_specs = None
    for site, path in zip(sites, paths, strict=True):
        shape = _npy_shape(path, "base_sequence")
        max_time = max(max_time, shape[1])
        if base_features is None:
            base_features = shape[2] + 5
        elif base_features != shape[2] + 5:
            raise ValueError("pooled base feature counts differ")
        with np.load(path, allow_pickle=False) as arrays:
            dates = np.asarray(arrays["dates"], dtype=str)
            blocks = tuple(str(value) for value in arrays["patch_block_names"])
            required = tuple(
                name for name in blocks if name.startswith("nbm_core_co_surface")
            ) or blocks
            eligible = np.logical_and.reduce([
                np.asarray(arrays[f"{name}_present"], dtype=bool)
                for name in required
            ])
            excluded = set(args.exclude_date)
            excluded.update(conflict_dates_for(
                args.settlement_audit, site, args.target,
            ))
            if excluded:
                eligible &= ~np.isin(dates, sorted(excluded))
            training_rows += int((eligible & (dates <= args.refit_end)).sum())
            evaluation_rows += int((eligible & (dates > args.refit_end)).sum())
            current_specs = {}
            for name in blocks:
                schema = json.loads(str(arrays[f"{name}_schema_json"]))
                raw_channels = tuple(
                    str(value) for value in arrays[f"{name}_channels"]
                )
                geometry = schema["patch"]
                current_specs[name] = (
                    int(schema["time_count"]),
                    len(transformed_patch_channel_names(raw_channels)),
                    int(geometry["rows"]),
                    int(geometry["columns"]),
                )
            if block_specs is None:
                block_specs = current_specs
            elif block_specs != current_specs:
                raise ValueError("pooled patch schemas differ")
    assert base_features is not None and block_specs is not None
    device = device_for(args.device, torch)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.torch_threads)
    batch = args.batch_size
    base = torch.randn(
        batch, max_time, base_features, device=device, dtype=torch.float32,
    )
    patches = {
        name: torch.randn(
            batch, *shape, device=device, dtype=torch.float32,
        )
        for name, shape in block_specs.items()
    }
    masks = {
        name: torch.ones_like(values, dtype=torch.bool)
        for name, values in patches.items()
    }
    locations = torch.arange(batch, device=device) % len(sites)
    target = torch.randn(batch, device=device)
    model = MultiPatchFusionRegressor(
        base_features=base_features,
        patch_channels={name: shape[1] for name, shape in block_specs.items()},
        temporal_width=args.temporal_width,
        patch_width=args.patch_width,
        fusion_width=args.fusion_width,
        dropout=args.dropout,
        location_count=len(sites),
        location_embedding_dim=args.location_embedding_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def train_step():
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        mean, log_scale = model(base, patches, masks, locations)
        loss = gaussian_nll(mean, log_scale, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        synchronize()
        return time.perf_counter() - started

    def evaluation_step():
        started = time.perf_counter()
        with torch.no_grad():
            mean, _log_scale = model(base, patches, masks, locations)
            mean.cpu().numpy()
        synchronize()
        return time.perf_counter() - started

    print(
        f"[compute] exact shapes: {len(sites)} sites, {training_rows} training "
        f"rows, {len(block_specs)} blocks on {device}",
        flush=True,
    )
    model.train()
    for _ in range(args.warmup_steps):
        train_step()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_times = [train_step() for _ in range(args.train_steps)]
    model.eval()
    evaluation_times = [
        evaluation_step() for _ in range(args.evaluation_steps)
    ]
    workload = CnnWorkload(
        model_count=1,
        normalization_samples=training_rows,
        training_batches_per_epoch=math.ceil(training_rows / args.batch_size),
        validation_batches_per_epoch=0,
        prediction_batches=math.ceil(evaluation_rows / args.batch_size),
    )
    projections = project_cnn_runtime(
        workload,
        dataset_initialization_seconds=0.0,
        normalization_seconds_per_sample=0.0,
        training_seconds_per_batch=statistics.median(train_times),
        evaluation_seconds_per_batch=statistics.median(evaluation_times),
        epoch_counts=tuple(args.projection_epochs),
    )
    report.update({
        "status": "completed_compute_only",
        "benchmark_scope": {
            "included": "CNN forward, Gaussian loss, backward, clipping, optimizer, evaluation",
            "excluded": "lazy-store reads, normalization, and archive initialization",
            "interpretation": "strict compute lower bound, not an end-to-end runtime estimate",
            "observed_exact_data_cold_start_lower_bound_seconds": (
                args.observed_cold_start_lower_bound_seconds
            ),
        },
        "system": system_info(args.dataset_dir),
        "sites": list(sites),
        "site_count": len(sites),
        "workload": workload.to_dict(),
        "base_features": base_features,
        "max_base_time": max_time,
        "patch_shapes_without_batch": {
            name: list(shape) for name, shape in block_specs.items()
        },
        "model_parameters": int(sum(
            parameter.numel() for parameter in model.parameters()
        )),
        "device": {
            "selected": str(device),
            "torch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "timings": {
            "training_batch_seconds": train_times,
            "training_median_seconds_per_batch": statistics.median(train_times),
            "evaluation_batch_seconds": evaluation_times,
            "evaluation_median_seconds_per_batch": statistics.median(evaluation_times),
        },
        "memory": {"process_peak_rss_bytes": peak_rss_bytes()},
        "projection": projections,
    })
    write_json_atomic(output, report)
    print(
        f"[compute] peak RSS={report['memory']['process_peak_rss_bytes'] / 1024**3:.2f} GiB",
        flush=True,
    )
    for epochs, projection in projections.items():
        print(
            f"[compute projection] {epochs} epochs: "
            f"{projection['total_hours']:.1f}h ({projection['total_days']:.1f}d)",
            flush=True,
        )
    print(f"[compute] report: {output}", flush=True)
    return 0


def main() -> int:
    args = parse_args()
    output = args.output or Path(
        f"artifacts/benchmarks/pooled-cnn-{args.target}-"
        f"{'compute' if args.compute_only else 'feasibility'}.json"
    )
    report: dict[str, object] = {
        "schema_version": "kalshiwx_pooled_cnn_feasibility_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "target": args.target,
    }
    try:
        if any(value < 1 for value in (
            args.batch_size, args.location_embedding_dim,
            args.normalization_samples_per_site, args.train_steps,
            args.evaluation_steps, args.torch_threads,
        )) or args.warmup_steps < 0:
            raise ValueError("benchmark counts and dimensions must be positive")
        if any(not 50 <= value <= 100 for value in args.projection_epochs):
            raise ValueError("projection epochs must be between 50 and 100")
        if not args.settlement_audit.exists():
            raise ValueError(f"settlement audit is missing: {args.settlement_audit}")
        if args.compute_only:
            return compute_only_benchmark(args, output, report)
        report["system"] = system_info(args.dataset_dir)
        load_started = time.perf_counter()
        prepared = prepare_pooled_target(args, args.target)
        initialization_seconds = time.perf_counter() - load_started
        sites = prepared["sites"]
        lanes = prepared["lanes"]
        train_masks = prepared["train_masks"]
        evaluation_masks = prepared["evaluation_masks"]
        blocks = prepared["active_blocks"]
        sampled = sampled_masks(
            train_masks, args.normalization_samples_per_site,
        )
        sampled_count = sum(int(mask.sum()) for mask in sampled)
        print(
            f"[benchmark] normalization sample: {sampled_count} rows "
            f"across {len(sites)} sites and {len(blocks)} blocks",
            flush=True,
        )
        normalization_started = time.perf_counter()
        normalization = fit_pooled_input_normalization(
            lanes, sampled, blocks,
        )
        normalization_seconds = time.perf_counter() - normalization_started
        print(
            f"[benchmark] normalization completed in {normalization_seconds:.2f}s",
            flush=True,
        )
        import torch

        torch.manual_seed(args.seed)
        torch.set_num_threads(args.torch_threads)
        device = device_for(args.device, torch)
        location_indices = tuple(range(len(sites)))
        train_dataset = PooledMultiArrayDataset(
            lanes, blocks, train_masks, location_indices,
        )
        evaluation_dataset = PooledMultiArrayDataset(
            lanes, blocks, evaluation_masks, location_indices,
        )
        patch_channels = {
            name: len(normalization.patches[name].channels) for name in blocks
        }
        model = MultiPatchFusionRegressor(
            base_features=train_dataset.base_features,
            patch_channels=patch_channels,
            temporal_width=args.temporal_width,
            patch_width=args.patch_width,
            fusion_width=args.fusion_width,
            dropout=args.dropout,
            location_count=len(sites),
            location_embedding_dim=args.location_embedding_dim,
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )

        def loader(dataset, shuffle):
            generator = torch.Generator().manual_seed(args.seed)
            return torch.utils.data.DataLoader(
                dataset, batch_size=args.batch_size, shuffle=shuffle,
                num_workers=0, pin_memory=device.type == "cuda",
                generator=generator,
            )

        def synchronize():
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        def forward(batch):
            base = batch["base"].to(device=device, dtype=torch.float32)
            patches = {
                name: batch["patches"][name].to(
                    device=device, dtype=torch.float32,
                )
                for name in blocks
            }
            masks = {
                name: batch["masks"][name].to(device=device, dtype=torch.bool)
                for name in blocks
            }
            locations = batch["location_index"].to(
                device=device, dtype=torch.long,
            )
            target = batch["target"].to(device=device, dtype=torch.float32)
            normalized = normalize_multi_torch_batch(
                base, patches, masks, normalization,
            )
            mean, log_scale = model(*normalized, locations)
            normalized_target = (
                target - normalization.target_mean
            ) / normalization.target_scale
            return mean, gaussian_nll(mean, log_scale, normalized_target), target

        def measured_steps(dataset, count, training):
            data = loader(dataset, training)
            iterator = iter(data)
            elapsed = []
            model.train(training)
            context = torch.enable_grad() if training else torch.no_grad()
            with context:
                for _ in range(count):
                    started = time.perf_counter()
                    try:
                        batch = next(iterator)
                    except StopIteration:
                        iterator = iter(data)
                        batch = next(iterator)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    mean, loss, target = forward(batch)
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                        optimizer.step()
                    else:
                        mean.detach().cpu().numpy()
                        target.detach().cpu().numpy()
                    synchronize()
                    elapsed.append(time.perf_counter() - started)
            return elapsed

        print(
            f"[benchmark] warmup={args.warmup_steps}, train={args.train_steps}, "
            f"evaluation={args.evaluation_steps} on {device}",
            flush=True,
        )
        if args.warmup_steps:
            measured_steps(train_dataset, args.warmup_steps, True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        train_times = measured_steps(train_dataset, args.train_steps, True)
        evaluation_times = measured_steps(
            evaluation_dataset, args.evaluation_steps, False,
        )
        workload = CnnWorkload(
            model_count=1,
            normalization_samples=len(train_dataset),
            training_batches_per_epoch=math.ceil(
                len(train_dataset) / args.batch_size,
            ),
            validation_batches_per_epoch=0,
            prediction_batches=math.ceil(
                len(evaluation_dataset) / args.batch_size,
            ),
        )
        projections = project_cnn_runtime(
            workload,
            dataset_initialization_seconds=initialization_seconds,
            normalization_seconds_per_sample=(
                normalization_seconds / sampled_count
            ),
            training_seconds_per_batch=statistics.median(train_times),
            evaluation_seconds_per_batch=statistics.median(evaluation_times),
            epoch_counts=tuple(args.projection_epochs),
        )
        report.update({
            "status": "completed",
            "sites": list(sites),
            "site_count": len(sites),
            "workload": workload.to_dict(),
            "active_blocks": list(blocks),
            "base_features": train_dataset.base_features,
            "max_base_time": train_dataset.max_time,
            "patch_channels": patch_channels,
            "model_parameters": int(sum(
                parameter.numel() for parameter in model.parameters()
            )),
            "device": {
                "selected": str(device),
                "torch_version": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count(),
            },
            "settings": {
                "batch_size": args.batch_size,
                "location_embedding_dim": args.location_embedding_dim,
                "normalization_samples_per_site": args.normalization_samples_per_site,
                "warmup_steps": args.warmup_steps,
                "train_steps": args.train_steps,
                "evaluation_steps": args.evaluation_steps,
            },
            "timings": {
                "initialization_seconds": initialization_seconds,
                "normalization_seconds": normalization_seconds,
                "normalization_seconds_per_sample": normalization_seconds / sampled_count,
                "training_batch_seconds": train_times,
                "training_median_seconds_per_batch": statistics.median(train_times),
                "evaluation_batch_seconds": evaluation_times,
                "evaluation_median_seconds_per_batch": statistics.median(evaluation_times),
            },
            "memory": {
                "process_peak_rss_bytes": peak_rss_bytes(),
                "cuda_peak_allocated_bytes": (
                    torch.cuda.max_memory_allocated(device)
                    if device.type == "cuda" else None
                ),
            },
            "projection": projections,
        })
        write_json_atomic(output, report)
        print(
            f"[benchmark] peak RSS={report['memory']['process_peak_rss_bytes'] / 1024**3:.2f} GiB",
            flush=True,
        )
        for epochs, projection in projections.items():
            print(
                f"[projection] {epochs} epochs: "
                f"{projection['total_hours']:.1f}h ({projection['total_days']:.1f}d)",
                flush=True,
            )
        print(f"[benchmark] report: {output}", flush=True)
        return 0
    except Exception as error:
        report["status"] = "failed"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        write_json_atomic(output, report)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
