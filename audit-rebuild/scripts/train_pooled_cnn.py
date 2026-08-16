#!/usr/bin/env python3
"""Train pooled all-site high/low CNNs with learned location embeddings."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import random

import numpy as np

from kalshiwx.locations import LOCATIONS, get_location
from kalshiwx.multi_patch_training import (
    MultiInputNormalization,
    PatchNormalization,
    normalize_multi_torch_batch,
    patch_block_names,
)
from kalshiwx.multi_spatial_model import MultiPatchFusionRegressor
from kalshiwx.pooled_cnn import (
    PooledMultiArrayDataset,
    TrainingLossEarlyStopper,
    attach_pooled_contiguous_cache,
    fit_pooled_input_normalization,
    load_pooled_lazy_datasets,
    retarget_pooled_input_normalization,
)
from kalshiwx.seasonality import append_seasonality
from kalshiwx.settlement_audit import conflict_dates_for
from kalshiwx.spatial_model import gaussian_nll


TRAINING_CHECKPOINT_SCHEMA_VERSION = "kalshiwx_pooled_cnn_training_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir", type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("artifacts/pooled-cnn-v1"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--refit-end", default="2024-12-31")
    parser.add_argument(
        "--target-transform",
        choices=("absolute_temperature", "baseline_residual"),
        default="absolute_temperature",
    )
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument(
        "--early-stop-patience", type=int, default=8,
        help="stop after this many epochs without meaningful training-NLL improvement; 0 disables",
    )
    parser.add_argument(
        "--early-stop-min-delta", type=float, default=1e-4,
        help="minimum training-NLL decrease that resets plateau patience",
    )
    parser.add_argument(
        "--early-stop-min-epochs", type=int, default=20,
        help="minimum completed epochs before plateau stopping is allowed",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--loader-workers", type=int, default=2,
        help="background DataLoader processes for patch reads; 0 disables",
    )
    parser.add_argument(
        "--prefetch-factor", type=int, default=2,
        help="batches prefetched per DataLoader worker",
    )
    parser.add_argument(
        "--contiguous-cache-dir", type=Path,
        help="optional packed sample-major patch cache root",
    )
    parser.add_argument("--temporal-width", type=int, default=32)
    parser.add_argument("--patch-width", type=int, default=32)
    parser.add_argument("--fusion-width", type=int, default=96)
    parser.add_argument("--location-embedding-dim", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--min-samples-per-site", type=int, default=30)
    parser.add_argument(
        "--settlement-audit", type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument("--exclude-date", action="append", default=[])
    parser.add_argument(
        "--normalization-source-dir",
        type=Path,
        help=(
            "completed pooled output root with matching input normalization; "
            "only target moments are refitted"
        ),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def write_torch_atomic(path: Path, payload: object, torch) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def normalization_from_dict(payload: object) -> MultiInputNormalization:
    if not isinstance(payload, dict) or not isinstance(payload.get("patches"), dict):
        raise ValueError("training checkpoint has invalid normalization")
    try:
        patches = {
            str(name): PatchNormalization(
                mean=np.asarray(spec["mean"], dtype=np.float64),
                scale=np.asarray(spec["scale"], dtype=np.float64),
                raw_channels=tuple(str(value) for value in spec["raw_channels"]),
                channels=tuple(str(value) for value in spec["channels"]),
            )
            for name, spec in payload["patches"].items()
        }
        return MultiInputNormalization(
            base_mean=np.asarray(payload["base_mean"], dtype=np.float64),
            base_scale=np.asarray(payload["base_scale"], dtype=np.float64),
            base_observed=np.asarray(payload["base_observed"], dtype=bool),
            target_mean=float(payload["target_mean"]),
            target_scale=float(payload["target_scale"]),
            patches=patches,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("training checkpoint has invalid normalization") from error


def training_identity(args, target: str, sites, blocks) -> dict[str, object]:
    return {
        "target": target,
        "sites": list(sites),
        "dataset_dir": str(args.dataset_dir.resolve()),
        "target_transform": args.target_transform,
        "refit_end": args.refit_end,
        "patch_blocks": list(blocks),
        "excluded_dates": sorted(set(args.exclude_date)),
        "settlement_audit": str(args.settlement_audit.resolve()),
        "seed": args.seed,
        "epochs": args.epochs,
        "model": {
            "temporal_width": args.temporal_width,
            "patch_width": args.patch_width,
            "fusion_width": args.fusion_width,
            "dropout": args.dropout,
            "location_embedding_dim": args.location_embedding_dim,
        },
        "optimizer": {
            "name": "AdamW",
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "early_stopping": {
            "patience": args.early_stop_patience,
            "min_delta": args.early_stop_min_delta,
            "min_epochs": args.early_stop_min_epochs,
        },
    }


def load_training_checkpoint(path: Path, identity: dict[str, object], torch):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"could not load training checkpoint {path}: {error}") from error
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != TRAINING_CHECKPOINT_SCHEMA_VERSION
    ):
        raise ValueError(f"unsupported training checkpoint: {path}")
    if payload.get("training_identity") != identity:
        raise ValueError(
            f"training checkpoint settings differ from this run: {path}; "
            "use --force to start over"
        )
    completed_epoch = payload.get("completed_epoch")
    if (
        not isinstance(completed_epoch, int)
        or isinstance(completed_epoch, bool)
        or completed_epoch < 0
        or completed_epoch > identity["epochs"]
    ):
        raise ValueError(f"training checkpoint has invalid completed_epoch: {path}")
    normalization_from_dict(payload.get("normalization"))
    return payload


def load_retargeted_normalization(
    path: Path,
    *,
    target: str,
    sites,
    blocks,
    refit_end: str,
    base_features: int,
    lanes,
    train_masks,
    torch,
) -> MultiInputNormalization:
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"could not load normalization source {path}: {error}") from error
    if (
        not isinstance(payload, dict)
        or payload.get("target_kind") != target
        or payload.get("site_order") != list(sites)
        or payload.get("patch_block_names") != list(blocks)
        or payload.get("refit_end") != refit_end
    ):
        raise ValueError(f"normalization source identity mismatch: {path}")
    normalization = normalization_from_dict(payload.get("normalization"))
    if (
        normalization.base_mean.shape != (base_features,)
        or tuple(normalization.patches) != tuple(blocks)
    ):
        raise ValueError(f"normalization source schema mismatch: {path}")
    for name in blocks:
        expected = tuple(str(value) for value in lanes[0][f"{name}_channels"])
        if normalization.patches[name].raw_channels != expected:
            raise ValueError(f"normalization source channels differ for {name}: {path}")
    return retarget_pooled_input_normalization(
        normalization, lanes, train_masks,
    )


def move_optimizer_state(optimizer, device) -> None:
    for state in optimizer.state.values():
        for name, value in state.items():
            if hasattr(value, "to"):
                state[name] = value.to(device)


def device_for(value: str, torch):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return result


def data_loader_kwargs(args, device) -> dict[str, object]:
    """Build bounded-memory loader settings for large lazy patch batches."""

    options: dict[str, object] = {
        "num_workers": args.loader_workers,
        "pin_memory": device.type == "cuda",
    }
    if args.loader_workers:
        options.update({
            "persistent_workers": True,
            "prefetch_factor": args.prefetch_factor,
        })
    return options


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean(np.square(
        np.asarray(actual, dtype=np.float64)
        - np.asarray(predicted, dtype=np.float64)
    ))))


def date_bounds(values) -> tuple[str, str]:
    dates = [str(value) for value in values]
    if not dates:
        raise ValueError("evaluation dates are empty")
    return min(dates), max(dates)


def probabilistic_scores(actual, mean, sigma) -> dict[str, float]:
    from scipy.special import ndtr

    actual = np.asarray(actual, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)
    z = (actual - mean) / sigma
    nll = 0.5 * np.log(2.0 * math.pi * sigma * sigma) + 0.5 * z * z
    density = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    crps = sigma * (
        z * (2.0 * ndtr(z) - 1.0)
        + 2.0 * density
        - 1.0 / math.sqrt(math.pi)
    )
    return {
        "gaussian_nll": float(nll.mean()),
        "gaussian_crps_f": float(crps.mean()),
    }


def prepare_pooled_target(args, target: str):
    sites = tuple(args.location or LOCATIONS)
    paths = [
        args.dataset_dir / f"{site}_{target}_patch_fusion_v1.npz"
        for site in sites
    ]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise ValueError(f"prepared dataset is missing: {missing[0]}")
    print(f"[pooled] loading {len(paths)} {target} datasets", flush=True)
    lanes = load_pooled_lazy_datasets(paths)
    train_masks, evaluation_masks = [], []
    required_blocks = None
    for site, arrays in zip(sites, lanes, strict=True):
        if str(arrays["site"]) != site or str(arrays["target_kind"]) != target:
            raise ValueError(f"pooled dataset identity mismatch for {site}/{target}")
        location = get_location(site)
        arrays["base_sequence"], seasonality_names = append_seasonality(
            arrays["base_sequence"], arrays["dates"],
            latitude=location.latitude, longitude=location.longitude,
            mode="solar", timestamps=arrays.get("decision_times"),
        )
        blocks = patch_block_names(arrays)
        required = tuple(
            name for name in blocks if name.startswith("nbm_core_co_surface")
        ) or blocks
        if required_blocks is None:
            required_blocks = required
        elif required != required_blocks:
            raise ValueError("pooled required patch blocks differ by site")
        eligible = np.logical_and.reduce([
            np.asarray(arrays[f"{name}_present"], dtype=bool)
            for name in required
        ])
        excluded = set(args.exclude_date)
        excluded.update(conflict_dates_for(args.settlement_audit, site, target))
        dates = np.asarray(arrays["dates"], dtype=str)
        if excluded:
            eligible &= ~np.isin(dates, sorted(excluded))
        train = eligible & (dates <= args.refit_end)
        evaluation = eligible & (dates > args.refit_end)
        counts = (int(train.sum()), int(evaluation.sum()))
        if min(counts) < args.min_samples_per_site:
            raise ValueError(
                f"insufficient pooled coverage for {site}/{target}: "
                f"train={counts[0]}, evaluation={counts[1]}"
            )
        arrays["actual_target"] = np.asarray(arrays["target"], dtype=np.float32)
        if args.target_transform == "baseline_residual":
            arrays["target"] = (
                arrays["actual_target"]
                - np.asarray(arrays["baseline"], dtype=np.float32)
            )
        train_masks.append(train)
        evaluation_masks.append(evaluation)
    assert required_blocks is not None
    common_blocks = patch_block_names(lanes[0])
    active_blocks = tuple(
        name for name in common_blocks
        if any(
            np.any(np.asarray(arrays[f"{name}_present"], dtype=bool) & train)
            for arrays, train in zip(lanes, train_masks, strict=True)
        )
    )
    contiguous_cache = None
    if args.contiguous_cache_dir is not None:
        contiguous_cache = attach_pooled_contiguous_cache(
            lanes, active_blocks, args.contiguous_cache_dir,
        )
    return {
        "sites": sites,
        "lanes": lanes,
        "train_masks": train_masks,
        "evaluation_masks": evaluation_masks,
        "active_blocks": active_blocks,
        "required_blocks": required_blocks,
        "seasonality_features": seasonality_names,
        "contiguous_cache": contiguous_cache,
    }


def write_predictions(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "site", "date", "actual_f", "ensemble_mean",
            "pooled_cnn", "pooled_cnn_sigma_f",
        ))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def train_target(args, target: str) -> dict[str, object]:
    import torch

    sites = tuple(args.location or LOCATIONS)
    output = args.output_dir / target
    metrics_path = output / "metrics.json"
    if metrics_path.exists() and not args.force:
        try:
            existing = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = None
        if (
            isinstance(existing, dict)
            and existing.get("epochs") == args.epochs
            and existing.get("refit_end") == args.refit_end
            and existing.get("sites") == list(sites)
            and existing.get("target_transform") == args.target_transform
            and existing.get("model_config", {}) == {
                "temporal_width": args.temporal_width,
                "patch_width": args.patch_width,
                "fusion_width": args.fusion_width,
                "dropout": args.dropout,
                "location_embedding_dim": args.location_embedding_dim,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay,
            }
            and existing.get("early_stopping", {}) == {
                "monitor": "training_gaussian_nll",
                "patience": args.early_stop_patience,
                "min_delta": args.early_stop_min_delta,
                "min_epochs": args.early_stop_min_epochs,
                "uses_post_2024_data": False,
            }
        ):
            print(f"[skip] completed pooled {target}: {metrics_path}", flush=True)
            return existing
        raise ValueError(
            f"pooled output already exists with different settings: {metrics_path}; "
            "choose another --output-dir or use --force"
        )
    prepared = prepare_pooled_target(args, target)
    lanes = prepared["lanes"]
    train_masks = prepared["train_masks"]
    evaluation_masks = prepared["evaluation_masks"]
    blocks = prepared["active_blocks"]
    output.mkdir(parents=True, exist_ok=True)
    device = device_for(args.device, torch)
    if device.type == "cuda":
        device = torch.device("cuda", device.index or 0)
        device_description = torch.cuda.get_device_name(device)
    else:
        device_description = "CPU"
    print(f"[device] pooled {target}: {device} ({device_description})", flush=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.torch_threads))
    location_indices = tuple(range(len(sites)))
    train_dataset = PooledMultiArrayDataset(
        lanes, blocks, train_masks, location_indices,
    )
    evaluation_dataset = PooledMultiArrayDataset(
        lanes, blocks, evaluation_masks, location_indices,
    )
    checkpoint_path = output / f"pooled_{target}_training_checkpoint.pt"
    identity = training_identity(args, target, sites, blocks)
    resume = None
    normalization_source = None
    if checkpoint_path.exists() and not args.force:
        resume = load_training_checkpoint(checkpoint_path, identity, torch)
        normalization = normalization_from_dict(resume["normalization"])
        normalization_source = resume.get("normalization_source")
        print(
            f"[resume] pooled {target}: {checkpoint_path} "
            f"after epoch {resume['completed_epoch']}",
            flush=True,
        )
    elif args.normalization_source_dir is not None:
        source_path = (
            args.normalization_source_dir / target / f"pooled_{target}_cnn.pt"
        )
        normalization = load_retargeted_normalization(
            source_path,
            target=target,
            sites=sites,
            blocks=blocks,
            refit_end=args.refit_end,
            base_features=train_dataset.base_features,
            lanes=lanes,
            train_masks=train_masks,
            torch=torch,
        )
        normalization_source = str(source_path)
        print(
            f"[pooled] reused input normalization from {source_path}; "
            f"refit target moments on {sum(int(mask.sum()) for mask in train_masks)} rows",
            flush=True,
        )
    else:
        print(
            f"[pooled] fitting normalization on "
            f"{sum(int(mask.sum()) for mask in train_masks)} rows",
            flush=True,
        )
        normalization = fit_pooled_input_normalization(
            lanes, train_masks, blocks,
        )
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = data_loader_kwargs(args, device)
    print(
        f"[loader] pooled {target}: workers={args.loader_workers} "
        f"prefetch={args.prefetch_factor if args.loader_workers else 0} "
        f"pin_memory={loader_kwargs['pin_memory']}",
        flush=True,
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        generator=generator, **loader_kwargs,
    )
    evaluation_loader = torch.utils.data.DataLoader(
        evaluation_dataset, batch_size=args.batch_size, shuffle=False,
        **loader_kwargs,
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
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
    )

    def forward(batch, with_target=True):
        base = batch["base"].to(
            device=device, dtype=torch.float32, non_blocking=True,
        )
        patches = {
            name: batch["patches"][name].to(
                device=device, dtype=torch.float32, non_blocking=True,
            )
            for name in blocks
        }
        masks = {
            name: batch["masks"][name].to(
                device=device, dtype=torch.bool, non_blocking=True,
            )
            for name in blocks
        }
        location = batch["location_index"].to(
            device=device, dtype=torch.long, non_blocking=True,
        )
        prepared_batch = normalize_multi_torch_batch(
            base, patches, masks, normalization,
        )
        mean, log_scale = model(*prepared_batch, location)
        if not with_target:
            return mean, log_scale, None
        target_values = batch["target"].to(
            device=device, dtype=torch.float32, non_blocking=True,
        )
        normalized_target = (
            target_values - normalization.target_mean
        ) / normalization.target_scale
        return mean, log_scale, gaussian_nll(
            mean, log_scale, normalized_target,
        )

    stopper = TrainingLossEarlyStopper(
        patience=args.early_stop_patience,
        min_delta=args.early_stop_min_delta,
        min_epochs=args.early_stop_min_epochs,
    )
    epoch_losses = []
    best_state = None
    early_stopped = False
    first_epoch = 1
    resume_should_stop = False
    if resume is not None:
        model.load_state_dict(resume["model_state_dict"])
        optimizer.load_state_dict(resume["optimizer_state_dict"])
        move_optimizer_state(optimizer, device)
        epoch_losses = [float(value) for value in resume["epoch_train_nll"]]
        best_state = resume.get("best_model_state_dict")
        stopper.best_loss = float(resume["early_stopper"]["best_loss"])
        stopper.best_epoch = int(resume["early_stopper"]["best_epoch"])
        stopper.stale_epochs = int(resume["early_stopper"]["stale_epochs"])
        generator.set_state(resume["data_loader_rng_state"])
        torch.set_rng_state(resume["torch_rng_state"])
        if device.type == "cuda" and resume.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(resume["cuda_rng_state_all"])
        first_epoch = int(resume["completed_epoch"]) + 1
        resume_should_stop = bool(resume.get("early_stopped", False))

    def save_training_state(completed_epoch: int, should_stop: bool) -> None:
        write_torch_atomic(checkpoint_path, {
            "schema_version": TRAINING_CHECKPOINT_SCHEMA_VERSION,
            "training_identity": identity,
            "completed_epoch": completed_epoch,
            "model_state_dict": {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            },
            "optimizer_state_dict": optimizer.state_dict(),
            "best_model_state_dict": best_state,
            "normalization": normalization.to_dict(),
            "normalization_source": normalization_source,
            "epoch_train_nll": epoch_losses,
            "early_stopper": {
                "best_loss": stopper.best_loss,
                "best_epoch": stopper.best_epoch,
                "stale_epochs": stopper.stale_epochs,
            },
            "early_stopped": should_stop,
            "data_loader_rng_state": generator.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": (
                torch.cuda.get_rng_state_all() if device.type == "cuda" else None
            ),
        }, torch)

    if resume is None:
        save_training_state(0, False)
        print(f"[checkpoint] pooled {target}: initialized {checkpoint_path}", flush=True)
    for epoch in range(first_epoch, args.epochs + 1):
        if resume_should_stop:
            early_stopped = True
            break
        model.train()
        loss_total = 0.0
        loss_rows = 0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            _mean, _log_scale, loss = forward(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batch_rows = int(batch["target"].shape[0])
            loss_total += float(loss.detach().cpu()) * batch_rows
            loss_rows += batch_rows
        epoch_loss = loss_total / loss_rows
        epoch_losses.append(epoch_loss)
        improved, should_stop = stopper.update(epoch, epoch_loss)
        if stopper.enabled and improved:
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        print(
            f"pooled {target} epoch {epoch:03d}/{args.epochs:03d}: "
            f"train_nll={epoch_loss:.5f} "
            f"plateau={stopper.stale_epochs}/{stopper.patience}",
            flush=True,
        )
        save_training_state(epoch, should_stop)
        if should_stop:
            early_stopped = True
            print(
                f"[early-stop] pooled {target}: training NLL did not improve "
                f"by {stopper.min_delta:g} for {stopper.patience} epochs; "
                f"restoring epoch {stopper.best_epoch}",
                flush=True,
            )
            break
    if stopper.enabled:
        assert best_state is not None
        model.load_state_dict(best_state)
    completed_epochs = len(epoch_losses)

    means, sigmas, lane_indices, row_indices = [], [], [], []
    model.eval()
    with torch.no_grad():
        for batch in evaluation_loader:
            mean, log_scale, _loss = forward(batch, with_target=False)
            means.append(
                mean.cpu().numpy() * normalization.target_scale
                + normalization.target_mean
            )
            sigmas.append(
                np.exp(log_scale.cpu().numpy()) * normalization.target_scale
            )
            lane_indices.extend(int(value) for value in batch["lane_index"])
            row_indices.extend(int(value) for value in batch["row_index"])
    mean = np.concatenate(means).astype(np.float32)
    sigma = np.concatenate(sigmas).astype(np.float32)
    rows = []
    actual, baseline, dates, row_sites = [], [], [], []
    for position, (lane_index, row_index) in enumerate(
        zip(lane_indices, row_indices, strict=True),
    ):
        arrays = lanes[lane_index]
        value = float(np.asarray(arrays["actual_target"])[row_index])
        base_value = float(np.asarray(arrays["baseline"])[row_index])
        prediction = float(mean[position])
        if args.target_transform == "baseline_residual":
            prediction += base_value
            mean[position] = prediction
        site = sites[lane_index]
        day = str(np.asarray(arrays["dates"])[row_index])
        actual.append(value)
        baseline.append(base_value)
        dates.append(day)
        row_sites.append(site)
        rows.append({
            "site": site,
            "date": day,
            "actual_f": value,
            "ensemble_mean": base_value,
            "pooled_cnn": prediction,
            "pooled_cnn_sigma_f": float(sigma[position]),
        })
    actual = np.asarray(actual, dtype=np.float32)
    baseline = np.asarray(baseline, dtype=np.float32)
    dates_array = np.asarray(dates, dtype=str)
    sites_array = np.asarray(row_sites, dtype=str)
    baseline_rmse = rmse(actual, baseline)
    pooled_rmse = rmse(actual, mean)
    evaluation_start, evaluation_end = date_bounds(dates_array)

    def scores(selection):
        base_score = rmse(actual[selection], baseline[selection])
        model_score = rmse(actual[selection], mean[selection])
        return {
            "samples": int(np.asarray(selection).sum()),
            "ensemble_rmse_f": base_score,
            "pooled_cnn_rmse_f": model_score,
            "skill_vs_ensemble_rmse": 1.0 - model_score / base_score,
            **probabilistic_scores(
                actual[selection], mean[selection], sigma[selection],
            ),
        }

    by_year = {
        year: scores(np.char.startswith(dates_array, year))
        for year in sorted({value[:4] for value in dates_array})
    }
    by_site = {
        site: scores(sites_array == site) for site in sites
    }
    checkpoint = output / f"pooled_{target}_cnn.pt"
    torch.save({
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
        "model_config": {
            "base_features": train_dataset.base_features,
            "patch_channels": patch_channels,
            "temporal_width": args.temporal_width,
            "patch_width": args.patch_width,
            "fusion_width": args.fusion_width,
            "dropout": args.dropout,
            "location_count": len(sites),
            "location_embedding_dim": args.location_embedding_dim,
        },
        "site_order": list(sites),
        "normalization": normalization.to_dict(),
        "normalization_source": normalization_source,
        "patch_block_names": list(blocks),
        "target_kind": target,
        "target_transform": args.target_transform,
        "epochs": args.epochs,
        "completed_epochs": completed_epochs,
        "early_stopped": early_stopped,
        "best_training_loss_epoch": stopper.best_epoch,
        "best_training_nll": stopper.best_loss,
        "early_stopping": {
            "monitor": "training_gaussian_nll",
            "patience": stopper.patience,
            "min_delta": stopper.min_delta,
            "min_epochs": stopper.min_epochs,
            "uses_post_2024_data": False,
        },
        "refit_end": args.refit_end,
    }, checkpoint)
    write_predictions(output / "test_predictions.csv", rows)
    result = {
        "model": "pooled_multi_patch_cnn_with_location_embedding",
        "target": target,
        "target_transform": args.target_transform,
        "sites": list(sites),
        "site_order_is_embedding_index": True,
        "epochs": args.epochs,
        "completed_epochs": completed_epochs,
        "early_stopped": early_stopped,
        "best_training_loss_epoch": stopper.best_epoch,
        "best_training_nll": stopper.best_loss,
        "early_stopping": {
            "monitor": "training_gaussian_nll",
            "patience": stopper.patience,
            "min_delta": stopper.min_delta,
            "min_epochs": stopper.min_epochs,
            "uses_post_2024_data": False,
        },
        "refit_end": args.refit_end,
        "evaluation_start": evaluation_start,
        "evaluation_end": evaluation_end,
        "training_rows": len(train_dataset),
        "evaluation_rows": len(evaluation_dataset),
        "active_patch_blocks": list(blocks),
        "required_blocks": list(prepared["required_blocks"]),
        "seasonality_features": list(prepared["seasonality_features"]),
        "normalization_source": normalization_source,
        "model_parameters": int(sum(value.numel() for value in model.parameters())),
        "model_config": {
            "temporal_width": args.temporal_width,
            "patch_width": args.patch_width,
            "fusion_width": args.fusion_width,
            "dropout": args.dropout,
            "location_embedding_dim": args.location_embedding_dim,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
        },
        "epoch_train_nll": epoch_losses,
        "metrics": {
            "samples": len(actual),
            "ensemble_rmse_f": baseline_rmse,
            "pooled_cnn_rmse_f": pooled_rmse,
            "skill_vs_ensemble_rmse": 1.0 - pooled_rmse / baseline_rmse,
            **probabilistic_scores(actual, mean, sigma),
        },
        "evaluation_by_year": by_year,
        "evaluation_by_site": by_site,
        "model_file": str(checkpoint),
        "prediction_file": str(output / "test_predictions.csv"),
        "device": str(device),
        "data_loader": {
            "workers": args.loader_workers,
            "prefetch_factor": args.prefetch_factor if args.loader_workers else 0,
            "pin_memory": bool(loader_kwargs["pin_memory"]),
        },
        "contiguous_cache": prepared["contiguous_cache"],
    }
    write_json_atomic(metrics_path, result)
    checkpoint_path.unlink(missing_ok=True)
    return result


def main() -> int:
    args = parse_args()
    if not 50 <= args.epochs <= 100:
        raise SystemExit("--epochs must be between 50 and 100")
    if args.refit_end > "2024-12-31":
        raise SystemExit("--refit-end must not extend beyond 2024-12-31")
    if args.batch_size < 1 or args.location_embedding_dim < 1:
        raise SystemExit("positive batch size and location embedding dimension required")
    if args.loader_workers < 0:
        raise SystemExit("--loader-workers must be nonnegative")
    if args.prefetch_factor < 1:
        raise SystemExit("--prefetch-factor must be positive")
    if args.early_stop_min_epochs > args.epochs:
        raise SystemExit("--early-stop-min-epochs must not exceed --epochs")
    try:
        TrainingLossEarlyStopper(
            patience=args.early_stop_patience,
            min_delta=args.early_stop_min_delta,
            min_epochs=args.early_stop_min_epochs,
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if not args.settlement_audit.exists():
        raise SystemExit(f"settlement audit is missing: {args.settlement_audit}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    targets = ("high", "low") if args.target == "both" else (args.target,)
    results = []
    for target in targets:
        results.append(train_target(args, target))
        gc.collect()
    write_json_atomic(args.output_dir / "metrics.json", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
