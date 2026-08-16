#!/usr/bin/env python3
"""Train and tune XGBoost/CNN models using every joined spatial feature block."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import random

import numpy as np

from kalshiwx.locations import get_location
from kalshiwx.final_cnn import load_final_cnn_selection, final_refit_splits
from kalshiwx.multi_patch_dataset import load_multi_patch_dataset
from kalshiwx.multi_patch_training import (
    fit_multi_input_normalization, normalize_multi_torch_batch, patch_block_names,
)
from kalshiwx.multi_spatial_model import MultiPatchFusionRegressor
from kalshiwx.pooled_cnn import attach_pooled_contiguous_cache
from kalshiwx.patch_training import chronological_splits, transform_patch_channels_numpy, transformed_patch_channel_names
from kalshiwx.seasonality import SEASONALITY_MODES, append_seasonality
from kalshiwx.settlement_audit import conflict_dates_for
from kalshiwx.spatial_model import gaussian_nll, patch_summary_features


def write_json_atomic(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--high-dataset", type=Path, default=Path("artifacts/chicago-patch-fusion/chicago_high_patch_fusion_v2.npz"))
    parser.add_argument("--low-dataset", type=Path, default=Path("artifacts/chicago-patch-fusion/chicago_low_patch_fusion_v2.npz"))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/chicago-all-patch-model-v2"))
    parser.add_argument("--model", action="append", choices=("xgboost_summary", "cnn"))
    parser.add_argument(
        "--target-transform",
        choices=("absolute_temperature", "baseline_residual"),
        default="absolute_temperature",
    )
    parser.add_argument("--required-block", action="append", help="Block required for sample eligibility; default is NBM core")
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--validation-end", default="2024-12-31")
    parser.add_argument(
        "--settlement-audit",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
        help="audit whose conflicted local-label dates are excluded from every split",
    )
    parser.add_argument(
        "--exclude-date",
        action="append",
        default=[],
        help="additional YYYY-MM-DD date to exclude (repeatable)",
    )
    parser.add_argument("--seasonality-encoder", choices=SEASONALITY_MODES, default="solar")
    parser.add_argument("--min-samples-per-split", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--summary-chunk-size", type=int, default=8)
    parser.add_argument("--xgb-tune-trials", type=int, default=0)
    parser.add_argument("--cnn-tune-trials", type=int, default=0)
    parser.add_argument(
        "--final-refit",
        action="store_true",
        help=(
            "fit one frozen CNN on all eligible rows through --refit-end and "
            "evaluate only later rows; requires --model cnn and --final-cnn-selection"
        ),
    )
    parser.add_argument(
        "--refit-end",
        default="2024-12-31",
        help="last training date in --final-refit mode",
    )
    parser.add_argument(
        "--final-cnn-selection",
        type=Path,
        help="pre-2025 frozen CNN parameter/epoch selection JSON",
    )
    parser.add_argument("--xgb-trees", type=int, default=700)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=8)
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
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=8)
    return parser.parse_args()


def load_arrays(path: Path, expected_kind: str) -> dict[str, np.ndarray]:
    arrays = load_multi_patch_dataset(path)
    if str(arrays.get("target_kind", "")) != expected_kind:
        raise ValueError(f"{path} does not contain {expected_kind!r} targets")
    blocks = patch_block_names(arrays)
    if not blocks:
        raise ValueError("dataset has no patch blocks")
    count = len(arrays["dates"])
    for name in blocks:
        for key in (name, f"{name}_mask", f"{name}_present", f"{name}_channels"):
            if key not in arrays:
                raise ValueError(f"dataset is missing {key}")
        if len(arrays[name]) != count or arrays[name].shape != arrays[f"{name}_mask"].shape:
            raise ValueError(f"invalid tensor or mask for patch block {name}")
    return arrays


def rmse(actual, predicted) -> float:
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def probabilistic_scores(actual, mean, sigma) -> dict[str, float]:
    from scipy.special import ndtr

    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-4)
    actual, mean = np.asarray(actual, dtype=np.float64), np.asarray(mean, dtype=np.float64)
    z = (actual - mean) / sigma
    nll = 0.5 * np.log(2.0 * math.pi * sigma * sigma) + 0.5 * z * z
    density = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    crps = sigma * (z * (2.0 * ndtr(z) - 1.0) + 2.0 * density - 1.0 / math.sqrt(math.pi))
    return {"gaussian_nll": float(nll.mean()), "gaussian_crps_f": float(crps.mean())}


def final_evaluation_by_year(dates, actual, baseline, mean, sigma):
    dates = np.asarray(dates, dtype=str)
    actual = np.asarray(actual)
    baseline = np.asarray(baseline)
    mean = np.asarray(mean)
    sigma = np.asarray(sigma)
    if not all(len(value) == len(dates) for value in (actual, baseline, mean, sigma)):
        raise ValueError("yearly evaluation arrays must have matching lengths")
    result = {}
    for year in sorted({value[:4] for value in dates}):
        selected = np.char.startswith(dates, year)
        baseline_score = rmse(actual[selected], baseline[selected])
        cnn_score = rmse(actual[selected], mean[selected])
        result[year] = {
            "samples": int(selected.sum()),
            "ensemble_rmse_f": baseline_score,
            "cnn_rmse_f": cnn_score,
            "skill_vs_ensemble_rmse": 1.0 - cnn_score / baseline_score,
            **probabilistic_scores(
                actual[selected], mean[selected], sigma[selected],
            ),
        }
    return result


def summarize_block(arrays, name: str, chunk_size: int):
    values, masks = arrays[name], arrays[f"{name}_mask"]
    channels = tuple(str(value) for value in arrays[f"{name}_channels"])
    output = None
    names = None
    for start in range(0, len(values), chunk_size):
        end = min(len(values), start + chunk_size)
        if hasattr(values, "read_pair"):
            raw_values, raw_masks = values.read_pair(slice(start, end))
        else:
            raw_values, raw_masks = values[start:end], masks[start:end]
        transformed, transformed_mask = transform_patch_channels_numpy(
            raw_values, raw_masks, channels,
        )
        block, block_names = patch_summary_features(
            transformed, transformed_mask, prefix=name,
            channel_names=transformed_patch_channel_names(channels),
        )
        if output is None:
            output = np.empty((len(values), block.shape[1]), dtype=np.float32)
            names = block_names
        output[start:end] = block.astype(np.float32, copy=False)
        print(f"{name} summary progress: {end}/{len(values)}", flush=True)
    return output, names


def xgb_configurations(args, rng: random.Random) -> list[dict[str, object]]:
    base = {
        "n_estimators": args.xgb_trees, "max_depth": 4, "learning_rate": 0.03,
        "min_child_weight": 1, "subsample": 0.8, "colsample_bytree": 0.8,
        "reg_alpha": 0.0, "reg_lambda": 1.0,
    }
    result = [base]
    for _ in range(args.xgb_tune_trials):
        result.append({
            "n_estimators": rng.choice((400, 700, 1000, 1400)),
            "max_depth": rng.choice((3, 4, 5, 6)),
            "learning_rate": rng.choice((0.015, 0.03, 0.05, 0.08)),
            "min_child_weight": rng.choice((1, 3, 6, 10)),
            "subsample": rng.choice((0.65, 0.8, 0.9, 1.0)),
            "colsample_bytree": rng.choice((0.55, 0.7, 0.85, 1.0)),
            "reg_alpha": rng.choice((0.0, 0.1, 0.5, 1.0)),
            "reg_lambda": rng.choice((1.0, 3.0, 10.0, 30.0)),
        })
    return result


def train_xgboost(arrays, active_blocks, train, validation, test, args, output):
    blocks = active_blocks
    from joblib import dump
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from xgboost import XGBRegressor

    matrices = [arrays["base_sequence"].reshape(len(arrays["dates"]), -1)]
    feature_names = []
    for name in blocks:
        matrix, names = summarize_block(arrays, name, args.summary_chunk_size)
        matrices.append(matrix)
        feature_names.extend(names)
    matrices.append(np.column_stack([arrays[f"{name}_present"] for name in blocks]).astype(np.float32))
    features = np.concatenate(matrices, axis=1)
    trials = []
    best = None
    for index, config in enumerate(xgb_configurations(args, random.Random(args.seed))):
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            XGBRegressor(
                **config, objective="reg:squarederror", n_jobs=-1,
                random_state=args.seed,
            ),
        )
        model.fit(features[train], arrays["target"][train])
        prediction = model.predict(features[validation])
        score = rmse(arrays["target"][validation], prediction)
        trials.append({"trial": index, "validation_rmse_f": score, "parameters": config})
        print(f"xgboost trial {index}: validation_rmse={score:.4f} F {config}", flush=True)
        if best is None or score < best[0]:
            best = (score, config, model, np.asarray(prediction, dtype=np.float32))
    assert best is not None
    combined = train | validation
    final = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        XGBRegressor(**best[1], objective="reg:squarederror", n_jobs=-1, random_state=args.seed),
    )
    final.fit(features[combined], arrays["target"][combined])
    dump(final, output / "xgboost_all_patches.joblib")
    return {
        "validation": best[3], "test": np.asarray(final.predict(features[test]), dtype=np.float32),
    }, {
        "model_file": str(output / "xgboost_all_patches.joblib"),
        "feature_count": int(features.shape[1]), "patch_summary_feature_count": len(feature_names),
        "best_parameters": best[1], "trials": trials,
        "test_refit_includes_validation": True,
    }


class MultiArrayDataset:
    def __init__(self, arrays, blocks, selection):
        self.arrays, self.blocks = arrays, tuple(blocks)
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
            "patches": patches, "masks": masks,
            "target": self.arrays["target"][index], "index": index,
        }

    def __getitems__(self, items):
        indices = np.asarray(
            [int(self.indices[int(item)]) for item in items], dtype=np.int64,
        )
        patches, masks = {}, {}
        for name in self.blocks:
            values = self.arrays[name]
            if hasattr(values, "read_pair"):
                patches[name], masks[name] = values.read_pair(indices)
            else:
                patches[name] = values[indices]
                masks[name] = self.arrays[f"{name}_mask"][indices]
        return [
            {
                "base": self.arrays["base_sequence"][index],
                "patches": {
                    name: patches[name][position] for name in self.blocks
                },
                "masks": {
                    name: masks[name][position] for name in self.blocks
                },
                "target": self.arrays["target"][index],
                "index": int(index),
            }
            for position, index in enumerate(indices)
        ]


def device_for(value, torch):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = torch.device(value)
    if result.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return result


def data_loader_kwargs(args, device) -> dict[str, object]:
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


def cnn_configurations(args, rng: random.Random):
    base = {
        "temporal_width": 32, "patch_width": 32, "fusion_width": 96,
        "dropout": 0.1, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "batch_size": args.batch_size,
    }
    result = [base]
    for _ in range(args.cnn_tune_trials):
        result.append({
            "temporal_width": rng.choice((16, 24, 32, 48, 64)),
            "patch_width": rng.choice((16, 24, 32, 48)),
            "fusion_width": rng.choice((64, 96, 128, 192)),
            "dropout": rng.choice((0.0, 0.05, 0.1, 0.2, 0.3)),
            "learning_rate": rng.choice((3e-4, 7e-4, 1e-3, 2e-3)),
            "weight_decay": rng.choice((1e-6, 1e-5, 1e-4, 5e-4)),
            "batch_size": rng.choice((2, 4, 8)),
        })
    return result


def train_cnn(arrays, active_blocks, train, validation, test, args, output):
    blocks = active_blocks
    import torch

    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.torch_threads))
    device = device_for(args.device, torch)
    loader_options = data_loader_kwargs(args, device)
    print(
        f"[loader] workers={args.loader_workers} "
        f"prefetch={args.prefetch_factor if args.loader_workers else 0} "
        f"pin_memory={loader_options['pin_memory']}",
        flush=True,
    )
    normalization = fit_multi_input_normalization(arrays, train, blocks)
    patch_channels = {name: len(normalization.patches[name].channels) for name in blocks}

    def loader(selection, batch_size, shuffle):
        generator = torch.Generator().manual_seed(args.seed)
        return torch.utils.data.DataLoader(
            MultiArrayDataset(arrays, blocks, selection), batch_size=batch_size,
            shuffle=shuffle, generator=generator, **loader_options,
        )

    def run_trial(config, trial_index):
        torch.manual_seed(args.seed + trial_index)
        model = MultiPatchFusionRegressor(
            base_features=arrays["base_sequence"].shape[2], patch_channels=patch_channels,
            temporal_width=config["temporal_width"], patch_width=config["patch_width"],
            fusion_width=config["fusion_width"], dropout=config["dropout"],
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"],
        )
        train_loader = loader(train, config["batch_size"], True)
        validation_loader = loader(validation, config["batch_size"], False)

        def forward(batch):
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
            target = batch["target"].to(
                device=device, dtype=torch.float32, non_blocking=True,
            )
            prepared = normalize_multi_torch_batch(base, patches, masks, normalization)
            mean, log_scale = model(*prepared)
            normalized_target = (target - normalization.target_mean) / normalization.target_scale
            return mean, log_scale, gaussian_nll(mean, log_scale, normalized_target), target

        best_state, best_rmse, best_epoch, stale = None, float("inf"), 0, 0
        for epoch in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                _mean, _scale, loss, _target = forward(batch)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            model.eval()
            means, targets = [], []
            with torch.no_grad():
                for batch in validation_loader:
                    mean, _scale, _loss, target = forward(batch)
                    means.append(mean.cpu().numpy() * normalization.target_scale + normalization.target_mean)
                    targets.append(target.cpu().numpy())
            score = rmse(np.concatenate(targets), np.concatenate(means))
            if score < best_rmse - 1e-4:
                best_rmse, best_epoch, stale = score, epoch, 0
                best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
            else:
                stale += 1
                if stale >= args.patience:
                    break
        model.load_state_dict(best_state)
        return model, best_state, best_rmse, best_epoch, forward

    trial_records, best = [], None
    for index, config in enumerate(cnn_configurations(args, random.Random(args.seed))):
        model, state, score, epoch, forward = run_trial(config, index)
        trial_records.append({"trial": index, "validation_rmse_f": score, "best_epoch": epoch, "parameters": config})
        print(f"cnn trial {index}: validation_rmse={score:.4f} F epoch={epoch} {config}", flush=True)
        if best is None or score < best[0]:
            best = (score, config, model, state, epoch, forward)
    assert best is not None
    model, forward = best[2], best[5]

    def predict(selection, batch_size):
        means, sigmas = [], []
        model.eval()
        with torch.no_grad():
            for batch in loader(selection, batch_size, False):
                mean, log_scale, _loss, _target = forward(batch)
                means.append(mean.cpu().numpy() * normalization.target_scale + normalization.target_mean)
                sigmas.append(np.exp(log_scale.cpu().numpy()) * normalization.target_scale)
        return {"mean": np.concatenate(means).astype(np.float32), "sigma": np.concatenate(sigmas).astype(np.float32)}

    checkpoint = output / "all_patch_fusion_cnn.pt"
    torch.save({
        "state_dict": best[3], "model_config": {
            "base_features": int(arrays["base_sequence"].shape[2]), "patch_channels": patch_channels,
            **{key: best[1][key] for key in ("temporal_width", "patch_width", "fusion_width", "dropout")},
        },
        "normalization": normalization.to_dict(), "patch_block_names": list(blocks),
        "target_kind": str(arrays["target_kind"]), "site": str(arrays.get("site", "chicago")),
        "target_transform": args.target_transform,
        "best_parameters": best[1], "best_epoch": best[4],
    }, checkpoint)
    return {
        "validation": predict(validation, best[1]["batch_size"]),
        "test": predict(test, best[1]["batch_size"]),
    }, {
        "model_file": str(checkpoint), "best_validation_rmse_f": best[0],
        "best_parameters": best[1], "best_epoch": best[4], "trials": trial_records,
        "normalization": normalization.to_dict(), "device": str(device),
        "data_loader": {
            "workers": args.loader_workers,
            "prefetch_factor": args.prefetch_factor if args.loader_workers else 0,
            "pin_memory": bool(loader_options["pin_memory"]),
        },
    }


def train_final_cnn(
    arrays, active_blocks, train, evaluation, args, output, selection,
):
    """Fit a frozen CNN without reading the post-cutoff evaluation targets."""

    import torch

    blocks = tuple(active_blocks)
    config = dict(selection["selected_parameters"])
    epochs = int(selection["fixed_epochs"])
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.torch_threads))
    device = device_for(args.device, torch)
    loader_options = data_loader_kwargs(args, device)
    print(
        f"[loader] workers={args.loader_workers} "
        f"prefetch={args.prefetch_factor if args.loader_workers else 0} "
        f"pin_memory={loader_options['pin_memory']}",
        flush=True,
    )
    normalization = fit_multi_input_normalization(arrays, train, blocks)
    patch_channels = {
        name: len(normalization.patches[name].channels) for name in blocks
    }

    def loader(selection_mask, batch_size, shuffle):
        generator = torch.Generator().manual_seed(args.seed)
        return torch.utils.data.DataLoader(
            MultiArrayDataset(arrays, blocks, selection_mask),
            batch_size=batch_size,
            shuffle=shuffle,
            generator=generator,
            **loader_options,
        )

    model = MultiPatchFusionRegressor(
        base_features=arrays["base_sequence"].shape[2],
        patch_channels=patch_channels,
        temporal_width=config["temporal_width"],
        patch_width=config["patch_width"],
        fusion_width=config["fusion_width"],
        dropout=config["dropout"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )
    train_loader = loader(train, config["batch_size"], True)

    def forward(batch):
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
        target = batch["target"].to(
            device=device, dtype=torch.float32, non_blocking=True,
        )
        prepared = normalize_multi_torch_batch(
            base, patches, masks, normalization,
        )
        mean, log_scale = model(*prepared)
        normalized_target = (
            target - normalization.target_mean
        ) / normalization.target_scale
        return mean, log_scale, gaussian_nll(
            mean, log_scale, normalized_target,
        )

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            _mean, _log_scale, loss = forward(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        print(
            f"final cnn epoch {epoch:03d}/{epochs:03d}: "
            f"train_nll={float(np.mean(losses)):.5f}",
            flush=True,
        )

    def predict(selection_mask):
        means, sigmas = [], []
        model.eval()
        with torch.no_grad():
            for batch in loader(selection_mask, config["batch_size"], False):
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
                prepared = normalize_multi_torch_batch(
                    base, patches, masks, normalization,
                )
                mean, log_scale = model(*prepared)
                means.append(
                    mean.cpu().numpy() * normalization.target_scale
                    + normalization.target_mean
                )
                sigmas.append(
                    np.exp(log_scale.cpu().numpy()) * normalization.target_scale
                )
        return {
            "mean": np.concatenate(means).astype(np.float32),
            "sigma": np.concatenate(sigmas).astype(np.float32),
        }

    checkpoint = output / "all_patch_fusion_cnn.pt"
    torch.save({
        "state_dict": {
            name: value.detach().cpu().clone()
            for name, value in model.state_dict().items()
        },
        "model_config": {
            "base_features": int(arrays["base_sequence"].shape[2]),
            "patch_channels": patch_channels,
            **{
                key: config[key]
                for key in (
                    "temporal_width", "patch_width", "fusion_width", "dropout",
                )
            },
        },
        "normalization": normalization.to_dict(),
        "patch_block_names": list(blocks),
        "target_kind": str(arrays["target_kind"]),
        "site": str(arrays.get("site", "chicago")),
        "target_transform": args.target_transform,
        "training_mode": "final_refit",
        "refit_end": args.refit_end,
        "fixed_parameters": config,
        "fixed_epochs": epochs,
        "selection": selection,
    }, checkpoint)
    return predict(evaluation), {
        "model_file": str(checkpoint),
        "fixed_parameters": config,
        "fixed_epochs": epochs,
        "selection": selection,
        "normalization": normalization.to_dict(),
        "device": str(device),
        "data_loader": {
            "workers": args.loader_workers,
            "prefetch_factor": args.prefetch_factor if args.loader_workers else 0,
            "pin_memory": bool(loader_options["pin_memory"]),
        },
        "training_rows": int(np.asarray(train, dtype=bool).sum()),
        "evaluation_rows": int(np.asarray(evaluation, dtype=bool).sum()),
    }


def write_predictions(path, arrays, selection, predictions, sigma=None):
    indices = np.flatnonzero(selection)
    with path.open("w", newline="", encoding="utf-8") as stream:
        fields = ["date", "actual_f", "ensemble_mean", *predictions]
        if sigma is not None:
            fields.append("patch_fusion_sigma_f")
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row, index in enumerate(indices):
            values = [arrays["dates"][index], float(arrays["target"][index]), float(arrays["baseline"][index])]
            values.extend(float(predictions[name][row]) for name in predictions)
            if sigma is not None:
                values.append(float(sigma[row]))
            writer.writerow(values)


def run_target(kind, path, args):
    arrays = load_arrays(path, kind)
    blocks = patch_block_names(arrays)
    location = get_location(str(arrays.get("site", "chicago")))
    arrays["base_sequence"], seasonality_names = append_seasonality(
        arrays["base_sequence"], arrays["dates"], latitude=location.latitude,
        longitude=location.longitude, mode=args.seasonality_encoder,
        timestamps=arrays.get("decision_times"),
    )
    required = tuple(args.required_block or [name for name in blocks if name.startswith("nbm_core_co_surface")])
    if not required:
        required = blocks
    unknown = set(required) - set(blocks)
    if unknown:
        raise ValueError(f"unknown required patch blocks: {sorted(unknown)}")
    eligible = np.logical_and.reduce([np.asarray(arrays[f"{name}_present"], dtype=bool) for name in required])
    if not args.settlement_audit.exists():
        raise ValueError(
            f"settlement audit is missing: {args.settlement_audit}; "
            "run scripts/audit_kalshi_settlements.py first"
        )
    excluded_dates = sorted(set(args.exclude_date) | set(
        conflict_dates_for(args.settlement_audit, location.slug, kind)
    ))
    if excluded_dates:
        eligible &= ~np.isin(np.asarray(arrays["dates"], dtype=str), excluded_dates)
        print(
            f"excluded audited/explicit label conflicts for {location.slug}/{kind}: "
            f"{excluded_dates}",
            flush=True,
        )
    requested = args.model or ["xgboost_summary", "cnn"]
    final_selection = None
    if args.final_refit:
        if requested != ["cnn"]:
            raise ValueError("--final-refit requires exactly --model cnn")
        if args.cnn_tune_trials:
            raise ValueError("--final-refit does not permit CNN tuning")
        if args.final_cnn_selection is None:
            raise ValueError("--final-refit requires --final-cnn-selection")
        final_selection = load_final_cnn_selection(args.final_cnn_selection)
        for key, actual in (
            ("site", location.slug),
            ("target", kind),
            ("target_transform", args.target_transform),
        ):
            if str(final_selection.get(key, "")) != actual:
                raise ValueError(
                    f"final CNN selection {key} does not match: "
                    f"{final_selection.get(key)!r} != {actual!r}"
                )
        train, test = final_refit_splits(arrays["dates"], args.refit_end, eligible)
        validation = None
        counts = {"train": int(train.sum()), "evaluation": int(test.sum())}
    else:
        if args.final_cnn_selection is not None:
            raise ValueError("--final-cnn-selection requires --final-refit")
        train, validation, test = chronological_splits(
            arrays["dates"], args.train_end, args.validation_end,
            eligible=eligible,
        )
        counts = {
            "train": int(train.sum()),
            "validation": int(validation.sum()),
            "test": int(test.sum()),
        }
    if min(counts.values()) < args.min_samples_per_split:
        raise ValueError(f"insufficient patch coverage: {counts}")
    output = args.output_dir / kind
    output.mkdir(parents=True, exist_ok=True)
    predictions = {"test": {"ensemble_mean": arrays["baseline"][test]}}
    if validation is not None:
        predictions["validation"] = {
            "ensemble_mean": arrays["baseline"][validation],
        }
    metadata, sigmas = {}, {"validation": None, "test": None}
    active_blocks = tuple(
        name for name in blocks
        if np.any(np.asarray(arrays[f"{name}_present"], dtype=bool) & train)
    )
    inactive_blocks = tuple(name for name in blocks if name not in active_blocks)
    if not active_blocks:
        raise ValueError("no patch block has training-period coverage")
    if inactive_blocks:
        print(f"inactive patch blocks with no training coverage: {inactive_blocks}", flush=True)
    contiguous_cache = None
    if "cnn" in requested and args.contiguous_cache_dir is not None:
        contiguous_cache = attach_pooled_contiguous_cache(
            [arrays], active_blocks, args.contiguous_cache_dir,
        )
    training_arrays = arrays
    if args.target_transform == "baseline_residual":
        training_arrays = dict(arrays)
        training_arrays["target"] = (
            np.asarray(arrays["target"], dtype=np.float32)
            - np.asarray(arrays["baseline"], dtype=np.float32)
        )
    if args.final_refit:
        assert final_selection is not None
        result, info = train_final_cnn(
            training_arrays, active_blocks, train, test, args, output,
            final_selection,
        )
        if args.target_transform == "baseline_residual":
            result["mean"] += arrays["baseline"][test]
        predictions["test"]["patch_fusion_cnn"] = result["mean"]
        sigmas["test"] = result["sigma"]
        info["target_transform"] = args.target_transform
        metadata["patch_fusion_cnn"] = info
        baseline_rmse = rmse(
            arrays["target"][test], predictions["test"]["ensemble_mean"],
        )
        score = rmse(
            arrays["target"][test], predictions["test"]["patch_fusion_cnn"],
        )
        metrics = {
            "ensemble_mean": {
                "evaluation_rmse_f": baseline_rmse,
                "skill_vs_ensemble_rmse": 0.0,
            },
            "patch_fusion_cnn": {
                "evaluation_rmse_f": score,
                "skill_vs_ensemble_rmse": 1.0 - score / baseline_rmse,
                **{
                    f"evaluation_{key}": value
                    for key, value in probabilistic_scores(
                        arrays["target"][test],
                        predictions["test"]["patch_fusion_cnn"],
                        sigmas["test"],
                    ).items()
                },
            },
        }
        write_predictions(
            output / "test_predictions.csv", arrays, test,
            {"patch_fusion_cnn": predictions["test"]["patch_fusion_cnn"]},
            sigmas["test"],
        )
        final_result = {
            "target": kind,
            "training_mode": "final_refit",
            "samples": counts,
            "patch_blocks": list(blocks),
            "active_patch_blocks": list(active_blocks),
            "inactive_no_training_coverage": list(inactive_blocks),
            "required_blocks": list(required),
            "seasonality_features": list(seasonality_names),
            "target_transform": args.target_transform,
            "excluded_dates": excluded_dates,
            "settlement_audit": str(args.settlement_audit),
            "split_dates": {
                "refit_end": args.refit_end,
                "evaluation_start": str(
                    np.asarray(arrays["dates"], dtype=str)[test][0]
                ),
                "evaluation_end": str(
                    np.asarray(arrays["dates"], dtype=str)[test][-1]
                ),
            },
            "selection_file": str(args.final_cnn_selection),
            "metrics": metrics,
            "evaluation_by_year": final_evaluation_by_year(
                np.asarray(arrays["dates"], dtype=str)[test],
                arrays["target"][test],
                predictions["test"]["ensemble_mean"],
                predictions["test"]["patch_fusion_cnn"],
                sigmas["test"],
            ),
            "models": metadata,
            "contiguous_cache": contiguous_cache,
        }
        write_json_atomic(output / "metrics.json", final_result)
        return final_result
    if "xgboost_summary" in requested:
        result, info = train_xgboost(
            training_arrays, active_blocks, train, validation, test, args, output,
        )
        if args.target_transform == "baseline_residual":
            result["validation"] += arrays["baseline"][validation]
            result["test"] += arrays["baseline"][test]
        predictions["validation"]["xgboost_summary"] = result["validation"]
        predictions["test"]["xgboost_summary"] = result["test"]
        info["target_transform"] = args.target_transform
        metadata["xgboost_summary"] = info
    if "cnn" in requested:
        result, info = train_cnn(
            training_arrays, active_blocks, train, validation, test, args, output,
        )
        if args.target_transform == "baseline_residual":
            result["validation"]["mean"] += arrays["baseline"][validation]
            result["test"]["mean"] += arrays["baseline"][test]
        for period in ("validation", "test"):
            predictions[period]["patch_fusion_cnn"] = result[period]["mean"]
            sigmas[period] = result[period]["sigma"]
        info["target_transform"] = args.target_transform
        metadata["patch_fusion_cnn"] = info
    baseline_rmse = rmse(arrays["target"][test], predictions["test"]["ensemble_mean"])
    metrics = {}
    for name, value in predictions["test"].items():
        score = rmse(arrays["target"][test], value)
        metrics[name] = {
            "validation_rmse_f": rmse(arrays["target"][validation], predictions["validation"][name]),
            "test_rmse_f": score,
            "skill_vs_ensemble_rmse": 0.0 if name == "ensemble_mean" else 1.0 - score / baseline_rmse,
        }
    if sigmas["test"] is not None:
        metrics["patch_fusion_cnn"].update({
            f"test_{key}": value for key, value in probabilistic_scores(
                arrays["target"][test], predictions["test"]["patch_fusion_cnn"], sigmas["test"],
            ).items()
        })
    for period, selection in (("validation", validation), ("test", test)):
        write_predictions(
            output / f"{period}_predictions.csv", arrays, selection,
            {name: value for name, value in predictions[period].items() if name != "ensemble_mean"},
            sigmas[period],
        )
    result = {
        "target": kind, "samples": counts, "patch_blocks": list(blocks),
        "active_patch_blocks": list(active_blocks),
        "inactive_no_training_coverage": list(inactive_blocks),
        "required_blocks": list(required), "seasonality_features": list(seasonality_names),
        "target_transform": args.target_transform,
        "excluded_dates": excluded_dates,
        "settlement_audit": str(args.settlement_audit),
        "split_dates": {"train_end": args.train_end, "validation_end": args.validation_end},
        "metrics": metrics, "models": metadata,
        "contiguous_cache": contiguous_cache,
    }
    write_json_atomic(output / "metrics.json", result)
    return result


def main() -> int:
    args = parse_args()
    if args.loader_workers < 0:
        raise SystemExit("--loader-workers must be nonnegative")
    if args.prefetch_factor < 1:
        raise SystemExit("--prefetch-factor must be positive")
    if args.final_refit and args.target == "both":
        raise SystemExit(
            "--final-refit accepts one target at a time because each lane has "
            "its own frozen selection"
        )
    if args.final_refit and args.refit_end > "2024-12-31":
        raise SystemExit("--refit-end must not extend beyond 2024-12-31")
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths = {"high": args.high_dataset, "low": args.low_dataset}
    kinds = ("high", "low") if args.target == "both" else (args.target,)
    results = [run_target(kind, paths[kind], args) for kind in kinds]
    write_json_atomic(args.output_dir / "metrics.json", results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
