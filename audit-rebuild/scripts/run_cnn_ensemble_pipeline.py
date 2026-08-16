#!/usr/bin/env python3
"""Select a pooled CNN target, train city models, and stack them with XGBoost."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from kalshiwx.cnn_pipeline import (
    SELECTION_FOLDS,
    TRANSFORMS,
    evaluate_stacked_predictions,
    select_pooled_cnn_transform,
    validate_city_ensemble_artifacts,
    validate_reusable_xgboost_walk_forward,
)
from kalshiwx.locations import LOCATIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pooled-selection-root", type=Path,
        default=Path("artifacts/pooled-cnn-transform-selection-v1"),
    )
    parser.add_argument(
        "--city-walk-forward-dir", type=Path,
        default=Path("artifacts/walk-forward-selected-cnn-xgb-v1"),
    )
    parser.add_argument(
        "--final-cnn-dir", type=Path,
        default=Path("artifacts/final-selected-cnn-v1"),
    )
    parser.add_argument(
        "--ensemble-dir", type=Path,
        default=Path("artifacts/stacked-selected-cnn-xgb-v1"),
    )
    parser.add_argument(
        "--absolute-xgb-walk-forward-dir", type=Path,
        default=Path("artifacts/walk-forward-absolute-hrrr-v2"),
    )
    parser.add_argument(
        "--residual-xgb-walk-forward-dir", type=Path,
        default=Path("artifacts/walk-forward-residual-hrrr-v2"),
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--pooled-loader-workers", type=int, default=4)
    parser.add_argument("--city-jobs", type=int, default=2)
    parser.add_argument("--city-torch-threads", type=int, default=2)
    parser.add_argument("--city-loader-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--contiguous-cache-dir", type=Path,
        default=Path("artifacts/pooled-contiguous-patch-cache-v1"),
    )
    parser.add_argument("--keep-contiguous-cache", action="store_true")
    parser.add_argument(
        "--city-contiguous-cache-dir", type=Path,
        default=Path("artifacts/city-contiguous-patch-cache-v1"),
    )
    return parser.parse_args()


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run(command: list[str]) -> None:
    print("[pipeline] " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> int:
    args = parse_args()
    if not 50 <= args.epochs <= 100:
        raise SystemExit("--epochs must be between 50 and 100")
    if min(
        args.pooled_loader_workers,
        args.city_jobs,
        args.city_torch_threads,
        args.city_loader_workers,
        args.prefetch_factor,
    ) < 1:
        raise SystemExit("pipeline worker, job, thread, and prefetch settings must be positive")
    pooled_trainer = Path(__file__).with_name("train_pooled_cnn.py")
    walk_forward = Path(__file__).with_name("train_walk_forward.py")
    final_trainer = Path(__file__).with_name("train_final_cnn.py")
    stacker = Path(__file__).with_name("build_stacked_predictions.py")

    for target in ("low", "high"):
        for transform in TRANSFORMS:
            for fold, refit_end, _validation_year in SELECTION_FOLDS:
                command = [
                    sys.executable, str(pooled_trainer),
                    "--target", target,
                    "--epochs", str(args.epochs),
                    "--refit-end", refit_end,
                    "--target-transform", transform,
                    "--output-dir", str(args.pooled_selection_root / transform / fold),
                    "--device", args.device,
                    "--torch-threads", str(args.torch_threads),
                    "--loader-workers", str(args.pooled_loader_workers),
                    "--prefetch-factor", str(args.prefetch_factor),
                    "--contiguous-cache-dir", str(args.contiguous_cache_dir),
                ]
                if transform == "baseline_residual":
                    command.extend((
                        "--normalization-source-dir",
                        str(args.pooled_selection_root / "absolute_temperature" / fold),
                    ))
                run(command)
        target_cache = args.contiguous_cache_dir / target
        if not args.keep_contiguous_cache and target_cache.exists():
            print(
                f"[pipeline] removing completed pooled {target} cache {target_cache}",
                flush=True,
            )
            shutil.rmtree(target_cache)

    selection = select_pooled_cnn_transform(args.pooled_selection_root)
    selection_path = args.pooled_selection_root / "selection.json"
    write_json_atomic(selection_path, selection)
    transform = str(selection["selected_target_transform"])
    print(
        f"[pipeline] selected {transform}: {selection['selected_rmse_f']:.4f} F",
        flush=True,
    )
    xgboost_root = (
        args.absolute_xgb_walk_forward_dir
        if transform == "absolute_temperature"
        else args.residual_xgb_walk_forward_dir
    )
    xgboost_inventory = validate_reusable_xgboost_walk_forward(
        xgboost_root,
        target_transform=transform,
        sites=LOCATIONS,
    )
    write_json_atomic(
        args.ensemble_dir / "xgboost-reuse-manifest.json", xgboost_inventory,
    )
    print(
        f"[pipeline] reusing {xgboost_inventory['lane_count']} completed "
        f"XGBoost fold lanes from {xgboost_root}",
        flush=True,
    )

    for target in ("low", "high"):
        run([
            sys.executable, str(walk_forward),
            "--output-dir", str(args.city_walk_forward_dir),
            "--target", target,
            "--model", "cnn",
            "--cnn-tune-trials", "0",
            "--target-transform", transform,
            "--device", args.device,
            "--jobs", str(args.city_jobs),
            "--torch-threads", str(args.city_torch_threads),
            "--loader-workers", str(args.city_loader_workers),
            "--prefetch-factor", str(args.prefetch_factor),
            "--contiguous-cache-dir", str(args.city_contiguous_cache_dir),
        ])
        run([
            sys.executable, str(final_trainer),
            "--selection-root", str(args.city_walk_forward_dir),
            "--output-dir", str(args.final_cnn_dir),
            "--target", target,
            "--target-transform", transform,
            "--device", args.device,
            "--torch-threads", str(args.city_torch_threads),
            "--jobs", str(args.city_jobs),
            "--loader-workers", str(args.city_loader_workers),
            "--prefetch-factor", str(args.prefetch_factor),
            "--contiguous-cache-dir", str(args.city_contiguous_cache_dir),
        ])
        target_cache = args.city_contiguous_cache_dir / target
        if not args.keep_contiguous_cache and target_cache.exists():
            print(
                f"[pipeline] removing completed city {target} cache {target_cache}",
                flush=True,
            )
            shutil.rmtree(target_cache)
    run([
        sys.executable, str(stacker),
        "--xgboost-walk-forward-dir", str(xgboost_root),
        "--cnn-walk-forward-dir", str(args.city_walk_forward_dir),
        "--output-dir", str(args.ensemble_dir),
    ])

    prediction_paths = [
        (
            site, target,
            args.ensemble_dir / "fold-2024" / site / target / "test_predictions.csv",
        )
        for site in LOCATIONS
        for target in ("high", "low")
    ]
    evaluation = evaluate_stacked_predictions(prediction_paths)
    evaluation.update({
        "selected_target_transform": transform,
        "transform_selection_file": str(selection_path),
        "stacking_fit_year": 2022,
        "stacking_manifest": str(args.ensemble_dir / "stacking-manifest.json"),
        "city_walk_forward_dir": str(args.city_walk_forward_dir),
        "xgboost_walk_forward_dir": str(xgboost_root),
        "final_cnn_dir": str(args.final_cnn_dir),
        "uses_post_2024_labels_for_selection_or_weights": False,
    })
    write_json_atomic(args.ensemble_dir / "metrics.json", evaluation)
    inventory = validate_city_ensemble_artifacts(
        city_walk_forward_dir=args.city_walk_forward_dir,
        xgboost_walk_forward_dir=xgboost_root,
        final_cnn_dir=args.final_cnn_dir,
        ensemble_dir=args.ensemble_dir,
        sites=LOCATIONS,
    )
    write_json_atomic(args.ensemble_dir / "predictor-manifest.json", {
        "schema_version": "kalshiwx_city_cnn_xgboost_predictor_manifest_v1",
        "target_transform": transform,
        "columns": ["ensemble_mean", "xgboost_summary", "patch_fusion_cnn"],
        "weights": str(args.ensemble_dir / "stacking-manifest.json"),
        "xgboost_models": str(xgboost_root / "fold-2024"),
        "cnn_models": str(args.final_cnn_dir),
        "evaluation": str(args.ensemble_dir / "metrics.json"),
        "selection": str(selection_path),
        "artifact_inventory": inventory,
    })
    print(f"[pipeline] completed: {args.ensemble_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
