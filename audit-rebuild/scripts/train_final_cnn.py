#!/usr/bin/env python3
"""Select pre-2025 CNN settings, refit through 2024, and evaluate 2025+."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

from kalshiwx.final_cnn import build_final_cnn_selection
from kalshiwx.locations import LOCATIONS


FOLDS = (
    ("fold-2022", "2021-12-31", "2022-12-31"),
    ("fold-2023", "2022-12-31", "2023-12-31"),
    ("fold-2024", "2023-12-31", "2024-12-31"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-root",
        type=Path,
        default=Path("artifacts/walk-forward-cnn-v1"),
        help="completed CNN walk-forward root containing all three folds",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/final-cnn-v1"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument(
        "--target-transform",
        choices=("absolute_temperature", "baseline_residual"),
        default="absolute_temperature",
    )
    parser.add_argument("--refit-end", default="2024-12-31")
    parser.add_argument("--min-samples-per-split", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="maximum independent site/target refit processes",
    )
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--contiguous-cache-dir", type=Path)
    parser.add_argument(
        "--settlement-audit",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument("--exclude-date", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def write_json_atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_fold_result(
    path: Path,
    *,
    fold: str,
    train_end: str,
    validation_end: str,
    site: str,
    target: str,
    target_transform: str,
) -> dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid fold metrics {path}: {error}") from error
    if not isinstance(payload, dict) or payload.get("target") != target:
        raise ValueError(f"fold metrics target mismatch: {path}")
    if payload.get("target_transform") != target_transform:
        raise ValueError(f"fold metrics target transform mismatch: {path}")
    expected_dates = {"train_end": train_end, "validation_end": validation_end}
    if payload.get("split_dates") != expected_dates:
        raise ValueError(f"fold metrics split mismatch: {path}")
    models = payload.get("models")
    if not isinstance(models, dict) or not isinstance(models.get("patch_fusion_cnn"), dict):
        raise ValueError(f"fold metrics do not contain a CNN: {path}")
    trials = models["patch_fusion_cnn"].get("trials")
    return {
        "fold": fold,
        "train_end": train_end,
        "validation_end": validation_end,
        "metrics_path": str(path),
        "site": site,
        "target": target,
        "trials": trials,
    }


def selection_for_lane(
    selection_root: Path, site: str, target: str, target_transform: str,
) -> dict[str, object]:
    results = []
    for fold, train_end, validation_end in FOLDS:
        path = selection_root / fold / site / target / "metrics.json"
        results.append(load_fold_result(
            path,
            fold=fold,
            train_end=train_end,
            validation_end=validation_end,
            site=site,
            target=target,
            target_transform=target_transform,
        ))
    return build_final_cnn_selection(
        site=site,
        target=target,
        target_transform=target_transform,
        selection_root=selection_root,
        fold_results=results,
    )


def completed_refit(
    path: Path, *, refit_end: str, selection: dict[str, object],
) -> bool:
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    model = payload.get("models", {}).get("patch_fusion_cnn", {})
    return bool(
        payload.get("training_mode") == "final_refit"
        and payload.get("split_dates", {}).get("refit_end") == refit_end
        and model.get("fixed_parameters") == selection["selected_parameters"]
        and model.get("fixed_epochs") == selection["fixed_epochs"]
    )


def main() -> int:
    args = parse_args()
    if args.refit_end > "2024-12-31":
        raise SystemExit("--refit-end must not extend beyond 2024-12-31")
    if not args.settlement_audit.exists():
        raise SystemExit(
            f"settlement audit is missing: {args.settlement_audit}; "
            "run scripts/audit_kalshi_settlements.py first"
        )
    if args.jobs < 1:
        raise SystemExit("--jobs must be positive")
    if args.loader_workers < 0 or args.prefetch_factor < 1:
        raise SystemExit("invalid loader worker or prefetch setting")
    locations = tuple(args.location or LOCATIONS)
    targets = ("high", "low") if args.target == "both" else (args.target,)
    trainer = Path(__file__).with_name("train_all_patch_fusion.py")
    manifest_path = args.output_dir / "final-refit-manifest.json"
    completed = []
    if manifest_path.exists() and not args.force:
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_manifest = None
        if (
            isinstance(existing_manifest, dict)
            and existing_manifest.get("selection_root") == str(args.selection_root)
            and existing_manifest.get("dataset_dir") == str(args.dataset_dir)
            and existing_manifest.get("refit_end") == args.refit_end
            and existing_manifest.get("target_transform") == args.target_transform
            and isinstance(existing_manifest.get("completed_lanes"), list)
        ):
            completed = list(dict.fromkeys(
                str(lane) for lane in existing_manifest["completed_lanes"]
            ))
    pending = []
    for site in locations:
        for target in targets:
            dataset = args.dataset_dir / f"{site}_{target}_patch_fusion_v1.npz"
            if not dataset.exists():
                raise SystemExit(f"prepared dataset is missing: {dataset}")
            try:
                selection = selection_for_lane(
                    args.selection_root, site, target, args.target_transform,
                )
            except ValueError as error:
                raise SystemExit(str(error)) from error
            lane_output = args.output_dir / site / target
            selection_path = lane_output / "selection.json"
            metrics_path = lane_output / "metrics.json"
            if completed_refit(
                metrics_path, refit_end=args.refit_end, selection=selection,
            ) and not args.force:
                print(f"[skip] {site}/{target}: {metrics_path}", flush=True)
                lane = f"{site}/{target}"
                if lane not in completed:
                    completed.append(lane)
                continue
            write_json_atomic(selection_path, selection)
            command = [
                sys.executable,
                str(trainer),
                "--target", target,
                f"--{target}-dataset", str(dataset),
                "--output-dir", str(args.output_dir / site),
                "--model", "cnn",
                "--final-refit",
                "--refit-end", args.refit_end,
                "--final-cnn-selection", str(selection_path),
                "--target-transform", args.target_transform,
                "--min-samples-per-split", str(args.min_samples_per_split),
                "--seed", str(args.seed),
                "--device", args.device,
                "--torch-threads", str(args.torch_threads),
                "--loader-workers", str(args.loader_workers),
                "--prefetch-factor", str(args.prefetch_factor),
                "--settlement-audit", str(args.settlement_audit),
            ]
            for value in args.exclude_date:
                command.extend(("--exclude-date", value))
            if args.contiguous_cache_dir is not None:
                command.extend((
                    "--contiguous-cache-dir", str(args.contiguous_cache_dir),
                ))
            pending.append((site, target, selection, command))

    def run_lane(item):
        site, target, selection, command = item
        print(
            f"[final-refit] {site}/{target}: "
            f"epochs={selection['fixed_epochs']} "
            f"mean_validation_rmse={selection['mean_validation_rmse_f']:.4f} F",
            flush=True,
        )
        subprocess.run(command, check=True)
        return f"{site}/{target}"

    if args.jobs == 1:
        finished = [run_lane(item) for item in pending]
    else:
        print(
            f"[scheduler] {len(pending)} final refits with at most "
            f"{args.jobs} concurrent jobs",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            finished = list(executor.map(run_lane, pending))
    for lane in finished:
        if lane not in completed:
            completed.append(lane)
        write_json_atomic(manifest_path, {
            "schema_version": "kalshiwx_final_cnn_refit_manifest_v1",
            "selection_root": str(args.selection_root),
            "dataset_dir": str(args.dataset_dir),
            "refit_end": args.refit_end,
            "evaluation_period": "after_refit_end",
            "target_transform": args.target_transform,
            "completed_lanes": completed,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
