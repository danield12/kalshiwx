#!/usr/bin/env python3
"""Train the prepared per-site fusion models in a resumable site/lane loop."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

from kalshiwx.locations import LOCATIONS


def completed_models(
    path: Path,
    kind: str,
    *,
    train_end: str,
    validation_end: str,
    target_transform: str,
) -> set[str]:
    if not path.exists():
        return set()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    if (
        not isinstance(payload, dict)
        or payload.get("target") != kind
        or not isinstance(payload.get("metrics"), dict)
        or not isinstance(payload.get("models"), dict)
        or payload.get("split_dates") != {
            "train_end": train_end,
            "validation_end": validation_end,
        }
        or payload.get("target_transform") != target_transform
    ):
        return set()
    return set(payload["models"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/all-sites-model-v1"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument(
        "--model",
        action="append",
        choices=("xgboost_summary", "cnn"),
    )
    parser.add_argument("--xgb-tune-trials", type=int, default=0)
    parser.add_argument("--cnn-tune-trials", type=int, default=0)
    parser.add_argument("--train-end", default="2023-12-31")
    parser.add_argument("--validation-end", default="2024-12-31")
    parser.add_argument(
        "--target-transform",
        choices=("absolute_temperature", "baseline_residual"),
        default="absolute_temperature",
    )
    parser.add_argument("--min-samples-per-split", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--jobs", type=int, default=1,
        help="maximum independent site/target training processes",
    )
    parser.add_argument("--torch-threads", type=int, default=8)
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


def main() -> int:
    args = parse_args()
    if args.jobs < 1:
        raise SystemExit("--jobs must be positive")
    if args.loader_workers < 0 or args.prefetch_factor < 1:
        raise SystemExit("invalid loader worker or prefetch setting")
    locations = tuple(args.location or LOCATIONS)
    kinds = ("high", "low") if args.target == "both" else (args.target,)
    requested = tuple(args.model or ("xgboost_summary", "cnn"))
    requested_metric_names = {
        "patch_fusion_cnn" if model == "cnn" else model
        for model in requested
    }
    trainer = Path(__file__).with_name("train_all_patch_fusion.py")
    if not args.settlement_audit.exists():
        raise SystemExit(
            f"settlement audit is missing: {args.settlement_audit}; "
            "run scripts/audit_kalshi_settlements.py first"
        )
    pending = []
    for site in locations:
        for kind in kinds:
            dataset = args.dataset_dir / f"{site}_{kind}_patch_fusion_v1.npz"
            if not dataset.exists():
                raise SystemExit(
                    f"prepared dataset is missing: {dataset}; "
                    "run scripts/prepare_all_site_training.py first"
                )
            output = args.output_dir / site
            metrics = output / kind / "metrics.json"
            existing_models = completed_models(
                metrics,
                kind,
                train_end=args.train_end,
                validation_end=args.validation_end,
                target_transform=args.target_transform,
            )
            if requested_metric_names <= existing_models and not args.force:
                print(f"[skip] {site}/{kind}: {metrics}", flush=True)
                continue
            if existing_models and not args.force:
                missing = sorted(requested_metric_names - existing_models)
                raise SystemExit(
                    f"{site}/{kind} has completed models {sorted(existing_models)} "
                    f"but is missing {missing}; use a separate --output-dir, or "
                    "repeat every model with --force to replace this lane"
                )
            command = [
                sys.executable,
                str(trainer),
                "--target",
                kind,
                f"--{kind}-dataset",
                str(dataset),
                "--output-dir",
                str(output),
                "--xgb-tune-trials",
                str(args.xgb_tune_trials),
                "--cnn-tune-trials",
                str(args.cnn_tune_trials),
                "--train-end",
                args.train_end,
                "--validation-end",
                args.validation_end,
                "--target-transform",
                args.target_transform,
                "--min-samples-per-split",
                str(args.min_samples_per_split),
                "--seed",
                str(args.seed),
                "--device",
                args.device,
                "--torch-threads",
                str(args.torch_threads),
                "--loader-workers",
                str(args.loader_workers),
                "--prefetch-factor",
                str(args.prefetch_factor),
                "--settlement-audit",
                str(args.settlement_audit),
            ]
            for value in args.exclude_date:
                command.extend(("--exclude-date", value))
            if args.contiguous_cache_dir is not None:
                command.extend((
                    "--contiguous-cache-dir", str(args.contiguous_cache_dir),
                ))
            for model in args.model or ():
                command.extend(("--model", model))
            pending.append((site, kind, command))

    def run_lane(item) -> None:
        site, kind, command = item
        print(f"[train] {site}/{kind}", flush=True)
        subprocess.run(command, check=True)

    if args.jobs == 1:
        for item in pending:
            run_lane(item)
    else:
        print(
            f"[scheduler] {len(pending)} lanes with at most {args.jobs} concurrent jobs",
            flush=True,
        )
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            list(executor.map(run_lane, pending))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
