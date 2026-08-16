#!/usr/bin/env python3
"""Train the two chronological folds required by the experiment matrix."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


FOLDS = (
    ("fold-2022", "2021-12-31", "2022-12-31"),
    ("fold-2023", "2022-12-31", "2023-12-31"),
    ("fold-2024", "2023-12-31", "2024-12-31"),
)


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
        default=Path("artifacts/walk-forward"),
    )
    parser.add_argument("--location", action="append")
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument(
        "--model",
        action="append",
        choices=("xgboost_summary", "cnn"),
    )
    parser.add_argument(
        "--target-transform",
        choices=("absolute_temperature", "baseline_residual"),
        default="absolute_temperature",
    )
    parser.add_argument("--xgb-tune-trials", type=int, default=0)
    parser.add_argument("--cnn-tune-trials", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--torch-threads", type=int, default=8)
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--contiguous-cache-dir", type=Path)
    parser.add_argument(
        "--settlement-audit",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    trainer = Path(__file__).with_name("train_prepared_sites.py")
    completed = []
    for name, train_end, validation_end in FOLDS:
        command = [
            sys.executable,
            str(trainer),
            "--dataset-dir", str(args.dataset_dir),
            "--output-dir", str(args.output_dir / name),
            "--target", args.target,
            "--train-end", train_end,
            "--validation-end", validation_end,
            "--target-transform", args.target_transform,
            "--xgb-tune-trials", str(args.xgb_tune_trials),
            "--cnn-tune-trials", str(args.cnn_tune_trials),
            "--device", args.device,
            "--jobs", str(args.jobs),
            "--torch-threads", str(args.torch_threads),
            "--loader-workers", str(args.loader_workers),
            "--prefetch-factor", str(args.prefetch_factor),
            "--settlement-audit", str(args.settlement_audit),
        ]
        for location in args.location or ():
            command.extend(("--location", location))
        if args.contiguous_cache_dir is not None:
            command.extend((
                "--contiguous-cache-dir", str(args.contiguous_cache_dir),
            ))
        for model in args.model or ():
            command.extend(("--model", model))
        if args.force:
            command.append("--force")
        print(
            f"[fold] {name}: train through {train_end}; validate through {validation_end}",
            flush=True,
        )
        subprocess.run(command, check=True)
        completed.append({
            "name": name,
            "train_end": train_end,
            "validation_end": validation_end,
            "output_dir": str(args.output_dir / name),
        })
        atomic_json(args.output_dir / "walk-forward-manifest.json", {
            "target_transform": args.target_transform,
            "models": args.model or ["xgboost_summary", "cnn"],
            "folds": completed,
        })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
