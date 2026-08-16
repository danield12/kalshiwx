#!/usr/bin/env python3
"""Check whether all inputs required for all-site training/backtesting are ready."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np

from kalshiwx.locations import LOCATIONS
from kalshiwx.settlement_audit import SCHEMA_VERSION


FOLDS = (
    ("fold-2022", "2021-12-31", "2022-12-31"),
    ("fold-2023", "2022-12-31", "2023-12-31"),
    ("fold-2024", "2023-12-31", "2024-12-31"),
)
MIN_SAMPLES_PER_SPLIT = 30


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument("--quote-dir", type=Path, default=Path("data/kalshi/backtest"))
    parser.add_argument(
        "--settlement-audit",
        type=Path,
        default=Path("data/kalshi/backtest/settlement-audit.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/training-readiness.json"),
    )
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def dataset_errors(
    path: Path,
    location: str,
    kind: str,
    *,
    conflict_dates: tuple[str, ...] = (),
) -> list[str]:
    """Validate the actual cutoff-safe lane, not just its manifest entry."""

    errors: list[str] = []
    try:
        with np.load(path, allow_pickle=False) as arrays:
            for name in (
                "dataset_schema_version", "site", "target_kind", "dates",
                "target", "baseline", "base_sequence", "patch_block_names",
            ):
                if name not in arrays:
                    errors.append(f"missing array {name}")
            if errors:
                return errors
            if str(arrays["dataset_schema_version"]) != "patch_fusion_v2":
                errors.append("unsupported dataset schema")
            if (str(arrays["site"]), str(arrays["target_kind"])) != (location, kind):
                errors.append("dataset identity mismatch")
            dates = np.asarray(arrays["dates"], dtype=str)
            if not len(dates):
                errors.append("dataset has no samples")
                return errors
            if any(len(arrays[name]) != len(dates) for name in ("target", "baseline", "base_sequence")):
                errors.append("sample arrays have different lengths")
            if len(np.unique(dates)) != len(dates) or np.any(dates[1:] <= dates[:-1]):
                errors.append("dates are not strictly increasing and unique")

            blocks = tuple(str(value) for value in arrays["patch_block_names"])
            core = tuple(
                name for name in blocks
                if name.startswith("nbm_core_co_surface")
            )
            if not blocks:
                errors.append("dataset has no spatial patch blocks")
            if not core:
                errors.append("dataset has no required NBM core patch block")
                return errors
            presence = []
            for name in core:
                key = f"{name}_present"
                if key not in arrays:
                    errors.append(f"missing required presence mask {key}")
                    continue
                mask = np.asarray(arrays[key], dtype=bool)
                if len(mask) != len(dates):
                    errors.append(f"presence mask length differs: {key}")
                    continue
                presence.append(mask)
            if len(presence) != len(core):
                return errors
            eligible = np.logical_and.reduce(presence)
            if conflict_dates:
                eligible &= ~np.isin(dates, conflict_dates)
            for fold, train_end, validation_end in FOLDS:
                counts = {
                    "train": int((eligible & (dates <= train_end)).sum()),
                    "validation": int((
                        eligible & (dates > train_end)
                        & (dates <= validation_end)
                    ).sum()),
                    "test": int((eligible & (dates > validation_end)).sum()),
                }
                if min(counts.values()) < MIN_SAMPLES_PER_SPLIT:
                    errors.append(
                        f"{fold} has insufficient eligible samples: {counts}; "
                        f"minimum is {MIN_SAMPLES_PER_SPLIT} per split"
                    )
    except (OSError, ValueError, KeyError) as error:
        errors.append(f"could not validate dataset: {error}")
    return errors


def main() -> int:
    args = parse_args()
    expected = tuple(
        (location, kind)
        for location in LOCATIONS
        for kind in ("high", "low")
    )
    manifest_path = args.dataset_dir / "preparation-manifest.json"
    errors = []
    manifest_entries = {}
    if not manifest_path.exists():
        errors.append(f"missing preparation manifest: {manifest_path}")
    else:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != "all_site_training_preparation_v1":
                errors.append(f"unsupported preparation manifest: {manifest_path}")
            manifest_entries = manifest.get("datasets", {})
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"invalid preparation manifest: {error}")

    audit_totals = None
    conflict_dates: dict[str, object] = {}
    if not args.settlement_audit.exists():
        errors.append(f"missing settlement audit: {args.settlement_audit}")
    else:
        try:
            audit = json.loads(args.settlement_audit.read_text(encoding="utf-8"))
            if audit.get("schema_version") != SCHEMA_VERSION:
                errors.append(f"unsupported settlement audit: {args.settlement_audit}")
            elif audit.get("cache_files") != len(expected):
                errors.append(
                    f"settlement audit covers {audit.get('cache_files')} of {len(expected)} caches"
                )
            audit_totals = audit.get("totals")
            if isinstance(audit.get("conflict_dates"), dict):
                conflict_dates = audit["conflict_dates"]
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"invalid settlement audit: {error}")

    dataset_ready = []
    quote_ready = []
    for location, kind in expected:
        key = f"{location}/{kind}"
        dataset = args.dataset_dir / f"{location}_{kind}_patch_fusion_v1.npz"
        if key in manifest_entries and dataset.exists():
            by_location = conflict_dates.get(location, {})
            conflicts = (
                tuple(str(value) for value in by_location.get(kind, ()))
                if isinstance(by_location, dict) else ()
            )
            lane_errors = dataset_errors(
                dataset, location, kind, conflict_dates=conflicts,
            )
            if lane_errors:
                errors.extend(
                    f"dataset not ready: {key}: {message}"
                    for message in lane_errors
                )
            else:
                dataset_ready.append(key)
        else:
            errors.append(f"dataset not ready: {key}")
        quote = args.quote_dir / f"{location}-{kind}.json"
        if not quote.exists():
            errors.append(f"missing quote cache: {quote}")
            continue
        try:
            payload = json.loads(quote.read_text(encoding="utf-8"))
            identity = (payload.get("location"), payload.get("kind"))
            if identity != (location, kind):
                errors.append(f"quote identity mismatch: {quote}")
            elif not payload.get("series_tickers"):
                errors.append(f"quote cache has no series: {quote}")
            else:
                quote_ready.append(key)
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"invalid quote cache {quote}: {error}")

    dependencies = {
        name: importlib.util.find_spec(name) is not None
        for name in ("joblib", "numpy", "scipy", "sklearn", "torch", "xgboost", "zarr")
    }
    for name, available in dependencies.items():
        if not available:
            errors.append(f"missing Python dependency: {name}")
    partial_files = sorted(
        str(path)
        for root in (args.dataset_dir, args.quote_dir)
        if root.exists()
        for path in root.rglob("*.part")
    )
    if partial_files:
        errors.append(f"{len(partial_files)} partial files remain")

    result = {
        "ready": not errors,
        "expected_lanes": len(expected),
        "prepared_datasets": len(dataset_ready),
        "quote_caches": len(quote_ready),
        "settlement_audit_totals": audit_totals,
        "dependencies": dependencies,
        "partial_files": partial_files,
        "errors": errors,
        "next_command": (
            "PYTHONPATH=src .venv/bin/python scripts/train_walk_forward.py "
            "--model xgboost_summary"
            if not errors else None
        ),
    }
    atomic_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0 if result["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
