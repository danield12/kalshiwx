#!/usr/bin/env python3
"""Build per-site base tensors and lazy all-source fusion datasets."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from kalshiwx.chicago_features import load_or_extract_site
from kalshiwx.locations import LOCATIONS
from kalshiwx.multi_patch_dataset import build_all_patch_dataset, discover_patch_blocks
from kalshiwx.patch_dataset import write_patch_fusion_dataset


_WORKER_BLOCKS = {}


def initialize_worker(feature_root: str, kinds: tuple[str, ...]) -> None:
    """Discover Zarr-backed inputs inside each process that will read them."""

    root = Path(feature_root)
    for kind in kinds:
        print(f"[discover:{os.getpid()}] {kind} patch blocks", flush=True)
        _WORKER_BLOCKS[kind] = discover_patch_blocks(root, target_kind=kind)
        print(
            f"[discover:{os.getpid()}] {kind}: "
            f"{len(_WORKER_BLOCKS[kind])} blocks",
            flush=True,
        )


def prepare_one(task: dict) -> tuple[str, dict]:
    """Build one independent site/lane inside a worker process."""

    site = task["site"]
    kind = task["kind"]
    key = f"{site}/{kind}"
    base_output_dir = Path(task["base_output_dir"])
    fusion_output_dir = Path(task["fusion_output_dir"])
    base_path = (
        base_output_dir / f"{site}_{kind}_surface_profile_site_v3_dataset.npz"
    )
    fusion_path = fusion_output_dir / f"{site}_{kind}_patch_fusion_v1.npz"
    print(f"[base] {key}", flush=True)
    base = load_or_extract_site(
        Path(task["database"]),
        base_output_dir,
        site,
        kind,
        task["rebuild_base"],
        np,
    )
    if task["rebuild_fusion"] or not fusion_path.exists():
        print(f"[fusion] {key}", flush=True)
        arrays = build_all_patch_dataset(
            base_path,
            Path(task["feature_root"]),
            materialize=False,
            blocks=_WORKER_BLOCKS[kind],
            progress=lambda completed, total: (
                print(f"[tabular] {key}: {completed}/{total}", flush=True)
                if completed == 1
                or completed == total
                or completed % 100 == 0
                else None
            ),
            site=site,
            target_kind=kind,
            decision_schedule=None,
            require_ingested_by_decision=task["require_ingested_by_decision"],
            max_output_bytes=int(task["max_memory_gb"] * 1024**3),
        )
        write_patch_fusion_dataset(fusion_path, arrays)
        block_names = [str(value) for value in arrays["patch_block_names"]]
    else:
        with np.load(fusion_path, allow_pickle=False) as arrays:
            block_names = [str(value) for value in arrays["patch_block_names"]]
    return key, {
        "base_dataset": str(base_path),
        "fusion_dataset": str(fusion_path),
        "samples": len(base.dates),
        "base_shape": list(base.sequence.shape),
        "patch_blocks": block_names,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("data/kalshiwx.sqlite3"))
    parser.add_argument("--feature-root", type=Path, default=Path("data/features"))
    parser.add_argument(
        "--base-output-dir",
        type=Path,
        default=Path("artifacts/all-sites-base-v1"),
    )
    parser.add_argument(
        "--fusion-output-dir",
        type=Path,
        default=Path("artifacts/all-sites-patch-fusion-v1"),
    )
    parser.add_argument("--location", action="append", choices=tuple(LOCATIONS))
    parser.add_argument("--target", choices=("high", "low", "both"), default="both")
    parser.add_argument("--rebuild-base", action="store_true")
    parser.add_argument("--rebuild-fusion", action="store_true")
    parser.add_argument(
        "--site-workers",
        type=int,
        default=2,
        help="Concurrent independent site/lane preparations (default: 2)",
    )
    parser.add_argument(
        "--require-ingested-by-decision",
        action="store_true",
        help="Replay local ingestion latency in addition to public availability",
    )
    parser.add_argument("--max-memory-gb", type=float, default=8.0)
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if args.max_memory_gb <= 0 or args.site_workers < 1:
        raise SystemExit("--max-memory-gb and --site-workers must be positive")
    if not args.database.exists():
        raise SystemExit(f"database does not exist: {args.database}")
    args.base_output_dir.mkdir(parents=True, exist_ok=True)
    args.fusion_output_dir.mkdir(parents=True, exist_ok=True)
    locations = tuple(args.location or LOCATIONS)
    kinds = ("high", "low") if args.target == "both" else (args.target,)
    manifest_path = args.fusion_output_dir / "preparation-manifest.json"
    manifest = {
        "schema_version": "all_site_training_preparation_v1",
        "database": str(args.database),
        "feature_root": str(args.feature_root),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
    }
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("schema_version") == manifest["schema_version"]:
            manifest["datasets"] = existing.get("datasets", {})

    jobs = [(site, kind) for site in locations for kind in kinds]
    worker_kinds = tuple(sorted({
        kind for site, kind in jobs
        if args.rebuild_fusion
        or not (
            args.fusion_output_dir / f"{site}_{kind}_patch_fusion_v1.npz"
        ).exists()
    }))
    tasks = [
        {
            "site": site,
            "kind": kind,
            "database": str(args.database),
            "feature_root": str(args.feature_root),
            "base_output_dir": str(args.base_output_dir),
            "fusion_output_dir": str(args.fusion_output_dir),
            "rebuild_base": args.rebuild_base,
            "rebuild_fusion": args.rebuild_fusion,
            "require_ingested_by_decision": args.require_ingested_by_decision,
            "max_memory_gb": args.max_memory_gb,
        }
        for site, kind in jobs
    ]
    with ProcessPoolExecutor(
        max_workers=min(args.site_workers, len(tasks)),
        initializer=initialize_worker,
        initargs=(str(args.feature_root), worker_kinds),
    ) as pool:
        futures = {
            pool.submit(prepare_one, task): (task["site"], task["kind"])
            for task in tasks
        }
        failures = []
        for future in as_completed(futures):
            site, kind = futures[future]
            try:
                key, entry = future.result()
            except Exception as error:
                failures.append((site, kind, error))
                print(f"[failed] {site}/{kind}: {error}", flush=True)
                continue
            manifest["datasets"][key] = entry
            manifest["updated_at"] = datetime.now(timezone.utc).isoformat()
            atomic_json(manifest_path, manifest)
            print(
                f"[ready] {key}: samples={entry['samples']} "
                f"blocks={len(entry['patch_blocks'])}",
                flush=True,
            )
    if failures:
        detail = "; ".join(
            f"{site}/{kind}: {error}" for site, kind, error in failures
        )
        raise SystemExit(f"{len(failures)} preparation jobs failed: {detail}")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
