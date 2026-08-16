#!/usr/bin/env python3
"""Run the frozen point-in-time PMF / Kalshi microstructure replay matrix."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from kalshiwx.market_replay_evaluator import (
    CONTRACT_SHA256,
    DEFAULT_STARTING_CASH,
    FROZEN_CONTRACT,
    evaluate_predeclared_matrix,
    load_pmf_artifact,
    prepare_from_frozen_corpus,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pmf-artifact", type=Path)
    parser.add_argument(
        "--corpus-manifest",
        type=Path,
        default=Path("data/kalshi/replay-corpus-manifest.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/market-replay-evaluator/result.json"),
    )
    parser.add_argument("--starting-cash", type=float, default=DEFAULT_STARTING_CASH)
    parser.add_argument(
        "--write-contract-only",
        action="store_true",
        help="Write the immutable evaluator contract without reading market data",
    )
    return parser.parse_args()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    if not args.starting_cash > 0:
        raise SystemExit("--starting-cash must be positive")
    if args.write_contract_only:
        payload = {
            "contract_sha256": CONTRACT_SHA256,
            "frozen_contract": FROZEN_CONTRACT,
            "written_at": datetime.now(timezone.utc).isoformat(),
            "evaluation_performed": False,
        }
        atomic_json(args.output, payload)
        print(json.dumps({"output": str(args.output), **payload}, indent=2))
        return 0
    if args.pmf_artifact is None:
        raise SystemExit("--pmf-artifact is required unless --write-contract-only is used")
    if not args.corpus_manifest.is_file():
        raise SystemExit(
            f"frozen corpus is unavailable: {args.corpus_manifest}; "
            "partial acquisition is never scored as an evaluation"
        )
    pmfs, pmf_source = load_pmf_artifact(args.pmf_artifact)
    events, corpus_source = prepare_from_frozen_corpus(pmfs, args.corpus_manifest)
    result = evaluate_predeclared_matrix(
        events,
        starting_cash=args.starting_cash,
    )
    result.update({
        "created_at": datetime.now(timezone.utc).isoformat(),
        "pmf_source": pmf_source,
        "corpus_source": corpus_source,
    })
    atomic_json(args.output, result)
    primary = next(
        scenario for scenario in result["scenarios"]
        if scenario["is_primary_scenario"]
    )
    print(json.dumps({
        "output": str(args.output),
        "contract_sha256": CONTRACT_SHA256,
        "eligible_complete_events": result["eligible_complete_events"],
        "rejected_events": corpus_source["rejected_events"],
        "primary": primary,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
