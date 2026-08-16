#!/usr/bin/env python3
"""Run a fixed-time, settlement-aware replay on the legacy feature store."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from kalshiwx.legacy_replay import (
    candidates_from_snapshots,
    replay_wallet,
    select_candidates,
    select_fixed_complete_event_curves,
    select_fixed_snapshots,
)


DEFAULT_DATASET = Path("/Users/cameronmyers/weather_kalshi_bot/data/research_feature_store.parquet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--probability-column", default="base_model_prob")
    parser.add_argument("--output", type=Path, default=Path("artifacts/legacy_fixed_replay/result.json"))
    parser.add_argument("--starting-cash", type=float, default=19.61)
    parser.add_argument("--minimum-edge", type=float, default=0.02)
    parser.add_argument("--side", choices=("no", "yes", "best"), default="no")
    parser.add_argument("--selector", choices=("every", "best_event"), default="best_event")
    parser.add_argument("--maximum-signals-per-day", type=int)
    parser.add_argument("--maximum-quote-age-seconds", type=int, default=3600)
    parser.add_argument("--slippage", type=float, nargs="+", default=(0.0, 0.01, 0.03, 0.05, 0.07))
    parser.add_argument(
        "--allow-unnormalized-probabilities",
        action="store_true",
        help=(
            "Allow a separate multiclass artifact's bare per-contract probabilities. "
            "This is an unsafe diagnostic because they need not sum to one."
        ),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    args = parse_args()
    columns = [
        "ticker", "event_ticker", "city", "temp_type", "target_date",
        "snapshot_time", "settlement_ts", "result", "yes_outcome",
        "yes_bid_close_dollars", "yes_ask_close_dollars",
    ]
    if args.predictions is None:
        columns.append(args.probability_column)
    frame = pd.read_parquet(args.dataset, columns=columns)
    frame["target_date"] = frame["target_date"].astype(str)
    dataset_sha256 = sha256(args.dataset)
    source_files = [{"path": str(args.dataset), "bytes": args.dataset.stat().st_size, "sha256": dataset_sha256}]
    probability_metadata: dict[str, object]
    if args.predictions is not None:
        predictions = pd.read_parquet(args.predictions)
        predictions["target_date"] = predictions["target_date"].astype(str)
        keys = ["ticker", "snapshot_time", "target_date"]
        if args.probability_column not in predictions.columns:
            raise ValueError(
                f"prediction column {args.probability_column!r} is absent from {args.predictions}"
            )
        prediction_columns = keys + [args.probability_column]
        requires_complete_curve = "curve_normalized" in args.probability_column
        if not requires_complete_curve and not args.allow_unnormalized_probabilities:
            raise ValueError(
                "separate weather-event predictions must use a *_curve_normalized "
                "column; pass --allow-unnormalized-probabilities only for an "
                "explicitly unsafe diagnostic"
            )
        if requires_complete_curve:
            if "complete_contract_curve" not in predictions.columns:
                raise ValueError(
                    "normalized curve probabilities require complete_contract_curve so "
                    "incomplete events can fail closed"
                )
            prediction_columns.append("complete_contract_curve")
        source_hash_match: bool | None = None
        if "source_dataset_sha256" in predictions.columns:
            prediction_hashes = {
                str(value) for value in predictions["source_dataset_sha256"].dropna().unique()
            }
            if prediction_hashes != {dataset_sha256}:
                raise ValueError(
                    "prediction artifact source_dataset_sha256 does not match the replay dataset"
                )
            source_hash_match = True
        chronology_columns = {
            "model_train_end_date",
            "calibration_start_date",
            "calibration_end_date",
            "fold_evidence_cutoff_date",
            "target_date",
        }
        chronology_verified: bool | None = None
        if chronology_columns.issubset(predictions.columns):
            chronology_verified = bool(
                (
                    predictions["model_train_end_date"].astype(str)
                    < predictions["calibration_start_date"].astype(str)
                ).all()
                and (
                    predictions["calibration_end_date"].astype(str)
                    < predictions["target_date"].astype(str)
                ).all()
                and (
                    predictions["fold_evidence_cutoff_date"].astype(str)
                    < predictions["target_date"].astype(str)
                ).all()
            )
            if not chronology_verified:
                raise ValueError("prediction artifact failed strict chronology validation")
        if args.probability_column in frame.columns:
            frame = frame.drop(columns=[args.probability_column])
        frame = frame.merge(
            predictions[prediction_columns],
            on=keys,
            how="left",
            validate="one_to_one",
        )
        if requires_complete_curve:
            complete = frame["complete_contract_curve"].fillna(False).astype(bool)
            frame.loc[~complete, args.probability_column] = pd.NA
        probability_metadata = {
            "kind": "separate_hashed_prediction_artifact",
            "column": args.probability_column,
            "normalized_complete_contract_curve_required": requires_complete_curve,
            "source_dataset_sha256_match": source_hash_match,
            "strict_chronology_verified": chronology_verified,
            "warning": (
                "The replay only establishes out-of-sample validity if the supplied artifact "
                "was itself produced with strictly prior training and calibration. "
                + (
                    "Normalized probabilities are consumed only as contemporaneous complete "
                    "six-contract curves."
                    if requires_complete_curve else
                    "Bare per-contract probabilities are an explicitly unsafe diagnostic and "
                    "need not form a coherent event distribution."
                )
            ),
        }
        source_files.append({"path": str(args.predictions), "bytes": args.predictions.stat().st_size, "sha256": sha256(args.predictions)})
    else:
        probability_metadata = {
            "kind": "embedded_feature_store_column",
            "column": args.probability_column,
            "normalized_complete_contract_curve_required": False,
            "warning": (
                "base_model_prob in the original feature store was generated by final models "
                "fit using the full weather sample; it is a leaked diagnostic unless replaced "
                "by strictly prior out-of-sample predictions"
            ),
        }

    records = frame.to_dict(orient="records")
    if args.predictions is not None and requires_complete_curve:
        snapshots = select_fixed_complete_event_curves(
            records,
            probability_column=args.probability_column,
            expected_contracts=6,
            maximum_age_seconds=args.maximum_quote_age_seconds,
        )
    else:
        snapshots = select_fixed_snapshots(
            records,
            maximum_age_seconds=args.maximum_quote_age_seconds,
        )
    scenarios = []
    for slippage in args.slippage:
        candidates = candidates_from_snapshots(
            snapshots,
            probability_column=args.probability_column,
            side_policy=args.side,
            slippage_per_contract=float(slippage),
        )
        selected = select_candidates(
            candidates,
            minimum_edge=args.minimum_edge,
            selector=args.selector,
            maximum_signals_per_day=args.maximum_signals_per_day,
        )
        for sizing in ("one_contract", "full_kelly"):
            replay = replay_wallet(
                selected,
                starting_cash=args.starting_cash,
                sizing=sizing,
            )
            scenarios.append({
                "slippage_per_contract": slippage,
                "candidate_count": len(candidates),
                "selected_signal_count": len(selected),
                "sizing": sizing,
                **replay,
            })

    payload = {
        "schema_version": "kalshiwx_legacy_fixed_replay_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "probability_source": probability_metadata,
        "decision_policy": {
            "tmin": "02:00:00Z on target date",
            "tmax": "14:00:00Z on target date",
            "snapshot": "last complete source row at or before the decision",
            "snapshot_selection_kind": (
                "latest_complete_six_contract_event_curve"
                if args.predictions is not None and requires_complete_curve else
                "latest_row_per_ticker"
            ),
            "normalized_curve_snapshot": (
                "latest shared six-contract snapshot with probabilities summing to one"
                if args.predictions is not None and requires_complete_curve else None
            ),
            "maximum_quote_age_seconds": args.maximum_quote_age_seconds,
            "best_snapshot_search": False,
        },
        "portfolio_policy": {
            "side": args.side,
            "selector": args.selector,
            "minimum_net_edge": args.minimum_edge,
            "maximum_signals_per_day": args.maximum_signals_per_day,
            "cash_locked_until_exchange_settlement": True,
            "leverage": False,
            "allocation_order": "decision time, descending contemporaneous edge, stable ticker tie-break",
        },
        "source_files": source_files,
        "source_rows": len(frame),
        "rows_with_probability": int(frame[args.probability_column].notna().sum()),
        "fixed_snapshot_rows": len(snapshots),
        "fixed_snapshot_event_count": len({
            (str(row.get("event_ticker")), str(row.get("decision_time")))
            for row in snapshots
        }),
        "scenarios": scenarios,
    }
    atomic_json(args.output, payload)
    print(json.dumps({
        "output": str(args.output),
        "source_rows": len(frame),
        "rows_with_probability": int(frame[args.probability_column].notna().sum()),
        "fixed_snapshot_rows": len(snapshots),
        "scenarios": [
            {
                key: value for key, value in scenario.items()
                if key in {"slippage_per_contract", "sizing", "trade_count", "contracts", "net_pnl", "ending_cash", "wallet_return", "maximum_drawdown_dollars"}
            }
            for scenario in scenarios
        ],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
