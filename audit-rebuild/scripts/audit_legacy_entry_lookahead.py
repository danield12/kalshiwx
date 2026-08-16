#!/usr/bin/env python3
"""Reproduce the legacy best-price result and compare an online entry rule."""

from __future__ import annotations

import argparse
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from kalshiwx.legacy_replay import (
    candidates_from_snapshots,
    replay_wallet,
    select_one_per_ticker,
)


DEFAULT_DATASET = Path("/Users/cameronmyers/weather_kalshi_bot/data/research_feature_store.parquet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=Path("artifacts/legacy_entry_lookahead/result.json"))
    parser.add_argument("--test-start", type=date.fromisoformat, default=date(2026, 2, 15))
    parser.add_argument("--test-end", type=date.fromisoformat, default=date(2026, 3, 20))
    parser.add_argument("--minimum-edge", type=float, default=0.02)
    parser.add_argument("--starting-cash", type=float, default=1000.0)
    parser.add_argument("--slippage", type=float, default=0.0)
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
        "yes_bid_close_dollars", "yes_ask_close_dollars", "base_model_prob",
        "hours_to_close",
    ]
    frame = pd.read_parquet(args.dataset, columns=columns)
    dates = frame["target_date"].astype(str)
    frame = frame[
        (dates >= args.test_start.isoformat())
        & (dates <= args.test_end.isoformat())
        & (frame["hours_to_close"] >= 0)
        & (frame["hours_to_close"] <= 48)
    ].copy()
    frame["target_date"] = frame["target_date"].astype(str)
    frame["snapshot_time"] = pd.to_datetime(frame["snapshot_time"], utc=True)
    frame["decision_time"] = frame["snapshot_time"]
    frame["quote_age_seconds"] = 0
    all_candidates = candidates_from_snapshots(
        frame.to_dict(orient="records"),
        probability_column="base_model_prob",
        side_policy="no",
        slippage_per_contract=args.slippage,
    )

    replays = {}
    selected_by_policy = {}
    for policy in ("first_crossing", "hindsight_best_edge"):
        selected = select_one_per_ticker(
            all_candidates,
            minimum_edge=args.minimum_edge,
            policy=policy,
        )
        selected_by_policy[policy] = selected
        replays[policy] = replay_wallet(
            selected,
            starting_cash=args.starting_cash,
            sizing="one_contract",
        )

    first = replays["first_crossing"]
    hindsight = replays["hindsight_best_edge"]
    same_tickers = {
        item.ticker for item in selected_by_policy["first_crossing"]
    } == {
        item.ticker for item in selected_by_policy["hindsight_best_edge"]
    }
    payload = {
        "schema_version": "kalshiwx_legacy_entry_lookahead_audit_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(args.dataset),
            "bytes": args.dataset.stat().st_size,
            "sha256": sha256(args.dataset),
            "rows_in_frozen_test_window": len(frame),
        },
        "frozen_rule": {
            "test_start": args.test_start.isoformat(),
            "test_end": args.test_end.isoformat(),
            "probability": "base_model_prob (itself full-sample/leaked)",
            "side": "no",
            "minimum_net_edge": args.minimum_edge,
            "hours_to_close": [0, 48],
            "fee": "conservative isolated taker order rounded up to one cent",
            "slippage_per_contract": args.slippage,
            "one_contract_per_ticker": True,
        },
        "same_eligible_ticker_set": same_tickers,
        "online_first_crossing": first,
        "legacy_hindsight_best_edge": hindsight,
        "lookahead_pnl_inflation_dollars": hindsight["net_pnl"] - first["net_pnl"],
        "lookahead_capital_discount_dollars": first["capital_deployed"] - hindsight["capital_deployed"],
        "interpretation": (
            "Both policies see the same model probabilities and eligible tickers. "
            "The online policy commits at the first threshold crossing; the legacy "
            "policy searches the entire future price path and keeps the cheapest entry."
        ),
    }
    atomic_json(args.output, payload)
    print(json.dumps({
        "output": str(args.output),
        "same_eligible_ticker_set": same_tickers,
        "first_crossing": {key: first[key] for key in (
            "trade_count", "wins", "losses", "capital_deployed", "fees", "net_pnl", "ending_cash"
        )},
        "hindsight_best_edge": {key: hindsight[key] for key in (
            "trade_count", "wins", "losses", "capital_deployed", "fees", "net_pnl", "ending_cash"
        )},
        "lookahead_pnl_inflation_dollars": payload["lookahead_pnl_inflation_dollars"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
