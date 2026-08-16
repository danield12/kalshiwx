from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from kalshiwx.legacy_replay import (
    ReplayCandidate,
    candidates_from_snapshots,
    conservative_order_fee,
    fixed_decision_time,
    full_kelly_fraction,
    replay_wallet,
    select_candidates,
    select_fixed_complete_event_curves,
    select_one_per_ticker,
    select_fixed_snapshots,
)


def test_fixed_decision_times_are_lane_specific() -> None:
    assert fixed_decision_time(date(2026, 2, 12), "tmin").hour == 2
    assert fixed_decision_time(date(2026, 2, 12), "tmax").hour == 14


def test_snapshot_selection_rejects_future_and_stale_rows() -> None:
    records = [
        {"ticker": "A", "target_date": "2026-02-12", "temp_type": "tmax", "snapshot_time": "2026-02-12T13:00:00Z", "v": 1},
        {"ticker": "A", "target_date": "2026-02-12", "temp_type": "tmax", "snapshot_time": "2026-02-12T14:00:00Z", "v": 2},
        {"ticker": "A", "target_date": "2026-02-12", "temp_type": "tmax", "snapshot_time": "2026-02-12T14:01:00Z", "v": 3},
        {"ticker": "B", "target_date": "2026-02-12", "temp_type": "tmax", "snapshot_time": "2026-02-12T12:59:59Z", "v": 4},
    ]
    selected = select_fixed_snapshots(records, maximum_age_seconds=3600)
    assert [(row["ticker"], row["v"]) for row in selected] == [("A", 2)]


def test_complete_curve_selection_falls_back_as_one_atomic_six_contract_curve() -> None:
    records = []
    for index in range(6):
        base = {
            "ticker": f"A{index}",
            "event_ticker": "EVENT",
            "target_date": "2026-02-12",
            "temp_type": "tmax",
            "complete_contract_curve": True,
            "prob": 1.0 / 6.0,
        }
        records.append({**base, "snapshot_time": "2026-02-12T13:00:00Z"})
        if index < 5:
            # A per-ticker selector would mix these five later rows with the
            # sixth contract's older row, which is not a coherent curve.
            records.append({**base, "snapshot_time": "2026-02-12T14:00:00Z"})

    selected = select_fixed_complete_event_curves(
        records,
        probability_column="prob",
    )
    assert len(selected) == 6
    assert {row["snapshot_time"] for row in selected} == {
        "2026-02-12T13:00:00+00:00"
    }
    assert sum(row["prob"] for row in selected) == pytest.approx(1.0)


def test_complete_curve_selection_rejects_partial_or_non_normalized_curve() -> None:
    partial = [{
        "ticker": f"A{index}",
        "event_ticker": "EVENT",
        "target_date": "2026-02-12",
        "temp_type": "tmax",
        "snapshot_time": "2026-02-12T14:00:00Z",
        "complete_contract_curve": True,
        "prob": 0.1,
    } for index in range(5)]
    assert select_fixed_complete_event_curves(
        partial, probability_column="prob"
    ) == []

    non_normalized = partial + [{**partial[0], "ticker": "A5"}]
    assert select_fixed_complete_event_curves(
        non_normalized, probability_column="prob"
    ) == []


def test_full_kelly_uses_all_in_cost() -> None:
    assert conservative_order_fee(0.5) == 0.02
    assert full_kelly_fraction(0.7, 0.52) == pytest.approx((0.7 - 0.52) / 0.48)
    assert full_kelly_fraction(0.5, 0.52) == 0


def test_batch_fee_uses_exact_decimal_execution_price() -> None:
    candidate = ReplayCandidate(
        ticker="A",
        event_ticker="E",
        target_date="2026-02-12",
        city="x",
        temp_type="tmax",
        side="yes",
        probability=0.999,
        quoted_ask=0.23,
        outcome=True,
        decision_at="2026-02-12T14:00:00Z",
        settlement_at="2026-02-13T12:00:00Z",
        quote_age_seconds=0,
        slippage_per_contract=0.07,
    )
    result = replay_wallet(
        [candidate],
        starting_cash=100.0,
        sizing="full_kelly",
        maximum_contracts=100,
    )
    assert result["trades"][0]["execution_price"] == pytest.approx(0.30)
    assert result["trades"][0]["fee"] == pytest.approx(1.47)
    assert result["trades"][0]["cost"] == pytest.approx(31.47)
    assert conservative_order_fee(Decimal("0.30"), 100) == pytest.approx(1.47)


def _candidate(
    ticker: str,
    *,
    decision: str,
    settlement: str,
    outcome: bool,
    probability: float = 0.8,
    ask: float = 0.4,
) -> ReplayCandidate:
    return ReplayCandidate(
        ticker=ticker,
        event_ticker=ticker,
        target_date="2026-02-12",
        city="x",
        temp_type="tmax",
        side="yes",
        probability=probability,
        quoted_ask=ask,
        outcome=outcome,
        decision_at=decision,
        settlement_at=settlement,
        quote_age_seconds=0,
    )


def test_wallet_locks_cash_until_settlement() -> None:
    candidates = [
        _candidate("A", decision="2026-02-12T14:00:00Z", settlement="2026-02-13T12:00:00Z", outcome=True, ask=0.60),
        _candidate("B", decision="2026-02-12T15:00:00Z", settlement="2026-02-13T12:00:00Z", outcome=True, ask=0.60),
    ]
    result = replay_wallet(candidates, starting_cash=0.70, sizing="one_contract")
    assert result["trade_count"] == 1
    assert result["cash_limited_signals"] == 1


def test_wallet_releases_settled_payout_before_later_entry() -> None:
    candidates = [
        _candidate("A", decision="2026-02-12T14:00:00Z", settlement="2026-02-13T12:00:00Z", outcome=True, ask=0.60),
        _candidate("B", decision="2026-02-13T13:00:00Z", settlement="2026-02-14T12:00:00Z", outcome=False, ask=0.60),
    ]
    result = replay_wallet(candidates, starting_cash=0.70, sizing="one_contract")
    assert result["trade_count"] == 2
    expected = 0.70 + (1 - 0.62) - 0.62
    assert result["ending_cash"] == pytest.approx(expected)


def test_full_kelly_never_leverages_cash() -> None:
    candidate = _candidate(
        "A",
        decision="2026-02-12T14:00:00Z",
        settlement="2026-02-13T12:00:00Z",
        outcome=False,
        probability=0.99,
        ask=0.40,
    )
    result = replay_wallet([candidate], starting_cash=2.0, sizing="full_kelly")
    assert result["trade_count"] == 1
    assert result["trades"][0]["cost"] <= 2.0
    assert result["ending_cash"] >= 0


def test_best_event_selects_only_one_side_for_the_event() -> None:
    yes = ReplayCandidate(
        ticker="YES",
        event_ticker="EVENT",
        target_date="2026-02-12",
        city="x",
        temp_type="tmax",
        side="yes",
        probability=0.80,
        quoted_ask=0.40,
        outcome=True,
        decision_at="2026-02-12T14:00:00Z",
        settlement_at="2026-02-13T12:00:00Z",
        quote_age_seconds=0,
    )
    no = ReplayCandidate(
        ticker="NO",
        event_ticker="EVENT",
        target_date="2026-02-12",
        city="x",
        temp_type="tmax",
        side="no",
        probability=0.75,
        quoted_ask=0.35,
        outcome=False,
        decision_at="2026-02-12T14:00:00Z",
        settlement_at="2026-02-13T12:00:00Z",
        quote_age_seconds=0,
    )
    selected = select_candidates(
        [yes, no], minimum_edge=0.02, selector="best_event"
    )
    assert len(selected) == 1
    assert selected[0] == yes


def test_first_crossing_does_not_replace_entry_with_future_better_price() -> None:
    early = _candidate(
        "A",
        decision="2026-02-12T14:00:00Z",
        settlement="2026-02-13T12:00:00Z",
        outcome=True,
        probability=0.9,
        ask=0.60,
    )
    late = _candidate(
        "A",
        decision="2026-02-12T15:00:00Z",
        settlement="2026-02-13T12:00:00Z",
        outcome=True,
        probability=0.9,
        ask=0.20,
    )
    first = select_one_per_ticker(
        [late, early], minimum_edge=0.02, policy="first_crossing"
    )
    hindsight = select_one_per_ticker(
        [late, early], minimum_edge=0.02, policy="hindsight_best_edge"
    )
    assert first == [early]
    assert hindsight == [late]


def test_scalar_settlement_uses_exact_selected_side_payout() -> None:
    rows = [{
        "ticker": "A",
        "event_ticker": "E",
        "target_date": "2026-02-24",
        "city": "dc",
        "temp_type": "tmax",
        "decision_time": "2026-02-24T14:00:00Z",
        "snapshot_time": "2026-02-24T14:00:00Z",
        "settlement_ts": "2026-02-25T12:00:00Z",
        "result": "scalar",
        "yes_outcome": 0.99,
        "quote_age_seconds": 0,
        "yes_bid_close_dollars": 0.20,
        "yes_ask_close_dollars": 0.21,
        "prob": 0.10,
    }]
    candidate = candidates_from_snapshots(
        rows, probability_column="prob", side_policy="no"
    )[0]
    assert candidate.outcome is False
    assert candidate.payout == pytest.approx(0.01)
    result = replay_wallet([candidate], starting_cash=2.0, sizing="one_contract")
    assert result["trades"][0]["settled_pnl"] == pytest.approx(0.01 - 0.82)
