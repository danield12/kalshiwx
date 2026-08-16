from datetime import date, datetime, timezone
from decimal import Decimal

from kalshiwx.nbm_hindcast import (
    central_interval,
    conservative_fee,
    cycle_for,
    decision_time,
    full_kelly_fraction,
    multiclass_brier,
    uncapped_full_kelly_counterfactual,
)


def test_precommitted_cycles_and_decisions() -> None:
    target = date(2026, 8, 12)
    assert cycle_for(target, "high") == datetime(2026, 8, 12, 1, tzinfo=timezone.utc)
    assert cycle_for(target, "low") == datetime(2026, 8, 11, 13, tzinfo=timezone.utc)
    assert decision_time(target, "high") == datetime(2026, 8, 12, 14, tzinfo=timezone.utc)
    assert decision_time(target, "low") == datetime(2026, 8, 12, 2, tzinfo=timezone.utc)


def test_full_kelly_uses_all_in_cost_without_haircut() -> None:
    probability = Decimal("0.70")
    cost = Decimal("0.42")
    assert full_kelly_fraction(probability, cost) == (probability - cost) / (1 - cost)
    assert full_kelly_fraction(Decimal("0.40"), cost) == 0
    assert conservative_fee(Decimal("0.40")) == Decimal("0.02")


def test_scores_and_intervals() -> None:
    pmf = {70: 0.1, 71: 0.2, 72: 0.4, 73: 0.2, 74: 0.1}
    assert central_interval(pmf, 0.8) == (70, 73)
    assert multiclass_brier({72: 1.0}, 72) == 0.0
    assert multiclass_brier({72: 1.0}, 73) == 2.0


def test_uncapped_full_kelly_preserves_cash_locks_and_no_leverage() -> None:
    # Literal values from the seven preselected bounded-replay signals.  The
    # first two overlap: the first loss settles only after signal two is sized.
    values = (
        ("06", "07T11:06:45Z", "0.4000", "0.1200", False),
        ("07", "08T11:06:45Z", "0.8520", "0.5400", True),
        ("08", "09T11:06:45Z", "0.6000", "0.3200", False),
        ("09", "10T11:06:35Z", "0.6000", "0.3100", False),
        ("10", "11T15:36:59Z", "0.3500", "0.1300", False),
        ("11", "12T11:10:49Z", "0.9522", "0.7000", False),
        ("12", "13T11:12:14Z", "0.9438", "0.6600", False),
    )
    signals = [
        {
            "target_date": f"2026-08-{day}",
            "decision_at": f"2026-08-{day}T02:00:00Z",
            "settlement_at": f"2026-08-{settlement}",
            "site": "fixture",
            "kind": "low",
            "ticker": f"FIXTURE-{day}",
            "side": "no",
            "probability": probability,
            "all_in_risk": risk,
            "won": won,
        }
        for day, settlement, probability, risk, won in values
    ]
    result = uncapped_full_kelly_counterfactual(signals)
    summary = result["summary"]
    assert summary["contracts"] == [53, 25, 0, 34, 48, 11, 1]
    assert summary["total_contracts"] == 172
    assert summary["capital_deployed"] == "45.0000"
    assert summary["net_pnl"] == "-20.0000"
    assert summary["ending_wallet"] == "0.0000"
    assert summary["bankroll_return"] == -1.0
    assert summary["peak_realized_equity"] == "25.1400"
    assert summary["maximum_drawdown_dollars"] == "25.1400"
    assert summary["cash_limited_signal_count"] == 3
    rows = result["signals"]
    assert [row["realized_equity_bankroll"] for row in rows] == [
        "20.0000", "20.0000", "13.6400", "25.1400", "25.1400", "14.6000", "8.3600",
    ]
    assert [row["available_cash_before"] for row in rows] == [
        "20.0000", "13.6400", "0.1400", "25.1400", "14.6000", "8.3600", "0.6600",
    ]
    assert all(Decimal(row["available_cash_after_fill"]) >= 0 for row in rows)
