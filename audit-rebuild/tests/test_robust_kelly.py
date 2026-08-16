from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import sqlite3

import pytest

from kalshiwx.paper_cli import main as paper_main
from kalshiwx.paper_engine import PaperLedger
from kalshiwx.robust_kelly import (
    CalibrationEvidence,
    assess_robust_kelly,
    wilson_lower_bound,
)


UTC = timezone.utc


def evidence(*, n: int, wins: int, lower: str, upper: str) -> dict[str, object]:
    return {
        "schema_version": "prequential_binomial_calibration_v1",
        "model_version": "model-v1",
        "as_of": "2026-08-12T23:59:00Z",
        "window_start": "2026-05-01T00:00:00Z",
        "window_end": "2026-08-12T23:00:00Z",
        "source_sha256": "b" * 64,
        "unit": "independent_target_date",
        "sample_size": n,
        "positive_count": wins,
        "probability_bin_lower": lower,
        "probability_bin_upper": upper,
    }


def candidate(
    ticker: str,
    *,
    probability: str,
    ask: str = "0.30",
    calibration: dict[str, object] | None = None,
) -> dict[str, object]:
    value: dict[str, object] = {
        "observed_at": "2026-08-13T14:00:00Z",
        "target_date": "2026-08-13",
        "event_ticker": "EVENT-2026-08-13",
        "ticker": ticker,
        "side": "yes",
        "ask_price": ask,
        "model_probability": probability,
        "quote_source": "test",
        "model_id": "model-v1",
    }
    if calibration is not None:
        value["calibration_evidence"] = calibration
    return value


def test_no_calibration_sample_has_zero_deployable_kelly_but_keeps_research_sample(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "missing.sqlite")
    decision = ledger.evaluate(candidate("MISSING", probability="0.90"))

    assert decision.full_kelly_fraction > 0  # diagnostic only
    assert decision.calibration_status == "calibration_evidence_missing"
    assert decision.robust_kelly_fraction == 0
    assert decision.robust_kelly_contracts == 0
    assert decision.accepted is False
    assert decision.research_sampled is True
    assert ledger.status()["cash"] == "20.0000"
    assert ledger.status()["open_position_count"] == 0
    assert ledger.status()["open_research_sample_count"] == 1
    initialized = ledger.events()[0]["payload"]
    assert initialized["schema_version"] == 2
    assert initialized["sizing_policy"] == "wilson_lower_bound_full_kelly_v1"
    assert initialized["execution_capability"] == (
        "none_public_data_and_virtual_settlement_only"
    )


def test_overconfident_probability_is_replaced_by_calibration_lower_bound(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "overconfident.sqlite")
    decision = ledger.evaluate(candidate(
        "OVERCONFIDENT",
        probability="0.90",
        calibration=evidence(n=100, wins=40, lower="0.85", upper="0.95"),
    ))

    assert decision.full_kelly_fraction > Decimal("0.80")
    assert decision.probability_lower_bound < Decimal("0.34")
    assert decision.lower_bound_net_edge <= 0
    assert decision.robust_kelly_fraction == 0
    assert decision.accepted is False
    assert "lower_bound_edge_not_positive" in decision.reasons


def test_positive_raw_edge_with_nonpositive_lower_bound_edge_deploys_zero(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "uncertain.sqlite")
    decision = ledger.evaluate(candidate(
        "UNCERTAIN",
        probability="0.70",
        ask="0.50",
        calibration=evidence(n=100, wins=60, lower="0.65", upper="0.75"),
    ))

    assert decision.net_edge > 0
    assert decision.lower_bound_net_edge <= 0
    assert decision.robust_kelly_fraction == 0
    assert decision.accepted is False


def test_well_calibrated_positive_lower_bound_uses_full_robust_kelly(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "supported.sqlite")
    decision = ledger.evaluate(candidate(
        "SUPPORTED",
        probability="0.80",
        calibration=evidence(n=500, wins=400, lower="0.75", upper="0.85"),
    ))

    expected = (
        decision.probability_lower_bound - decision.all_in_risk
    ) / (Decimal(1) - decision.all_in_risk)
    assert decision.calibration_status == "supported"
    assert decision.lower_bound_net_edge > Decimal("0.08")
    assert decision.robust_kelly_fraction == expected
    assert decision.robust_kelly_fraction < decision.full_kelly_fraction
    assert decision.robust_kelly_contracts > 0
    assert decision.accepted is True

    fill = next(
        event for event in ledger.events() if event["event_type"] == "paper_fill"
    )
    policy = fill["payload"]["calibration_policy"]
    assert policy["policy"] == "wilson_lower_bound_full_kelly_v1"
    assert policy["calibration_evidence"]["source_sha256"] == "b" * 64
    assert fill["payload"]["raw_full_kelly_diagnostic_only"] is True
    assert fill["payload"]["robust_kelly_contracts_before_caps"] > 0


def test_zero_sized_calibration_record_fails_closed() -> None:
    calibration = CalibrationEvidence.from_mapping(
        evidence(n=0, wins=0, lower="0.75", upper="0.85")
    )
    result = assess_robust_kelly(
        raw_probability=Decimal("0.80"),
        all_in_cost=Decimal("0.33"),
        model_version="model-v1",
        observed_at=datetime(2026, 8, 13, 14, tzinfo=UTC),
        evidence=calibration,
    )
    assert result.calibration_status == "no_calibration_sample"
    assert result.robust_kelly_fraction == 0


def test_deployment_gate_requires_100_independent_dates_and_60_days() -> None:
    too_few = CalibrationEvidence.from_mapping(
        evidence(n=99, wins=99, lower="0.75", upper="0.85")
    )
    result = assess_robust_kelly(
        raw_probability=Decimal("0.80"),
        all_in_cost=Decimal("0.10"),
        model_version="model-v1",
        observed_at=datetime(2026, 8, 13, 14, tzinfo=UTC),
        evidence=too_few,
    )
    assert result.calibration_status == "calibration_sample_below_100_independent_target_dates"
    assert result.robust_kelly_fraction == 0

    short_window_raw = evidence(n=100, wins=100, lower="0.75", upper="0.85")
    short_window_raw["window_start"] = "2026-07-01T00:00:00Z"
    short_window = CalibrationEvidence.from_mapping(short_window_raw)
    result = assess_robust_kelly(
        raw_probability=Decimal("0.80"),
        all_in_cost=Decimal("0.10"),
        model_version="model-v1",
        observed_at=datetime(2026, 8, 13, 14, tzinfo=UTC),
        evidence=short_window,
    )
    assert result.calibration_status == "calibration_window_below_60_days"
    assert result.robust_kelly_fraction == 0


def test_wilson_policy_cannot_be_configured_below_one_sided_95_percent() -> None:
    with pytest.raises(ValueError, match="more aggressive"):
        wilson_lower_bound(90, 100, z_score=Decimal("1.28"))


def test_research_sample_settles_without_touching_deployable_cash(tmp_path) -> None:
    path = tmp_path / "research.sqlite"
    ledger = PaperLedger.create(path)
    decision = ledger.evaluate(candidate("RESEARCH", probability="0.90"))
    assert decision.research_sampled
    settlement = ledger.settle(
        "RESEARCH", "no", effective_at="2026-08-14T00:00:00Z"
    )
    assert settlement["research_only"] is True
    assert ledger.status()["cash"] == "20.0000"
    assert ledger.status()["realized_pnl"] == "0.0000"
    assert ledger.report()["research_sampling"]["virtual_pnl"] == "-0.3300"

    connection = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute(
                "UPDATE ledger_events SET payload_json = '{}' WHERE event_type = 'decision'"
            )
    finally:
        connection.close()


def test_cli_fresh_v2_uncalibrated_candidate_deploys_zero(tmp_path, capsys) -> None:
    import json

    ledger_path = tmp_path / "cli-v2.sqlite"
    candidate_path = tmp_path / "uncalibrated.json"
    candidate_path.write_text(
        json.dumps(candidate("CLI-RESEARCH", probability="0.90")),
        encoding="utf-8",
    )
    assert paper_main([
        "init", "--ledger", str(ledger_path), "--capital", "20",
    ]) == 0
    capsys.readouterr()
    assert paper_main([
        "ingest", "--ledger", str(ledger_path), "--input", str(candidate_path),
    ]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["accepted"] == 0
    assert output["decisions"][0]["robust_kelly_contracts"] == 0
    assert output["decisions"][0]["research_sampled"] is True
    status = PaperLedger(ledger_path).status()
    assert status["cash"] == "20.0000"
    assert status["open_research_sample_count"] == 1
