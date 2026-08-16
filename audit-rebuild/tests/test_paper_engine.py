from __future__ import annotations

import io
import json
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from kalshiwx.paper_cli import main as paper_main
from kalshiwx.paper_engine import (
    CandidateError,
    LedgerError,
    PaperEngineError,
    PaperLedger,
    RiskLimits,
    load_candidate_records,
)


NOW = datetime(2026, 8, 13, 14, 0, tzinfo=timezone.utc)


def fixed_clock() -> datetime:
    return NOW


def candidate(ticker: str, **overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "observed_at": "2026-08-13T14:00:00Z",
        "target_date": "2026-08-13",
        "event_ticker": "KXHIGHTATL-26AUG13",
        "ticker": ticker,
        "side": "yes",
        "ask_price": "0.30",
        "model_probability": "0.80",
        "quote_source": "kalshi_public_api",
        "model_id": "nbm-quantiles-v1",
    }
    record.update(overrides)
    if "calibration_evidence" not in overrides:
        if record.get("model_probability") not in (None, ""):
            probability = Decimal(str(record["model_probability"]))
        else:
            yes_probability = Decimal(str(record["model_yes_probability"]))
            probability = yes_probability if record["side"] == "yes" else Decimal(1) - yes_probability
        sample_size = 1000
        positive_count = int(probability * sample_size)
        record["calibration_evidence"] = {
            "schema_version": "prequential_binomial_calibration_v1",
            "model_version": str(record["model_id"]),
            "as_of": "2026-08-12T23:59:00Z",
            "window_start": "2026-05-01T00:00:00Z",
            "window_end": "2026-08-12T23:00:00Z",
            "source_sha256": "0" * 64,
            "unit": "independent_target_date",
            "sample_size": sample_size,
            "positive_count": positive_count,
            "probability_bin_lower": str(max(Decimal(0), probability - Decimal("0.05"))),
            "probability_bin_upper": str(min(Decimal(1), probability + Decimal("0.05"))),
        }
    return record


def test_default_capital_ceiling_requires_explicit_policy(tmp_path) -> None:
    with pytest.raises(LedgerError, match="exceeds configured ceiling"):
        PaperLedger.create(tmp_path / "too-large.sqlite", starting_capital="20.01")

    explicit = RiskLimits(max_starting_capital=Decimal("25"))
    ledger = PaperLedger.create(
        tmp_path / "explicit.sqlite",
        starting_capital="25",
        limits=explicit,
        clock=fixed_clock,
    )
    assert ledger.status()["starting_capital"] == "25.0000"


def test_accepted_candidate_persists_snapshots_fill_and_raw_metadata(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    result = ledger.evaluate(candidate("KXHIGHTATL-26AUG13-T90"))

    assert result.accepted is True
    assert result.reasons == ()
    assert result.execution_price == Decimal("0.3100")
    assert result.estimated_fee == Decimal("0.0200")
    assert result.all_in_risk == Decimal("0.3300")
    assert result.net_edge == Decimal("0.4700")
    assert result.full_kelly_fraction.quantize(Decimal("0.0001")) == Decimal("0.7015")
    assert result.full_kelly_target_risk == Decimal("14.0299")
    assert result.full_kelly_contracts == 42

    status = ledger.status()
    assert status["cash"] == "19.6700"
    assert status["open_risk"] == "0.3300"
    assert status["open_position_count"] == 1
    assert status["quote_snapshots"] == 1
    assert status["model_snapshots"] == 1

    events = ledger.events()
    assert [event["event_type"] for event in events] == [
        "ledger_initialized",
        "quote_snapshot",
        "model_snapshot",
        "decision",
        "paper_fill",
    ]
    assert events[1]["payload"]["raw_candidate"]["target_date"] == "2026-08-13"
    assert events[2]["payload"]["model_version"] == "nbm-quantiles-v1"
    assert events[3]["payload"]["sizing_method"] == "robust_lower_confidence_bound_full_kelly"
    assert events[3]["payload"]["raw_full_kelly_diagnostic_only"] is True
    assert events[3]["payload"]["calibration_policy"]["calibration_status"] == "supported"
    assert events[4]["payload"]["contracts_after_caps"] == 1


def test_full_kelly_is_not_fractionally_scaled_or_rounded_up(tmp_path) -> None:
    with pytest.raises(PaperEngineError, match="locked to full Kelly"):
        RiskLimits(kelly_multiplier=Decimal("0.25"))

    # A tiny wallet can have positive expected edge while full Kelly supports
    # less than one whole contract. The engine skips instead of forcing one.
    limits = RiskLimits(max_starting_capital=Decimal("20"), min_net_edge=Decimal("0"))
    ledger = PaperLedger.create(
        tmp_path / "tiny.sqlite",
        starting_capital="0.05",
        limits=limits,
        clock=fixed_clock,
    )
    result = ledger.evaluate(
        candidate("KXTEST-TINY", ask_price="0.01", model_probability="0.10")
    )
    assert result.net_edge > 0
    assert result.full_kelly_contracts == 0
    assert result.accepted is False
    assert result.reasons == ("robust_kelly_below_one_contract",)


def test_record_slippage_can_only_make_policy_more_conservative(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    result = ledger.evaluate(
        candidate(
            "KXHIGHTATL-26AUG13-T91",
            ask_price="0.30",
            slippage_buffer="0.03",
        )
    )
    assert result.execution_price == Decimal("0.3300")
    fill = next(event for event in ledger.events() if event["event_type"] == "paper_fill")
    assert fill["payload"]["slippage"] == "0.0300"


def test_low_edge_rejection_still_persists_quote_model_and_decision(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    result = ledger.evaluate(
        candidate(
            "KXHIGHTATL-26AUG13-T92",
            ask_price="0.50",
            model_probability="0.58",
        )
    )
    assert result.accepted is False
    assert result.reasons == ("lower_bound_edge_below_minimum",)
    assert [event["event_type"] for event in ledger.events()][-4:] == [
        "quote_snapshot",
        "model_snapshot",
        "decision",
        "research_sample_fill",
    ]
    assert ledger.status()["open_position_count"] == 0


def test_one_contract_per_market_even_after_settlement(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    ticker = "KXHIGHTATL-26AUG13-T90"
    assert ledger.evaluate(candidate(ticker)).accepted
    settlement = ledger.settle(ticker, "yes", effective_at="2026-08-13T20:00:00Z")
    assert settlement["won"] is True
    assert settlement["realized_pnl"] == "0.6700"

    second = ledger.evaluate(candidate(ticker, observed_at="2026-08-13T21:00:00Z"))
    assert second.accepted is False
    assert second.reasons == (
        "market_already_traded",
        "event_already_traded",
        "max_trades_per_target_date",
    )
    report = ledger.report()
    assert report["settled_trades"] == 1
    assert report["wins"] == 1
    assert report["settled_cost_basis"] == "0.3300"
    assert report["realized_pnl"] == "0.6700"
    assert report["rejection_reasons"] == {
        "event_already_traded": 1,
        "market_already_traded": 1,
        "max_trades_per_target_date": 1,
    }


def test_total_open_risk_rejects_third_position(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    for index, suffix in enumerate(("T90", "T91"), 13):
        result = ledger.evaluate(
            candidate(
                f"KXHIGHTATL-26AUG13-{suffix}",
                ask_price="0.70",
                model_probability="1.00",
                event_ticker=f"EVENT-{suffix}",
                target_date=f"2026-08-{index}",
            )
        )
        assert result.accepted is True
    rejected = ledger.evaluate(
        candidate(
            "KXHIGHTATL-26AUG13-T92",
            ask_price="0.70",
            model_probability="1.00",
            event_ticker="EVENT-T92",
            target_date="2026-08-15",
        )
    )
    assert rejected.accepted is False
    assert rejected.reasons == ("max_total_open_risk",)
    assert ledger.status()["open_risk"] == "1.4600"


def test_daily_stop_uses_realized_settlements_on_utc_date(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    tickers = ["KXTEST-ONE", "KXTEST-TWO"]
    for index, ticker in enumerate(tickers, 1):
        assert ledger.evaluate(
            candidate(
                ticker,
                ask_price="0.50",
                model_probability="0.95",
                event_ticker=f"EVENT-{index}",
                target_date=f"2026-08-{12 + index}",
            )
        ).accepted
        ledger.settle(ticker, "no", effective_at="2026-08-13T20:00:00Z")

    status = ledger.status()
    assert status["daily_realized_pnl_utc"] == {"2026-08-13": "-1.0600"}
    assert status["stopped"]["daily_loss_dates_utc"] == ["2026-08-13"]

    rejected = ledger.evaluate(
        candidate(
            "KXTEST-THREE",
            event_ticker="EVENT-THREE",
            target_date="2026-08-15",
            observed_at="2026-08-13T21:00:00Z",
        )
    )
    assert rejected.accepted is False
    assert rejected.reasons == ("daily_loss_stop",)

    next_day = ledger.evaluate(
        candidate(
            "KXTEST-FOUR",
            event_ticker="EVENT-FOUR",
            target_date="2026-08-16",
            observed_at="2026-08-14T14:00:00Z",
        )
    )
    assert next_day.accepted is True


def test_total_drawdown_stop_does_not_reset_next_day(tmp_path) -> None:
    limits = RiskLimits(total_drawdown_stop=Decimal("0.50"))
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", limits=limits, clock=fixed_clock)
    assert ledger.evaluate(
        candidate("KXTEST-ONE", ask_price="0.50", model_probability="0.95")
    ).accepted
    ledger.settle("KXTEST-ONE", "no", effective_at="2026-08-13T20:00:00Z")

    result = ledger.evaluate(
        candidate(
            "KXTEST-TWO",
            event_ticker="EVENT-TWO",
            target_date="2026-08-14",
            observed_at="2026-08-14T14:00:00Z",
        )
    )
    assert result.accepted is False
    assert result.reasons == ("total_drawdown_stop",)


def test_events_are_protected_against_update_and_delete(tmp_path) -> None:
    path = tmp_path / "paper.sqlite"
    PaperLedger.create(path, clock=fixed_clock)
    connection = sqlite3.connect(path)
    try:
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("UPDATE ledger_events SET event_type = 'changed'")
        connection.rollback()
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            connection.execute("DELETE FROM ledger_events")
    finally:
        connection.close()


def test_duplicate_candidate_is_rejected_without_a_second_fill(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    record = candidate("KXTEST-ONE")
    assert ledger.evaluate(record).accepted
    duplicate = ledger.evaluate(record)
    assert duplicate.accepted is False
    assert duplicate.reasons == (
        "duplicate_candidate",
        "market_already_traded",
        "event_already_traded",
        "max_trades_per_target_date",
    )
    assert sum(event["event_type"] == "paper_fill" for event in ledger.events()) == 1


def test_candidate_validation_and_yes_probability_conversion() -> None:
    from kalshiwx.paper_engine import Candidate

    parsed = Candidate.from_mapping(
        candidate("KXTEST-NO", side="no", model_probability=None, model_yes_probability="0.2")
    )
    assert parsed.model_probability == Decimal("0.8000")
    with pytest.raises(CandidateError, match="timezone"):
        Candidate.from_mapping(candidate("KXTEST-BAD", observed_at="2026-08-13T14:00:00"))


def test_one_trade_per_event_and_target_date(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "paper.sqlite", clock=fixed_clock)
    assert ledger.evaluate(candidate("KXTEST-A", event_ticker="EVENT-A")).accepted

    same_event = ledger.evaluate(candidate(
        "KXTEST-B", event_ticker="EVENT-A", target_date="2026-08-14",
    ))
    assert same_event.accepted is False
    assert same_event.reasons == ("event_already_traded",)

    same_date = ledger.evaluate(candidate(
        "KXTEST-C", event_ticker="EVENT-C", target_date="2026-08-13",
    ))
    assert same_date.accepted is False
    assert same_date.reasons == ("max_trades_per_target_date",)


def test_load_json_jsonl_and_csv() -> None:
    json_records = list(
        load_candidate_records(
            io.StringIO(json.dumps({"candidates": [candidate("A"), candidate("B")]})),
            input_format="json",
        )
    )
    assert [record["ticker"] for record in json_records] == ["A", "B"]

    jsonl = "\n".join(json.dumps(candidate(ticker)) for ticker in ("C", "D"))
    assert len(list(load_candidate_records(io.StringIO(jsonl), input_format="jsonl"))) == 2

    csv_text = (
        "observed_at,ticker,side,ask,model_probability\n"
        "2026-08-13T14:00:00Z,E,yes,0.30,0.80\n"
    )
    csv_records = list(load_candidate_records(io.StringIO(csv_text), input_format="csv"))
    assert csv_records[0]["ticker"] == "E"


def test_cli_end_to_end(tmp_path, capsys) -> None:
    ledger_path = tmp_path / "cli.sqlite"
    input_path = tmp_path / "candidate.json"
    input_path.write_text(json.dumps(candidate("KXTEST-CLI")), encoding="utf-8")

    assert paper_main(["init", "--ledger", str(ledger_path), "--capital", "20"]) == 0
    capsys.readouterr()
    assert paper_main(
        ["ingest", "--ledger", str(ledger_path), "--input", str(input_path)]
    ) == 0
    ingest_output = json.loads(capsys.readouterr().out)
    assert ingest_output["accepted"] == 1

    assert paper_main(["status", "--ledger", str(ledger_path)]) == 0
    status_output = json.loads(capsys.readouterr().out)
    assert status_output["mode"] == "paper_only"
    assert status_output["open_position_count"] == 1

    assert paper_main(["report", "--ledger", str(ledger_path)]) == 0
    report_output = json.loads(capsys.readouterr().out)
    assert report_output["simulated_fills"] == 1
