from datetime import datetime, timezone

from kalshiwx.paper_engine import PaperLedger
from kalshiwx.paper_runner import run_iteration, scheduled_lane, settle_finalized_positions
from kalshiwx.public_scanner import ScanResult


UTC = timezone.utc


def record(ticker: str = "KXTEST-MARKET") -> dict:
    return {
        "observed_at": "2026-08-13T14:02:00Z",
        "target_date": "2026-08-13",
        "event_ticker": "KXTEST-EVENT",
        "ticker": ticker,
        "side": "yes",
        "ask_price": "0.30",
        "model_probability": "0.80",
        "quote_source": "test",
        "model_id": "test-model",
        "calibration_evidence": {
            "schema_version": "prequential_binomial_calibration_v1",
            "model_version": "test-model",
            "as_of": "2026-08-12T23:59:00Z",
            "window_start": "2026-05-01T00:00:00Z",
            "window_end": "2026-08-12T23:00:00Z",
            "source_sha256": "a" * 64,
            "unit": "independent_target_date",
            "sample_size": 1000,
            "positive_count": 800,
            "probability_bin_lower": "0.75",
            "probability_bin_upper": "0.85",
        },
    }


def test_scheduled_lane_is_fixed_to_first_ten_minutes() -> None:
    assert scheduled_lane(datetime(2026, 8, 13, 2, 9, tzinfo=UTC)) == (
        "2026-08-13:low", "low",
    )
    assert scheduled_lane(datetime(2026, 8, 13, 14, 0, tzinfo=UTC)) == (
        "2026-08-13:high", "high",
    )
    assert scheduled_lane(datetime(2026, 8, 13, 14, 10, tzinfo=UTC)) is None
    assert scheduled_lane(datetime(2026, 8, 13, 17, 0, tzinfo=UTC)) is None


def test_finalized_public_market_settles_open_paper_fill(tmp_path) -> None:
    ledger = PaperLedger.create(tmp_path / "ledger.sqlite")
    assert ledger.evaluate(record()).accepted

    settlements = settle_finalized_positions(
        ledger,
        now=datetime(2026, 8, 13, 20, tzinfo=UTC),
        market_fetcher=lambda ticker: {
            "ticker": ticker,
            "status": "finalized",
            "result": "yes",
            "expiration_value": "91.00",
            "updated_time": "2026-08-13T19:59:00Z",
        },
    )
    assert len(settlements) == 1
    assert settlements[0]["settlement_source"] == "kalshi_public_api_finalized"
    assert settlements[0]["settlement_metadata"]["expiration_value"] == "91.00"
    assert ledger.status()["open_position_count"] == 0


def test_runner_executes_each_lane_once(tmp_path, monkeypatch) -> None:
    ledger = PaperLedger.create(tmp_path / "ledger.sqlite")
    calls = []

    def fake_scan(**kwargs):
        calls.append(kwargs)
        return ScanResult(
            scan_id="abc",
            observed_at="2026-08-13T14:02:00Z",
            nbm_cycles=("2026-08-13T01:00:00Z",),
            series_count=20,
            market_count=120,
            forecast_count=40,
            candidates=(record(),),
            errors=(),
        )

    monkeypatch.setattr("kalshiwx.paper_runner.scan_public_markets", fake_scan)
    now = datetime(2026, 8, 13, 14, 2, tzinfo=UTC)
    first = run_iteration(ledger=ledger, data_dir=tmp_path / "paper", now=now)
    second = run_iteration(ledger=ledger, data_dir=tmp_path / "paper", now=now)
    assert first["scan"]["accepted"] == 1
    assert second["scan"] is None
    assert len(calls) == 1
    assert ledger.status()["open_position_count"] == 1


def test_fresh_runner_without_calibration_deploys_zero_and_samples_once(
    tmp_path, monkeypatch
) -> None:
    ledger = PaperLedger.create(tmp_path / "robust-v2.sqlite")
    uncalibrated = record()
    uncalibrated.pop("calibration_evidence")

    monkeypatch.setattr(
        "kalshiwx.paper_runner.scan_public_markets",
        lambda **kwargs: ScanResult(
            scan_id="uncalibrated",
            observed_at="2026-08-13T14:02:00Z",
            nbm_cycles=("2026-08-13T01:00:00Z",),
            series_count=20,
            market_count=120,
            forecast_count=40,
            candidates=(uncalibrated,),
            errors=(),
        ),
    )
    result = run_iteration(
        ledger=ledger,
        data_dir=tmp_path / "paper",
        now=datetime(2026, 8, 13, 14, 2, tzinfo=UTC),
    )

    assert result["scan"]["accepted"] == 0
    assert result["scan"]["research_sampled"] == 1
    assert result["scan"]["decisions"][0]["robust_kelly_contracts"] == 0
    assert result["status"]["cash"] == "20.0000"
    assert result["status"]["open_position_count"] == 0
    assert result["status"]["open_research_sample_count"] == 1
