"""A deliberately paper-only, event-sourced trading ledger.

This module has no HTTP client and no order-submission path.  It accepts
already-normalized market/model observations, applies conservative risk gates,
and records every observation, decision, simulated fill, and settlement as an
immutable SQLite event.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_CEILING, ROUND_FLOOR
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, TextIO

from .robust_kelly import (
    CalibrationError,
    CalibrationEvidence,
    assess_robust_kelly,
)


ZERO = Decimal("0")
ONE = Decimal("1")
MONEY_QUANTUM = Decimal("0.0001")


class PaperEngineError(ValueError):
    """Base error for invalid paper-ledger operations."""


class CandidateError(PaperEngineError):
    """Raised when a candidate is not in the normalized input format."""


class LedgerError(PaperEngineError):
    """Raised when a ledger cannot perform the requested transition."""


def _decimal(value: Any, field: str) -> Decimal:
    if isinstance(value, bool) or value is None:
        raise CandidateError(f"{field} must be a decimal number")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise CandidateError(f"{field} must be a decimal number") from exc
    if not result.is_finite():
        raise CandidateError(f"{field} must be finite")
    return result


def _money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANTUM)


def _decimal_text(value: Decimal) -> str:
    return format(_money(value), "f")


def _round_up(value: Decimal, increment: Decimal) -> Decimal:
    units = (value / increment).to_integral_value(rounding=ROUND_CEILING)
    return _money(units * increment)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _timestamp(value: str | datetime, field: str = "timestamp") -> str:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(text)
        except ValueError as exc:
            raise CandidateError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise CandidateError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _json_safe(value: Any) -> Any:
    """Return a JSON-compatible copy without silently dropping input fields."""

    return json.loads(json.dumps(value, default=str, sort_keys=True))


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class RiskLimits:
    """Immutable risk policy embedded in a ledger's first event.

    The default policy is intentionally sized for the user's $20 experiment.
    A caller must construct an explicit policy to raise the capital ceiling.
    """

    max_starting_capital: Decimal = Decimal("20.00")
    max_contracts_per_market: int = 1
    max_trades_per_target_date: int = 1
    max_total_open_risk: Decimal = Decimal("2.00")
    daily_loss_stop: Decimal = Decimal("1.00")
    total_drawdown_stop: Decimal = Decimal("2.00")
    min_net_edge: Decimal = Decimal("0.08")
    slippage_per_contract: Decimal = Decimal("0.01")
    fee_rate: Decimal = Decimal("0.07")
    fee_rounding: Decimal = Decimal("0.01")
    minimum_fee_per_contract: Decimal = Decimal("0.02")
    kelly_multiplier: Decimal = Decimal("1.00")
    research_sampling_enabled: bool = True
    max_research_samples_per_target_date: int = 1

    def __post_init__(self) -> None:
        decimal_fields = (
            "max_starting_capital",
            "max_total_open_risk",
            "daily_loss_stop",
            "total_drawdown_stop",
            "min_net_edge",
            "slippage_per_contract",
            "fee_rate",
            "fee_rounding",
            "minimum_fee_per_contract",
            "kelly_multiplier",
        )
        for name in decimal_fields:
            raw = getattr(self, name)
            value = raw if isinstance(raw, Decimal) else _decimal(raw, name)
            object.__setattr__(self, name, value)
        if self.max_starting_capital <= ZERO:
            raise PaperEngineError("max_starting_capital must be positive")
        if self.max_contracts_per_market != 1:
            raise PaperEngineError("paper engine requires exactly one contract per market")
        if self.max_trades_per_target_date < 1:
            raise PaperEngineError("max_trades_per_target_date must be positive")
        if self.max_total_open_risk <= ZERO:
            raise PaperEngineError("max_total_open_risk must be positive")
        if self.daily_loss_stop <= ZERO or self.total_drawdown_stop <= ZERO:
            raise PaperEngineError("loss stops must be positive")
        if not ZERO <= self.min_net_edge < ONE:
            raise PaperEngineError("min_net_edge must be in [0, 1)")
        if not ZERO <= self.slippage_per_contract < ONE:
            raise PaperEngineError("slippage_per_contract must be in [0, 1)")
        if self.fee_rate < ZERO:
            raise PaperEngineError("fee_rate cannot be negative")
        if self.fee_rounding <= ZERO:
            raise PaperEngineError("fee_rounding must be positive")
        if not ZERO <= self.minimum_fee_per_contract < ONE:
            raise PaperEngineError("minimum_fee_per_contract must be in [0, 1)")
        if self.kelly_multiplier != ONE:
            raise PaperEngineError(
                "this wallet is locked to full Kelly (kelly_multiplier must equal 1)"
            )
        if not isinstance(self.research_sampling_enabled, bool):
            raise PaperEngineError("research_sampling_enabled must be boolean")
        if self.max_research_samples_per_target_date != 1:
            raise PaperEngineError(
                "research sampling is locked to at most one virtual contract per target date"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_starting_capital": _decimal_text(self.max_starting_capital),
            "max_contracts_per_market": self.max_contracts_per_market,
            "max_trades_per_target_date": self.max_trades_per_target_date,
            "max_total_open_risk": _decimal_text(self.max_total_open_risk),
            "daily_loss_stop": _decimal_text(self.daily_loss_stop),
            "total_drawdown_stop": _decimal_text(self.total_drawdown_stop),
            "min_net_edge": _decimal_text(self.min_net_edge),
            "slippage_per_contract": _decimal_text(self.slippage_per_contract),
            "fee_rate": _decimal_text(self.fee_rate),
            "fee_rounding": _decimal_text(self.fee_rounding),
            "minimum_fee_per_contract": _decimal_text(self.minimum_fee_per_contract),
            "kelly_multiplier": _decimal_text(self.kelly_multiplier),
            "research_sampling_enabled": self.research_sampling_enabled,
            "max_research_samples_per_target_date": self.max_research_samples_per_target_date,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "RiskLimits":
        allowed = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise PaperEngineError(f"unknown risk setting(s): {', '.join(unknown)}")
        return cls(**dict(values))


@dataclass(frozen=True)
class Candidate:
    market_ticker: str
    event_ticker: str
    target_date: str
    observed_at: str
    side: str
    ask: Decimal
    model_probability: Decimal
    quote_source: str
    model_version: str
    quoted_fee: Decimal | None
    slippage_buffer: Decimal | None
    calibration_evidence: CalibrationEvidence | None
    raw: dict[str, Any]

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "Candidate":
        ticker = str(raw.get("market_ticker", raw.get("ticker", ""))).strip().upper()
        if not ticker or any(character.isspace() for character in ticker):
            raise CandidateError("market_ticker is required and cannot contain whitespace")
        side = str(raw.get("side", "")).strip().lower()
        if side not in {"yes", "no"}:
            raise CandidateError("side must be 'yes' or 'no'")
        if "observed_at" not in raw:
            raise CandidateError("observed_at is required")
        observed_at = _timestamp(str(raw["observed_at"]), "observed_at")
        event_ticker = str(raw.get("event_ticker", ticker)).strip().upper()
        if not event_ticker or any(character.isspace() for character in event_ticker):
            raise CandidateError("event_ticker cannot contain whitespace")
        target_date = str(raw.get("target_date", observed_at[:10])).strip()
        try:
            date.fromisoformat(target_date)
        except ValueError as exc:
            raise CandidateError("target_date must be an ISO-8601 date") from exc
        ask = _decimal(raw.get("ask", raw.get("ask_price")), "ask")
        if not ZERO < ask < ONE:
            raise CandidateError("ask must be strictly between 0 and 1")

        if "model_probability" in raw and raw.get("model_probability") not in (None, ""):
            probability = _decimal(raw["model_probability"], "model_probability")
        elif "model_yes_probability" in raw and raw.get("model_yes_probability") not in (None, ""):
            yes_probability = _decimal(raw["model_yes_probability"], "model_yes_probability")
            probability = yes_probability if side == "yes" else ONE - yes_probability
        else:
            raise CandidateError("model_probability or model_yes_probability is required")
        if not ZERO <= probability <= ONE:
            raise CandidateError("model probability must be in [0, 1]")

        quoted_fee_raw = raw.get("fee_dollars")
        quoted_fee = None
        if quoted_fee_raw not in (None, ""):
            quoted_fee = _decimal(quoted_fee_raw, "fee_dollars")
            if quoted_fee < ZERO:
                raise CandidateError("fee_dollars cannot be negative")

        slippage_raw = raw.get("slippage_buffer")
        slippage_buffer = None
        if slippage_raw not in (None, ""):
            slippage_buffer = _decimal(slippage_raw, "slippage_buffer")
            if not ZERO <= slippage_buffer < ONE:
                raise CandidateError("slippage_buffer must be in [0, 1)")

        calibration_raw = raw.get("calibration_evidence")
        if calibration_raw is None:
            calibration_evidence = None
        elif not isinstance(calibration_raw, Mapping):
            raise CandidateError("calibration_evidence must be an object")
        else:
            try:
                calibration_evidence = CalibrationEvidence.from_mapping(calibration_raw)
            except CalibrationError as exc:
                raise CandidateError(str(exc)) from exc

        return cls(
            market_ticker=ticker,
            event_ticker=event_ticker,
            target_date=target_date,
            observed_at=observed_at,
            side=side,
            ask=_money(ask),
            model_probability=_money(probability),
            quote_source=str(raw.get("quote_source", "unspecified")).strip() or "unspecified",
            model_version=str(raw.get("model_version", raw.get("model_id", "unspecified"))).strip()
            or "unspecified",
            quoted_fee=_money(quoted_fee) if quoted_fee is not None else None,
            slippage_buffer=_money(slippage_buffer) if slippage_buffer is not None else None,
            calibration_evidence=calibration_evidence,
            raw=_json_safe(dict(raw)),
        )

    @property
    def fingerprint(self) -> str:
        normalized = {
            "market_ticker": self.market_ticker,
            "event_ticker": self.event_ticker,
            "target_date": self.target_date,
            "observed_at": self.observed_at,
            "side": self.side,
            "ask": _decimal_text(self.ask),
            "model_probability": _decimal_text(self.model_probability),
            "quote_source": self.quote_source,
            "model_version": self.model_version,
            "quoted_fee": _decimal_text(self.quoted_fee) if self.quoted_fee is not None else None,
            "slippage_buffer": (
                _decimal_text(self.slippage_buffer) if self.slippage_buffer is not None else None
            ),
            "calibration_evidence": (
                self.calibration_evidence.to_dict()
                if self.calibration_evidence is not None
                else None
            ),
        }
        return hashlib.sha256(_canonical_json(normalized).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Decision:
    accepted: bool
    market_ticker: str
    fingerprint: str
    reasons: tuple[str, ...]
    execution_price: Decimal
    estimated_fee: Decimal
    all_in_risk: Decimal
    net_edge: Decimal
    full_kelly_fraction: Decimal
    full_kelly_target_risk: Decimal
    full_kelly_contracts: int
    calibration_status: str
    probability_lower_bound: Decimal
    lower_bound_net_edge: Decimal
    robust_kelly_fraction: Decimal
    robust_kelly_target_risk: Decimal
    robust_kelly_contracts: int
    research_sampled: bool = False
    research_sequence: int | None = None
    fill_sequence: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "market_ticker": self.market_ticker,
            "fingerprint": self.fingerprint,
            "reasons": list(self.reasons),
            "execution_price": _decimal_text(self.execution_price),
            "estimated_fee": _decimal_text(self.estimated_fee),
            "all_in_risk": _decimal_text(self.all_in_risk),
            "net_edge": _decimal_text(self.net_edge),
            "sizing_method": "robust_lower_confidence_bound_full_kelly",
            "kelly_multiplier": "1.0000",
            "raw_full_kelly_diagnostic_only": True,
            "full_kelly_fraction": _decimal_text(self.full_kelly_fraction),
            "full_kelly_target_risk": _decimal_text(self.full_kelly_target_risk),
            "full_kelly_contracts": self.full_kelly_contracts,
            "calibration_status": self.calibration_status,
            "probability_lower_bound": _decimal_text(self.probability_lower_bound),
            "lower_bound_net_edge": _decimal_text(self.lower_bound_net_edge),
            "robust_kelly_fraction": _decimal_text(self.robust_kelly_fraction),
            "robust_kelly_target_risk": _decimal_text(self.robust_kelly_target_risk),
            "robust_kelly_contracts": self.robust_kelly_contracts,
            "research_sampled": self.research_sampled,
            "research_sequence": self.research_sequence,
            "fill_sequence": self.fill_sequence,
        }


@dataclass(frozen=True)
class _State:
    starting_capital: Decimal
    cash: Decimal
    realized_pnl: Decimal
    equity: Decimal
    peak_equity: Decimal
    drawdown: Decimal
    open_risk: Decimal
    open_fills: tuple[dict[str, Any], ...]
    open_research_fills: tuple[dict[str, Any], ...]
    traded_markets: frozenset[str]
    traded_events: frozenset[str]
    trades_by_target_date: dict[str, int]
    sampled_markets: frozenset[str]
    sampled_events: frozenset[str]
    samples_by_target_date: dict[str, int]
    daily_realized_pnl: dict[str, Decimal]
    accepted_decisions: int
    rejected_decisions: int
    quote_snapshots: int
    model_snapshots: int


class PaperLedger:
    """Persistent event-sourced paper ledger.

    Only ``INSERT`` statements are used after schema creation. SQLite triggers
    reject attempts to mutate or delete recorded events.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], datetime] = _now_utc,
    ) -> None:
        self.path = Path(path)
        self._clock = clock
        if not self.path.exists():
            raise LedgerError(f"ledger does not exist: {self.path}")
        self._limits, self._starting_capital = self._read_configuration()

    @classmethod
    def create(
        cls,
        path: str | Path,
        *,
        starting_capital: Decimal | str | float = Decimal("20.00"),
        limits: RiskLimits | None = None,
        clock: Callable[[], datetime] = _now_utc,
    ) -> "PaperLedger":
        ledger_path = Path(path)
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        policy = limits or RiskLimits()
        capital = _decimal(starting_capital, "starting_capital")
        if capital <= ZERO:
            raise LedgerError("starting_capital must be positive")
        if capital > policy.max_starting_capital:
            raise LedgerError(
                f"starting_capital {_decimal_text(capital)} exceeds configured ceiling "
                f"{_decimal_text(policy.max_starting_capital)}"
            )

        connection = sqlite3.connect(ledger_path)
        try:
            connection.executescript(
                """
                PRAGMA journal_mode = WAL;
                PRAGMA synchronous = FULL;
                CREATE TABLE IF NOT EXISTS ledger_events (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    effective_at TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    market_ticker TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS ledger_events_type_idx
                    ON ledger_events(event_type, sequence);
                CREATE INDEX IF NOT EXISTS ledger_events_market_idx
                    ON ledger_events(market_ticker, sequence);
                CREATE TRIGGER IF NOT EXISTS ledger_events_no_update
                    BEFORE UPDATE ON ledger_events
                    BEGIN SELECT RAISE(ABORT, 'ledger events are append-only'); END;
                CREATE TRIGGER IF NOT EXISTS ledger_events_no_delete
                    BEFORE DELETE ON ledger_events
                    BEGIN SELECT RAISE(ABORT, 'ledger events are append-only'); END;
                """
            )
            connection.execute("BEGIN IMMEDIATE")
            configured = connection.execute(
                "SELECT COUNT(*) FROM ledger_events WHERE event_type = 'ledger_initialized'"
            ).fetchone()[0]
            if configured:
                raise LedgerError(f"ledger is already initialized: {ledger_path}")
            now = _timestamp(clock())
            payload = {
                "schema_version": 2,
                "mode": "paper_only",
                "execution_capability": "none_public_data_and_virtual_settlement_only",
                "sizing_policy": "wilson_lower_bound_full_kelly_v1",
                "starting_capital": _decimal_text(capital),
                "risk_limits": policy.to_dict(),
            }
            connection.execute(
                """INSERT INTO ledger_events
                   (recorded_at, effective_at, event_type, market_ticker, payload_json)
                   VALUES (?, ?, 'ledger_initialized', NULL, ?)""",
                (now, now, _canonical_json(payload)),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return cls(ledger_path, clock=clock)

    @property
    def limits(self) -> RiskLimits:
        return self._limits

    @property
    def starting_capital(self) -> Decimal:
        return self._starting_capital

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _read_configuration(self) -> tuple[RiskLimits, Decimal]:
        connection = self._connect()
        try:
            row = connection.execute(
                """SELECT payload_json FROM ledger_events
                   WHERE event_type = 'ledger_initialized' ORDER BY sequence LIMIT 1"""
            ).fetchone()
        except sqlite3.Error as exc:
            raise LedgerError(f"not a paper ledger: {self.path}") from exc
        finally:
            connection.close()
        if row is None:
            raise LedgerError(f"ledger is not initialized: {self.path}")
        payload = json.loads(row["payload_json"])
        if payload.get("mode") != "paper_only":
            raise LedgerError("ledger mode is not paper_only")
        if payload.get("schema_version") != 2:
            raise LedgerError(
                "legacy paper ledger uses the unsafe raw-probability Kelly policy; "
                "create a new schema-v2 robust-Kelly ledger"
            )
        if payload.get("execution_capability") != "none_public_data_and_virtual_settlement_only":
            raise LedgerError("ledger does not declare the paper-only execution boundary")
        return (
            RiskLimits.from_mapping(payload["risk_limits"]),
            _decimal(payload["starting_capital"], "starting_capital"),
        )

    def _record_event(
        self,
        connection: sqlite3.Connection,
        *,
        event_type: str,
        effective_at: str,
        payload: Mapping[str, Any],
        market_ticker: str | None = None,
    ) -> int:
        recorded_at = _timestamp(self._clock())
        cursor = connection.execute(
            """INSERT INTO ledger_events
               (recorded_at, effective_at, event_type, market_ticker, payload_json)
               VALUES (?, ?, ?, ?, ?)""",
            (
                recorded_at,
                effective_at,
                event_type,
                market_ticker,
                _canonical_json(payload),
            ),
        )
        return int(cursor.lastrowid)

    def evaluate(self, candidate_input: Candidate | Mapping[str, Any]) -> Decision:
        candidate = (
            candidate_input
            if isinstance(candidate_input, Candidate)
            else Candidate.from_mapping(candidate_input)
        )
        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            state = self._derive_state(connection)
            fingerprint = candidate.fingerprint
            snapshot_common = {
                "fingerprint": fingerprint,
                "raw_candidate": candidate.raw,
            }
            self._record_event(
                connection,
                event_type="quote_snapshot",
                effective_at=candidate.observed_at,
                market_ticker=candidate.market_ticker,
                payload={
                    **snapshot_common,
                    "side": candidate.side,
                    "ask": _decimal_text(candidate.ask),
                    "quote_source": candidate.quote_source,
                },
            )
            self._record_event(
                connection,
                event_type="model_snapshot",
                effective_at=candidate.observed_at,
                market_ticker=candidate.market_ticker,
                payload={
                    **snapshot_common,
                    "side": candidate.side,
                    "model_probability": _decimal_text(candidate.model_probability),
                    "model_version": candidate.model_version,
                },
            )

            slippage = self.limits.slippage_per_contract
            if candidate.slippage_buffer is not None:
                slippage = max(slippage, candidate.slippage_buffer)
            execution_price = _money(candidate.ask + slippage)
            fee_basis_price = min(execution_price, ONE)
            computed_fee = _round_up(
                self.limits.fee_rate * fee_basis_price * (ONE - fee_basis_price),
                self.limits.fee_rounding,
            )
            estimated_fee = max(computed_fee, self.limits.minimum_fee_per_contract)
            if candidate.quoted_fee is not None:
                estimated_fee = max(estimated_fee, candidate.quoted_fee)
            all_in_risk = _money(execution_price + estimated_fee)
            net_edge = _money(candidate.model_probability - all_in_risk)
            observed_datetime = datetime.fromisoformat(
                candidate.observed_at.replace("Z", "+00:00")
            )
            assessment = assess_robust_kelly(
                raw_probability=candidate.model_probability,
                all_in_cost=all_in_risk,
                model_version=candidate.model_version,
                observed_at=observed_datetime,
                evidence=candidate.calibration_evidence,
            )
            # Raw full Kelly remains visible for diagnosis, but it is never an
            # execution permission. Deployable sizing is full Kelly at the
            # lower edge of the precommitted calibration confidence set.
            full_kelly_fraction = assessment.raw_full_kelly_fraction
            full_kelly_target_exact = state.equity * full_kelly_fraction
            full_kelly_target_risk = _money(full_kelly_target_exact)
            if all_in_risk <= ZERO:
                full_kelly_contracts = 0
            else:
                full_kelly_contracts = int(
                    (full_kelly_target_exact / all_in_risk).to_integral_value(
                        rounding=ROUND_FLOOR
                    )
                )
            robust_kelly_fraction = assessment.robust_kelly_fraction
            robust_kelly_target_exact = state.equity * robust_kelly_fraction
            robust_kelly_target_risk = _money(robust_kelly_target_exact)
            if all_in_risk <= ZERO:
                robust_kelly_contracts = 0
            else:
                robust_kelly_contracts = int(
                    (robust_kelly_target_exact / all_in_risk).to_integral_value(
                        rounding=ROUND_FLOOR
                    )
                )

            reasons: list[str] = []
            prior_decisions = connection.execute(
                "SELECT payload_json FROM ledger_events WHERE event_type = 'decision'"
            ).fetchall()
            if any(
                json.loads(row["payload_json"]).get("fingerprint") == fingerprint
                for row in prior_decisions
            ):
                reasons.append("duplicate_candidate")
            if candidate.market_ticker in state.traded_markets:
                reasons.append("market_already_traded")
            if candidate.event_ticker in state.traded_events:
                reasons.append("event_already_traded")
            if (
                state.trades_by_target_date.get(candidate.target_date, 0)
                >= self.limits.max_trades_per_target_date
            ):
                reasons.append("max_trades_per_target_date")
            if execution_price >= ONE or all_in_risk >= ONE:
                reasons.append("nonviable_execution_cost")
            if assessment.calibration_status != "supported":
                reasons.append(assessment.calibration_status)
            elif assessment.lower_bound_net_edge <= ZERO:
                reasons.append("lower_bound_edge_not_positive")
            elif assessment.lower_bound_net_edge < self.limits.min_net_edge:
                reasons.append("lower_bound_edge_below_minimum")
            if robust_kelly_contracts < 1:
                reasons.append("robust_kelly_below_one_contract")
            if state.open_risk + all_in_risk > self.limits.max_total_open_risk:
                reasons.append("max_total_open_risk")
            if all_in_risk > state.cash:
                reasons.append("insufficient_cash")
            observed_date = candidate.observed_at[:10]
            if state.daily_realized_pnl.get(observed_date, ZERO) <= -self.limits.daily_loss_stop:
                reasons.append("daily_loss_stop")
            if state.drawdown >= self.limits.total_drawdown_stop:
                reasons.append("total_drawdown_stop")

            accepted = not reasons
            research_blockers: list[str] = []
            if not self.limits.research_sampling_enabled:
                research_blockers.append("research_sampling_disabled")
            if accepted:
                research_blockers.append("deployable_fill_already_selected")
            if any(reason in reasons for reason in (
                "duplicate_candidate",
                "market_already_traded",
                "event_already_traded",
                "max_trades_per_target_date",
                "nonviable_execution_cost",
            )):
                research_blockers.append("deployment_or_identity_conflict")
            if candidate.market_ticker in state.sampled_markets:
                research_blockers.append("market_already_research_sampled")
            if candidate.event_ticker in state.sampled_events:
                research_blockers.append("event_already_research_sampled")
            if (
                state.samples_by_target_date.get(candidate.target_date, 0)
                >= self.limits.max_research_samples_per_target_date
            ):
                research_blockers.append("max_research_samples_per_target_date")
            if net_edge <= ZERO:
                research_blockers.append("raw_model_edge_not_positive")
            research_sampled = not research_blockers
            decision_payload = {
                "fingerprint": fingerprint,
                "accepted": accepted,
                "reasons": reasons,
                "side": candidate.side,
                "event_ticker": candidate.event_ticker,
                "target_date": candidate.target_date,
                "contracts": 1 if accepted else 0,
                "research_sampled": research_sampled,
                "research_contracts": 1 if research_sampled else 0,
                "research_blockers": research_blockers,
                "ask": _decimal_text(candidate.ask),
                "slippage": _decimal_text(slippage),
                "execution_price": _decimal_text(execution_price),
                "estimated_fee": _decimal_text(estimated_fee),
                "all_in_risk": _decimal_text(all_in_risk),
                "model_probability": _decimal_text(candidate.model_probability),
                "net_edge": _decimal_text(net_edge),
                "sizing_method": "robust_lower_confidence_bound_full_kelly",
                "kelly_multiplier": _decimal_text(self.limits.kelly_multiplier),
                "kelly_bankroll": _decimal_text(state.equity),
                "raw_full_kelly_diagnostic_only": True,
                "full_kelly_fraction": _decimal_text(full_kelly_fraction),
                "full_kelly_target_risk": _decimal_text(full_kelly_target_risk),
                "full_kelly_contracts_before_caps": full_kelly_contracts,
                "calibration_policy": assessment.to_dict(),
                "probability_lower_bound": _decimal_text(
                    assessment.probability_lower_bound
                ),
                "lower_bound_net_edge": _decimal_text(
                    assessment.lower_bound_net_edge
                ),
                "robust_kelly_fraction": _decimal_text(robust_kelly_fraction),
                "robust_kelly_target_risk": _decimal_text(robust_kelly_target_risk),
                "robust_kelly_contracts_before_caps": robust_kelly_contracts,
                "contracts_after_caps": 1 if accepted else 0,
                "open_risk_before": _decimal_text(state.open_risk),
                "cash_before": _decimal_text(state.cash),
                "drawdown_before": _decimal_text(state.drawdown),
                "daily_realized_pnl_before": _decimal_text(
                    state.daily_realized_pnl.get(observed_date, ZERO)
                ),
            }
            self._record_event(
                connection,
                event_type="decision",
                effective_at=candidate.observed_at,
                market_ticker=candidate.market_ticker,
                payload=decision_payload,
            )
            fill_sequence: int | None = None
            research_sequence: int | None = None
            if accepted:
                fill_sequence = self._record_event(
                    connection,
                    event_type="paper_fill",
                    effective_at=candidate.observed_at,
                    market_ticker=candidate.market_ticker,
                    payload={
                        "fingerprint": fingerprint,
                        "side": candidate.side,
                        "event_ticker": candidate.event_ticker,
                        "target_date": candidate.target_date,
                        "contracts": 1,
                        "ask": _decimal_text(candidate.ask),
                        "slippage": _decimal_text(slippage),
                        "execution_price": _decimal_text(execution_price),
                        "estimated_fee": _decimal_text(estimated_fee),
                        "all_in_risk": _decimal_text(all_in_risk),
                        "model_probability": _decimal_text(candidate.model_probability),
                        "net_edge": _decimal_text(net_edge),
                        "sizing_method": "robust_lower_confidence_bound_full_kelly",
                        "kelly_multiplier": _decimal_text(self.limits.kelly_multiplier),
                        "kelly_bankroll": _decimal_text(state.equity),
                        "raw_full_kelly_diagnostic_only": True,
                        "full_kelly_fraction": _decimal_text(full_kelly_fraction),
                        "full_kelly_target_risk": _decimal_text(full_kelly_target_risk),
                        "full_kelly_contracts_before_caps": full_kelly_contracts,
                        "calibration_policy": assessment.to_dict(),
                        "probability_lower_bound": _decimal_text(
                            assessment.probability_lower_bound
                        ),
                        "lower_bound_net_edge": _decimal_text(
                            assessment.lower_bound_net_edge
                        ),
                        "robust_kelly_fraction": _decimal_text(robust_kelly_fraction),
                        "robust_kelly_target_risk": _decimal_text(
                            robust_kelly_target_risk
                        ),
                        "robust_kelly_contracts_before_caps": robust_kelly_contracts,
                        "contracts_after_caps": 1,
                        "fill_assumption": "immediate_taker_at_ask_plus_fixed_slippage",
                    },
                )
            elif research_sampled:
                research_sequence = self._record_event(
                    connection,
                    event_type="research_sample_fill",
                    effective_at=candidate.observed_at,
                    market_ticker=candidate.market_ticker,
                    payload={
                        "fingerprint": fingerprint,
                        "side": candidate.side,
                        "event_ticker": candidate.event_ticker,
                        "target_date": candidate.target_date,
                        "contracts": 1,
                        "execution_price": _decimal_text(execution_price),
                        "estimated_fee": _decimal_text(estimated_fee),
                        "all_in_risk": _decimal_text(all_in_risk),
                        "model_probability": _decimal_text(candidate.model_probability),
                        "raw_net_edge": _decimal_text(net_edge),
                        "calibration_policy": assessment.to_dict(),
                        "research_only": True,
                        "cash_effect": "none",
                        "live_order_capability": "none",
                        "sampling_policy": "one_virtual_contract_per_target_date_v1",
                        "fill_assumption": "virtual_taker_at_ask_plus_fixed_slippage",
                    },
                )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

        return Decision(
            accepted=accepted,
            market_ticker=candidate.market_ticker,
            fingerprint=fingerprint,
            reasons=tuple(reasons),
            execution_price=execution_price,
            estimated_fee=estimated_fee,
            all_in_risk=all_in_risk,
            net_edge=net_edge,
            full_kelly_fraction=full_kelly_fraction,
            full_kelly_target_risk=full_kelly_target_risk,
            full_kelly_contracts=full_kelly_contracts,
            calibration_status=assessment.calibration_status,
            probability_lower_bound=assessment.probability_lower_bound,
            lower_bound_net_edge=assessment.lower_bound_net_edge,
            robust_kelly_fraction=robust_kelly_fraction,
            robust_kelly_target_risk=robust_kelly_target_risk,
            robust_kelly_contracts=robust_kelly_contracts,
            research_sampled=research_sampled,
            research_sequence=research_sequence,
            fill_sequence=fill_sequence,
        )

    def settle(
        self,
        market_ticker: str,
        outcome: str,
        *,
        effective_at: str | datetime | None = None,
        settlement_source: str = "manual_paper_command",
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        ticker = str(market_ticker).strip().upper()
        resolved_outcome = str(outcome).strip().lower()
        if resolved_outcome not in {"yes", "no"}:
            raise LedgerError("outcome must be 'yes' or 'no'")
        source = str(settlement_source).strip()
        if not source:
            raise LedgerError("settlement_source cannot be empty")
        settlement_at = _timestamp(effective_at or self._clock(), "effective_at")

        connection = self._connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            state = self._derive_state(connection)
            matches = [
                fill
                for fill in (*state.open_fills, *state.open_research_fills)
                if fill["market_ticker"] == ticker
            ]
            if not matches:
                raise LedgerError(f"no open paper position or research sample for {ticker}")
            if len(matches) != 1:
                raise LedgerError(f"ledger invariant violation: multiple open fills for {ticker}")
            fill = matches[0]
            research_only = bool(fill.get("research_only"))
            won = fill["side"] == resolved_outcome
            payout = ONE if won else ZERO
            pnl = _money(payout - fill["all_in_risk"])
            payload = {
                "fill_sequence": fill["sequence"],
                "side": fill["side"],
                "outcome": resolved_outcome,
                "won": won,
                "contracts": 1,
                "all_in_risk": _decimal_text(fill["all_in_risk"]),
                "payout": _decimal_text(payout),
                "realized_pnl": _decimal_text(pnl),
                "settlement_source": source,
                "settlement_metadata": _json_safe(dict(metadata or {})),
                "research_only": research_only,
                "cash_effect": "none" if research_only else "paper_wallet",
            }
            sequence = self._record_event(
                connection,
                event_type="research_sample_settlement" if research_only else "settlement",
                effective_at=settlement_at,
                market_ticker=ticker,
                payload=payload,
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
        return {"sequence": sequence, "market_ticker": ticker, **payload}

    def _derive_state(self, connection: sqlite3.Connection) -> _State:
        rows = connection.execute(
            "SELECT sequence, effective_at, event_type, market_ticker, payload_json "
            "FROM ledger_events ORDER BY sequence"
        ).fetchall()
        fills: dict[int, dict[str, Any]] = {}
        settled: set[int] = set()
        research_fills: dict[int, dict[str, Any]] = {}
        research_settled: set[int] = set()
        traded_markets: set[str] = set()
        traded_events: set[str] = set()
        trades_by_target_date: dict[str, int] = {}
        sampled_markets: set[str] = set()
        sampled_events: set[str] = set()
        samples_by_target_date: dict[str, int] = {}
        cash = self.starting_capital
        realized = ZERO
        equity = self.starting_capital
        peak = self.starting_capital
        daily: dict[str, Decimal] = {}
        accepted = rejected = quotes = models = 0

        for row in rows:
            event_type = row["event_type"]
            payload = json.loads(row["payload_json"])
            if event_type == "quote_snapshot":
                quotes += 1
            elif event_type == "model_snapshot":
                models += 1
            elif event_type == "decision":
                if payload["accepted"]:
                    accepted += 1
                else:
                    rejected += 1
            elif event_type == "paper_fill":
                risk = _decimal(payload["all_in_risk"], "all_in_risk")
                fills[int(row["sequence"])] = {
                    "sequence": int(row["sequence"]),
                    "market_ticker": row["market_ticker"],
                    "effective_at": row["effective_at"],
                    "side": payload["side"],
                    "event_ticker": payload.get("event_ticker", row["market_ticker"]),
                    "target_date": payload.get("target_date", str(row["effective_at"])[:10]),
                    "all_in_risk": risk,
                    "execution_price": _decimal(payload["execution_price"], "execution_price"),
                    "estimated_fee": _decimal(payload["estimated_fee"], "estimated_fee"),
                    "net_edge": _decimal(payload["net_edge"], "net_edge"),
                }
                traded_markets.add(str(row["market_ticker"]))
                traded_events.add(str(payload.get("event_ticker", row["market_ticker"])))
                target_date = str(
                    payload.get("target_date", str(row["effective_at"])[:10])
                )
                trades_by_target_date[target_date] = (
                    trades_by_target_date.get(target_date, 0) + 1
                )
                cash -= risk
            elif event_type == "research_sample_fill":
                risk = _decimal(payload["all_in_risk"], "all_in_risk")
                target_date = str(
                    payload.get("target_date", str(row["effective_at"])[:10])
                )
                research_fills[int(row["sequence"])] = {
                    "sequence": int(row["sequence"]),
                    "market_ticker": row["market_ticker"],
                    "effective_at": row["effective_at"],
                    "side": payload["side"],
                    "event_ticker": payload.get("event_ticker", row["market_ticker"]),
                    "target_date": target_date,
                    "all_in_risk": risk,
                    "execution_price": _decimal(payload["execution_price"], "execution_price"),
                    "estimated_fee": _decimal(payload["estimated_fee"], "estimated_fee"),
                    "net_edge": _decimal(payload["raw_net_edge"], "raw_net_edge"),
                    "research_only": True,
                }
                sampled_markets.add(str(row["market_ticker"]))
                sampled_events.add(str(payload.get("event_ticker", row["market_ticker"])))
                samples_by_target_date[target_date] = (
                    samples_by_target_date.get(target_date, 0) + 1
                )
            elif event_type == "settlement":
                fill_sequence = int(payload["fill_sequence"])
                if fill_sequence in settled:
                    raise LedgerError(f"duplicate settlement for fill {fill_sequence}")
                if fill_sequence not in fills:
                    raise LedgerError(f"settlement refers to unknown fill {fill_sequence}")
                settled.add(fill_sequence)
                payout = _decimal(payload["payout"], "payout")
                pnl = _decimal(payload["realized_pnl"], "realized_pnl")
                cash += payout
                realized += pnl
                equity = self.starting_capital + realized
                peak = max(peak, equity)
                day = str(row["effective_at"])[:10]
                daily[day] = daily.get(day, ZERO) + pnl
            elif event_type == "research_sample_settlement":
                fill_sequence = int(payload["fill_sequence"])
                if fill_sequence in research_settled:
                    raise LedgerError(
                        f"duplicate research settlement for fill {fill_sequence}"
                    )
                if fill_sequence not in research_fills:
                    raise LedgerError(
                        f"research settlement refers to unknown fill {fill_sequence}"
                    )
                research_settled.add(fill_sequence)

        open_fills = tuple(fill for sequence, fill in fills.items() if sequence not in settled)
        open_research_fills = tuple(
            fill
            for sequence, fill in research_fills.items()
            if sequence not in research_settled
        )
        open_risk = sum((fill["all_in_risk"] for fill in open_fills), ZERO)
        equity = self.starting_capital + realized
        drawdown = max(ZERO, peak - equity)
        return _State(
            starting_capital=self.starting_capital,
            cash=_money(cash),
            realized_pnl=_money(realized),
            equity=_money(equity),
            peak_equity=_money(peak),
            drawdown=_money(drawdown),
            open_risk=_money(open_risk),
            open_fills=open_fills,
            open_research_fills=open_research_fills,
            traded_markets=frozenset(traded_markets),
            traded_events=frozenset(traded_events),
            trades_by_target_date=trades_by_target_date,
            sampled_markets=frozenset(sampled_markets),
            sampled_events=frozenset(sampled_events),
            samples_by_target_date=samples_by_target_date,
            daily_realized_pnl={day: _money(pnl) for day, pnl in daily.items()},
            accepted_decisions=accepted,
            rejected_decisions=rejected,
            quote_snapshots=quotes,
            model_snapshots=models,
        )

    def status(self) -> dict[str, Any]:
        connection = self._connect()
        try:
            state = self._derive_state(connection)
            event_count = connection.execute("SELECT COUNT(*) FROM ledger_events").fetchone()[0]
        finally:
            connection.close()
        return {
            "mode": "paper_only",
            "ledger": str(self.path.resolve()),
            "event_count": int(event_count),
            "starting_capital": _decimal_text(state.starting_capital),
            "cash": _decimal_text(state.cash),
            "realized_pnl": _decimal_text(state.realized_pnl),
            "equity_before_open_mark_to_market": _decimal_text(state.equity),
            "peak_realized_equity": _decimal_text(state.peak_equity),
            "realized_drawdown": _decimal_text(state.drawdown),
            "open_risk": _decimal_text(state.open_risk),
            "open_position_count": len(state.open_fills),
            "open_positions": [
                {
                    **{key: value for key, value in fill.items() if not isinstance(value, Decimal)},
                    **{
                        key: _decimal_text(value)
                        for key, value in fill.items()
                        if isinstance(value, Decimal)
                    },
                }
                for fill in state.open_fills
            ],
            "open_research_sample_count": len(state.open_research_fills),
            "open_research_samples": [
                {
                    **{key: value for key, value in fill.items() if not isinstance(value, Decimal)},
                    **{
                        key: _decimal_text(value)
                        for key, value in fill.items()
                        if isinstance(value, Decimal)
                    },
                }
                for fill in state.open_research_fills
            ],
            "daily_realized_pnl_utc": {
                day: _decimal_text(pnl) for day, pnl in sorted(state.daily_realized_pnl.items())
            },
            "accepted_decisions": state.accepted_decisions,
            "rejected_decisions": state.rejected_decisions,
            "quote_snapshots": state.quote_snapshots,
            "model_snapshots": state.model_snapshots,
            "risk_limits": self.limits.to_dict(),
            "stopped": {
                "drawdown": state.drawdown >= self.limits.total_drawdown_stop,
                "daily_loss_dates_utc": [
                    day
                    for day, pnl in sorted(state.daily_realized_pnl.items())
                    if pnl <= -self.limits.daily_loss_stop
                ],
            },
        }

    def events(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        connection = self._connect()
        try:
            sql = (
                "SELECT sequence, recorded_at, effective_at, event_type, market_ticker, "
                "payload_json FROM ledger_events ORDER BY sequence"
            )
            parameters: tuple[Any, ...] = ()
            if limit is not None:
                if limit <= 0:
                    raise LedgerError("limit must be positive")
                sql = (
                    "SELECT * FROM ("
                    "SELECT sequence, recorded_at, effective_at, event_type, market_ticker, "
                    "payload_json FROM ledger_events ORDER BY sequence DESC LIMIT ?"
                    ") ORDER BY sequence"
                )
                parameters = (limit,)
            rows = connection.execute(sql, parameters).fetchall()
        finally:
            connection.close()
        return [
            {
                "sequence": int(row["sequence"]),
                "recorded_at": row["recorded_at"],
                "effective_at": row["effective_at"],
                "event_type": row["event_type"],
                "market_ticker": row["market_ticker"],
                "payload": json.loads(row["payload_json"]),
            }
            for row in rows
        ]

    def report(self) -> dict[str, Any]:
        """Return a compact realized-performance and decision-quality report."""

        audit_events = self.events()
        fills = {
            event["sequence"]: event
            for event in audit_events
            if event["event_type"] == "paper_fill"
        }
        settlements = [
            event for event in audit_events if event["event_type"] == "settlement"
        ]
        research_fills = {
            event["sequence"]: event
            for event in audit_events
            if event["event_type"] == "research_sample_fill"
        }
        research_settlements = [
            event
            for event in audit_events
            if event["event_type"] == "research_sample_settlement"
        ]
        settled_cost = sum(
            (
                _decimal(
                    fills[int(event["payload"]["fill_sequence"])]["payload"]["all_in_risk"],
                    "all_in_risk",
                )
                for event in settlements
            ),
            ZERO,
        )
        payout = sum(
            (_decimal(event["payload"]["payout"], "payout") for event in settlements),
            ZERO,
        )
        realized = payout - settled_cost
        wins = sum(bool(event["payload"]["won"]) for event in settlements)
        fill_edges = [
            _decimal(event["payload"]["net_edge"], "net_edge") for event in fills.values()
        ]
        rejection_reasons: dict[str, int] = {}
        for event in audit_events:
            if event["event_type"] != "decision" or event["payload"]["accepted"]:
                continue
            for reason in event["payload"]["reasons"]:
                rejection_reasons[str(reason)] = rejection_reasons.get(str(reason), 0) + 1

        realized_return = ZERO if settled_cost == ZERO else realized / settled_cost
        win_rate = ZERO if not settlements else Decimal(wins) / Decimal(len(settlements))
        average_edge = ZERO if not fill_edges else sum(fill_edges, ZERO) / len(fill_edges)
        research_cost = sum(
            (
                _decimal(
                    research_fills[int(event["payload"]["fill_sequence"])]
                    ["payload"]["all_in_risk"],
                    "all_in_risk",
                )
                for event in research_settlements
            ),
            ZERO,
        )
        research_payout = sum(
            (
                _decimal(event["payload"]["payout"], "payout")
                for event in research_settlements
            ),
            ZERO,
        )
        research_wins = sum(
            bool(event["payload"]["won"]) for event in research_settlements
        )
        return {
            "mode": "paper_only",
            "settled_trades": len(settlements),
            "wins": wins,
            "losses": len(settlements) - wins,
            "win_rate": _decimal_text(win_rate),
            "settled_cost_basis": _decimal_text(settled_cost),
            "settlement_payout": _decimal_text(payout),
            "realized_pnl": _decimal_text(realized),
            "realized_return_on_cost": _decimal_text(realized_return),
            "simulated_fills": len(fills),
            "average_recorded_net_edge": _decimal_text(average_edge),
            "research_sampling": {
                "virtual_fills": len(research_fills),
                "settled_samples": len(research_settlements),
                "wins": research_wins,
                "losses": len(research_settlements) - research_wins,
                "virtual_cost_basis": _decimal_text(research_cost),
                "virtual_payout": _decimal_text(research_payout),
                "virtual_pnl": _decimal_text(research_payout - research_cost),
                "cash_effect": "none",
                "purpose": "prospective calibration measurement only",
            },
            "rejection_reasons": dict(sorted(rejection_reasons.items())),
            "status": self.status(),
            "interpretation": (
                "Prospective paper results only; they do not establish future profitability."
            ),
        }


def load_candidate_records(
    source: str | Path | TextIO,
    *,
    input_format: str = "auto",
) -> Iterator[dict[str, Any]]:
    """Load normalized candidate records from JSON, JSONL, or CSV.

    JSON may be a single object, a list, or ``{"candidates": [...]}``.
    ``source`` may be an open text stream, which also supports CLI stdin.
    """

    close_stream = False
    path: Path | None = None
    if hasattr(source, "read"):
        stream = source  # type: ignore[assignment]
    else:
        path = Path(source)  # type: ignore[arg-type]
        stream = path.open("r", encoding="utf-8", newline="")
        close_stream = True

    selected_format = input_format.lower()
    if selected_format == "auto":
        if path is not None and path.suffix.lower() == ".csv":
            selected_format = "csv"
        elif path is not None and path.suffix.lower() in {".jsonl", ".ndjson"}:
            selected_format = "jsonl"
        elif path is not None and path.suffix.lower() == ".json":
            selected_format = "json"
        else:
            selected_format = "jsonl"
    if selected_format not in {"json", "jsonl", "csv"}:
        if close_stream:
            stream.close()
        raise CandidateError("input_format must be auto, json, jsonl, or csv")

    try:
        if selected_format == "csv":
            for row in csv.DictReader(stream):
                yield dict(row)
        elif selected_format == "jsonl":
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise CandidateError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
                if not isinstance(item, dict):
                    raise CandidateError(f"JSONL line {line_number} must be an object")
                yield item
        else:
            try:
                document = json.load(stream)
            except json.JSONDecodeError as exc:
                raise CandidateError(f"invalid JSON: {exc.msg}") from exc
            if isinstance(document, dict) and "candidates" in document:
                document = document["candidates"]
            if isinstance(document, dict):
                yield document
            elif isinstance(document, list):
                for index, item in enumerate(document):
                    if not isinstance(item, dict):
                        raise CandidateError(f"JSON candidate {index} must be an object")
                    yield item
            else:
                raise CandidateError("JSON input must be an object or a list of objects")
    finally:
        if close_stream:
            stream.close()


def evaluate_records(
    ledger: PaperLedger,
    records: Iterable[Mapping[str, Any]],
) -> list[Decision]:
    """Evaluate records in input order; each decision is committed atomically."""

    return [ledger.evaluate(record) for record in records]
