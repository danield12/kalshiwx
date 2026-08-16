"""Frozen evaluator for point-in-time weather PMFs and executable Kalshi asks.

This module is deliberately narrower than the exploratory experiment scripts.
It consumes one already-frozen PMF per lane/date, requires a complete six-bucket
event and exact prepared microstructure rows, and evaluates only a predeclared
NO-side threshold/slippage matrix.  It contains no parameter tuning.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from .kalshi_fee_schedule import load_fee_schedules, resolve_fee_strict_historical
from .legacy_replay import ReplayCandidate, replay_wallet, select_candidates
from .microstructure_profitability import decision_timestamp, load_lane_index
from .profitability import bucket_hit


SCHEMA_VERSION = "kalshiwx_market_microstructure_evaluator_v1"
PMF_SCHEMA_VERSION = "kalshiwx_point_in_time_temperature_pmf_v1"
CORPUS_SCHEMA_VERSION = "kalshiwx_market_replay_corpus_v1"
EXPECTED_CONTRACTS = 6
MAX_QUOTE_AGE_SECONDS = 60
EDGE_THRESHOLDS = (0.02, 0.05, 0.08)
SLIPPAGE_STRESSES = (0.00, 0.01, 0.03, 0.05, 0.07)
PRIMARY_EDGE_THRESHOLD = 0.02
PRIMARY_SLIPPAGE = 0.01
DEFAULT_STARTING_CASH = 19.61


FROZEN_CONTRACT = {
    "schema_version": SCHEMA_VERSION,
    "strategy": {
        "side": "no_only",
        "selector": "one_highest_net_edge_contract_per_event",
        "minimum_net_edge_thresholds": list(EDGE_THRESHOLDS),
        "slippage_per_contract_stresses": list(SLIPPAGE_STRESSES),
        "primary_minimum_net_edge": PRIMARY_EDGE_THRESHOLD,
        "primary_slippage_per_contract": PRIMARY_SLIPPAGE,
        "outcome_based_tuning": False,
    },
    "forecast": {
        "input_schema": PMF_SCHEMA_VERSION,
        "point_in_time_availability_required": True,
        "source_assets_required": (
            "name, source_event_ts, available_ts, ingested_ts, bytes, sha256; "
            "each asset independently available and ingested before forecast issue"
        ),
        "temperature_pmf_sum_tolerance": 1e-8,
        "contract_curve_sum_tolerance": 1e-8,
        "chronology": (
            "model_fit_cutoff and every source evidence/availability timestamp "
            "must independently precede forecast issue/availability and decision"
        ),
    },
    "market": {
        "low_decision_time": "02:00:00Z on target date",
        "high_decision_time": "14:00:00Z on target date",
        "execution_source": "prepared exact microstructure index only",
        "quote_cache_fallback": False,
        "maximum_quote_age_seconds": MAX_QUOTE_AGE_SECONDS,
        "candle_observability": (
            "one-minute end_period_ts is the bar close; it must be at or before "
            "the decision and the strict primary admits only age 0..60 seconds"
        ),
        "required_contracts_per_event": EXPECTED_CONTRACTS,
        "incomplete_event_policy": "fail_closed",
        "fee_source": "point-in-time historical series schedule",
        "fee_mode": "kalshi-taker",
        "settlement_authentication": (
            "every quoted ticker's binary payout and strike economics must match "
            "the independently archived raw finalized-market corpus; the archive "
            "is checksum-reverified again when the evaluator loads the corpus"
        ),
        "eligible_event_shape": (
            "exchange-declared mutually exclusive event with an authenticated "
            "structural integer partition and exactly one YES payout"
        ),
    },
    "portfolio": {
        "primary_sizing": "one_contract",
        "counterfactual_sizing": "isolated_signal_unscaled_full_kelly",
        "cash_locked_until_exchange_settlement": True,
        "leverage": False,
        "historical_depth_assumed": False,
        "counterfactual_capacity_is_executable": False,
    },
}


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


CONTRACT_SHA256 = _canonical_sha256(FROZEN_CONTRACT)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _timestamp(value: int | float | str) -> int:
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError("timestamp must be finite")
        return int(value)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError("timestamp must be timezone-aware")
    return int(parsed.astimezone(timezone.utc).timestamp())


def _iso(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class PointInTimePMF:
    location: str
    kind: str
    target_date: str
    model_version: str
    model_fit_cutoff_ts: int
    evidence_cutoff_ts: int
    forecast_issue_ts: int
    forecast_available_ts: int
    decision_ts: int
    support_f: tuple[float, ...]
    probabilities: tuple[float, ...]
    source_asset_count: int
    source_assets_sha256: str

    @property
    def key(self) -> tuple[str, str, str]:
        return self.location, self.kind, self.target_date


def parse_pmf_event(record: Mapping) -> PointInTimePMF:
    """Validate one immutable point-in-time temperature PMF record."""

    location = str(record.get("location") or "")
    kind = str(record.get("kind") or "")
    target_date = str(record.get("target_date") or "")
    model_version = str(record.get("model_version") or "")
    if not location or kind not in {"high", "low"} or not model_version:
        raise ValueError("PMF identity requires location, high/low kind, and model_version")
    expected_decision = decision_timestamp(target_date, kind)
    supplied_decision = _timestamp(record.get("decision_ts", expected_decision))
    if supplied_decision != expected_decision:
        raise ValueError(f"PMF decision timestamp is not the frozen cutoff: {location}/{kind}/{target_date}")
    fit = _timestamp(record["model_fit_cutoff_ts"])
    evidence = _timestamp(record["evidence_cutoff_ts"])
    issue = _timestamp(record["forecast_issue_ts"])
    available = _timestamp(record["forecast_available_ts"])
    if not fit <= issue <= available <= expected_decision:
        raise ValueError(f"PMF chronology is not point-in-time: {location}/{kind}/{target_date}")
    assets = record.get("source_assets")
    if not isinstance(assets, list) or not assets:
        raise ValueError(f"PMF requires nonempty source_assets provenance: {location}/{kind}/{target_date}")
    normalized_assets = []
    evidence_times = []
    for asset in assets:
        if not isinstance(asset, Mapping):
            raise ValueError("PMF source asset must be an object")
        name = str(asset.get("name") or "")
        source_event = _timestamp(asset["source_event_ts"])
        source_available = _timestamp(asset["available_ts"])
        ingested = _timestamp(asset["ingested_ts"])
        checksum = str(asset.get("sha256") or "").lower()
        byte_count = int(asset.get("bytes", 0))
        if not name or len(checksum) != 64 or any(
            character not in "0123456789abcdef" for character in checksum
        ) or byte_count < 1:
            raise ValueError("PMF source asset identity/checksum/bytes are invalid")
        if not source_event <= source_available <= ingested <= issue:
            raise ValueError(
                f"PMF source asset was not independently available before forecast issue: {name}"
            )
        evidence_times.append(source_event)
        normalized_assets.append({
            "name": name,
            "source_event_ts": source_event,
            "available_ts": source_available,
            "ingested_ts": ingested,
            "sha256": checksum,
            "bytes": byte_count,
        })
    if evidence != max(evidence_times):
        raise ValueError("PMF evidence_cutoff_ts must equal the latest source asset event time")
    support = tuple(float(value) for value in record["support_f"])
    probabilities = tuple(float(value) for value in record["probabilities"])
    if not support or len(support) != len(probabilities) or len(set(support)) != len(support):
        raise ValueError(f"PMF support is empty, duplicated, or misaligned: {location}/{kind}/{target_date}")
    if any(not math.isfinite(value) for value in support):
        raise ValueError("PMF support must be finite")
    if any(not math.isfinite(value) or value < 0.0 for value in probabilities):
        raise ValueError("PMF probabilities must be finite and non-negative")
    if not math.isclose(math.fsum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-8):
        raise ValueError(f"PMF probabilities do not sum to one: {location}/{kind}/{target_date}")
    return PointInTimePMF(
        location=location,
        kind=kind,
        target_date=target_date,
        model_version=model_version,
        model_fit_cutoff_ts=fit,
        evidence_cutoff_ts=evidence,
        forecast_issue_ts=issue,
        forecast_available_ts=available,
        decision_ts=expected_decision,
        support_f=support,
        probabilities=probabilities,
        source_asset_count=len(normalized_assets),
        source_assets_sha256=_canonical_sha256(normalized_assets),
    )


def load_pmf_artifact(path: Path) -> tuple[list[PointInTimePMF], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != PMF_SCHEMA_VERSION:
        raise ValueError(f"unsupported PMF artifact schema: {path}")
    rows = [parse_pmf_event(record) for record in payload.get("events", ())]
    if not rows:
        raise ValueError(f"PMF artifact has no events: {path}")
    keys = [row.key for row in rows]
    if len(keys) != len(set(keys)):
        raise ValueError(f"PMF artifact has duplicate lane/date keys: {path}")
    return rows, {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "events": len(rows),
    }


def _settlement_value(market: Mapping) -> float:
    raw = market.get("settlement_value_dollars")
    if raw is None:
        raise ValueError(f"missing explicit settlement value: {market.get('ticker')}")
    value = float(raw)
    if not math.isfinite(value) or value not in {0.0, 1.0}:
        raise ValueError(f"nonbinary settlement value: {market.get('ticker')}")
    expected = str(market.get("result") or "").lower()
    if expected not in {"yes", "no"} or (value == 1.0) != (expected == "yes"):
        raise ValueError(f"settlement value/result mismatch: {market.get('ticker')}")
    return value


def prepare_event(
    pmf: PointInTimePMF,
    records: Iterable[Mapping],
    execution_index: Mapping[tuple[str, str], Mapping],
    fee_schedules: Mapping,
) -> dict:
    """Validate and join one complete PMF/market/execution event."""

    values = list(records)
    if len(values) != EXPECTED_CONTRACTS:
        raise ValueError("event_contract_count")
    tickers = [str(record.get("market", {}).get("ticker") or "") for record in values]
    events = {str(record.get("market", {}).get("event_ticker") or "") for record in values}
    if not all(tickers) or len(set(tickers)) != EXPECTED_CONTRACTS or len(events) != 1 or "" in events:
        raise ValueError("event_identity_or_unique_tickers")

    coverage = [0] * len(pmf.support_f)
    contracts = []
    yes_results = 0
    for record in values:
        market = record["market"]
        ticker = str(market["ticker"])
        if market.get("status") != "finalized":
            raise ValueError("market_not_finalized")
        hits = [bool(bucket_hit(market, value)) for value in pmf.support_f]
        if not any(hits):
            raise ValueError("bucket_has_no_pmf_support")
        for index, hit in enumerate(hits):
            coverage[index] += int(hit)
        yes_probability = math.fsum(
            probability
            for probability, hit in zip(pmf.probabilities, hits, strict=True)
            if hit
        )
        payout = _settlement_value(market)
        yes_results += int(payout == 1.0)
        settlement_raw = market.get("settlement_ts")
        if not settlement_raw:
            raise ValueError("missing_settlement_timestamp")
        settlement_ts = _timestamp(str(settlement_raw))
        if settlement_ts <= pmf.decision_ts:
            raise ValueError("settlement_not_after_decision")

        execution = execution_index.get((pmf.target_date, ticker))
        if execution is None:
            raise ValueError("missing_execution_index_row")
        quote = record.get("quote", {})
        quote_ts = int(execution.get("quote_ts", -1))
        quote_age = pmf.decision_ts - quote_ts
        if int(execution.get("decision_ts", pmf.decision_ts)) != pmf.decision_ts:
            raise ValueError("execution_decision_timestamp_mismatch")
        if quote_age < 0 or quote_age > MAX_QUOTE_AGE_SECONDS:
            raise ValueError("quote_age_over_60_seconds")
        if quote_ts != int(quote.get("snapshot_ts", -2)):
            raise ValueError("execution_quote_timestamp_not_exact")
        for side in ("yes_ask", "no_ask"):
            if side not in execution or side not in quote:
                raise ValueError("execution_quote_missing_ask")
            if not math.isclose(
                float(execution[side]), float(quote[side]), rel_tol=0.0, abs_tol=1e-12,
            ):
                raise ValueError("execution_quote_price_not_exact")
        no_ask = float(execution["no_ask"])
        if not 0.0 < no_ask <= 1.0:
            raise ValueError("invalid_no_ask")
        fee = resolve_fee_strict_historical(
            market_ticker=ticker,
            decision_ts=pmf.decision_ts,
            mode="kalshi-taker",
            payload=dict(fee_schedules),
        )
        contracts.append({
            "ticker": ticker,
            "event_ticker": next(iter(events)),
            "yes_probability": yes_probability,
            "yes_settlement_payout": payout,
            "no_ask": no_ask,
            "quote_ts": quote_ts,
            "quote_age_seconds": quote_age,
            "settlement_ts": settlement_ts,
            "fee": fee,
        })
    if any(value != 1 for value in coverage):
        raise ValueError("six_buckets_do_not_partition_pmf_support")
    if yes_results != 1:
        raise ValueError("event_does_not_have_exactly_one_yes_result")
    if not math.isclose(
        math.fsum(contract["yes_probability"] for contract in contracts),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-8,
    ):
        raise ValueError("contract_probability_curve_not_normalized")
    return {
        "location": pmf.location,
        "kind": pmf.kind,
        "target_date": pmf.target_date,
        "decision_ts": pmf.decision_ts,
        "model_version": pmf.model_version,
        "model_fit_cutoff_ts": pmf.model_fit_cutoff_ts,
        "evidence_cutoff_ts": pmf.evidence_cutoff_ts,
        "forecast_issue_ts": pmf.forecast_issue_ts,
        "forecast_available_ts": pmf.forecast_available_ts,
        "source_asset_count": pmf.source_asset_count,
        "source_assets_sha256": pmf.source_assets_sha256,
        "event_ticker": next(iter(events)),
        "contracts": sorted(contracts, key=lambda value: value["ticker"]),
    }


def scenario_candidates(events: Iterable[Mapping], slippage: float) -> list[ReplayCandidate]:
    candidates = []
    for event in events:
        for contract in event["contracts"]:
            candidates.append(ReplayCandidate(
                ticker=str(contract["ticker"]),
                event_ticker=str(event["event_ticker"]),
                target_date=str(event["target_date"]),
                city=str(event["location"]),
                temp_type=str(event["kind"]),
                side="no",
                probability=1.0 - float(contract["yes_probability"]),
                quoted_ask=float(contract["no_ask"]),
                outcome=(float(contract["yes_settlement_payout"]) == 0.0),
                decision_at=_iso(int(event["decision_ts"])),
                settlement_at=_iso(int(contract["settlement_ts"])),
                quote_age_seconds=int(contract["quote_age_seconds"]),
                settlement_payout=1.0 - float(contract["yes_settlement_payout"]),
                slippage_per_contract=float(slippage),
                fee_rate=float(contract["fee"]["effective_rate"]),
            ))
    return candidates


def _without_trades(result: dict) -> dict:
    trades = result.get("trades", ())
    return {
        **{key: value for key, value in result.items() if key != "trades"},
        "trade_records_sha256": _canonical_sha256(trades),
    }


def evaluate_predeclared_matrix(
    events: Iterable[Mapping],
    *,
    starting_cash: float = DEFAULT_STARTING_CASH,
    evaluation_status: str = "evaluative_frozen_corpus",
) -> dict:
    """Evaluate the immutable 3x5 matrix; never select parameters from outcomes."""

    values = tuple(events)
    scenarios = []
    for threshold in EDGE_THRESHOLDS:
        for slippage in SLIPPAGE_STRESSES:
            candidates = scenario_candidates(values, slippage)
            selected = select_candidates(
                candidates,
                minimum_edge=threshold,
                selector="best_event",
            )
            primary = replay_wallet(
                selected,
                starting_cash=starting_cash,
                sizing="one_contract",
            )
            capacity = replay_wallet(
                selected,
                starting_cash=starting_cash,
                sizing="full_kelly",
            )
            scenarios.append({
                "minimum_net_edge": threshold,
                "slippage_per_contract": slippage,
                "is_primary_scenario": (
                    threshold == PRIMARY_EDGE_THRESHOLD
                    and slippage == PRIMARY_SLIPPAGE
                ),
                "complete_event_count": len(values),
                "contract_candidate_count": len(candidates),
                "selected_signal_count": len(selected),
                "one_contract_executable_primary": _without_trades(primary),
                "isolated_full_kelly_capacity_counterfactual": _without_trades(capacity),
            })
    return {
        "schema_version": SCHEMA_VERSION,
        "evaluation_status": evaluation_status,
        "research_only": True,
        "live_orders": False,
        "contract_sha256": CONTRACT_SHA256,
        "frozen_contract": FROZEN_CONTRACT,
        "starting_cash": starting_cash,
        "eligible_complete_events": len(values),
        "eligible_event_inputs_sha256": _canonical_sha256(values),
        "model_versions": sorted({str(value["model_version"]) for value in values}),
        "scenarios": scenarios,
    }


def _verify_file(record: Mapping) -> Path:
    path = Path(str(record["path"]))
    if not path.is_file():
        raise ValueError(f"corpus input is missing: {path}")
    if path.stat().st_size != int(record["bytes"]) or _sha256(path) != str(record["sha256"]):
        raise ValueError(f"corpus input checksum mismatch: {path}")
    return path


def _quote_events(path: Path) -> dict[str, list[dict]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in payload.get("records", ()):
        market = record.get("market", {})
        event = str(market.get("event_ticker") or "")
        if event:
            grouped[event].append(record)
    return grouped


def prepare_from_frozen_corpus(
    pmfs: Iterable[PointInTimePMF],
    corpus_manifest_path: Path,
) -> tuple[list[dict], dict]:
    """Join PMFs to a checksum-verified finalized corpus, failing events closed."""

    pmf_values = tuple(pmfs)
    manifest = json.loads(corpus_manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != CORPUS_SCHEMA_VERSION or not manifest.get("valid"):
        raise ValueError("market replay corpus is absent, partial, or invalid")
    recorded_identity = str(manifest.get("corpus_identity_sha256") or "")
    identity_payload = {
        key: value for key, value in manifest.items()
        if key not in {"created_at", "corpus_identity_sha256"}
    }
    if _canonical_sha256(identity_payload) != recorded_identity:
        raise ValueError("market replay corpus identity hash mismatch")
    fee_path = _verify_file(manifest["fee_schedule"])
    fee_schedules = load_fee_schedules(fee_path)
    lanes = {
        (str(lane["location"]), str(lane["kind"])): lane
        for lane in manifest.get("lanes", ())
    }
    loaded: dict[tuple[str, str], tuple[dict[str, list[dict]], dict]] = {}
    eligible = []
    rejections = Counter()
    rejection_examples: dict[str, list[str]] = defaultdict(list)
    for pmf in pmf_values:
        lane_key = (pmf.location, pmf.kind)
        lane = lanes.get(lane_key)
        if lane is None:
            reason = "lane_missing_from_frozen_corpus"
            rejections[reason] += 1
            rejection_examples[reason].append("/".join(pmf.key))
            continue
        if lane_key not in loaded:
            quote_path = _verify_file(lane["quote_cache"])
            execution_path = _verify_file(lane["execution_index"])
            expected_path = Path(str(lane["execution_index"]["path"]))
            if execution_path != expected_path:
                raise ValueError("execution path resolution changed unexpectedly")
            loaded[lane_key] = (
                _quote_events(quote_path),
                load_lane_index(execution_path.parents[2], pmf.location, pmf.kind),
            )
        quote_events, execution_index = loaded[lane_key]
        matching = [
            records for records in quote_events.values()
            if records
            and str(records[0]["market"].get("event_ticker", "")).endswith(
                datetime.fromisoformat(pmf.target_date).strftime("-%y%b%d").upper()
            )
        ]
        if len(matching) != 1:
            reason = "event_missing_or_ambiguous_for_lane_date"
            rejections[reason] += 1
            rejection_examples[reason].append("/".join(pmf.key))
            continue
        try:
            eligible.append(prepare_event(
                pmf,
                matching[0],
                execution_index,
                fee_schedules,
            ))
        except (KeyError, TypeError, ValueError) as error:
            reason = str(error) or type(error).__name__
            rejections[reason] += 1
            if len(rejection_examples[reason]) < 10:
                rejection_examples[reason].append("/".join(pmf.key))
    return eligible, {
        "path": str(corpus_manifest_path),
        "bytes": corpus_manifest_path.stat().st_size,
        "sha256": _sha256(corpus_manifest_path),
        "corpus_identity_sha256": recorded_identity,
        "pmf_events": len(pmf_values),
        "eligible_complete_events": len(eligible),
        "rejected_events": sum(rejections.values()),
        "rejection_reasons": dict(sorted(rejections.items())),
        "rejection_examples": {
            key: value[:10] for key, value in sorted(rejection_examples.items())
        },
    }


__all__ = [
    "CONTRACT_SHA256",
    "DEFAULT_STARTING_CASH",
    "EDGE_THRESHOLDS",
    "EXPECTED_CONTRACTS",
    "FROZEN_CONTRACT",
    "MAX_QUOTE_AGE_SECONDS",
    "PMF_SCHEMA_VERSION",
    "PRIMARY_EDGE_THRESHOLD",
    "PRIMARY_SLIPPAGE",
    "PointInTimePMF",
    "SCHEMA_VERSION",
    "SLIPPAGE_STRESSES",
    "evaluate_predeclared_matrix",
    "load_pmf_artifact",
    "parse_pmf_event",
    "prepare_event",
    "prepare_from_frozen_corpus",
    "scenario_candidates",
]
