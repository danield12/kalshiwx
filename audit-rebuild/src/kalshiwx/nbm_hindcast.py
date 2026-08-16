"""Bounded, point-in-time replay for the uncalibrated NBM QMD baseline.

This is intentionally a research evaluator, not an order client.  It consumes
frozen NOAA NBP bulletins and already-captured Kalshi candlestick snapshots.
The lane schedule is precommitted: prior-day 13Z NBP / 02Z quote for lows and
same-day 01Z NBP / 14Z quote for highs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
import hashlib
import json
from pathlib import Path
import statistics
from typing import Iterable, Mapping, Sequence

from .nbm_probability import NbmExtremeForecast, contract_probability
from .nbm_text_backfill import parse_nbm_station_text


MODEL_ID = "noaa_nbm_qmd_percentiles_v1_uncalibrated"
STARTING_BANKROLL = Decimal("20.00")
SLIPPAGE = Decimal("0.01")
FEE_RATE = Decimal("0.07")
MINIMUM_FEE = Decimal("0.02")
MINIMUM_NET_EDGE = Decimal("0.08")
MAX_OPEN_RISK = Decimal("2.00")


def _d(value: object) -> Decimal:
    return Decimal(str(value))


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.0001"))


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cycle_for(target_date: date, kind: str) -> datetime:
    """Return the frozen NBP cycle selected before looking at outcomes."""

    if kind == "high":
        return datetime.combine(target_date, datetime.min.time(), timezone.utc).replace(hour=1)
    if kind == "low":
        prior = target_date - timedelta(days=1)
        return datetime.combine(prior, datetime.min.time(), timezone.utc).replace(hour=13)
    raise ValueError("kind must be high or low")


def decision_time(target_date: date, kind: str) -> datetime:
    hour = {"low": 2, "high": 14}.get(kind)
    if hour is None:
        raise ValueError("kind must be high or low")
    return datetime.combine(target_date, datetime.min.time(), timezone.utc).replace(hour=hour)


def conservative_fee(execution_price: Decimal) -> Decimal:
    raw = FEE_RATE * execution_price * (Decimal("1") - execution_price)
    rounded_cent = raw.quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    return max(MINIMUM_FEE, rounded_cent)


def full_kelly_fraction(probability: Decimal, all_in_risk: Decimal) -> Decimal:
    """Full binary Kelly fraction when all costs are paid at entry."""

    if all_in_risk >= 1:
        return Decimal("0")
    return max(
        Decimal("0"),
        (probability - all_in_risk) / (Decimal("1") - all_in_risk),
    )


def _parse_timestamp(value: object) -> datetime:
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)


def uncapped_full_kelly_counterfactual(
    signals: Sequence[Mapping[str, object]],
    *,
    starting_bankroll: Decimal = STARTING_BANKROLL,
) -> dict[str, object]:
    """Size preselected signals at literal full Kelly without operational caps.

    The only execution constraint is no leverage: contracts are the lesser of
    the floored Kelly target and the contracts affordable from currently
    available cash.  Cash remains locked until each signal's actual settlement
    time.  The Kelly bankroll follows the operational realized-equity policy
    (starting bankroll plus settled P&L), so an unresolved position is carried
    at entry value rather than marked to a later quote.

    Costs are scaled linearly from the same conservative per-contract all-in
    risk used to select the signals.  This is a deliberately unsafe research
    counterfactual, not an executable policy.
    """

    if starting_bankroll <= 0:
        raise ValueError("starting_bankroll must be positive")
    ordered = sorted(signals, key=lambda item: _parse_timestamp(item["decision_at"]))
    cash = _money(starting_bankroll)
    realized_pnl = Decimal("0")
    peak_equity = _money(starting_bankroll)
    maximum_drawdown = Decimal("0")
    open_positions: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []

    def settle_through(cutoff: datetime) -> None:
        nonlocal cash, realized_pnl, peak_equity, maximum_drawdown
        remaining: list[dict[str, object]] = []
        for position in sorted(
            open_positions, key=lambda item: _parse_timestamp(item["settlement_at"]),
        ):
            if _parse_timestamp(position["settlement_at"]) > cutoff:
                remaining.append(position)
                continue
            contracts = int(position["contracts"])
            payout = Decimal(contracts) if bool(position["won"]) else Decimal("0")
            pnl = _money(payout - Decimal(contracts) * _d(position["all_in_risk"]))
            cash = _money(cash + payout)
            realized_pnl = _money(realized_pnl + pnl)
            equity = _money(starting_bankroll + realized_pnl)
            peak_equity = max(peak_equity, equity)
            maximum_drawdown = max(maximum_drawdown, peak_equity - equity)
            row = rows[int(position["row_index"])]
            row.update({
                "net_pnl": str(pnl),
                "cash_after_settlement": str(cash),
                "realized_equity_after_settlement": str(equity),
                "settled": True,
            })
        open_positions[:] = remaining

    for signal in ordered:
        decision_at = _parse_timestamp(signal["decision_at"])
        settlement_at = _parse_timestamp(signal["settlement_at"])
        if settlement_at <= decision_at:
            raise ValueError("signal settlement must follow its decision")
        settle_through(decision_at)
        probability = _d(signal["probability"])
        all_in_risk = _d(signal["all_in_risk"])
        if not Decimal("0") < all_in_risk < Decimal("1"):
            raise ValueError("all_in_risk must be in (0, 1)")
        if not Decimal("0") <= probability <= Decimal("1"):
            raise ValueError("probability must be in [0, 1]")
        bankroll = _money(starting_bankroll + realized_pnl)
        fraction = full_kelly_fraction(probability, all_in_risk)
        target_risk = bankroll * fraction
        target_contracts = int(
            (target_risk / all_in_risk).to_integral_value(rounding=ROUND_FLOOR)
        )
        cash_limit = int(
            (cash / all_in_risk).to_integral_value(rounding=ROUND_FLOOR)
        )
        contracts = min(target_contracts, cash_limit)
        risk_locked = _money(Decimal(contracts) * all_in_risk)
        cash_before = cash
        cash = _money(cash - risk_locked)
        if cash < 0:
            raise RuntimeError("no-leverage invariant violated")
        row: dict[str, object] = {
            "target_date": str(signal["target_date"]),
            "decision_at": _iso(decision_at),
            "settlement_at": _iso(settlement_at),
            "site": str(signal["site"]),
            "kind": str(signal["kind"]),
            "ticker": str(signal["ticker"]),
            "side": str(signal["side"]),
            "won": bool(signal["won"]),
            "probability": str(_money(probability)),
            "all_in_risk_per_contract": str(_money(all_in_risk)),
            "realized_equity_bankroll": str(bankroll),
            "available_cash_before": str(cash_before),
            "full_kelly_fraction": str(_money(fraction)),
            "full_kelly_target_risk": str(_money(target_risk)),
            "full_kelly_target_contracts": target_contracts,
            "available_cash_contract_limit": cash_limit,
            "contracts": contracts,
            "cash_limited": contracts < target_contracts,
            "risk_locked": str(risk_locked),
            "available_cash_after_fill": str(cash),
            "net_pnl": "0.0000" if contracts == 0 else None,
            "cash_after_settlement": None,
            "realized_equity_after_settlement": None,
            "settled": contracts == 0,
            "status": "skipped_zero_affordable_contracts" if contracts == 0 else "filled",
        }
        rows.append(row)
        if contracts:
            open_positions.append({
                "row_index": len(rows) - 1,
                "settlement_at": _iso(settlement_at),
                "contracts": contracts,
                "won": bool(signal["won"]),
                "all_in_risk": str(_money(all_in_risk)),
            })

    settle_through(datetime.max.replace(tzinfo=timezone.utc))
    if open_positions:
        raise RuntimeError("counterfactual ended with unsettled positions")
    ending_equity = _money(starting_bankroll + realized_pnl)
    if cash != ending_equity:
        raise RuntimeError("settled cash and realized equity differ")
    total_risk = sum(_d(row["risk_locked"]) for row in rows)
    return {
        "label": "unsafe_research_only_uncapped_full_kelly",
        "warning": (
            "Not an operational policy. It removes the one-contract and $2 risk caps "
            "from the same preselected signals and can lose the entire wallet."
        ),
        "policy": {
            "signal_selection": "same_chronologically_selected_operational_signals",
            "kelly_multiplier": "1.00",
            "whole_contract_rounding": "floor",
            "one_contract_cap": None,
            "open_risk_cap": None,
            "leverage": False,
            "cash_locking": "until_actual_settlement_at",
            "bankroll_basis": "starting_bankroll_plus_settled_realized_pnl",
            "cost_scaling": "linear_from_operational_per_contract_all_in_risk",
        },
        "summary": {
            "signal_count": len(rows),
            "executed_signal_count": sum(int(row["contracts"]) > 0 for row in rows),
            "zero_contract_signal_count": sum(int(row["contracts"]) == 0 for row in rows),
            "cash_limited_signal_count": sum(bool(row["cash_limited"]) for row in rows),
            "contracts": [int(row["contracts"]) for row in rows],
            "total_contracts": sum(int(row["contracts"]) for row in rows),
            "capital_deployed": str(_money(total_risk)),
            "net_pnl": str(_money(realized_pnl)),
            "ending_wallet": str(ending_equity),
            "bankroll_return": float(realized_pnl / starting_bankroll),
            "peak_realized_equity": str(_money(peak_equity)),
            "maximum_drawdown_dollars": str(_money(maximum_drawdown)),
            "maximum_drawdown_from_peak_fraction": (
                float(maximum_drawdown / peak_equity) if peak_equity else None
            ),
        },
        "signals": rows,
    }


@dataclass(frozen=True, slots=True)
class LaneForecast:
    forecast: NbmExtremeForecast
    pmf: dict[int, float]
    input_path: str
    input_sha256: str


@dataclass(frozen=True, slots=True)
class TradeCandidate:
    target_date: str
    kind: str
    site: str
    ticker: str
    event_ticker: str
    side: str
    probability: Decimal
    ask: Decimal
    execution_price: Decimal
    fee: Decimal
    all_in_risk: Decimal
    net_edge: Decimal
    won: bool
    decision_at: str
    quote_snapshot_at: str
    settlement_at: str
    quote_input: str
    model_cycle: str


def load_lane_forecasts(
    *,
    raw_root: Path,
    target_dates: Sequence[date],
    site_kinds: Iterable[tuple[str, str]],
) -> tuple[dict[tuple[str, str, str], LaneForecast], list[dict[str, object]]]:
    """Parse each required NBP bulletin once and select only frozen lanes."""

    wanted = {(site, kind, value.isoformat()) for site, kind in site_kinds for value in target_dates}
    cycles = sorted({cycle_for(date.fromisoformat(value), kind) for _, kind, value in wanted})
    forecasts: dict[tuple[str, str, str], LaneForecast] = {}
    assets: list[dict[str, object]] = []
    for cycle in cycles:
        path = raw_root / f"blend.{cycle:%Y%m%d}.{cycle:%H}.nbptx"
        if not path.exists():
            raise FileNotFoundError(f"missing frozen NBP bulletin: {path}")
        raw = path.read_bytes()
        checksum = hashlib.sha256(raw).hexdigest()
        rows, diagnostics = parse_nbm_station_text(
            raw.decode("ascii", "replace"),
            initialized_at=cycle,
            product="nbp",
            source_sha256=checksum,
        )
        # This is a historical archive replay.  The HTTP object itself is the
        # frozen vintage; local capture time in 2026 is not used as availability.
        from .nbm_probability import forecasts_from_nbp_rows

        parsed = forecasts_from_nbp_rows(
            rows,
            captured_at=cycle,
        )
        for item in parsed:
            key = (item.site, item.kind, item.target_date.isoformat())
            if key not in wanted or item.initialized_at != cycle:
                continue
            forecasts[key] = LaneForecast(
                forecast=item,
                pmf=item.pmf(),
                input_path=str(path),
                input_sha256=checksum,
            )
        assets.append({
            "path": str(path),
            "sha256": checksum,
            "byte_count": len(raw),
            "initialized_at": _iso(cycle),
            "diagnostics": diagnostics,
        })
    missing = sorted(wanted - set(forecasts))
    if missing:
        raise ValueError(f"missing selected NBP lane forecasts: {missing}")
    return forecasts, assets


def candidates_from_quote_cache(
    *,
    path: Path,
    forecast: LaneForecast,
) -> tuple[list[TradeCandidate], dict[str, object]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records = payload.get("records", []) if isinstance(payload, dict) else payload
    expected_date = forecast.forecast.target_date.isoformat()
    expected_kind = forecast.forecast.kind
    expected_decision = decision_time(forecast.forecast.target_date, expected_kind)
    output: list[TradeCandidate] = []
    actual_values: set[float] = set()
    for record in records:
        market = record.get("market", {})
        if expected_date not in str(market.get("event_ticker", "")):
            # Event tickers use 26AUG12 rather than ISO dates; rely on the
            # downloader's market date helper without importing network code.
            from .kalshi_backtest_data import market_date

            if market_date(market) != expected_date:
                continue
        quote = record.get("quote", {})
        snapshot_ts = int(quote.get("snapshot_ts", 0))
        if snapshot_ts > int(expected_decision.timestamp()):
            raise ValueError(f"post-decision quote in {path}: {market.get('ticker')}")
        result = str(market.get("result", "")).lower()
        if result not in {"yes", "no"}:
            continue
        if market.get("expiration_value") is not None:
            actual_values.add(float(market["expiration_value"]))
        yes_probability = Decimal(str(contract_probability(market, forecast.pmf)))
        settlement_raw = market.get("settlement_ts")
        if not settlement_raw:
            settlement = expected_decision + timedelta(days=1)
        else:
            settlement = datetime.fromisoformat(str(settlement_raw).replace("Z", "+00:00"))
        for side, probability, ask in (
            ("yes", yes_probability, quote.get("yes_ask")),
            ("no", Decimal("1") - yes_probability, quote.get("no_ask")),
        ):
            if ask is None:
                continue
            ask_d = _d(ask)
            execution = _money(ask_d + SLIPPAGE)
            fee = conservative_fee(execution)
            risk = _money(execution + fee)
            output.append(TradeCandidate(
                target_date=expected_date,
                kind=expected_kind,
                site=forecast.forecast.site,
                ticker=str(market["ticker"]),
                event_ticker=str(market["event_ticker"]),
                side=side,
                probability=probability,
                ask=ask_d,
                execution_price=execution,
                fee=fee,
                all_in_risk=risk,
                net_edge=_money(probability - risk),
                won=(side == result),
                decision_at=_iso(expected_decision),
                quote_snapshot_at=_iso(datetime.fromtimestamp(snapshot_ts, timezone.utc)),
                settlement_at=_iso(settlement),
                quote_input=str(path),
                model_cycle=_iso(forecast.forecast.initialized_at),
            ))
    return output, {
        "quoted_market_count": len(output) // 2,
        "actual_value": next(iter(actual_values)) if len(actual_values) == 1 else None,
        "quote_path": str(path),
        "quote_sha256": sha256_file(path),
    }


def multiclass_brier(pmf: Mapping[int, float], actual: int) -> float:
    support = set(pmf) | {actual}
    return sum((float(pmf.get(value, 0.0)) - (1.0 if value == actual else 0.0)) ** 2 for value in support)


def central_interval(pmf: Mapping[int, float], mass: float) -> tuple[int, int]:
    if not 0 < mass < 1:
        raise ValueError("mass must be in (0, 1)")
    lower_p = (1 - mass) / 2
    upper_p = 1 - lower_p
    running = 0.0
    lower = min(pmf)
    upper = max(pmf)
    found_lower = False
    for value, probability in sorted(pmf.items()):
        running += probability
        if running >= lower_p and not found_lower:
            lower = value
            found_lower = True
        if running >= upper_p:
            upper = value
            break
    return lower, upper


def replay(
    *,
    lanes: Sequence[tuple[LaneForecast, Path]],
) -> dict[str, object]:
    """Replay a single shared wallet in event time with full Kelly sizing."""

    all_candidates: list[TradeCandidate] = []
    lane_scores: list[dict[str, object]] = []
    quote_assets: list[dict[str, object]] = []
    for forecast, quote_path in lanes:
        candidates, metadata = candidates_from_quote_cache(path=quote_path, forecast=forecast)
        all_candidates.extend(candidates)
        quote_assets.append(metadata)
        actual_raw = metadata["actual_value"]
        if actual_raw is not None:
            actual = int(float(actual_raw))
            pmf = forecast.pmf
            q50 = central_interval(pmf, 0.50)
            q80 = central_interval(pmf, 0.80)
            lane_scores.append({
                "target_date": forecast.forecast.target_date.isoformat(),
                "site": forecast.forecast.site,
                "kind": forecast.forecast.kind,
                "actual_f": actual,
                "median_f": forecast.forecast.median_f,
                "absolute_error_f": abs(forecast.forecast.median_f - actual),
                "multiclass_brier": multiclass_brier(pmf, actual),
                "central_50_hit": q50[0] <= actual <= q50[1],
                "central_80_hit": q80[0] <= actual <= q80[1],
            })

    by_lane: dict[tuple[str, str], list[TradeCandidate]] = {}
    for item in all_candidates:
        by_lane.setdefault((item.decision_at, item.target_date), []).append(item)

    cash = STARTING_BANKROLL
    realized = Decimal("0")
    open_trades: list[dict[str, object]] = []
    trades: list[dict[str, object]] = []
    traded_dates: set[str] = set()
    peak = STARTING_BANKROLL
    maximum_drawdown = Decimal("0")

    def settle_through(timestamp: str) -> None:
        nonlocal cash, realized, peak, maximum_drawdown
        remaining = []
        for trade in open_trades:
            if str(trade["settlement_at"]) > timestamp:
                remaining.append(trade)
                continue
            payout = Decimal("1") if trade["won"] else Decimal("0")
            pnl = _money(payout - _d(trade["all_in_risk"]))
            cash = _money(cash + payout)
            realized = _money(realized + pnl)
            trade["net_pnl"] = str(pnl)
            trade["settled"] = True
            equity = STARTING_BANKROLL + realized
            peak = max(peak, equity)
            maximum_drawdown = max(maximum_drawdown, peak - equity)
        open_trades[:] = remaining

    for (observed_at, target), candidates in sorted(by_lane.items()):
        settle_through(observed_at)
        if target in traded_dates:
            continue
        open_risk = sum(_d(item["all_in_risk"]) for item in open_trades)
        equity = STARTING_BANKROLL + realized
        eligible: list[tuple[Decimal, str, TradeCandidate, Decimal, Decimal, int]] = []
        for candidate in candidates:
            fraction = full_kelly_fraction(candidate.probability, candidate.all_in_risk)
            target_risk = equity * fraction
            raw_contracts = int(
                (target_risk / candidate.all_in_risk).to_integral_value(rounding=ROUND_FLOOR)
            ) if candidate.all_in_risk > 0 else 0
            if (
                candidate.net_edge >= MINIMUM_NET_EDGE
                and raw_contracts >= 1
                and candidate.all_in_risk <= cash
                and open_risk + candidate.all_in_risk <= MAX_OPEN_RISK
                and candidate.all_in_risk < 1
            ):
                eligible.append((candidate.net_edge, candidate.ticker + candidate.side, candidate,
                                 fraction, target_risk, raw_contracts))
        if not eligible:
            continue
        _, _, candidate, fraction, target_risk, raw_contracts = max(
            eligible, key=lambda row: (row[0], row[1])
        )
        cash = _money(cash - candidate.all_in_risk)
        row = {
            **asdict(candidate),
            "probability": str(_money(candidate.probability)),
            "ask": str(_money(candidate.ask)),
            "execution_price": str(candidate.execution_price),
            "fee": str(candidate.fee),
            "all_in_risk": str(candidate.all_in_risk),
            "net_edge": str(candidate.net_edge),
            "sizing_method": "full_kelly",
            "kelly_multiplier": "1.0000",
            "kelly_bankroll": str(_money(equity)),
            "full_kelly_fraction": str(_money(fraction)),
            "full_kelly_target_risk": str(_money(target_risk)),
            "full_kelly_contracts_before_caps": raw_contracts,
            "contracts_after_caps": 1,
            "caps": {"contracts": 1, "total_open_risk": "2.0000", "trades_per_target_date": 1},
            "cash_after_fill": str(cash),
            "settled": False,
        }
        trades.append(row)
        open_trades.append(row)
        traded_dates.add(target)

    settle_through("9999-12-31T23:59:59Z")
    total_risk = sum(_d(trade["all_in_risk"]) for trade in trades)
    net_pnl = sum(_d(trade.get("net_pnl", "0")) for trade in trades)
    total_fees = sum(_d(trade["fee"]) for trade in trades)
    total_slippage = SLIPPAGE * len(trades)
    quote_gross_pnl = sum(
        (Decimal("1") - _d(trade["ask"])) if trade["won"] else -_d(trade["ask"])
        for trade in trades
    )
    wins = sum(bool(trade["won"]) for trade in trades)
    score_count = len(lane_scores)
    uncapped_counterfactual = uncapped_full_kelly_counterfactual(trades)
    return {
        "policy": {
            "model_id": MODEL_ID,
            "entry_schedule": {"low": "02:00Z", "high": "14:00Z"},
            "forecast_vintages": {"low": "prior-day 13Z NBP", "high": "same-day 01Z NBP"},
            "starting_bankroll": str(STARTING_BANKROLL),
            "sizing": "full_kelly_then_hard_caps",
            "kelly_multiplier": "1.00",
            "slippage_per_contract": str(SLIPPAGE),
            "minimum_fee_per_contract": str(MINIMUM_FEE),
            "fee_rate": str(FEE_RATE),
            "minimum_net_edge": str(MINIMUM_NET_EDGE),
            "max_contracts": 1,
            "max_open_risk": str(MAX_OPEN_RISK),
            "max_trades_per_target_date": 1,
        },
        "coverage": {
            "lane_count": len(lanes),
            "scored_lane_count": score_count,
            "quoted_market_count": sum(int(item["quoted_market_count"]) for item in quote_assets),
            "candidate_side_count": len(all_candidates),
        },
        "forecast_scores": {
            "multiclass_brier_mean": (
                sum(float(item["multiclass_brier"]) for item in lane_scores) / score_count
                if score_count else None
            ),
            "median_absolute_error_f": (
                statistics.median(float(item["absolute_error_f"]) for item in lane_scores)
                if score_count else None
            ),
            "central_50_coverage": (
                sum(bool(item["central_50_hit"]) for item in lane_scores) / score_count
                if score_count else None
            ),
            "central_80_coverage": (
                sum(bool(item["central_80_hit"]) for item in lane_scores) / score_count
                if score_count else None
            ),
        },
        "trading": {
            "trade_count": len(trades),
            "wins": wins,
            "losses": len(trades) - wins,
            "win_rate": wins / len(trades) if trades else None,
            "capital_deployed": str(_money(total_risk)),
            "gross_quote_pnl": str(_money(quote_gross_pnl)),
            "modeled_fees": str(_money(total_fees)),
            "modeled_slippage": str(_money(total_slippage)),
            "net_pnl": str(_money(net_pnl)),
            "return_on_deployed_capital": float(net_pnl / total_risk) if total_risk else None,
            "bankroll_return": float(net_pnl / STARTING_BANKROLL),
            "ending_bankroll": str(_money(STARTING_BANKROLL + net_pnl)),
            "maximum_drawdown_dollars": str(_money(maximum_drawdown)),
            "raw_full_kelly_contracts": [trade["full_kelly_contracts_before_caps"] for trade in trades],
            "safety_capped_contracts": sum(int(trade["contracts_after_caps"]) for trade in trades),
        },
        "quote_assets": quote_assets,
        "lane_scores": lane_scores,
        "trades": trades,
        "research_counterfactual_uncapped_full_kelly": uncapped_counterfactual,
    }


__all__ = [
    "LaneForecast", "TradeCandidate", "candidates_from_quote_cache",
    "central_interval", "conservative_fee", "cycle_for", "decision_time",
    "full_kelly_fraction", "load_lane_forecasts", "multiclass_brier", "replay",
    "sha256_file", "uncapped_full_kelly_counterfactual",
]
