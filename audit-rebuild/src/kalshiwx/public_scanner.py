"""Read-only Kalshi/NOAA scanner for the prospective paper wallet.

The scanner fetches only public resources and emits normalized candidate
records.  It has no credential handling and no order endpoint.  Candidates are
consumed by :mod:`kalshiwx.paper_engine`, which is a separate offline boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from pathlib import Path
import re
from typing import Callable, Iterable, Mapping
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .kalshi import discover_temperature_series
from .locations import LOCATIONS
from .nbm_probability import MODEL_ID, NbmExtremeForecast, contract_probability, forecasts_from_nbp_rows
from .nbm_text_backfill import nbm_text_url, parse_nbm_station_text


KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
USER_AGENT = "kalshiwx-paper-scanner/0.1 (public-read-only)"
SCHEMA_VERSION = "kalshiwx_public_paper_scan_v1"
_EVENT_DATE = re.compile(
    r"-(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d{2})(?:-|$)",
    re.IGNORECASE,
)


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _utc(value, "timestamp").isoformat().replace("+00:00", "Z")


def _json_request(
    url: str,
    *,
    timeout: int = 45,
    opener: Callable = urlopen,
) -> dict:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with opener(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object from {url}")
    return payload


def _bytes_request(
    url: str,
    *,
    timeout: int = 90,
    opener: Callable = urlopen,
) -> bytes:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with opener(request, timeout=timeout) as response:
        return response.read()


def fetch_market(market_ticker: str, *, opener: Callable = urlopen) -> dict:
    """Fetch one public market record; this function performs only an HTTP GET."""

    ticker = str(market_ticker).strip().upper()
    if not ticker or any(character.isspace() for character in ticker):
        raise ValueError("market_ticker is invalid")
    payload = _json_request(f"{KALSHI_API}/markets/{ticker}", opener=opener)
    market = payload.get("market")
    if not isinstance(market, dict) or str(market.get("ticker", "")).upper() != ticker:
        raise ValueError(f"market response identity mismatch for {ticker}")
    return market


def event_target_date(event_ticker: str) -> date | None:
    match = _EVENT_DATE.search(event_ticker)
    if match is None:
        return None
    return datetime.strptime("".join(match.groups()), "%y%b%d").date()


def latest_nbp_cycle(now: datetime) -> datetime:
    """Return the latest complete NBP cycle under NOAA's published schedule.

    Full probabilistic station products are published for 01/07/13/19 UTC.  We
    use conservative ready times 01:05, 08:15, 13:05, and 18:55 UTC.  Local
    receipt is recorded separately and remains the hard prospective cutoff.
    """

    now = _utc(now, "now")
    candidates = []
    for offset in (0, 1):
        day = (now - timedelta(days=offset)).date()
        for hour, ready_hour, ready_minute in (
            (1, 1, 5),
            (7, 8, 15),
            (13, 13, 5),
            (19, 18, 55),
        ):
            initialized = datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc).replace(hour=hour)
            ready = initialized.replace(hour=ready_hour, minute=ready_minute)
            if hour == 19 and ready_hour == 18:
                ready = initialized - timedelta(minutes=5)
            if ready <= now:
                candidates.append(initialized)
    if not candidates:
        raise ValueError("no complete NBP cycle precedes the scan time")
    return max(candidates)


def nbp_cycle_for_target(target_date: date, kind: str) -> datetime:
    """Return the frozen NBP vintage for the precommitted decision lane.

    NBP lists a daily maximum at 00 UTC (belonging to the preceding calendar
    target date) and a daily minimum at 12 UTC.  The same-day 01Z bulletin is
    therefore the last complete probabilistic input for the 14Z high decision;
    the prior-day 13Z bulletin is the last such input for the 02Z low decision.
    """

    if kind == "high":
        day, hour = target_date, 1
    elif kind == "low":
        day, hour = target_date - timedelta(days=1), 13
    else:
        raise ValueError("kind must be high or low")
    return datetime.combine(day, datetime.min.time(), tzinfo=timezone.utc).replace(hour=hour)


def nbp_ready_at(cycle: datetime) -> datetime:
    """Conservative public-availability time for a selected NBP cycle."""

    cycle = _utc(cycle, "cycle")
    if cycle.hour == 1:
        return cycle.replace(minute=5)
    if cycle.hour == 13:
        return cycle.replace(minute=5)
    raise ValueError("prospective lane policy supports only complete 01Z/13Z NBP cycles")


def decision_time_for_target(target_date: date, kind: str) -> datetime:
    """Fixed UTC quote cutoff used by the historical experiment design."""

    if kind == "high":
        hour = 14
    elif kind == "low":
        hour = 2
    else:
        raise ValueError("kind must be high or low")
    return datetime.combine(target_date, datetime.min.time(), tzinfo=timezone.utc).replace(hour=hour)


def official_quadratic_fee(
    price: float,
    *,
    contracts: int = 1,
    rate: float = 0.07,
) -> float:
    """Current per-trade fee rounded up to Kalshi's $0.0001 precision.

    The live balance can still be affected by Kalshi's fill/order rounding
    accumulator.  The paper ledger therefore applies a larger conservative fee
    floor and never treats this isolated estimate as the final account debit.
    """

    if contracts < 1 or not 0.0 <= price <= 1.0 or rate < 0:
        raise ValueError("invalid fee inputs")
    raw = Decimal(str(rate)) * Decimal(contracts) * Decimal(str(price)) * (
        Decimal(1) - Decimal(str(price))
    )
    return float(raw.quantize(Decimal("0.0001"), rounding=ROUND_CEILING))


def _selected_price(market: Mapping[str, object], side: str) -> float | None:
    value = market.get(f"{side}_ask_dollars")
    if value is None:
        cents = market.get(f"{side}_ask")
        if cents is None:
            return None
        numeric = float(cents)
        return numeric / 100.0 if numeric > 1 else numeric
    return float(value)


def _selected_bid(market: Mapping[str, object], side: str) -> float | None:
    value = market.get(f"{side}_bid_dollars")
    if value is None:
        cents = market.get(f"{side}_bid")
        if cents is None:
            return None
        numeric = float(cents)
        return numeric / 100.0 if numeric > 1 else numeric
    return float(value)


def candidates_for_forecast(
    forecast: NbmExtremeForecast,
    markets: Iterable[Mapping[str, object]],
    *,
    observed_at: datetime,
    series_ticker: str,
    spread_inflation: float = 1.25,
    slippage_buffer: float = 0.01,
    max_quote_spread: float = 0.10,
) -> list[dict[str, object]]:
    """Create both YES and NO selected-side candidates from a complete event."""

    observed_at = _utc(observed_at, "observed_at")
    pmf = forecast.pmf(spread_inflation=spread_inflation)
    output: list[dict[str, object]] = []
    for market in markets:
        ticker = str(market.get("ticker", ""))
        event_ticker = str(market.get("event_ticker", ""))
        if not ticker or event_target_date(event_ticker) != forecast.target_date:
            continue
        if str(market.get("status", "")).lower() not in {"active", "open"}:
            continue
        yes_probability = contract_probability(market, pmf)
        for side, probability in (("yes", yes_probability), ("no", 1.0 - yes_probability)):
            ask = _selected_price(market, side)
            bid = _selected_bid(market, side)
            if ask is None or bid is None or not 0.0 < ask < 1.0:
                continue
            spread = ask - bid
            if spread < -1e-9 or spread > max_quote_spread:
                continue
            execution_price = ask + slippage_buffer
            if execution_price >= 1.0:
                continue
            conservative_fee = max(0.02, official_quadratic_fee(execution_price))
            shadow_net_edge = probability - execution_price - conservative_fee
            output.append({
                "schema_version": SCHEMA_VERSION,
                "observed_at": _iso(observed_at),
                "target_date": forecast.target_date.isoformat(),
                "site": forecast.site,
                "station_id": forecast.station_id,
                "kind": forecast.kind,
                "series_ticker": series_ticker,
                "event_ticker": event_ticker,
                "ticker": ticker,
                "side": side,
                "ask_price": f"{ask:.4f}",
                "bid_price": f"{bid:.4f}",
                "bid_ask_spread": f"{spread:.4f}",
                "model_probability": f"{probability:.6f}",
                "model_yes_probability": f"{yes_probability:.6f}",
                "slippage_buffer": f"{slippage_buffer:.4f}",
                "fee_dollars": f"{official_quadratic_fee(execution_price):.4f}",
                "paper_fee_floor_dollars": f"{conservative_fee:.4f}",
                "shadow_net_edge": f"{shadow_net_edge:.6f}",
                "quote_source": "kalshi_public_api_top_of_book",
                "model_id": forecast.model_id,
                "model_status": "uncalibrated_shadow_baseline",
                "nbm_initialized_at": _iso(forecast.initialized_at),
                "nbm_available_at": _iso(forecast.available_at),
                "nbm_quantiles_f": list(forecast.quantiles_f),
                "nbm_source_sha256": forecast.source_sha256,
                "spread_inflation": spread_inflation,
            })
    return output


@dataclass(frozen=True, slots=True)
class ScanResult:
    scan_id: str
    observed_at: str
    nbm_cycles: tuple[str, ...]
    series_count: int
    market_count: int
    forecast_count: int
    candidates: tuple[dict[str, object], ...]
    errors: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @property
    def nbm_cycle(self) -> str:
        """Compatibility display for callers that previously expected one cycle."""

        return ",".join(self.nbm_cycles)


def scan_public_markets(
    *,
    now: datetime | None = None,
    nbm_cycle: datetime | None = None,
    locations: Iterable[str] | None = None,
    kinds: Iterable[str] = ("high", "low"),
    spread_inflation: float = 1.25,
    slippage_buffer: float = 0.01,
    max_quote_spread: float = 0.10,
    decision_window_minutes: int = 10,
    json_opener: Callable = urlopen,
    bytes_opener: Callable = urlopen,
) -> ScanResult:
    """Fetch current public markets and the frozen NBM lane vintages.

    Entries are emitted only during the first ``decision_window_minutes`` after
    the fixed 02Z low or 14Z high cutoff.  This prevents an always-on process
    from retrospectively choosing whichever intraday quote looks best.
    """

    observed_at = _utc(now or datetime.now(timezone.utc), "now")
    cycle_override = None if nbm_cycle is None else _utc(nbm_cycle, "nbm_cycle")
    selected_locations = set(LOCATIONS if locations is None else locations)
    unknown_locations = selected_locations - set(LOCATIONS)
    selected_kinds = set(kinds)
    if unknown_locations:
        raise ValueError(f"unknown locations: {', '.join(sorted(unknown_locations))}")
    if not selected_kinds or not selected_kinds <= {"high", "low"}:
        raise ValueError("kinds must contain only high/low")
    if decision_window_minutes < 1 or decision_window_minutes > 60:
        raise ValueError("decision_window_minutes must be in [1, 60]")

    series = [
        item for item in discover_temperature_series(opener=json_opener)
        if item["location"] in selected_locations and item["kind"] in selected_kinds
    ]
    candidates: list[dict[str, object]] = []
    errors: list[str] = []
    market_count = 0
    market_groups: list[tuple[dict, date, list[dict]]] = []
    for item in series:
        query = urlencode({"series_ticker": item["series_ticker"], "limit": 1000})
        try:
            payload = _json_request(f"{KALSHI_API}/markets?{query}", opener=json_opener)
            markets = payload.get("markets", [])
            if not isinstance(markets, list):
                raise ValueError("markets response has no list")
        except Exception as error:  # one failed lane must be visible, not fatal to all lanes
            errors.append(f"{item['series_ticker']}: {type(error).__name__}: {error}")
            continue
        market_count += len(markets)
        by_date: dict[date, list[dict]] = {}
        for market in markets:
            if str(market.get("status", "")).lower() not in {"active", "open"}:
                continue
            target_date = event_target_date(str(market.get("event_ticker", "")))
            if target_date is not None:
                by_date.setdefault(target_date, []).append(market)
        for target_date, event_markets in by_date.items():
            decision_time = decision_time_for_target(target_date, item["kind"])
            if not (
                decision_time
                <= observed_at
                <= decision_time + timedelta(minutes=decision_window_minutes)
            ):
                continue
            market_groups.append((item, target_date, event_markets))

    required_cycles = {
        cycle_override or nbp_cycle_for_target(target_date, item["kind"])
        for item, target_date, _ in market_groups
    }
    forecast_map: dict[tuple[str, str, date], NbmExtremeForecast] = {}
    source_checksums: dict[str, str] = {}
    for cycle in sorted(required_cycles):
        ready_at = nbp_ready_at(cycle)
        if ready_at > observed_at:
            errors.append(
                f"{_iso(cycle)}: NBP lane bulletin is not available by scan time"
            )
            continue
        try:
            bulletin_url = nbm_text_url(cycle, "nbp")
            raw = _bytes_request(bulletin_url, opener=bytes_opener)
            checksum = hashlib.sha256(raw).hexdigest()
            rows, _ = parse_nbm_station_text(
                raw.decode("ascii"),
                initialized_at=cycle,
                product="nbp",
                source_sha256=checksum,
                upstream_available_at=ready_at,
            )
            forecasts = forecasts_from_nbp_rows(
                rows,
                captured_at=observed_at,
                decision_time=observed_at,
            )
            source_checksums[_iso(cycle)] = checksum
            for forecast in forecasts:
                if (
                    forecast.site in selected_locations
                    and forecast.kind in selected_kinds
                ):
                    forecast_map[(
                        forecast.site,
                        forecast.kind,
                        forecast.target_date,
                    )] = forecast
        except Exception as error:
            errors.append(f"{_iso(cycle)}: {type(error).__name__}: {error}")

    for item, target_date, event_markets in market_groups:
        forecast = forecast_map.get((item["location"], item["kind"], target_date))
        if forecast is None:
            continue
        candidates.extend(candidates_for_forecast(
            forecast,
            event_markets,
            observed_at=observed_at,
            series_ticker=item["series_ticker"],
            spread_inflation=spread_inflation,
            slippage_buffer=slippage_buffer,
            max_quote_spread=max_quote_spread,
        ))

    candidates.sort(key=lambda item: (
        str(item["target_date"]),
        -float(item["shadow_net_edge"]),
        str(item["site"]),
        str(item["kind"]),
        str(item["ticker"]),
        str(item["side"]),
    ))
    scan_id = hashlib.sha256(json.dumps({
        "observed_at": _iso(observed_at),
        "nbm_cycles": sorted(source_checksums),
        "source_sha256": source_checksums,
        "series": [item["series_ticker"] for item in series],
    }, sort_keys=True).encode()).hexdigest()
    for candidate in candidates:
        candidate["scan_id"] = scan_id
    return ScanResult(
        scan_id=scan_id,
        observed_at=_iso(observed_at),
        nbm_cycles=tuple(sorted(source_checksums)),
        series_count=len(series),
        market_count=market_count,
        forecast_count=len(forecast_map),
        candidates=tuple(candidates),
        errors=tuple(errors),
    )


def atomic_write_scan(path: str | Path, result: ScanResult) -> None:
    """Write a complete raw scan before any candidate reaches the ledger."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    temporary.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)


__all__ = [
    "KALSHI_API",
    "SCHEMA_VERSION",
    "ScanResult",
    "atomic_write_scan",
    "candidates_for_forecast",
    "event_target_date",
    "fetch_market",
    "decision_time_for_target",
    "latest_nbp_cycle",
    "nbp_cycle_for_target",
    "nbp_ready_at",
    "official_quadratic_fee",
    "scan_public_markets",
]
