"""Resumable public Kalshi quote snapshots for temperature-market backtests."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Callable, Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .kalshi import discover_temperature_series
from .locations import LOCATIONS


API = "https://external-api.kalshi.com/trade-api/v2"
SCHEMA_VERSION = "kalshi_temperature_decision_quotes_v1"
DEFAULT_DECISION_HOURS = {"high": 14, "low": 2}

# The documented account-tier budget does not establish the separate anonymous
# public/IP policy used by this downloader.  A sustained 15 GET/s scheduler was
# still throttled in practice on 2026-08-13, while the earlier collector ran at
# roughly 4.4 completed GET/s without a 429.  Start at 4, hard-cap configuration
# at 5, and make every observed 429 globally slow all workers.
DEFAULT_MAX_GET_RATE = 4.0
MAX_MAX_GET_RATE = 5.0
MIN_ADAPTIVE_GET_RATE = 0.5
RATE_DECREASE_FACTOR = 0.5
RATE_RECOVERY_INCREMENT = 0.25
DEFAULT_RATE_RECOVERY_INTERVAL_SECONDS = 300.0
MIN_RATE_RECOVERY_INTERVAL_SECONDS = 60.0
MAX_RATE_RECOVERY_INTERVAL_SECONDS = 3600.0
DEFAULT_HTTP_429_COOLDOWN_SECONDS = 60.0
MIN_HTTP_429_COOLDOWN_SECONDS = 30.0
MAX_HTTP_429_COOLDOWN_SECONDS = 300.0
DEFAULT_TELEMETRY_INTERVAL_SECONDS = 5.0
DEFAULT_RETRY_ATTEMPTS = 8
MAX_RETRY_ATTEMPTS = 8
DEFAULT_RETRY_BACKOFF_BASE_SECONDS = 1.0
DEFAULT_RETRY_BACKOFF_CAP_SECONDS = 30.0
MAX_RETRY_BACKOFF_CAP_SECONDS = 30.0
DEFAULT_RETRY_JITTER_SECONDS = 0.25
MAX_RETRY_JITTER_SECONDS = 1.0
TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})
MAX_QUOTE_WORKERS = 24


@dataclass(frozen=True)
class RawJsonResponse:
    """One public JSON response with the exact transport bytes retained."""

    url: str
    status: int
    fetched_at: str
    headers: tuple[tuple[str, str], ...]
    body: bytes
    payload: dict


@dataclass(frozen=True)
class PublicRequestConfig:
    max_get_rate: float = DEFAULT_MAX_GET_RATE
    retry_attempts: int = DEFAULT_RETRY_ATTEMPTS
    retry_backoff_base_seconds: float = DEFAULT_RETRY_BACKOFF_BASE_SECONDS
    retry_backoff_cap_seconds: float = DEFAULT_RETRY_BACKOFF_CAP_SECONDS
    retry_jitter_seconds: float = DEFAULT_RETRY_JITTER_SECONDS
    http_429_cooldown_seconds: float = DEFAULT_HTTP_429_COOLDOWN_SECONDS
    rate_recovery_interval_seconds: float = DEFAULT_RATE_RECOVERY_INTERVAL_SECONDS

    def __post_init__(self) -> None:
        if not 0 < self.max_get_rate <= MAX_MAX_GET_RATE:
            raise ValueError(
                f"max_get_rate must be in (0, {MAX_MAX_GET_RATE}]",
            )
        if not 1 <= self.retry_attempts <= MAX_RETRY_ATTEMPTS:
            raise ValueError(
                f"retry_attempts must be in [1, {MAX_RETRY_ATTEMPTS}]",
            )
        if self.retry_backoff_base_seconds <= 0:
            raise ValueError("retry_backoff_base_seconds must be positive")
        if not (
            self.retry_backoff_base_seconds
            <= self.retry_backoff_cap_seconds
            <= MAX_RETRY_BACKOFF_CAP_SECONDS
        ):
            raise ValueError(
                "retry_backoff_cap_seconds must be at least the base and no "
                f"more than {MAX_RETRY_BACKOFF_CAP_SECONDS}",
            )
        if not 0 <= self.retry_jitter_seconds <= MAX_RETRY_JITTER_SECONDS:
            raise ValueError(
                f"retry_jitter_seconds must be in [0, {MAX_RETRY_JITTER_SECONDS}]",
            )
        if not (
            MIN_HTTP_429_COOLDOWN_SECONDS
            <= self.http_429_cooldown_seconds
            <= MAX_HTTP_429_COOLDOWN_SECONDS
        ):
            raise ValueError(
                "http_429_cooldown_seconds must be in "
                f"[{MIN_HTTP_429_COOLDOWN_SECONDS}, "
                f"{MAX_HTTP_429_COOLDOWN_SECONDS}]",
            )
        if not (
            MIN_RATE_RECOVERY_INTERVAL_SECONDS
            <= self.rate_recovery_interval_seconds
            <= MAX_RATE_RECOVERY_INTERVAL_SECONDS
        ):
            raise ValueError(
                "rate_recovery_interval_seconds must be in "
                f"[{MIN_RATE_RECOVERY_INTERVAL_SECONDS}, "
                f"{MAX_RATE_RECOVERY_INTERVAL_SECONDS}]",
            )


class PublicGetRuntime:
    """Adaptive monotonic GET gate and telemetry shared by every worker."""

    def __init__(
        self,
        config: PublicRequestConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        random_fraction: Callable[[], float] = random.random,
        telemetry_path: Path | None = None,
        telemetry_interval_seconds: float = DEFAULT_TELEMETRY_INTERVAL_SECONDS,
    ) -> None:
        self.config = config
        self._clock = clock
        self._sleeper = sleeper
        self._random_fraction = random_fraction
        self._telemetry_path = telemetry_path
        self._telemetry_interval_seconds = telemetry_interval_seconds
        self._state_lock = threading.Lock()
        self._persist_lock = threading.Lock()
        self._next_slot = 0.0
        self._started_at = self._clock()
        self._current_get_rate = config.max_get_rate
        self._minimum_effective_get_rate = config.max_get_rate
        self._shared_cooldown_until = 0.0
        self._next_rate_recovery_at = float("inf")
        self._last_429_at: float | None = None
        self._last_persisted_at = float("-inf")
        self._logical_requests = 0
        self._attempts = 0
        self._retry_attempts = 0
        self._successes = 0
        self._network_errors = 0
        self._status_counts: dict[str, int] = {}
        self._latency_total = 0.0
        self._latency_max = 0.0
        self._backoff_total = 0.0
        self._rate_decrease_events = 0
        self._rate_recovery_events = 0
        self._shared_cooldown_events = 0
        self._maximum_shared_cooldown_seconds = 0.0

        if telemetry_interval_seconds <= 0:
            raise ValueError("telemetry_interval_seconds must be positive")

    def begin_request(self) -> None:
        with self._state_lock:
            self._logical_requests += 1

    def _recover_rate_locked(self, now: float) -> None:
        if (
            self._current_get_rate >= self.config.max_get_rate
            or now < self._next_rate_recovery_at
        ):
            return
        interval = self.config.rate_recovery_interval_seconds
        steps = int((now - self._next_rate_recovery_at) // interval) + 1
        old_rate = self._current_get_rate
        self._current_get_rate = min(
            self.config.max_get_rate,
            old_rate + steps * RATE_RECOVERY_INCREMENT,
        )
        actual_steps = round(
            (self._current_get_rate - old_rate) / RATE_RECOVERY_INCREMENT,
        )
        self._rate_recovery_events += max(0, actual_steps)
        if self._current_get_rate >= self.config.max_get_rate:
            self._next_rate_recovery_at = float("inf")
        else:
            self._next_rate_recovery_at += steps * interval

    def wait_for_slot(self, *, retry: bool) -> float:
        """Pass one actual start through the shared rate and cooldown gate.

        The lock is released while sleeping so a 429 from another in-flight
        request can extend the cooldown.  Every wake recomputes eligibility;
        only the thread that atomically reserves ``_next_slot`` may proceed.
        """

        while True:
            with self._state_lock:
                now = self._clock()
                self._recover_rate_locked(now)
                eligible = max(self._next_slot, self._shared_cooldown_until)
                if now >= eligible:
                    actual = now
                    self._next_slot = actual + (1.0 / self._current_get_rate)
                    self._attempts += 1
                    if retry:
                        self._retry_attempts += 1
                    return actual
                delay = eligible - now
            self._sleeper(delay)

    def record_attempt(
        self,
        *,
        status: int | str,
        latency: float,
        retry_after: float | None = None,
    ) -> None:
        key = str(status)
        force_persist = status == 429
        with self._state_lock:
            now = self._clock()
            self._status_counts[key] = self._status_counts.get(key, 0) + 1
            if isinstance(status, int) and 200 <= status < 300:
                self._successes += 1
            if status == "network_error":
                self._network_errors += 1
            self._latency_total += max(0.0, latency)
            self._latency_max = max(self._latency_max, max(0.0, latency))
            if status == 429:
                self._last_429_at = now
                self._rate_decrease_events += 1
                self._current_get_rate = max(
                    MIN_ADAPTIVE_GET_RATE,
                    self._current_get_rate * RATE_DECREASE_FACTOR,
                )
                self._minimum_effective_get_rate = min(
                    self._minimum_effective_get_rate,
                    self._current_get_rate,
                )
                cooldown = max(
                    self.config.http_429_cooldown_seconds,
                    retry_after or 0.0,
                )
                self._shared_cooldown_until = max(
                    self._shared_cooldown_until,
                    now + cooldown,
                )
                self._next_rate_recovery_at = max(
                    self._next_rate_recovery_at
                    if self._next_rate_recovery_at != float("inf")
                    else 0.0,
                    self._shared_cooldown_until
                    + self.config.rate_recovery_interval_seconds,
                )
                self._shared_cooldown_events += 1
                self._maximum_shared_cooldown_seconds = max(
                    self._maximum_shared_cooldown_seconds,
                    self._shared_cooldown_until - now,
                )
        self.persist(force=force_persist)

    def retry_delay(self, attempt: int, retry_after: float | None = None) -> float:
        """Return and sleep a jittered exponential delay bounded by the cap."""

        config = self.config
        exponential = config.retry_backoff_base_seconds * (2**attempt)
        base = min(
            config.retry_backoff_cap_seconds,
            max(exponential, retry_after or 0.0),
        )
        jitter_room = min(
            config.retry_jitter_seconds,
            max(0.0, config.retry_backoff_cap_seconds - base),
        )
        fraction = min(1.0, max(0.0, float(self._random_fraction())))
        delay = base + jitter_room * fraction
        with self._state_lock:
            self._backoff_total += delay
        self._sleeper(delay)
        return delay

    def telemetry(self) -> dict:
        now = self._clock()
        with self._state_lock:
            self._recover_rate_locked(now)
            elapsed = max(0.0, now - self._started_at)
            attempts = self._attempts
            status_counts = dict(sorted(self._status_counts.items()))
            return {
                "configured_max_get_rate_per_second": self.config.max_get_rate,
                "effective_get_rate_per_second": self._current_get_rate,
                "minimum_effective_get_rate_per_second": (
                    self._minimum_effective_get_rate
                ),
                "adaptive_minimum_get_rate_per_second": MIN_ADAPTIVE_GET_RATE,
                "rate_decrease_events": self._rate_decrease_events,
                "rate_recovery_events": self._rate_recovery_events,
                "shared_cooldown_events": self._shared_cooldown_events,
                "shared_cooldown_remaining_seconds": max(
                    0.0,
                    self._shared_cooldown_until - now,
                ),
                "maximum_shared_cooldown_seconds": (
                    self._maximum_shared_cooldown_seconds
                ),
                "seconds_since_last_429": (
                    None
                    if self._last_429_at is None
                    else max(0.0, now - self._last_429_at)
                ),
                "logical_requests": self._logical_requests,
                "attempts": attempts,
                "retry_attempts": self._retry_attempts,
                "successes": self._successes,
                "status_counts": status_counts,
                "http_429": status_counts.get("429", 0),
                "http_5xx": sum(
                    count
                    for status, count in status_counts.items()
                    if status.isdigit() and 500 <= int(status) <= 599
                ),
                "network_errors": self._network_errors,
                "latency_seconds": {
                    "mean": self._latency_total / attempts if attempts else 0.0,
                    "maximum": self._latency_max,
                },
                "backoff_seconds": self._backoff_total,
                "elapsed_seconds": elapsed,
                "observed_attempt_rate_per_second": (
                    attempts / elapsed if elapsed > 0 else 0.0
                ),
            }

    def persist(self, *, force: bool = False) -> None:
        """Atomically persist bounded-rate telemetry for crash diagnosis."""

        path = self._telemetry_path
        if path is None:
            return
        with self._persist_lock:
            now = self._clock()
            if (
                not force
                and now - self._last_persisted_at
                < self._telemetry_interval_seconds
            ):
                return
            payload = {
                "schema_version": "kalshiwx_public_get_telemetry_v1",
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "process_id": os.getpid(),
                "metrics": self.telemetry(),
            }
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(path.name + ".part")
            temporary.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, path)
            self._last_persisted_at = now


_PUBLIC_GET_RUNTIME = PublicGetRuntime(PublicRequestConfig())


def configure_public_requests(
    *,
    max_get_rate: float = DEFAULT_MAX_GET_RATE,
    retry_attempts: int = DEFAULT_RETRY_ATTEMPTS,
    retry_backoff_base_seconds: float = DEFAULT_RETRY_BACKOFF_BASE_SECONDS,
    retry_backoff_cap_seconds: float = DEFAULT_RETRY_BACKOFF_CAP_SECONDS,
    retry_jitter_seconds: float = DEFAULT_RETRY_JITTER_SECONDS,
    http_429_cooldown_seconds: float = DEFAULT_HTTP_429_COOLDOWN_SECONDS,
    rate_recovery_interval_seconds: float = DEFAULT_RATE_RECOVERY_INTERVAL_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleeper: Callable[[float], None] = time.sleep,
    random_fraction: Callable[[], float] = random.random,
    telemetry_path: Path | None = None,
    telemetry_interval_seconds: float = DEFAULT_TELEMETRY_INTERVAL_SECONDS,
) -> None:
    """Configure a fresh process-wide public-GET scheduler before workers start."""

    global _PUBLIC_GET_RUNTIME
    _PUBLIC_GET_RUNTIME = PublicGetRuntime(
        PublicRequestConfig(
            max_get_rate=max_get_rate,
            retry_attempts=retry_attempts,
            retry_backoff_base_seconds=retry_backoff_base_seconds,
            retry_backoff_cap_seconds=retry_backoff_cap_seconds,
            retry_jitter_seconds=retry_jitter_seconds,
            http_429_cooldown_seconds=http_429_cooldown_seconds,
            rate_recovery_interval_seconds=rate_recovery_interval_seconds,
        ),
        clock=clock,
        sleeper=sleeper,
        random_fraction=random_fraction,
        telemetry_path=telemetry_path,
        telemetry_interval_seconds=telemetry_interval_seconds,
    )


def public_request_telemetry() -> dict:
    _PUBLIC_GET_RUNTIME.persist(force=True)
    return _PUBLIC_GET_RUNTIME.telemetry()


def add_public_request_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the same bounded public-GET policy to every acquisition CLI."""

    parser.add_argument(
        "--max-get-rate",
        type=float,
        default=DEFAULT_MAX_GET_RATE,
        help=(
            "Process-wide public GET starts per second "
            f"(default: {DEFAULT_MAX_GET_RATE:g}; hard cap: {MAX_MAX_GET_RATE:g})"
        ),
    )
    parser.add_argument(
        "--retry-attempts",
        type=int,
        default=DEFAULT_RETRY_ATTEMPTS,
        help=f"Total attempts per transient request (maximum: {MAX_RETRY_ATTEMPTS})",
    )
    parser.add_argument(
        "--retry-backoff-base-seconds",
        type=float,
        default=DEFAULT_RETRY_BACKOFF_BASE_SECONDS,
    )
    parser.add_argument(
        "--retry-backoff-cap-seconds",
        type=float,
        default=DEFAULT_RETRY_BACKOFF_CAP_SECONDS,
        help=f"Maximum retry delay (hard cap: {MAX_RETRY_BACKOFF_CAP_SECONDS:g}s)",
    )
    parser.add_argument(
        "--retry-jitter-seconds",
        type=float,
        default=DEFAULT_RETRY_JITTER_SECONDS,
        help=f"Maximum additive retry jitter (hard cap: {MAX_RETRY_JITTER_SECONDS:g}s)",
    )
    parser.add_argument(
        "--http-429-cooldown-seconds",
        type=float,
        default=DEFAULT_HTTP_429_COOLDOWN_SECONDS,
        help=(
            "Shared cooldown applied to every worker after any HTTP 429 "
            f"(range: {MIN_HTTP_429_COOLDOWN_SECONDS:g}-"
            f"{MAX_HTTP_429_COOLDOWN_SECONDS:g}s)"
        ),
    )
    parser.add_argument(
        "--rate-recovery-interval-seconds",
        type=float,
        default=DEFAULT_RATE_RECOVERY_INTERVAL_SECONDS,
        help=(
            f"Seconds per +{RATE_RECOVERY_INCREMENT:g} GET/s recovery after "
            f"a 429 (range: {MIN_RATE_RECOVERY_INTERVAL_SECONDS:g}-"
            f"{MAX_RATE_RECOVERY_INTERVAL_SECONDS:g}s)"
        ),
    )
    parser.add_argument(
        "--request-telemetry-path",
        type=Path,
        help="Atomic sidecar for live request/rate/retry telemetry",
    )


def configure_public_requests_from_args(args: argparse.Namespace) -> None:
    configure_public_requests(
        max_get_rate=args.max_get_rate,
        retry_attempts=args.retry_attempts,
        retry_backoff_base_seconds=args.retry_backoff_base_seconds,
        retry_backoff_cap_seconds=args.retry_backoff_cap_seconds,
        retry_jitter_seconds=args.retry_jitter_seconds,
        http_429_cooldown_seconds=args.http_429_cooldown_seconds,
        rate_recovery_interval_seconds=args.rate_recovery_interval_seconds,
        telemetry_path=args.request_telemetry_path,
    )


def _retry_after_seconds(error: HTTPError) -> float | None:
    value = error.headers.get("Retry-After") if error.headers is not None else None
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        try:
            deadline = parsedate_to_datetime(str(value))
        except (TypeError, ValueError, OverflowError):
            return None
        if deadline.tzinfo is None:
            deadline = deadline.replace(tzinfo=timezone.utc)
        return max(
            0.0,
            (deadline.astimezone(timezone.utc) - datetime.now(timezone.utc)).total_seconds(),
        )
    return parsed if parsed >= 0 else None


def request_raw_json(
    path: str,
    query: dict[str, str | int] | None = None,
) -> RawJsonResponse:
    """GET public JSON while preserving exact bytes and response provenance."""

    url = f"{API}{path}"
    if query:
        url += "?" + urlencode(query)
    request = Request(url, headers={"User-Agent": "kalshiwx-backtest/0.2"})
    runtime = _PUBLIC_GET_RUNTIME
    runtime.begin_request()
    for attempt in range(runtime.config.retry_attempts):
        runtime.wait_for_slot(retry=attempt > 0)
        started = runtime._clock()
        try:
            with urlopen(request, timeout=30) as response:
                final_url = (
                    str(response.geturl())
                    if hasattr(response, "geturl")
                    else url
                )
                if final_url != url:
                    raise RuntimeError(
                        "public JSON request was redirected: "
                        f"requested={url!r} final={final_url!r}"
                    )
                payload = response.read()
                status = int(response.getcode()) if hasattr(response, "getcode") else 200
                headers = tuple(sorted(
                    (str(key).lower(), str(value))
                    for key, value in (
                        response.headers.items()
                        if getattr(response, "headers", None) is not None
                        else ()
                    )
                ))
                fetched_at = datetime.now(timezone.utc).isoformat()
            runtime.record_attempt(
                status=status,
                latency=runtime._clock() - started,
            )
            decoded = json.loads(payload)
            if not isinstance(decoded, dict):
                raise ValueError(f"public JSON response is not an object: {url}")
            return RawJsonResponse(
                url=url,
                status=status,
                fetched_at=fetched_at,
                headers=headers,
                body=payload,
                payload=decoded,
            )
        except HTTPError as error:
            retry_after = _retry_after_seconds(error)
            runtime.record_attempt(
                status=int(error.code),
                latency=runtime._clock() - started,
                retry_after=retry_after,
            )
            if (
                error.code not in TRANSIENT_HTTP_STATUSES
                or attempt == runtime.config.retry_attempts - 1
            ):
                raise
            runtime.retry_delay(attempt, retry_after)
        except (URLError, TimeoutError, ConnectionError):
            runtime.record_attempt(
                status="network_error",
                latency=runtime._clock() - started,
            )
            if attempt == runtime.config.retry_attempts - 1:
                raise
            runtime.retry_delay(attempt)
    raise RuntimeError("request retry loop exhausted")


def request_json(path: str, query: dict[str, str | int] | None = None) -> dict:
    return request_raw_json(path, query).payload


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def market_date(market: dict) -> str | None:
    match = re.search(
        r"-(\d{2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d{2})$",
        market.get("event_ticker", ""),
    )
    if match:
        return datetime.strptime("".join(match.groups()), "%y%b%d").date().isoformat()
    value = market.get("occurrence_datetime")
    return parse_time(value).date().isoformat() if value else None


def fetch_markets(series_ticker: str) -> list[dict]:
    """Fetch both archived and current partitions, deduplicated by market ticker."""

    found: dict[str, dict] = {}
    for path, partition in (("/historical/markets", "historical"), ("/markets", "live")):
        cursor: str | None = None
        while True:
            query: dict[str, str | int] = {
                "series_ticker": series_ticker,
                "limit": 1000,
            }
            if cursor:
                query["cursor"] = cursor
            page = request_json(path, query)
            for market in page.get("markets", []):
                found[market["ticker"]] = {**market, "_partition": partition}
            cursor = page.get("cursor")
            if not cursor:
                break
    return list(found.values())


def _price(candle: dict, side: str) -> float | None:
    block = candle.get(side) or {}
    dollars = block.get("close_dollars")
    if dollars is not None:
        return float(dollars)
    cents = block.get("close")
    if cents is None:
        return None
    value = float(cents)
    return value / 100.0 if value > 1.0 else value


def snapshot(market: dict, issuance: datetime) -> dict | None:
    """Return the final executable quote at or before a decision timestamp."""

    start = int(issuance.timestamp()) - 3600
    end = int(issuance.timestamp())
    if market.get("_partition") == "live":
        payload = request_json(
            "/markets/candlesticks",
            {
                "market_tickers": market["ticker"],
                "start_ts": start,
                "end_ts": end,
                "period_interval": 1,
            },
        )
        groups = payload.get("markets", [])
        candles = groups[0].get("candlesticks", []) if groups else []
    else:
        payload = request_json(
            f"/historical/markets/{market['ticker']}/candlesticks",
            {"start_ts": start, "end_ts": end, "period_interval": 1},
        )
        candles = payload.get("candlesticks", [])
    candles = [item for item in candles if item.get("end_period_ts", 0) <= end]
    if not candles:
        return None
    candle = max(candles, key=lambda item: item["end_period_ts"])
    yes_ask, yes_bid = _price(candle, "yes_ask"), _price(candle, "yes_bid")
    if yes_ask is None or yes_bid is None:
        return None
    return {
        "yes_ask": yes_ask,
        "no_ask": 1.0 - yes_bid,
        "snapshot_ts": candle["end_period_ts"],
    }


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, separators=(",", ":"), sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _new_cache(location: str, kind: str, decision_hour: int) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "location": location,
        "kind": kind,
        "decision_hour_utc": decision_hour,
        "series_tickers": [],
        "completed_dates": [],
        "no_quote_dates": [],
        "records": [],
    }


def load_cache(path: Path, location: str, kind: str, decision_hour: int) -> dict:
    if not path.exists():
        return _new_cache(location, kind, decision_hour)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        cache = _new_cache(location, kind, decision_hour)
        cache["records"] = payload
        cache["completed_dates"] = sorted({
            value for record in payload
            if (value := market_date(record.get("market", {}))) is not None
        })
        return cache
    expected = (SCHEMA_VERSION, location, kind, decision_hour)
    actual = (
        payload.get("schema_version"),
        payload.get("location"),
        payload.get("kind"),
        payload.get("decision_hour_utc"),
    )
    if actual != expected:
        raise ValueError(f"{path} cache identity differs: expected {expected}, found {actual}")
    return payload


def import_records(cache: dict, paths: Iterable[Path]) -> None:
    by_ticker = {
        record["market"]["ticker"]: record
        for record in cache.get("records", [])
        if record.get("market", {}).get("ticker")
    }
    completed = set(cache.get("completed_dates", []))
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload if isinstance(payload, list) else payload.get("records", [])
        for record in records:
            market = record.get("market", {})
            ticker = market.get("ticker")
            value = market_date(market)
            if ticker and value:
                by_ticker[ticker] = record
                completed.add(value)
    cache["records"] = sorted(
        by_ticker.values(),
        key=lambda item: (
            market_date(item["market"]) or "",
            item["market"]["ticker"],
        ),
    )
    cache["completed_dates"] = sorted(completed)


def _eligible_market(market: dict, start: date | None, end: date) -> bool:
    value = market_date(market)
    if value is None:
        return False
    target = date.fromisoformat(value)
    if target > end or (start is not None and target < start):
        return False
    return market.get("status") == "finalized" and market.get("result") in {"yes", "no"}


def download_group(
    *,
    location: str,
    kind: str,
    series_tickers: Iterable[str],
    output: Path,
    start_date: date | None = None,
    end_date: date | None = None,
    workers: int = 6,
    date_workers: int = 1,
    checkpoint_dates: int = 25,
    import_paths: Iterable[Path] = (),
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Download one lane with one bounded market pool and ordered checkpoints.

    ``date_workers`` is retained as a compatibility argument for existing
    launch scripts, but no longer creates nested executors.  Individual market
    snapshots from all pending dates share one pool capped at 24 workers.  A
    date is committed only after all of its market futures succeed, and commits
    advance in target-date order so concurrency cannot change cache bytes.
    """

    if location not in LOCATIONS or kind not in DEFAULT_DECISION_HOURS:
        raise ValueError("unknown location or target kind")
    if workers < 1 or date_workers < 1 or checkpoint_dates < 1:
        raise ValueError("worker and checkpoint counts must be positive")
    if workers > MAX_QUOTE_WORKERS:
        raise ValueError(f"workers must not exceed {MAX_QUOTE_WORKERS}")
    end_date = end_date or (datetime.now(timezone.utc).date() - timedelta(days=1))
    decision_hour = DEFAULT_DECISION_HOURS[kind]
    cache = load_cache(output, location, kind, decision_hour)
    import_records(cache, import_paths)
    tickers = sorted(set(series_tickers))
    cache["series_tickers"] = sorted(set(cache.get("series_tickers", ())) | set(tickers))

    markets: dict[str, dict] = {}
    for ticker in tickers:
        if progress:
            progress(f"[markets] {location}/{kind} {ticker}")
        for market in fetch_markets(ticker):
            if _eligible_market(market, start_date, end_date):
                markets[market["ticker"]] = market
    by_date: dict[str, list[dict]] = {}
    for market in markets.values():
        value = market_date(market)
        assert value is not None
        by_date.setdefault(value, []).append(market)

    completed = set(cache.get("completed_dates", ()))
    pending = [value for value in sorted(by_date) if value not in completed]
    records = {
        record["market"]["ticker"]: record
        for record in cache.get("records", [])
        if record.get("market", {}).get("ticker")
    }
    no_quotes = set(cache.get("no_quote_dates", ()))

    def checkpoint() -> None:
        cache.update({
            "completed_dates": sorted(completed),
            "no_quote_dates": sorted(no_quotes),
            "records": sorted(
                records.values(),
                key=lambda item: (
                    market_date(item["market"]) or "",
                    item["market"]["ticker"],
                ),
            ),
            "market_count": len(markets),
            "last_refreshed_at": datetime.now(timezone.utc).isoformat(),
        })
        _atomic_json(output, cache)

    def fetch_market(value: str, market: dict) -> dict | None:
        issuance = datetime.fromisoformat(
            f"{value}T{decision_hour:02d}:00:00+00:00"
        )
        return snapshot(market, issuance)

    day_markets_by_date = {
        value: sorted(by_date[value], key=lambda item: item["ticker"])
        for value in pending
    }
    quotes_by_date: dict[str, list[dict | None]] = {
        value: [None] * len(day_markets_by_date[value])
        for value in pending
    }
    remaining = {
        value: len(day_markets_by_date[value])
        for value in pending
    }
    committed_count = 0
    pool: ThreadPoolExecutor | None = None
    futures: dict[Future, tuple[str, int]] = {}
    try:
        task_count = sum(remaining.values())
        if task_count:
            pool = ThreadPoolExecutor(max_workers=min(workers, task_count))
            for value in pending:
                for position, market in enumerate(day_markets_by_date[value]):
                    future = pool.submit(fetch_market, value, market)
                    futures[future] = (value, position)

            for future in as_completed(futures):
                value, position = futures[future]
                quotes_by_date[value][position] = future.result()
                remaining[value] -= 1

                # Futures may finish in any order.  Advance the commit cursor
                # only over a contiguous prefix of fully completed dates.
                while (
                    committed_count < len(pending)
                    and remaining[pending[committed_count]] == 0
                ):
                    commit_value = pending[committed_count]
                    day_markets = day_markets_by_date[commit_value]
                    quotes = quotes_by_date[commit_value]
                    found = 0
                    for market, quote in zip(day_markets, quotes, strict=True):
                        if quote is not None:
                            records[market["ticker"]] = {
                                "market": market,
                                "quote": quote,
                            }
                            found += 1
                    completed.add(commit_value)
                    if found:
                        no_quotes.discard(commit_value)
                    else:
                        no_quotes.add(commit_value)
                    committed_count += 1
                    if progress:
                        progress(
                            f"[quotes] {location}/{kind} "
                            f"{committed_count}/{len(pending)} {commit_value}: "
                            f"{found}/{len(day_markets)}"
                        )
                    if (
                        committed_count % checkpoint_dates == 0
                        or committed_count == len(pending)
                    ):
                        checkpoint()
    except BaseException:
        for future in futures:
            future.cancel()
        # Preserve every fully committed prefix even when interruption occurs
        # between regular checkpoint boundaries. Partial dates never enter it.
        if committed_count:
            checkpoint()
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    if not pending:
        checkpoint()
    return {
        "location": location,
        "kind": kind,
        "series_tickers": tickers,
        "market_count": len(markets),
        "date_count": len(by_date),
        "completed_dates": len(completed),
        "no_quote_dates": len(no_quotes),
        "record_count": len(records),
        "output": str(output),
    }


def temperature_series_by_group() -> dict[tuple[str, str], list[str]]:
    result: dict[tuple[str, str], list[str]] = {}
    # Historical downloads need retired aliases as well as today's exact series.
    for row in discover_temperature_series(include_legacy=True):
        result.setdefault((row["location"], row["kind"]), []).append(
            row["series_ticker"]
        )
    return result


__all__ = [
    "DEFAULT_MAX_GET_RATE",
    "DEFAULT_DECISION_HOURS",
    "MAX_MAX_GET_RATE",
    "MAX_QUOTE_WORKERS",
    "PublicGetRuntime",
    "PublicRequestConfig",
    "SCHEMA_VERSION",
    "add_public_request_arguments",
    "configure_public_requests",
    "configure_public_requests_from_args",
    "download_group",
    "fetch_markets",
    "import_records",
    "load_cache",
    "market_date",
    "public_request_telemetry",
    "request_json",
    "snapshot",
    "temperature_series_by_group",
]
