"""Resumable one-minute candle and public-trade archives for Kalshi weather."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Callable, Iterable
from urllib.error import HTTPError

from .kalshi_backtest_data import (
    DEFAULT_DECISION_HOURS,
    market_date,
    parse_time,
    request_json,
)
from .locations import LOCATIONS


SCHEMA_VERSION = "kalshi_temperature_microstructure_v1"
DEFAULT_HOURS_BEFORE = 6
DEFAULT_HOURS_AFTER = 2
WINDOW_FIXED = "fixed"
WINDOW_MARKET_LIFETIME = "market_lifetime"


def decision_window(
    target_date: str,
    kind: str,
    *,
    hours_before: int = DEFAULT_HOURS_BEFORE,
    hours_after: int = DEFAULT_HOURS_AFTER,
) -> tuple[datetime, datetime]:
    if kind not in DEFAULT_DECISION_HOURS or hours_before < 0 or hours_after < 0:
        raise ValueError("invalid target kind or window")
    decision = datetime.fromisoformat(
        f"{target_date}T{DEFAULT_DECISION_HOURS[kind]:02d}:00:00+00:00",
    )
    return (
        decision - timedelta(hours=hours_before),
        decision + timedelta(hours=hours_after),
    )


def market_lifetime_window(market: dict) -> tuple[datetime, datetime]:
    """Return the exchange-advertised tradable lifetime of a market."""

    try:
        start = parse_time(str(market["open_time"]))
        end = parse_time(str(market["close_time"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(
            f"market {market.get('ticker', '<unknown>')} has no valid open/close time",
        ) from error
    if end <= start:
        raise ValueError(
            f"market {market.get('ticker', '<unknown>')} closes before it opens",
        )
    return start, end


def _number(value) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _price_dollars(record: dict, dollars_key: str, legacy_key: str) -> float | None:
    dollars = record.get(dollars_key)
    if dollars is not None:
        return float(dollars)
    raw = record.get(legacy_key)
    if raw is None:
        return None
    value = float(raw)
    return value / 100.0 if value > 1.0 else value


def _candle_value(candle: dict, block: str, field: str) -> float | None:
    values = candle.get(block) or {}
    dollars = values.get(f"{field}_dollars")
    if dollars is not None:
        return float(dollars)
    raw = values.get(field)
    if raw is None:
        return None
    value = float(raw)
    return value / 100.0 if value > 1.0 else value


def normalize_candle(
    *,
    location: str,
    kind: str,
    target_date: str,
    market: dict,
    candle: dict,
) -> dict:
    output = {
        "location": location,
        "kind": kind,
        "target_date": target_date,
        "event_ticker": str(market.get("event_ticker", "")),
        "ticker": str(market["ticker"]),
        "end_period_ts": int(candle["end_period_ts"]),
        "result": str(market.get("result", "")),
        "strike_type": market.get("strike_type"),
        "floor_strike": _number(market.get("floor_strike")),
        "cap_strike": _number(market.get("cap_strike")),
    }
    for block in ("yes_bid", "yes_ask", "price"):
        for field in ("open", "low", "high", "close"):
            output[f"{block}_{field}"] = _candle_value(candle, block, field)
    output["price_mean"] = _candle_value(candle, "price", "mean")
    output["price_previous"] = _candle_value(candle, "price", "previous")
    output["volume"] = _number(candle.get("volume_fp", candle.get("volume")))
    output["open_interest"] = _number(
        candle.get("open_interest_fp", candle.get("open_interest")),
    )
    return output


def normalize_trade(
    *,
    location: str,
    kind: str,
    target_date: str,
    market: dict,
    trade: dict,
) -> dict:
    created = str(trade["created_time"])
    return {
        "location": location,
        "kind": kind,
        "target_date": target_date,
        "event_ticker": str(market.get("event_ticker", "")),
        "ticker": str(trade.get("ticker", market["ticker"])),
        "trade_id": str(trade["trade_id"]),
        "created_time": created,
        "created_ts": int(parse_time(created).timestamp()),
        "count": float(trade.get("count_fp", trade.get("count", 0))),
        "yes_price": _price_dollars(trade, "yes_price_dollars", "yes_price"),
        "no_price": _price_dollars(trade, "no_price_dollars", "no_price"),
        "taker_side": trade.get("taker_side"),
        "taker_outcome_side": trade.get("taker_outcome_side"),
        "taker_book_side": trade.get("taker_book_side"),
        "result": str(market.get("result", "")),
    }


def fetch_candles(
    market: dict,
    start: datetime,
    end: datetime,
    *,
    requester: Callable = request_json,
    market_cutoff: datetime | None = None,
) -> list[dict]:
    query = {
        "start_ts": int(start.timestamp()),
        "end_ts": int(end.timestamp()),
        "period_interval": 1,
    }
    settlement = market.get("settlement_ts")
    historical = (
        parse_time(settlement) < market_cutoff
        if settlement and market_cutoff is not None
        else market.get("_partition") == "historical"
    )

    def historical_request():
        return requester(
            f"/historical/markets/{market['ticker']}/candlesticks",
            query,
        ).get("candlesticks", [])

    def live_request():
        payload = requester(
            "/markets/candlesticks",
            {"market_tickers": market["ticker"], **query},
        )
        groups = payload.get("markets", [])
        group = next(
            (
                value for value in groups
                if value.get("market_ticker", value.get("ticker")) == market["ticker"]
            ),
            groups[0] if groups else {},
        )
        return group.get("candlesticks", [])

    primary, fallback = (
        (historical_request, live_request)
        if historical else (live_request, historical_request)
    )
    try:
        values = primary()
    except HTTPError as error:
        if error.code != 404:
            raise
        values = fallback()
    lower, upper = int(start.timestamp()), int(end.timestamp())
    return sorted(
        (
            candle for candle in values
            if lower <= int(candle.get("end_period_ts", -1)) <= upper
        ),
        key=lambda candle: int(candle["end_period_ts"]),
    )


def _trade_pages(
    path: str,
    ticker: str,
    start: datetime,
    end: datetime,
    requester: Callable,
) -> list[dict]:
    cursor = None
    output = []
    while True:
        query = {
            "ticker": ticker,
            "min_ts": int(start.timestamp()),
            "max_ts": int(end.timestamp()),
            "limit": 1000,
        }
        if cursor:
            query["cursor"] = cursor
        try:
            payload = requester(path, query)
        except HTTPError as error:
            if error.code == 404:
                return []
            raise
        output.extend(payload.get("trades", ()))
        cursor = payload.get("cursor")
        if not cursor:
            return output


def fetch_trades(
    market: dict,
    start: datetime,
    end: datetime,
    *,
    requester: Callable = request_json,
    trades_cutoff: datetime | None = None,
) -> list[dict]:
    paths = []
    if trades_cutoff is None or start < trades_cutoff:
        paths.append("/historical/trades")
    if trades_cutoff is None or end >= trades_cutoff:
        paths.append("/markets/trades")
    found = {}
    for path in paths:
        for trade in _trade_pages(
            path,
            market["ticker"],
            start,
            end,
            requester,
        ):
            found[str(trade["trade_id"])] = trade
    return sorted(
        found.values(),
        key=lambda trade: (str(trade["created_time"]), str(trade["trade_id"])),
    )


def fetch_market_catalog(
    series_ticker: str,
    *,
    requester: Callable = request_json,
) -> list[dict]:
    """Fetch historical and current markets with controllable request routing."""

    found: dict[str, dict] = {}
    for path, partition in (("/historical/markets", "historical"), ("/markets", "live")):
        cursor = None
        while True:
            query = {"series_ticker": series_ticker, "limit": 1000}
            if cursor:
                query["cursor"] = cursor
            try:
                payload = requester(path, query)
            except HTTPError as error:
                if error.code == 404:
                    break
                raise
            for market in payload.get("markets", ()):
                found[str(market["ticker"])] = {**market, "_partition": partition}
            cursor = payload.get("cursor")
            if not cursor:
                break
    return list(found.values())


def _candle_schema():
    import pyarrow as pa

    fields = [
        ("location", pa.string()),
        ("kind", pa.string()),
        ("target_date", pa.string()),
        ("event_ticker", pa.string()),
        ("ticker", pa.string()),
        ("end_period_ts", pa.int64()),
        ("result", pa.string()),
        ("strike_type", pa.string()),
        ("floor_strike", pa.float64()),
        ("cap_strike", pa.float64()),
    ]
    fields.extend(
        (f"{block}_{field}", pa.float64())
        for block in ("yes_bid", "yes_ask", "price")
        for field in ("open", "low", "high", "close")
    )
    fields.extend([
        ("price_mean", pa.float64()),
        ("price_previous", pa.float64()),
        ("volume", pa.float64()),
        ("open_interest", pa.float64()),
    ])
    return pa.schema(fields)


def _trade_schema():
    import pyarrow as pa

    return pa.schema([
        ("location", pa.string()),
        ("kind", pa.string()),
        ("target_date", pa.string()),
        ("event_ticker", pa.string()),
        ("ticker", pa.string()),
        ("trade_id", pa.string()),
        ("created_time", pa.string()),
        ("created_ts", pa.int64()),
        ("count", pa.float64()),
        ("yes_price", pa.float64()),
        ("no_price", pa.float64()),
        ("taker_side", pa.string()),
        ("taker_outcome_side", pa.string()),
        ("taker_book_side", pa.string()),
        ("result", pa.string()),
    ])


def _validate_rows(
    candles: list[dict],
    trades: list[dict],
    start: datetime,
    end: datetime,
    market_windows: dict[str, dict[str, str]] | None = None,
) -> None:
    lower, upper = int(start.timestamp()), int(end.timestamp())
    candle_keys = [(row["ticker"], row["end_period_ts"]) for row in candles]
    trade_ids = [row["trade_id"] for row in trades]
    if len(candle_keys) != len(set(candle_keys)) or len(trade_ids) != len(set(trade_ids)):
        raise ValueError("microstructure rows are not unique")
    for row in candles:
        if not lower <= row["end_period_ts"] <= upper:
            raise ValueError("candle is outside the requested window")
        if market_windows:
            window = market_windows.get(row["ticker"])
            if window is None:
                raise ValueError("candle market has no recorded request window")
            market_start = int(parse_time(window["window_start"]).timestamp())
            market_end = int(parse_time(window["window_end"]).timestamp())
            if not market_start <= row["end_period_ts"] <= market_end:
                raise ValueError("candle is outside its market lifetime")
        for key, value in row.items():
            if (
                value is not None
                and ("_bid_" in key or "_ask_" in key or key.startswith("price_"))
                and not 0.0 <= float(value) <= 1.0
            ):
                raise ValueError(f"candle price is outside [0, 1]: {key}={value}")
    for row in trades:
        if not lower <= row["created_ts"] <= upper or row["count"] < 0:
            raise ValueError("trade is outside the window or has negative count")
        if market_windows:
            window = market_windows.get(row["ticker"])
            if window is None:
                raise ValueError("trade market has no recorded request window")
            market_start = int(parse_time(window["window_start"]).timestamp())
            market_end = int(parse_time(window["window_end"]).timestamp())
            if not market_start <= row["created_ts"] <= market_end:
                raise ValueError("trade is outside its market lifetime")
        for key in ("yes_price", "no_price"):
            if row[key] is not None and not 0.0 <= row[key] <= 1.0:
                raise ValueError("trade price is outside [0, 1]")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_parquet(path: Path, rows: list[dict], schema, kind: str) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        b"kalshiwx_schema_version": SCHEMA_VERSION.encode(),
        b"kalshiwx_record_kind": kind.encode(),
    }
    table = pa.Table.from_pylist(rows, schema=schema.with_metadata(metadata))
    temporary = path.with_name(path.name + ".part")
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
    )
    parquet = pq.ParquetFile(temporary)
    actual_metadata = parquet.schema_arrow.metadata or {}
    if (
        parquet.metadata.num_rows != len(rows)
        or actual_metadata.get(b"kalshiwx_schema_version") != SCHEMA_VERSION.encode()
        or actual_metadata.get(b"kalshiwx_record_kind") != kind.encode()
    ):
        raise ValueError(f"Parquet verification failed: {temporary}")
    checksum = _sha256(temporary)
    size = temporary.stat().st_size
    os.replace(temporary, path)
    return {
        "path": str(path),
        "rows": len(rows),
        "bytes": size,
        "sha256": checksum,
    }


def write_date_partitions(
    root: Path,
    *,
    location: str,
    kind: str,
    target_date: str,
    candles: list[dict],
    trades: list[dict],
    start: datetime,
    end: datetime,
    market_windows: dict[str, dict[str, str]] | None = None,
) -> dict:
    _validate_rows(candles, trades, start, end, market_windows)
    year = target_date[:4]
    candle_path = root / location / kind / "candles" / year / f"{target_date}.parquet"
    trade_path = root / location / kind / "trades" / year / f"{target_date}.parquet"
    candle_record = _write_parquet(candle_path, candles, _candle_schema(), "candle")
    trade_record = _write_parquet(trade_path, trades, _trade_schema(), "trade")
    candle_record["path"] = str(candle_path.relative_to(root))
    trade_record["path"] = str(trade_path.relative_to(root))
    result = {
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "market_count": len({row["ticker"] for row in candles + trades}),
        "candles": candle_record,
        "trades": trade_record,
    }
    if market_windows is not None:
        result["market_windows"] = dict(sorted(market_windows.items()))
    return result


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def load_manifest(
    path: Path,
    *,
    location: str,
    kind: str,
    hours_before: int,
    hours_after: int,
    window_mode: str = WINDOW_FIXED,
) -> dict:
    if window_mode not in {WINDOW_FIXED, WINDOW_MARKET_LIFETIME}:
        raise ValueError(f"unknown window mode: {window_mode}")
    expected = {
        "schema_version": SCHEMA_VERSION,
        "location": location,
        "kind": kind,
        "decision_hour_utc": DEFAULT_DECISION_HOURS[kind],
    }
    if window_mode == WINDOW_FIXED:
        # Keep the original identity byte-for-byte compatible with the existing
        # six-hour/two-hour archive.
        expected.update({
            "hours_before": hours_before,
            "hours_after": hours_after,
        })
    else:
        expected.update({
            "window_mode": WINDOW_MARKET_LIFETIME,
            "window_policy": "market.open_time through market.close_time",
        })
    if not path.exists():
        return {**expected, "series_tickers": [], "dates": {}}
    payload = json.loads(path.read_text(encoding="utf-8"))
    actual = {key: payload.get(key) for key in expected}
    if actual != expected:
        raise ValueError(
            f"{path} identity differs: expected {expected}, found {actual}",
        )
    if not isinstance(payload.get("dates"), dict):
        raise ValueError(f"{path} has no valid date manifest")
    return payload


def fetch_cutoffs(requester: Callable = request_json) -> dict[str, datetime]:
    payload = requester("/historical/cutoff")
    return {
        key: parse_time(str(payload[key]))
        for key in ("market_settled_ts", "trades_created_ts", "orders_updated_ts")
    }


def validate_manifest_partitions(
    manifest_path: Path,
    *,
    verify_checksums: bool = False,
) -> dict:
    """Validate recorded Parquet partitions without loading their row payloads."""

    import pyarrow.parquet as pq

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = []
    rows = {"candles": 0, "trades": 0}
    size = 0
    checked = 0
    for target_date, partition in sorted(manifest.get("dates", {}).items()):
        if manifest.get("window_mode") == WINDOW_MARKET_LIFETIME:
            windows = partition.get("market_windows")
            if not isinstance(windows, dict):
                errors.append(f"{target_date}: market lifetime windows are missing")
            else:
                if len(windows) != int(partition.get("requested_markets", -1)):
                    errors.append(
                        f"{target_date}: market window count {len(windows)} != "
                        f"requested markets {partition.get('requested_markets')}",
                    )
                try:
                    bounds = [
                        (
                            parse_time(value["window_start"]),
                            parse_time(value["window_end"]),
                        )
                        for value in windows.values()
                    ]
                    if any(end <= start for start, end in bounds):
                        errors.append(f"{target_date}: unordered market lifetime")
                    elif bounds and (
                        min(start for start, _end in bounds).isoformat()
                        != partition.get("window_start")
                        or max(end for _start, end in bounds).isoformat()
                        != partition.get("window_end")
                    ):
                        errors.append(f"{target_date}: aggregate lifetime bounds mismatch")
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{target_date}: invalid market lifetime metadata")
        for label, record_kind in (("candles", "candle"), ("trades", "trade")):
            record = partition.get(label, {})
            path = Path(str(record.get("path", "")))
            if not path.is_absolute() and not path.exists():
                candidate = manifest_path.parents[2] / path
                if candidate.exists():
                    path = candidate
            if not path.is_file():
                errors.append(f"{target_date}/{label}: missing {path}")
                continue
            try:
                parquet = pq.ParquetFile(path)
                metadata = parquet.schema_arrow.metadata or {}
                actual_rows = parquet.metadata.num_rows
                if actual_rows != int(record.get("rows", -1)):
                    errors.append(
                        f"{target_date}/{label}: rows {actual_rows} != "
                        f"{record.get('rows')}",
                    )
                if metadata.get(b"kalshiwx_schema_version") != SCHEMA_VERSION.encode():
                    errors.append(f"{target_date}/{label}: schema version mismatch")
                if metadata.get(b"kalshiwx_record_kind") != record_kind.encode():
                    errors.append(f"{target_date}/{label}: record kind mismatch")
                if path.stat().st_size != int(record.get("bytes", -1)):
                    errors.append(f"{target_date}/{label}: byte size mismatch")
                if verify_checksums and _sha256(path) != record.get("sha256"):
                    errors.append(f"{target_date}/{label}: checksum mismatch")
                rows[label] += actual_rows
                size += path.stat().st_size
                checked += 1
            except (OSError, ValueError) as error:
                errors.append(f"{target_date}/{label}: {error}")
    return {
        "valid": not errors,
        "dates": len(manifest.get("dates", {})),
        "partitions_checked": checked,
        "candle_rows": rows["candles"],
        "trade_rows": rows["trades"],
        "bytes": size,
        "errors": errors,
    }


def download_lane(
    *,
    location: str,
    kind: str,
    series_tickers: Iterable[str],
    root: Path,
    start_date: date | None = None,
    end_date: date | None = None,
    hours_before: int = DEFAULT_HOURS_BEFORE,
    hours_after: int = DEFAULT_HOURS_AFTER,
    window_mode: str = WINDOW_FIXED,
    market_workers: int = 6,
    date_workers: int = 1,
    checkpoint_dates: int = 1,
    max_dates: int | None = None,
    newest_first: bool = False,
    force: bool = False,
    requester: Callable = request_json,
    market_fetcher: Callable[[str], list[dict]] | None = None,
    progress: Callable[[str], None] | None = None,
    storage_budget=None,
) -> dict:
    if location not in LOCATIONS or kind not in DEFAULT_DECISION_HOURS:
        raise ValueError("unknown location or target kind")
    if (
        market_workers < 1
        or date_workers < 1
        or checkpoint_dates < 1
        or (max_dates is not None and max_dates < 1)
    ):
        raise ValueError("workers, checkpoints, and maximum dates must be positive")
    manifest_path = root / location / kind / "manifest.json"
    manifest = load_manifest(
        manifest_path,
        location=location,
        kind=kind,
        hours_before=hours_before,
        hours_after=hours_after,
        window_mode=window_mode,
    )
    tickers = sorted(set(series_tickers))
    manifest["series_tickers"] = sorted(
        set(manifest.get("series_tickers", ())) | set(tickers),
    )
    cutoffs = fetch_cutoffs(requester)
    markets = {}
    for series in tickers:
        if progress:
            progress(f"[markets] {location}/{kind} {series}")
        catalog = (
            market_fetcher(series)
            if market_fetcher is not None
            else fetch_market_catalog(series, requester=requester)
        )
        for market in catalog:
            value = market_date(market)
            if (
                value is not None
                and market.get("status") == "finalized"
                and market.get("result") in {"yes", "no"}
                and (start_date is None or date.fromisoformat(value) >= start_date)
                and (end_date is None or date.fromisoformat(value) <= end_date)
            ):
                markets[market["ticker"]] = market
    by_date = {}
    for market in markets.values():
        by_date.setdefault(market_date(market), []).append(market)
    completed = set() if force else set(manifest["dates"])
    pending = [
        value
        for value in sorted(by_date, reverse=newest_first)
        if value not in completed
    ]
    if max_dates is not None:
        pending = pending[:max_dates]

    def fetch_market(item):
        target_date, market = item
        if window_mode == WINDOW_MARKET_LIFETIME:
            start, end = market_lifetime_window(market)
        else:
            start, end = decision_window(
                target_date,
                kind,
                hours_before=hours_before,
                hours_after=hours_after,
            )
        candles = [
            normalize_candle(
                location=location,
                kind=kind,
                target_date=target_date,
                market=market,
                candle=candle,
            )
            for candle in fetch_candles(
                market,
                start,
                end,
                requester=requester,
                market_cutoff=cutoffs["market_settled_ts"],
            )
        ]
        trades = [
            normalize_trade(
                location=location,
                kind=kind,
                target_date=target_date,
                market=market,
                trade=trade,
            )
            for trade in fetch_trades(
                market,
                start,
                end,
                requester=requester,
                trades_cutoff=cutoffs["trades_created_ts"],
            )
        ]
        return candles, trades, start, end, str(market["ticker"])

    def fetch_date(target_date):
        day_markets = sorted(by_date[target_date], key=lambda item: item["ticker"])
        if storage_budget is not None:
            storage_budget.require(
                500_000_000,
                f"Kalshi {location}/{kind} {target_date}",
            )
        with ThreadPoolExecutor(max_workers=min(market_workers, len(day_markets))) as pool:
            values = list(pool.map(
                fetch_market,
                [(target_date, market) for market in day_markets],
            ))
        return target_date, day_markets, values

    with ThreadPoolExecutor(
        max_workers=min(date_workers, len(pending) or 1),
    ) as date_pool:
        for index, (target_date, day_markets, values) in enumerate(
            date_pool.map(fetch_date, pending),
            1,
        ):
            candles = sorted(
                (
                    row
                    for market_rows, _trade_rows, *_rest in values
                    for row in market_rows
                ),
                key=lambda row: (row["ticker"], row["end_period_ts"]),
            )
            trades = sorted(
                (
                    row
                    for _candle_rows, market_rows, *_rest in values
                    for row in market_rows
                ),
                key=lambda row: (row["created_time"], row["trade_id"]),
            )
            if window_mode == WINDOW_MARKET_LIFETIME:
                market_windows = {
                    ticker: {
                        "window_start": start.isoformat(),
                        "window_end": end.isoformat(),
                    }
                    for _candles, _trades, start, end, ticker in values
                }
                start = min(value[2] for value in values)
                end = max(value[3] for value in values)
            else:
                market_windows = None
                start, end = decision_window(
                    target_date,
                    kind,
                    hours_before=hours_before,
                    hours_after=hours_after,
                )
            partition = write_date_partitions(
                root,
                location=location,
                kind=kind,
                target_date=target_date,
                candles=candles,
                trades=trades,
                start=start,
                end=end,
                market_windows=market_windows,
            )
            partition["requested_markets"] = len(day_markets)
            manifest["dates"][target_date] = partition
            manifest["last_refreshed_at"] = datetime.now(timezone.utc).isoformat()
            if progress:
                progress(
                    f"[microstructure] {location}/{kind} {index}/{len(pending)} "
                    f"{target_date}: markets={len(day_markets)} "
                    f"candles={len(candles)} trades={len(trades)}",
                )
            if index % checkpoint_dates == 0 or index == len(pending):
                _atomic_json(manifest_path, manifest)
    if not pending:
        manifest["last_refreshed_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(manifest_path, manifest)
    return {
        "location": location,
        "kind": kind,
        "window_mode": window_mode,
        "series_tickers": tickers,
        "market_count": len(markets),
        "available_dates": len(by_date),
        "completed_dates": len(manifest["dates"]),
        "downloaded_this_run": len(pending),
        "candle_rows": sum(
            int(value["candles"]["rows"]) for value in manifest["dates"].values()
        ),
        "trade_rows": sum(
            int(value["trades"]["rows"]) for value in manifest["dates"].values()
        ),
        "manifest": str(manifest_path),
    }


__all__ = [
    "DEFAULT_HOURS_AFTER",
    "DEFAULT_HOURS_BEFORE",
    "SCHEMA_VERSION",
    "WINDOW_FIXED",
    "WINDOW_MARKET_LIFETIME",
    "decision_window",
    "download_lane",
    "fetch_candles",
    "fetch_cutoffs",
    "fetch_market_catalog",
    "fetch_trades",
    "load_manifest",
    "market_lifetime_window",
    "normalize_candle",
    "normalize_trade",
    "validate_manifest_partitions",
    "write_date_partitions",
]
