"""Point-in-time Kalshi microstructure inputs for profitability experiments."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Iterable

from .kalshi_backtest_data import DEFAULT_DECISION_HOURS, market_date


SCHEMA_VERSION = "kalshi_profitability_microstructure_v1"
RECENT_WINDOW_SECONDS = 3600


def decision_timestamp(target_date: str, kind: str) -> int:
    if kind not in DEFAULT_DECISION_HOURS:
        raise ValueError(f"unknown target kind: {kind}")
    value = datetime.fromisoformat(
        f"{target_date}T{DEFAULT_DECISION_HOURS[kind]:02d}:00:00+00:00",
    )
    return int(value.timestamp())


def summarize_date(
    candles: Iterable[dict],
    trades: Iterable[dict],
    *,
    location: str,
    kind: str,
    target_date: str,
    recent_window_seconds: int = RECENT_WINDOW_SECONDS,
) -> list[dict]:
    """Collapse raw rows to the last executable quote available at decision time."""

    if recent_window_seconds < 1:
        raise ValueError("recent window must be positive")
    cutoff = decision_timestamp(target_date, kind)
    recent_start = cutoff - recent_window_seconds
    states: dict[str, dict] = {}

    for candle in candles:
        ticker = str(candle["ticker"])
        timestamp = int(candle["end_period_ts"])
        if timestamp > cutoff:
            continue
        state = states.setdefault(ticker, {
            "window_candle_volume": 0.0,
            "recent_candle_volume": 0.0,
            "latest": None,
        })
        volume = float(candle.get("volume") or 0.0)
        state["window_candle_volume"] += volume
        if timestamp >= recent_start:
            state["recent_candle_volume"] += volume
        bid = candle.get("yes_bid_close")
        ask = candle.get("yes_ask_close")
        if bid is None or ask is None:
            continue
        bid, ask = float(bid), float(ask)
        if not 0.0 <= bid <= ask <= 1.0:
            continue
        if state["latest"] is None or timestamp > int(state["latest"]["end_period_ts"]):
            state["latest"] = candle

    trade_states: dict[str, dict] = {}
    for trade in trades:
        ticker = str(trade["ticker"])
        timestamp = int(trade["created_ts"])
        if timestamp > cutoff:
            continue
        state = trade_states.setdefault(ticker, {
            "window_trade_count": 0,
            "window_trade_contracts": 0.0,
            "recent_trade_count": 0,
            "recent_trade_contracts": 0.0,
            "latest": None,
        })
        contracts = float(trade.get("count") or 0.0)
        state["window_trade_count"] += 1
        state["window_trade_contracts"] += contracts
        if timestamp >= recent_start:
            state["recent_trade_count"] += 1
            state["recent_trade_contracts"] += contracts
        latest = state["latest"]
        if latest is None or (
            timestamp,
            str(trade.get("trade_id", "")),
        ) > (
            int(latest["created_ts"]),
            str(latest.get("trade_id", "")),
        ):
            state["latest"] = trade

    output = []
    for ticker, state in sorted(states.items()):
        candle = state["latest"]
        if candle is None:
            continue
        bid, ask = float(candle["yes_bid_close"]), float(candle["yes_ask_close"])
        trade_state = trade_states.get(ticker, {})
        last_trade = trade_state.get("latest")
        quote_ts = int(candle["end_period_ts"])
        last_trade_ts = int(last_trade["created_ts"]) if last_trade else None
        output.append({
            "location": location,
            "kind": kind,
            "target_date": target_date,
            "event_ticker": str(candle.get("event_ticker", "")),
            "ticker": ticker,
            "decision_ts": cutoff,
            "quote_ts": quote_ts,
            "quote_age_seconds": cutoff - quote_ts,
            "yes_bid": bid,
            "yes_ask": ask,
            "no_bid": 1.0 - ask,
            "no_ask": 1.0 - bid,
            "bid_ask_spread": ask - bid,
            "midpoint": (bid + ask) / 2.0,
            "open_interest": (
                float(candle["open_interest"])
                if candle.get("open_interest") is not None
                else None
            ),
            "last_candle_volume": (
                float(candle["volume"])
                if candle.get("volume") is not None
                else None
            ),
            "window_candle_volume": float(state["window_candle_volume"]),
            "recent_candle_volume": float(state["recent_candle_volume"]),
            "window_trade_count": int(trade_state.get("window_trade_count", 0)),
            "window_trade_contracts": float(
                trade_state.get("window_trade_contracts", 0.0),
            ),
            "recent_trade_count": int(trade_state.get("recent_trade_count", 0)),
            "recent_trade_contracts": float(
                trade_state.get("recent_trade_contracts", 0.0),
            ),
            "last_trade_ts": last_trade_ts,
            "last_trade_age_seconds": (
                cutoff - last_trade_ts if last_trade_ts is not None else None
            ),
            "last_trade_yes_price": (
                float(last_trade["yes_price"])
                if last_trade and last_trade.get("yes_price") is not None
                else None
            ),
        })
    return output


def _schema():
    import pyarrow as pa

    return pa.schema([
        ("location", pa.string()),
        ("kind", pa.string()),
        ("target_date", pa.string()),
        ("event_ticker", pa.string()),
        ("ticker", pa.string()),
        ("decision_ts", pa.int64()),
        ("quote_ts", pa.int64()),
        ("quote_age_seconds", pa.int64()),
        ("yes_bid", pa.float64()),
        ("yes_ask", pa.float64()),
        ("no_bid", pa.float64()),
        ("no_ask", pa.float64()),
        ("bid_ask_spread", pa.float64()),
        ("midpoint", pa.float64()),
        ("open_interest", pa.float64()),
        ("last_candle_volume", pa.float64()),
        ("window_candle_volume", pa.float64()),
        ("recent_candle_volume", pa.float64()),
        ("window_trade_count", pa.int64()),
        ("window_trade_contracts", pa.float64()),
        ("recent_trade_count", pa.int64()),
        ("recent_trade_contracts", pa.float64()),
        ("last_trade_ts", pa.int64()),
        ("last_trade_age_seconds", pa.int64()),
        ("last_trade_yes_price", pa.float64()),
    ])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _source_fingerprint(raw_manifest: dict, quote_path: Path) -> str:
    dates = {
        target_date: {
            label: partition[label]["sha256"]
            for label in ("candles", "trades")
        }
        for target_date, partition in sorted(raw_manifest.get("dates", {}).items())
    }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "raw_schema_version": raw_manifest.get("schema_version"),
        "location": raw_manifest.get("location"),
        "kind": raw_manifest.get("kind"),
        "decision_hour_utc": raw_manifest.get("decision_hour_utc"),
        "recent_window_seconds": RECENT_WINDOW_SECONDS,
        "dates": dates,
        "quote_cache_sha256": _sha256(quote_path),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _resolve_raw_path(source_root: Path, record: dict) -> Path:
    path = Path(str(record["path"]))
    return path if path.is_absolute() else source_root / path


def _write_index(path: Path, rows: list[dict]) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq

    metadata = {
        b"kalshiwx_schema_version": SCHEMA_VERSION.encode(),
        b"kalshiwx_record_kind": b"profitability_execution",
        b"kalshiwx_recent_window_seconds": str(RECENT_WINDOW_SECONDS).encode(),
    }
    table = pa.Table.from_pylist(rows, schema=_schema().with_metadata(metadata))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    pq.write_table(
        table,
        temporary,
        compression="zstd",
        use_dictionary=True,
        write_statistics=True,
    )
    parquet = pq.ParquetFile(temporary)
    if parquet.metadata.num_rows != len(rows):
        raise ValueError(f"row verification failed: {temporary}")
    if (
        (parquet.schema_arrow.metadata or {}).get(b"kalshiwx_schema_version")
        != SCHEMA_VERSION.encode()
    ):
        raise ValueError(f"schema verification failed: {temporary}")
    checksum = _sha256(temporary)
    size = temporary.stat().st_size
    os.replace(temporary, path)
    return {
        "path": str(path),
        "rows": len(rows),
        "bytes": size,
        "sha256": checksum,
    }


def _coverage(rows: list[dict], quote_path: Path) -> dict:
    payload = json.loads(quote_path.read_text(encoding="utf-8"))
    records = payload if isinstance(payload, list) else payload.get("records", ())
    indexed = {(row["target_date"], row["ticker"]): row for row in rows}
    matched = exact_price = exact_timestamp = 0
    max_price_difference = 0.0
    missing = []
    for record in records:
        target_date = market_date(record.get("market", {}))
        ticker = str(record.get("market", {}).get("ticker", ""))
        if not target_date or not ticker:
            continue
        row = indexed.get((target_date, ticker))
        if row is None:
            missing.append(f"{target_date}/{ticker}")
            continue
        matched += 1
        quote = record["quote"]
        difference = max(
            abs(float(quote["yes_ask"]) - row["yes_ask"]),
            abs(float(quote["no_ask"]) - row["no_ask"]),
        )
        max_price_difference = max(max_price_difference, difference)
        exact_price += difference < 1e-12
        exact_timestamp += int(quote["snapshot_ts"]) == row["quote_ts"]
    return {
        "quote_cache_records": len(records),
        "matched_records": matched,
        "missing_records": len(missing),
        "missing_examples": missing[:20],
        "exact_price_matches": exact_price,
        "exact_timestamp_matches": exact_timestamp,
        "maximum_price_difference": max_price_difference,
        "index_rows_not_in_quote_cache": max(0, len(rows) - matched),
    }


def _valid_existing(sidecar: Path, fingerprint: str) -> dict | None:
    if not sidecar.is_file():
        return None
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        path = Path(payload["output"]["path"])
        if (
            payload.get("schema_version") == SCHEMA_VERSION
            and payload.get("source_fingerprint") == fingerprint
            and path.is_file()
            and path.stat().st_size == int(payload["output"]["bytes"])
            and _sha256(path) == payload["output"]["sha256"]
        ):
            return payload
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    return None


def prepare_lane(
    *,
    source_root: Path,
    quote_path: Path,
    output_root: Path,
    location: str,
    kind: str,
    force: bool = False,
    progress=None,
) -> dict:
    import pyarrow.parquet as pq

    raw_manifest_path = source_root / location / kind / "manifest.json"
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    if (
        raw_manifest.get("location"),
        raw_manifest.get("kind"),
    ) != (location, kind):
        raise ValueError(f"raw manifest identity mismatch: {raw_manifest_path}")
    fingerprint = _source_fingerprint(raw_manifest, quote_path)
    lane_root = output_root / location / kind
    sidecar = lane_root / "manifest.json"
    existing = None if force else _valid_existing(sidecar, fingerprint)
    if existing is not None:
        return {**existing, "skipped": True}

    rows = []
    for index, (target_date, partition) in enumerate(
        sorted(raw_manifest.get("dates", {}).items()),
        1,
    ):
        candle_path = _resolve_raw_path(source_root, partition["candles"])
        trade_path = _resolve_raw_path(source_root, partition["trades"])
        candles = pq.read_table(candle_path, columns=[
            "event_ticker",
            "ticker",
            "end_period_ts",
            "yes_bid_close",
            "yes_ask_close",
            "volume",
            "open_interest",
        ]).to_pylist()
        trades = pq.read_table(trade_path, columns=[
            "ticker",
            "trade_id",
            "created_ts",
            "count",
            "yes_price",
        ]).to_pylist()
        rows.extend(summarize_date(
            candles,
            trades,
            location=location,
            kind=kind,
            target_date=target_date,
        ))
        if progress and (index == 1 or index % 100 == 0 or index == len(raw_manifest["dates"])):
            progress(
                f"[prepare-microstructure] {location}/{kind} "
                f"{index}/{len(raw_manifest['dates'])}: rows={len(rows)}",
            )
    rows.sort(key=lambda row: (row["target_date"], row["ticker"]))
    output = _write_index(lane_root / "execution.parquet", rows)
    coverage = _coverage(rows, quote_path)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "location": location,
        "kind": kind,
        "source_manifest": str(raw_manifest_path),
        "source_fingerprint": fingerprint,
        "recent_window_seconds": RECENT_WINDOW_SECONDS,
        "dates": len(raw_manifest.get("dates", {})),
        "output": output,
        "coverage": coverage,
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "skipped": False,
    }
    _atomic_json(sidecar, payload)
    return payload


def load_lane_index(
    root: Path,
    location: str,
    kind: str,
) -> dict[tuple[str, str], dict]:
    import pyarrow.parquet as pq

    path = root / location / kind / "execution.parquet"
    rows = pq.read_table(path).to_pylist()
    output = {}
    for row in rows:
        key = (str(row["target_date"]), str(row["ticker"]))
        if key in output:
            raise ValueError(f"duplicate execution row in {path}: {key}")
        output[key] = row
    return output


def attach_execution_quotes(
    records_by_date: dict[str, list[dict]],
    index: dict[tuple[str, str], dict],
    *,
    kind: str,
    fallback: str = "quote-cache",
) -> tuple[dict[str, list[dict]], dict]:
    """Replace cache quotes with point-in-time index quotes and attach diagnostics."""

    if fallback not in {"quote-cache", "skip", "error"}:
        raise ValueError(f"unknown microstructure fallback: {fallback}")
    output: dict[str, list[dict]] = {}
    stats = {
        "quote_cache_records": 0,
        "microstructure_records": 0,
        "fallback_records": 0,
        "newer_quote_cache_records": 0,
        "dropped_records": 0,
    }
    for target_date, records in records_by_date.items():
        selected = []
        cutoff = decision_timestamp(target_date, kind)
        for record in records:
            stats["quote_cache_records"] += 1
            ticker = str(record["market"]["ticker"])
            cache_quote = record["quote"]
            cache_ts = int(cache_quote["snapshot_ts"])
            if cache_ts > cutoff:
                raise ValueError(
                    f"post-decision quote-cache row: {target_date}/{ticker} "
                    f"at {cache_ts} > {cutoff}",
                )
            execution = index.get((target_date, ticker))
            if execution is not None:
                execution_ts = int(execution["quote_ts"])
                if execution_ts > cutoff:
                    raise ValueError(
                        f"post-decision microstructure row: {target_date}/{ticker} "
                        f"at {execution_ts} > {cutoff}",
                    )
                if cache_ts > execution_ts:
                    if fallback == "error":
                        raise ValueError(
                            f"microstructure row is older than quote cache: "
                            f"{target_date}/{ticker} ({execution_ts} < {cache_ts})",
                        )
                    if fallback == "skip":
                        stats["dropped_records"] += 1
                        continue
                    yes_ask = float(cache_quote["yes_ask"])
                    no_ask = float(cache_quote["no_ask"])
                    quote = dict(cache_quote)
                    metadata = {
                        **execution,
                        "source": "quote-cache-newer",
                        "quote_ts": cache_ts,
                        "quote_age_seconds": cutoff - cache_ts,
                        "yes_bid": 1.0 - no_ask,
                        "yes_ask": yes_ask,
                        "no_bid": 1.0 - yes_ask,
                        "no_ask": no_ask,
                        "bid_ask_spread": yes_ask + no_ask - 1.0,
                    }
                    stats["fallback_records"] += 1
                    stats["newer_quote_cache_records"] += 1
                else:
                    quote = {
                        "yes_ask": float(execution["yes_ask"]),
                        "no_ask": float(execution["no_ask"]),
                        "snapshot_ts": execution_ts,
                    }
                    metadata = {
                        **execution,
                        "source": "microstructure",
                    }
                    stats["microstructure_records"] += 1
            elif fallback == "error":
                raise ValueError(f"missing microstructure execution row: {target_date}/{ticker}")
            elif fallback == "skip":
                stats["dropped_records"] += 1
                continue
            else:
                quote = dict(record["quote"])
                yes_bid = 1.0 - float(quote["no_ask"])
                yes_ask = float(quote["yes_ask"])
                metadata = {
                    "source": "quote-cache",
                    "quote_ts": int(quote["snapshot_ts"]),
                    "quote_age_seconds": cutoff - int(quote["snapshot_ts"]),
                    "yes_bid": yes_bid,
                    "yes_ask": yes_ask,
                    "no_bid": 1.0 - yes_ask,
                    "no_ask": float(quote["no_ask"]),
                    "bid_ask_spread": yes_ask - yes_bid,
                    "open_interest": None,
                    "recent_candle_volume": None,
                    "recent_trade_count": None,
                    "recent_trade_contracts": None,
                    "last_trade_age_seconds": None,
                }
                stats["fallback_records"] += 1
            selected.append({
                **record,
                "quote": quote,
                "execution": metadata,
            })
        if selected:
            output[target_date] = selected
    return output, stats


__all__ = [
    "RECENT_WINDOW_SECONDS",
    "SCHEMA_VERSION",
    "attach_execution_quotes",
    "decision_timestamp",
    "load_lane_index",
    "prepare_lane",
    "summarize_date",
]
