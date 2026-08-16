"""Checksum-complete public Kalshi settlement archive for weather markets.

Decision-quote caches intentionally omit markets that had no executable quote
at the research cutoff.  They therefore cannot authenticate event settlement
values.  This module independently archives every paginated market-definition
response for every supported temperature series, preserves the exact response
bytes, and derives event-level settlement records only after strict validation.

The archive is public-GET-only.  It contains no authentication or order path.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
import re
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence
from urllib.parse import urlencode

from .kalshi_backtest_data import API, RawJsonResponse, market_date, request_raw_json
from .locations import LOCATIONS
from .profitability import bucket_hit


UTC = timezone.utc
ARCHIVE_SCHEMA_VERSION = "kalshiwx_finalized_market_archive_v1"
SERIES_SCHEMA_VERSION = "kalshiwx_finalized_market_series_v2"
PAGE_SCHEMA_VERSION = "kalshiwx_finalized_market_page_v1"
EVENT_SCHEMA_VERSION = "kalshiwx_finalized_temperature_event_v1"
LABEL_SCHEMA_VERSION = "kalshiwx_finalized_temperature_label_v1"

# Live-updating activity counters that Kalshi's serving layers may report
# differently for the same finalized market (the historical partition freezes
# or zeroes them at snapshot time; live keeps updating them).  They carry no
# settlement semantics.  Observed 2026-08-13: KXHIGHAUS-26JUN12-T99 reported
# open_interest_fp '0.00' from /historical and '1235.25' from /markets.
ACTIVITY_COUNTER_FIELDS = frozenset({
    "open_interest", "open_interest_fp",
    "volume", "volume_fp",
    "volume_24h", "volume_24h_fp",
    "liquidity", "liquidity_fp",
})

# Legacy 2021-era monthly threshold tickers carry a day-less date segment
# (e.g. MINNYC-21DEC-T20).  They are month-scope contracts, not daily
# settlement markets, so they are enumerated and excluded from daily events
# rather than parsed or guessed.  Observed 2026-08-14 in the migrated
# KXMINNYC series.
_LEGACY_MONTHLY_DATE = re.compile(
    r"\A\d{2}(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)\Z"
)


def _is_legacy_monthly_ticker(ticker: str) -> bool:
    parts = str(ticker).split("-")
    return len(parts) >= 2 and bool(_LEGACY_MONTHLY_DATE.fullmatch(parts[1]))

POLICY = {
    "version": "kalshi_finalized_temperature_settlement_v2",
    "transport": "public GET only; exact raw JSON bytes retained",
    "partitions": ["historical", "live"],
    "pagination": "cursor chain must terminate without repetition; limit=1000",
    "deduplication": (
        "same ticker across pages, aliases, or partitions must have "
        "byte-semantic canonical market equality outside the declared "
        "activity-counter fields; the canonical market is the first record "
        "encountered (historical partition first, aliases in sorted order), "
        "and every activity-counter divergence is retained verbatim in the "
        "series manifest rather than merged or discarded"
    ),
    "activity_counter_exemption": sorted(ACTIVITY_COUNTER_FIELDS),
    "scope": (
        "daily target-date temperature markets only; legacy month-granular "
        "threshold tickers (day-less date segment) are enumerated in the "
        "manifest and excluded from daily events; any other ticker without a "
        "parseable daily target date fails closed"
    ),
    "scalar_settlement": (
        "an event whose finalized results are all in {'no','scalar'} with at "
        "least one 'scalar' is classified finalized_scalar_settlement: no YES "
        "outcome, no exchange-exact temperature, excluded from bucket scoring "
        "and replay P&L, all raw records retained; a 'yes' mixed with "
        "'scalar' fails closed"
    ),
    "unsettled_events": (
        "an event whose markets are all status 'closed' with empty results "
        "never settled; it is enumerated in the manifest and excluded from "
        "events; a closed/finalized mixture fails closed"
    ),
    "expiration_value_annotations": (
        "a non-numeric expiration_value (prose settlement note or literal "
        "'No') is never parsed for a value; the text is retained verbatim on "
        "the event and exactness derives only from clean identical integer "
        "fields; numeric non-integer values fail closed"
    ),
    "event": (
        "terminal binary markets authenticated per ticker; legacy threshold "
        "ladders may have multiple YES results and asynchronous settlement"
    ),
    "exact_value": (
        "one or more identical, finite integer expiration_value fields across "
        "the complete event; every bucket result must agree"
    ),
    "missing_exact_value": (
        "retain finalized result for P&L but mark the temperature label unavailable"
    ),
    "curve_tiering": (
        "coherent mutually-exclusive bucket curves are identified separately; "
        "legacy independent binaries never enter six-bucket model scoring"
    ),
    "label_available_at": "exchange-reported common event settlement_ts",
    "integer_partition_validation_support_f": [-200, 200],
    "live_orders": False,
}
PARTITIONS = (("historical", "/historical/markets"), ("live", "/markets"))
TERMINAL_STATUSES = frozenset({"finalized", "settled"})


def _canonical(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with temporary.open("wb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_json(path: Path, value: object) -> None:
    _atomic_bytes(
        path,
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8")
        + b"\n",
    )


def _atomic_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    value = b"".join(_canonical(dict(row)) + b"\n" for row in rows)
    _atomic_bytes(path, value)


def _iso_z(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _parse_utc(value: object, *, field: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ValueError(f"{field} is not an ISO timestamp: {value!r}") from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} is not timezone-aware")
    return parsed.astimezone(UTC)


def temperature_series_registry() -> dict[str, tuple[str, str]]:
    """Return the exact supported series-alias to lane mapping."""

    result: dict[str, tuple[str, str]] = {}
    for location in LOCATIONS.values():
        for kind, aliases in (
            ("high", location.high_series_tickers),
            ("low", location.low_series_tickers),
        ):
            for series in aliases:
                prior = result.get(series)
                lane = (location.slug, kind)
                if prior is not None and prior != lane:
                    raise RuntimeError(f"temperature series alias collision: {series}")
                result[series] = lane
    if not result:
        raise RuntimeError("temperature series registry is empty")
    return dict(sorted(result.items()))


def _expected_url(path: str, query: Mapping[str, object]) -> str:
    return f"{API}{path}?{urlencode(query)}"


def _validate_page_response(
    response: RawJsonResponse,
    *,
    expected_url: str,
    series_ticker: str,
) -> tuple[list[dict], str | None]:
    if response.url != expected_url or response.status != 200:
        raise RuntimeError(f"public market page transport differs: {response.url}")
    if _sha256(response.body) != _sha256(_canonical(response.payload)):
        # The API may pretty-print, so exact raw bytes need not be canonical.
        # Reparse instead of requiring canonical formatting.
        try:
            reparsed = json.loads(response.body)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise RuntimeError("public market response bytes are invalid JSON") from error
        if reparsed != response.payload:
            raise RuntimeError("public market response bytes/payload differ")
    if "markets" not in response.payload or "cursor" not in response.payload:
        raise RuntimeError(f"market page omits required fields for {series_ticker}")
    markets = response.payload["markets"]
    cursor = response.payload["cursor"]
    if not isinstance(markets, list) or len(markets) > 1000:
        raise RuntimeError(f"invalid market page size for {series_ticker}")
    if cursor in {None, ""}:
        next_cursor = None
    elif isinstance(cursor, str):
        next_cursor = cursor
    else:
        raise RuntimeError(f"invalid market cursor for {series_ticker}")
    tickers = []
    for market in markets:
        if not isinstance(market, dict) or not isinstance(market.get("ticker"), str):
            raise RuntimeError(f"invalid market object for {series_ticker}")
        tickers.append(str(market["ticker"]))
    if len(tickers) != len(set(tickers)):
        raise RuntimeError(f"duplicate ticker within market page for {series_ticker}")
    return markets, next_cursor


def _load_cached_page(
    body_path: Path,
    meta_path: Path,
    *,
    expected: Mapping[str, object],
) -> tuple[list[dict], str | None, dict[str, object]]:
    existence = (body_path.is_file(), meta_path.is_file())
    if any(existence) and not all(existence):
        raise RuntimeError(f"partial finalized-market page cache: {body_path.parent}")
    if not all(existence):
        raise FileNotFoundError
    body = body_path.read_bytes()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if (
        meta.get("schema_version") != PAGE_SCHEMA_VERSION
        or meta.get("request") != expected
        or meta.get("body_byte_count") != len(body)
        or meta.get("body_sha256") != _sha256(body)
    ):
        raise RuntimeError(f"finalized-market cached page identity differs: {body_path}")
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError(f"finalized-market cached page is invalid: {body_path}") from error
    synthetic = RawJsonResponse(
        url=str(expected["url"]),
        status=int(meta["status"]),
        fetched_at=str(meta["fetched_at"]),
        headers=tuple(tuple(map(str, row)) for row in meta.get("response_headers", ())),
        body=body,
        payload=payload,
    )
    markets, cursor = _validate_page_response(
        synthetic,
        expected_url=str(expected["url"]),
        series_ticker=str(expected["series_ticker"]),
    )
    if (
        meta.get("next_cursor") != cursor
        or meta.get("market_tickers") != [str(row["ticker"]) for row in markets]
    ):
        raise RuntimeError(f"finalized-market cached page contents differ: {body_path}")
    return markets, cursor, meta


def _settlement_semantic(market: Mapping[str, object]) -> bytes:
    """Canonical bytes of a market with activity counters removed."""

    return _canonical({
        key: value for key, value in market.items()
        if key not in ACTIVITY_COUNTER_FIELDS
    })


def _activity_divergences(
    canonical: Mapping[str, object], observed: Mapping[str, object],
) -> list[dict[str, object]]:
    return [
        {
            "field": field,
            "canonical": canonical.get(field),
            "observed": observed.get(field),
        }
        for field in sorted(ACTIVITY_COUNTER_FIELDS)
        if canonical.get(field) != observed.get(field)
    ]


def archive_series(
    *,
    series_ticker: str,
    lane: tuple[str, str],
    root: Path,
    requester: Callable[[str, dict[str, object]], RawJsonResponse] = request_raw_json,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Archive both cursor partitions for one series, resumably and atomically."""

    location, kind = lane
    if kind not in {"high", "low"} or not series_ticker:
        raise ValueError("invalid finalized-market series identity")
    root = Path(root)
    manifest_path = root / "series" / f"{series_ticker}.json"
    pages: list[dict[str, object]] = []
    found: dict[
        str, tuple[dict, list[dict[str, object]], list[dict[str, object]]]
    ] = {}
    for partition, path in PARTITIONS:
        cursor: str | None = None
        seen_cursors: set[str] = set()
        page_number = 0
        partition_tickers: set[str] = set()
        while True:
            query: dict[str, object] = {
                "series_ticker": series_ticker,
                "limit": 1000,
            }
            if cursor is not None:
                query["cursor"] = cursor
            expected_url = _expected_url(path, query)
            expected = {
                "partition": partition,
                "path": path,
                "query": query,
                "url": expected_url,
                "series_ticker": series_ticker,
                "cursor_in": cursor,
            }
            page_root = root / "raw" / series_ticker / partition
            body_path = page_root / f"{page_number:06d}.json"
            meta_path = page_root / f"{page_number:06d}.meta.json"
            try:
                markets, next_cursor, meta = _load_cached_page(
                    body_path, meta_path, expected=expected,
                )
            except FileNotFoundError:
                response = requester(path, query)
                markets, next_cursor = _validate_page_response(
                    response,
                    expected_url=expected_url,
                    series_ticker=series_ticker,
                )
                _atomic_bytes(body_path, response.body)
                meta = {
                    "schema_version": PAGE_SCHEMA_VERSION,
                    "request": expected,
                    "status": response.status,
                    "fetched_at": response.fetched_at,
                    "response_headers": [list(row) for row in response.headers],
                    "body_path": str(body_path),
                    "body_byte_count": len(response.body),
                    "body_sha256": _sha256(response.body),
                    "market_tickers": [str(row["ticker"]) for row in markets],
                    "next_cursor": next_cursor,
                }
                _atomic_json(meta_path, meta)
            page_record = {
                **meta,
                "meta_path": str(meta_path),
                "meta_byte_count": meta_path.stat().st_size,
                "meta_sha256": _sha256_file(meta_path),
            }
            pages.append(page_record)
            for market in markets:
                ticker = str(market["ticker"])
                if ticker in partition_tickers:
                    raise RuntimeError(
                        f"ticker repeats across {partition} pages: {ticker}"
                    )
                partition_tickers.add(ticker)
                source = {
                    "series_ticker": series_ticker,
                    "partition": partition,
                    "page_body_sha256": str(meta["body_sha256"]),
                    "page_body_path": str(body_path),
                    "fetched_at": str(meta["fetched_at"]),
                }
                prior = found.get(ticker)
                if prior is None:
                    found[ticker] = (market, [source], [])
                elif _settlement_semantic(prior[0]) != _settlement_semantic(market):
                    raise RuntimeError(
                        f"market differs across pages/partitions for {ticker}"
                    )
                else:
                    prior[1].append(source)
                    prior[2].extend(
                        {**row, "partition": partition,
                         "page_body_sha256": str(meta["body_sha256"])}
                        for row in _activity_divergences(prior[0], market)
                    )
            if progress is not None:
                progress(
                    f"[settlements] {series_ticker}/{partition} page {page_number + 1}: "
                    f"{len(markets)} markets"
                )
            if next_cursor is None:
                break
            if next_cursor in seen_cursors or next_cursor == cursor:
                raise RuntimeError(f"market cursor repeats for {series_ticker}/{partition}")
            seen_cursors.add(next_cursor)
            cursor = next_cursor
            page_number += 1
            if page_number >= 10_000:
                raise RuntimeError(f"market pagination is unbounded for {series_ticker}")
        expected_bodies = {
            f"{index:06d}.json" for index in range(page_number + 1)
        }
        expected_meta = {
            f"{index:06d}.meta.json" for index in range(page_number + 1)
        }
        page_root = root / "raw" / series_ticker / partition
        actual_meta = {path.name for path in page_root.glob("*.meta.json")}
        actual_bodies = {
            path.name for path in page_root.glob("*.json")
            if not path.name.endswith(".meta.json")
        }
        if actual_bodies != expected_bodies or actual_meta != expected_meta:
            raise RuntimeError(
                f"unreferenced/missing market pages for {series_ticker}/{partition}"
            )
    markets = [
        {
            "market": market,
            "market_sha256": _sha256(_canonical(market)),
            "settlement_semantic_sha256": _sha256(_settlement_semantic(market)),
            "sources": sorted(sources, key=lambda row: (
                str(row["partition"]), str(row["page_body_sha256"]),
            )),
            "partition_divergences": sorted(
                divergences, key=lambda row: (
                    str(row["field"]), str(row["partition"]),
                ),
            ),
        }
        for _ticker, (market, sources, divergences) in sorted(found.items())
    ]
    manifest = {
        "schema_version": SERIES_SCHEMA_VERSION,
        "policy": POLICY,
        "series_ticker": series_ticker,
        "location": location,
        "kind": kind,
        "pagination_complete": True,
        "pages": pages,
        "page_count": len(pages),
        "market_count": len(markets),
        "market_records_sha256": _sha256(_canonical(markets)),
        "markets": markets,
    }
    _atomic_json(manifest_path, manifest)
    manifest["manifest_path"] = str(manifest_path)
    manifest["manifest_byte_count"] = manifest_path.stat().st_size
    manifest["manifest_sha256"] = _sha256_file(manifest_path)
    return manifest


def _integer_expiration(value: object) -> int | None:
    if value in {None, ""}:
        return None
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"expiration_value is not numeric: {value!r}") from error
    if not parsed.is_finite() or parsed != parsed.to_integral_value():
        raise ValueError(f"expiration_value is not a finite integer: {value!r}")
    integer = int(parsed)
    if not -200 <= integer <= 200:
        raise ValueError(f"expiration_value is outside weather bounds: {integer}")
    return integer


def _validate_bucket_partition(markets: Sequence[dict]) -> None:
    supported = {"less", "between", "greater"}
    if any(str(market.get("strike_type")) not in supported for market in markets):
        raise ValueError("event has an unsupported strike type")
    hit_counts = {str(market["ticker"]): 0 for market in markets}
    lower, upper = POLICY["integer_partition_validation_support_f"]
    for value in range(int(lower), int(upper) + 1):
        hits = [market for market in markets if bucket_hit(market, value) is True]
        if len(hits) != 1:
            raise ValueError(
                f"event buckets are not mutually exclusive/exhaustive at {value}F"
            )
        hit_counts[str(hits[0]["ticker"])] += 1
    if not all(hit_counts.values()):
        raise ValueError("event contains a bucket with no integer support")


def validate_event(
    *,
    location: str,
    kind: str,
    event_ticker: str,
    target_date: str,
    market_records: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Validate one complete event and derive its exact value when available."""

    if not market_records:
        raise ValueError(f"event has no markets: {event_ticker}")
    markets = [dict(record["market"]) for record in market_records]
    tickers = [str(market.get("ticker", "")) for market in markets]
    if not all(tickers) or len(tickers) != len(set(tickers)):
        raise ValueError(f"event tickers are missing/duplicated: {event_ticker}")
    # Kalshi can settle an event "scalar" (no YES bucket outcome, e.g. a
    # settlement-source failure).  Observed 2026 shapes: six events with every
    # bucket "scalar" (KXLOWTATL-26APR14 et al.) and two Miami events mixing
    # "no" with "scalar" (partial scalar payout on the candidate buckets).
    # Both shapes share the same truth: no YES winner and no exchange-exact
    # value.  A "yes" mixed with "scalar" would be incoherent and still fails
    # closed below.
    results = {str(market.get("result", "")).lower() for market in markets}
    scalar_event = "scalar" in results and results <= {"no", "scalar"}
    if any(
        str(market.get("event_ticker")) != event_ticker
        or market_date(market) != target_date
        or str(market.get("status", "")).lower() not in TERMINAL_STATUSES
        or (
            not scalar_event
            and str(market.get("result", "")).lower() not in {"yes", "no"}
        )
        or str(market.get("market_type", "")).lower() != "binary"
        for market in markets
    ):
        raise ValueError(f"event market identity/finality differs: {event_ticker}")
    target_end = datetime.combine(
        date.fromisoformat(target_date) + __import__("datetime").timedelta(days=1),
        datetime.min.time(), tzinfo=UTC,
    )
    yes_markets = [
        market for market in markets if str(market["result"]).lower() == "yes"
    ]
    settlement_datetimes = {
        str(market["ticker"]): _parse_utc(
            market.get("settlement_ts"), field="settlement_ts"
        )
        for market in markets
    }
    if any(value < target_end for value in settlement_datetimes.values()):
        raise ValueError(f"event settlement predates target-day completion: {event_ticker}")
    settlement_by_ticker = {
        ticker: _iso_z(value) for ticker, value in settlement_datetimes.items()
    }
    # Kalshi sometimes writes prose into expiration_value: an explanatory
    # settlement note ("84. Although the Daily Climate Report was not
    # finalized ..." on KXHIGHMIA-24NOV05) or a literal "No" on scalar-settled
    # buckets.  Non-numeric text is never parsed for a value; it is retained
    # verbatim and exactness is derived only from clean integer fields.
    # Numeric but non-integer values still fail closed.
    annotated_expirations: dict[str, str] = {}
    values = set()
    for market in markets:
        raw_expiration = market.get("expiration_value")
        try:
            value = _integer_expiration(raw_expiration)
        except ValueError:
            try:
                Decimal(str(raw_expiration))
            except (InvalidOperation, ValueError):
                annotated_expirations[str(market["ticker"])] = str(raw_expiration)
                continue
            raise
        if value is not None:
            values.add(value)
    if len(values) > 1:
        raise ValueError(f"event expiration values conflict: {event_ticker}")
    exact_value = next(iter(values)) if values else None
    semantic_issues: list[str] = []
    if annotated_expirations:
        semantic_issues.append(
            "non-numeric expiration_value annotation retained for "
            + ",".join(sorted(annotated_expirations))
        )
    supported_contracts = 0
    result_agreements = 0
    result_disagreements: list[str] = []
    if exact_value is not None:
        for market in markets:
            expected = bucket_hit(market, exact_value)
            if expected is None:
                continue
            supported_contracts += 1
            actual = str(market["result"]).lower() == "yes"
            if expected == actual:
                result_agreements += 1
            else:
                result_disagreements.append(str(market["ticker"]))
    try:
        _validate_bucket_partition(markets)
        partition_valid = True
    except ValueError as error:
        partition_valid = False
        semantic_issues.append(str(error))
    mutually_exclusive = (
        partition_valid
        and len(yes_markets) == 1
        and exact_value is not None
        and not result_disagreements
    )
    if scalar_event:
        semantic_issues.append(
            "scalar settlement without a YES bucket outcome"
        )
    elif partition_valid and len(yes_markets) != 1:
        semantic_issues.append(
            f"supported partition has {len(yes_markets)} YES results"
        )
    if result_disagreements:
        semantic_issues.append(
            "expiration value/result disagreement for "
            + ",".join(sorted(result_disagreements))
        )
    record_by_ticker = {
        str(record["market"]["ticker"]): record for record in market_records
    }
    return {
        "schema_version": EVENT_SCHEMA_VERSION,
        "location": location,
        "kind": kind,
        "target_date": target_date,
        "event_ticker": event_ticker,
        "status": (
            "finalized_scalar_settlement" if scalar_event
            else "finalized_exact" if exact_value is not None
            else "finalized_no_exact_value"
        ),
        "exact_expiration_value_f": exact_value,
        "annotated_expiration_values": dict(sorted(annotated_expirations.items())),
        "label_available_at": _iso_z(max(settlement_datetimes.values())),
        "settlement_ts_by_ticker": dict(sorted(settlement_by_ticker.items())),
        "yes_ticker": (
            str(yes_markets[0]["ticker"]) if len(yes_markets) == 1 else None
        ),
        "yes_tickers": sorted(str(market["ticker"]) for market in yes_markets),
        "market_count": len(markets),
        "market_tickers": sorted(tickers),
        "market_sha256": {
            ticker: str(record_by_ticker[ticker]["market_sha256"])
            for ticker in sorted(tickers)
        },
        "source_pages": sorted({
            (
                str(source["series_ticker"]), str(source["partition"]),
                str(source["page_body_sha256"]), str(source["page_body_path"]),
            )
            for record in market_records for source in record["sources"]
        }),
        "result_by_ticker": {
            str(market["ticker"]): str(market["result"]).lower()
            for market in sorted(markets, key=lambda row: str(row["ticker"]))
        },
        "semantic_validation": {
            "shape": (
                "mutually_exclusive_bucket_partition"
                if mutually_exclusive else "independent_binary_or_unverified"
            ),
            "coherent_bucket_partition": mutually_exclusive,
            "coherent_six_bucket_curve": mutually_exclusive and len(markets) == 6,
            "supported_contract_count": supported_contracts,
            "expiration_result_agreement_count": result_agreements,
            "expiration_result_disagreement_tickers": sorted(result_disagreements),
            "issues": semantic_issues,
        },
    }


def _lane_label(records: Sequence[Mapping[str, object]]) -> dict[str, object]:
    first = records[0]
    contradictory_events = [
        record for record in records
        if record.get("semantic_validation", {}).get(
            "expiration_result_disagreement_tickers"
        )
    ]
    values = {
        int(record["exact_expiration_value_f"])
        for record in records if record["exact_expiration_value_f"] is not None
    }
    exact_events = sum(
        record["exact_expiration_value_f"] is not None for record in records
    )
    if contradictory_events:
        status = "result_conflict"
        value = None
    elif len(values) > 1:
        status = "conflict"
        value = None
    elif not values:
        status = "unavailable"
        value = None
    elif exact_events == len(records):
        status = "exact"
        value = next(iter(values))
    else:
        status = "partial_exact"
        value = next(iter(values))
    return {
        "schema_version": LABEL_SCHEMA_VERSION,
        "source_tier": "kalshi_finalized_expiration_value",
        "exchange_exact": status == "exact",
        "training_usable": status == "exact",
        "status": status,
        "location": first["location"],
        "kind": first["kind"],
        "target_date": first["target_date"],
        "value_f": value,
        "available_at": _iso_z(max(
            _parse_utc(record["label_available_at"], field="label_available_at")
            for record in records
        )),
        "event_count": len(records),
        "exact_event_count": exact_events,
        "contradictory_event_tickers": sorted(
            str(record["event_ticker"]) for record in contradictory_events
        ),
        "event_tickers": sorted(str(record["event_ticker"]) for record in records),
        "event_sha256": [
            _sha256(_canonical(record))
            for record in sorted(records, key=lambda row: str(row["event_ticker"]))
        ],
    }


def build_finalized_market_archive(
    *,
    output_root: Path,
    start_date: date,
    end_date: date,
    registry: Mapping[str, tuple[str, str]] | None = None,
    requester: Callable[[str, dict[str, object]], RawJsonResponse] = request_raw_json,
    progress: Callable[[str], None] | None = None,
) -> dict[str, object]:
    """Archive all supported market pages and build strict event/label artifacts."""

    if end_date < start_date:
        raise ValueError("finalized-market end_date precedes start_date")
    mapping = dict(registry or temperature_series_registry())
    if not mapping:
        raise ValueError("finalized-market series registry is empty")
    output_root = Path(output_root)
    full_registry = temperature_series_registry()
    full_registry_complete = mapping == full_registry
    series_records = []
    by_ticker: dict[str, dict[str, object]] = {}
    ticker_lanes: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for series_ticker, lane in sorted(mapping.items()):
        record = archive_series(
            series_ticker=series_ticker,
            lane=lane,
            root=output_root,
            requester=requester,
            progress=progress,
        )
        series_records.append({
            key: record[key] for key in (
                "series_ticker", "location", "kind", "pagination_complete",
                "page_count", "market_count", "market_records_sha256",
                "manifest_path", "manifest_byte_count", "manifest_sha256",
            )
        })
        for market_record in record["markets"]:
            ticker = str(market_record["market"]["ticker"])
            prior = by_ticker.get(ticker)
            if prior is not None and (
                prior["settlement_semantic_sha256"]
                != market_record["settlement_semantic_sha256"]
            ):
                raise RuntimeError(f"market differs across series aliases: {ticker}")
            if prior is None:
                by_ticker[ticker] = dict(market_record)
            else:
                sources = prior["sources"] + market_record["sources"]
                prior["sources"] = sorted(
                    {tuple(sorted(source.items())) for source in sources},
                    key=str,
                )
                prior["sources"] = [dict(source) for source in prior["sources"]]
                prior["partition_divergences"] = list(
                    prior["partition_divergences"]
                ) + [
                    {**row, "cross_alias_series": series_ticker}
                    for row in _activity_divergences(
                        prior["market"], market_record["market"],
                    )
                ] + list(market_record["partition_divergences"])
            ticker_lanes[ticker].add(tuple(lane))
    grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = defaultdict(list)
    ignored = 0
    monthly_legacy: list[str] = []
    aliases_by_lane: dict[tuple[str, str], set[str]] = defaultdict(set)
    for series, lane in mapping.items():
        aliases_by_lane[tuple(lane)].add(series)
    for ticker, market_record in sorted(by_ticker.items()):
        market = market_record["market"]
        target = market_date(market)
        if target is None:
            if _is_legacy_monthly_ticker(ticker):
                monthly_legacy.append(ticker)
                continue
            raise RuntimeError(f"temperature market has no target date: {ticker}")
        target_value = date.fromisoformat(target)
        if not start_date <= target_value <= end_date:
            ignored += 1
            continue
        lanes = ticker_lanes[ticker]
        if len(lanes) != 1:
            raise RuntimeError(f"temperature market maps to multiple lanes: {ticker}")
        location, kind = next(iter(lanes))
        event_ticker = str(market.get("event_ticker", ""))
        if not event_ticker:
            raise RuntimeError(f"temperature market has no event ticker: {ticker}")
        if not any(
            event_ticker.startswith(series + "-")
            for series in aliases_by_lane[(location, kind)]
        ):
            raise RuntimeError(
                f"temperature event does not match its lane registry: {event_ticker}"
            )
        grouped[(location, kind, target, event_ticker)].append(market_record)
    # An event whose markets are ALL merely "closed" with empty results never
    # settled at all (observed KXLOWTBOS-26APR02, closed 2026-04 and still
    # unsettled four months later).  It carries no settlement truth, so it is
    # enumerated and excluded; any closed/finalized mixture still reaches
    # validate_event and fails closed there.
    unsettled_event_tickers: list[str] = []
    unsettled_market_count = 0
    settled_grouped: dict[tuple[str, str, str, str], list[dict[str, object]]] = {}
    for key, records in sorted(grouped.items()):
        states = {
            (
                str(record["market"].get("status", "")).lower(),
                str(record["market"].get("result", "")),
            )
            for record in records
        }
        if states == {("closed", "")}:
            unsettled_event_tickers.append(key[3])
            unsettled_market_count += len(records)
            continue
        settled_grouped[key] = records
    events = [
        validate_event(
            location=key[0], kind=key[1], target_date=key[2],
            event_ticker=key[3], market_records=records,
        )
        for key, records in sorted(settled_grouped.items())
    ]
    lane_groups: dict[tuple[str, str, str], list[dict[str, object]]] = defaultdict(list)
    for event in events:
        lane_groups[(
            str(event["location"]), str(event["kind"]), str(event["target_date"]),
        )].append(event)
    labels = [_lane_label(records) for _key, records in sorted(lane_groups.items())]
    conflicts = [record for record in labels if record["status"] == "conflict"]
    if conflicts:
        raise RuntimeError(
            f"finalized market labels conflict for {len(conflicts)} lane-dates"
        )
    events_path = output_root / "events.jsonl"
    labels_path = output_root / "labels.jsonl"
    _atomic_jsonl(events_path, events)
    _atomic_jsonl(labels_path, labels)
    manifest = {
        "schema_version": ARCHIVE_SCHEMA_VERSION,
        "policy": POLICY,
        "generated_at": _iso_z(datetime.now(UTC)),
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "series_registry": {
            series: {"location": lane[0], "kind": lane[1]}
            for series, lane in sorted(mapping.items())
        },
        "series": series_records,
        "series_count": len(series_records),
        "raw_market_count": len(by_ticker),
        "out_of_range_market_count": ignored,
        "monthly_legacy_market_count": len(monthly_legacy),
        "monthly_legacy_market_tickers": sorted(monthly_legacy),
        "unsettled_event_count": len(unsettled_event_tickers),
        "unsettled_event_tickers": sorted(unsettled_event_tickers),
        "unsettled_market_count": unsettled_market_count,
        "event_count": len(events),
        "exact_event_count": sum(
            event["exact_expiration_value_f"] is not None for event in events
        ),
        "scalar_settlement_event_count": sum(
            event["status"] == "finalized_scalar_settlement" for event in events
        ),
        "lane_date_count": len(labels),
        "exact_lane_date_count": sum(label["status"] == "exact" for label in labels),
        "partial_exact_lane_date_count": sum(
            label["status"] == "partial_exact" for label in labels
        ),
        "unavailable_lane_date_count": sum(
            label["status"] == "unavailable" for label in labels
        ),
        "events": {
            "path": str(events_path), "byte_count": events_path.stat().st_size,
            "sha256": _sha256_file(events_path),
        },
        "labels": {
            "path": str(labels_path), "byte_count": labels_path.stat().st_size,
            "sha256": _sha256_file(labels_path),
        },
        "complete_for_declared_registry": True,
        "full_registry_complete": full_registry_complete,
        "complete": full_registry_complete,
        "live_orders": False,
    }
    manifest_path = output_root / "manifest.json"
    _atomic_json(manifest_path, manifest)
    return manifest


def verify_finalized_market_archive(
    path: Path, *, require_full: bool = True,
) -> dict[str, object]:
    """Verify top-level immutable artifacts and every referenced raw page."""

    path = Path(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        manifest.get("schema_version") != ARCHIVE_SCHEMA_VERSION
        or manifest.get("policy") != POLICY
        or manifest.get("complete_for_declared_registry") is not True
        or manifest.get("live_orders") is not False
    ):
        raise RuntimeError(f"invalid finalized-market archive identity: {path}")
    if require_full and (
        manifest.get("full_registry_complete") is not True
        or manifest.get("complete") is not True
        or manifest.get("series_registry") != {
            series: {"location": lane[0], "kind": lane[1]}
            for series, lane in temperature_series_registry().items()
        }
    ):
        raise RuntimeError("finalized-market archive is a diagnostic series subset")
    for key in ("events", "labels"):
        record = manifest.get(key)
        target = Path(str(record.get("path"))) if isinstance(record, dict) else Path()
        if (
            not target.is_file()
            or target.stat().st_size != int(record.get("byte_count", -1))
            or _sha256_file(target) != record.get("sha256")
        ):
            raise RuntimeError(f"finalized-market {key} artifact differs: {target}")
    if len(manifest.get("series", ())) != int(manifest.get("series_count", -1)):
        raise RuntimeError("finalized-market series coverage differs")
    for series in manifest["series"]:
        series_path = Path(str(series["manifest_path"]))
        if (
            not series_path.is_file()
            or series_path.stat().st_size != int(series["manifest_byte_count"])
            or _sha256_file(series_path) != series["manifest_sha256"]
        ):
            raise RuntimeError(f"finalized-market series manifest differs: {series_path}")
        payload = json.loads(series_path.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != SERIES_SCHEMA_VERSION
            or payload.get("policy") != POLICY
            or payload.get("pagination_complete") is not True
            or payload.get("series_ticker") != series.get("series_ticker")
        ):
            raise RuntimeError(f"finalized-market series identity differs: {series_path}")
        for page in payload.get("pages", ()):
            body = Path(str(page["body_path"]))
            meta = Path(str(page["meta_path"]))
            if (
                not body.is_file()
                or body.stat().st_size != int(page["body_byte_count"])
                or _sha256_file(body) != page["body_sha256"]
                or not meta.is_file()
                or meta.stat().st_size != int(page["meta_byte_count"])
                or _sha256_file(meta) != page["meta_sha256"]
            ):
                raise RuntimeError(f"finalized-market raw page differs: {body}")
    return manifest


__all__ = [
    "ARCHIVE_SCHEMA_VERSION", "EVENT_SCHEMA_VERSION", "LABEL_SCHEMA_VERSION",
    "PAGE_SCHEMA_VERSION", "POLICY", "SERIES_SCHEMA_VERSION", "archive_series",
    "build_finalized_market_archive", "temperature_series_registry",
    "validate_event", "verify_finalized_market_archive",
]
