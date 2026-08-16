"""Public Kalshi series discovery for supported daily-temperature markets.

Kalshi moved the domestic daily-temperature series settlement URL from an NWS
CLI URL (which encoded the station in its query string) to ``weather.com`` in
August 2026.  Series identity therefore comes from an explicit, reviewed ticker
registry.  The old CLI-URL path remains as a title-validated fallback for
historical catalogs, but it is never sufficient by itself.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Iterable
from urllib.parse import parse_qs, urlencode, urlparse
import urllib.request

from .locations import BY_CLI_CODE, BY_SERIES_TICKER, LOCATIONS, Location

API = "https://external-api.kalshi.com/trade-api/v2"


@dataclass(frozen=True)
class SeriesCatalogIssue:
    ticker: str
    title: str
    reason: str


class SeriesCatalogError(ValueError):
    """A supported-looking series could not be identified safely."""

    def __init__(self, issues: Iterable[SeriesCatalogIssue]):
        self.issues = tuple(issues)
        details = "; ".join(
            f"{issue.ticker or '<missing ticker>'}: {issue.reason} ({issue.title!r})"
            for issue in self.issues
        )
        super().__init__(f"unsafe Kalshi temperature-series catalog: {details}")


def discover_temperature_series(
    *,
    strict: bool = True,
    include_legacy: bool = False,
    opener=urllib.request.urlopen,
) -> list[dict]:
    query = urlencode({"category": "Climate and Weather", "include_product_metadata": "true", "limit": 1000})
    request = urllib.request.Request(f"{API}/series?{query}", headers={"User-Agent": "kalshiwx/0.1"})
    with opener(request, timeout=30) as response:
        series = json.load(response)["series"]
    return parse_temperature_series_catalog(
        series, strict=strict, include_legacy=include_legacy,
    )


def parse_temperature_series_catalog(
    series: Iterable[dict],
    *,
    strict: bool = True,
    include_legacy: bool = False,
) -> list[dict]:
    """Identify supported series and fail closed on unknown supported-city rows.

    International, hourly, monthly, and other unrelated climate series are
    intentionally ignored.  A daily high/low row naming one of our supported
    cities is an error when its exact ticker is unknown and no consistent
    legacy CLI URL is available.  This makes a future ticker migration visible
    instead of silently deleting a city from the catalog.
    """

    results = []
    issues: list[SeriesCatalogIssue] = []
    for item in series:
        title = str(item.get("title") or "")
        ticker = str(item.get("ticker", "")).upper()
        registered = BY_SERIES_TICKER.get(ticker)
        if not _is_daily_extreme(title, ticker):
            if registered:
                issues.append(SeriesCatalogIssue(
                    ticker, title,
                    "registered ticker title is not an unambiguous daily temperature extreme",
                ))
            continue
        kind = _temperature_kind(title)
        title_locations = _locations_from_title(title)

        if registered:
            location, expected_kind = registered
            if kind != expected_kind:
                issues.append(SeriesCatalogIssue(
                    ticker, title,
                    f"title says {kind or 'ambiguous'} but registry says {expected_kind}",
                ))
                continue
            if location not in title_locations:
                issues.append(SeriesCatalogIssue(
                    ticker, title,
                    f"title does not name registered location {location.slug}",
                ))
                continue
            tickers = (
                location.high_series_tickers if kind == "high"
                else location.low_series_tickers
            )
            alias_status = "current" if ticker == tickers[0] else "legacy"
            results.append(_series_row(
                item, location, kind, "ticker_registry", alias_status,
            ))
            continue

        # Historical catalogs used a CLI settlement URL.  Require the title to
        # independently agree with that location; the URL alone is not enough.
        cli_code = _cli_code(item.get("settlement_sources") or [])
        location = BY_CLI_CODE.get(cli_code or "")
        if location and kind and title_locations == (location,):
            results.append(_series_row(
                item, location, kind, "legacy_cli_url_and_title", "legacy",
            ))
            continue

        if title_locations:
            expected = ",".join(value.slug for value in title_locations)
            source_note = f"; CLI URL resolved to {location.slug}" if location else ""
            issues.append(SeriesCatalogIssue(
                ticker, title,
                f"unregistered ticker for supported title location(s) {expected}{source_note}",
            ))

    if issues and strict:
        raise SeriesCatalogError(issues)
    if not include_legacy:
        current_groups = {
            (row["location"], row["kind"])
            for row in results
            if row["alias_status"] == "current"
        }
        results = [
            row for row in results
            if row["alias_status"] == "current"
            or (row["location"], row["kind"]) not in current_groups
        ]
    return sorted(results, key=lambda row: (row["location"], row["kind"], row["series_ticker"]))


def _series_row(
    item: dict,
    location: Location,
    kind: str,
    identity_source: str,
    alias_status: str,
) -> dict:
    return {
        "series_ticker": str(item["ticker"]).upper(),
        "title": item.get("title", ""),
        "kind": kind,
        "location": location.slug,
        "station_id": location.station_id,
        "cli_product": f"CLI{location.cli_code}",
        "identity_source": identity_source,
        "alias_status": alias_status,
        "settlement_sources": item.get("settlement_sources", []),
        "last_updated_ts": item.get("last_updated_ts", item.get("last_updated")),
    }


def _is_daily_extreme(title: str, ticker: str) -> bool:
    if re.search(r"hourly|monthly|annual|holiday|cities", title, re.I):
        return False
    return _temperature_kind(title) is not None and bool(
        re.search(r"\btemp(?:erature)?\b", title, re.I)
    )


def _temperature_kind(title: str) -> str | None:
    high = bool(re.search(r"\b(high|highest|maximum|max)\b", title, re.I))
    low = bool(re.search(r"\b(low|lowest|minimum|min)\b", title, re.I))
    if high == low:
        return None
    return "high" if high else "low"


def _normalized_words(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def _title_matches_location(title: str, location: Location) -> bool:
    padded_title = f" {_normalized_words(title)} "
    aliases = location.market_title_aliases or (location.city,)
    return any(f" {_normalized_words(alias)} " in padded_title for alias in aliases)


def _locations_from_title(title: str) -> tuple[Location, ...]:
    return tuple(
        location
        for location in LOCATIONS.values()
        if _title_matches_location(title, location)
    )


def _cli_code(sources: list[dict]) -> str | None:
    for source in sources:
        if not isinstance(source, dict) or not isinstance(source.get("url"), str):
            continue
        parsed = urlparse(source["url"])
        query = parse_qs(parsed.query)
        if query.get("product", [""])[0].upper() == "CLI":
            code = query.get("issuedby", [""])[0].upper()
            return code
    return None
