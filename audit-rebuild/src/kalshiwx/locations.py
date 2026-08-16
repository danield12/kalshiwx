"""Kalshi NWS daily-temperature settlement locations.

Coordinates are from NOAA Aviation Weather Center station metadata.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CliSource:
    station_id: str
    start_date: str | None = None
    end_date: str | None = None


@dataclass(frozen=True)
class Location:
    slug: str
    city: str
    station_id: str
    cli_code: str
    wfo: str
    state: str
    latitude: float
    longitude: float
    elevation_m: float
    timezone: str
    cli_sources: tuple[CliSource, ...] = ()
    bufkit_station_id: str | None = None
    market_title_aliases: tuple[str, ...] = ()
    high_series_tickers: tuple[str, ...] = ()
    low_series_tickers: tuple[str, ...] = ()

    @property
    def iem_station(self) -> str:
        return self.station_id.removeprefix("K")

    @property
    def iem_network(self) -> str:
        return f"{self.state}_ASOS"

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def cli_history(self) -> tuple[CliSource, ...]:
        return self.cli_sources or (CliSource(self.station_id),)

    @property
    def bufkit_station(self) -> str:
        return self.bufkit_station_id or self.station_id


_LOCATIONS = (
    Location(
        "atlanta", "Atlanta", "KATL", "ATL", "FFC", "GA",
        33.62972, -84.44223, 309, "America/New_York",
        market_title_aliases=("Atlanta",),
        high_series_tickers=("KXHIGHTATL",),
        low_series_tickers=("KXLOWTATL",),
    ),
    Location(
        "austin", "Austin", "KAUS", "AUS", "EWX", "TX",
        30.18310, -97.68063, 148, "America/Chicago",
        market_title_aliases=("Austin",),
        high_series_tickers=("KXHIGHAUS", "HIGHAUS"),
        low_series_tickers=("KXLOWTAUS", "KXLOWAUS"),
    ),
    Location(
        "boston", "Boston", "KBOS", "BOS", "BOX", "MA",
        42.36057, -71.00974, 4, "America/New_York",
        market_title_aliases=("Boston",),
        high_series_tickers=("KXHIGHTBOS",),
        low_series_tickers=("KXLOWTBOS",),
    ),
    Location(
        "chicago", "Chicago", "KMDW", "MDW", "LOT", "IL",
        41.78412, -87.75515, 186, "America/Chicago",
        market_title_aliases=("Chicago",),
        high_series_tickers=("KXHIGHCHI", "HIGHCHI"),
        low_series_tickers=("KXLOWTCHI", "KXLOWCHI"),
    ),
    Location(
        "dallas", "Dallas", "KDFW", "DFW", "FWD", "TX",
        32.89744, -97.02195, 168, "America/Chicago",
        market_title_aliases=("Dallas",),
        high_series_tickers=("KXHIGHTDAL",),
        low_series_tickers=("KXLOWTDAL",),
    ),
    Location(
        "dc", "Washington, DC", "KDCA", "DCA", "LWX", "VA",
        38.84720, -77.03453, 4, "America/New_York",
        market_title_aliases=("Washington DC", "DC"),
        high_series_tickers=("KXHIGHTDC",),
        low_series_tickers=("KXLOWTDC",),
    ),
    Location(
        "denver", "Denver", "KDEN", "DEN", "BOU", "CO",
        39.84657, -104.65623, 1656, "America/Denver",
        market_title_aliases=("Denver",),
        high_series_tickers=("KXHIGHDEN", "KXDENHIGH", "KXHIGHTEMPDEN"),
        low_series_tickers=("KXLOWTDEN", "KXLOWDEN"),
    ),
    Location(
        "houston", "Houston", "KHOU", "HOU", "HGX", "TX",
        29.64582, -95.28214, 13, "America/Chicago",
        market_title_aliases=("Houston", "Houston Hobby"),
        high_series_tickers=(
            "KXHIGHTHOU", "KXHOBBYTEMP", "KXHIGHHOU", "KXHIGHOU", "KXHOUHIGH",
        ),
        low_series_tickers=("KXLOWTHOU",),
    ),
    Location(
        "las-vegas", "Las Vegas", "KLAS", "LAS", "VEF", "NV",
        36.07188, -115.16343, 662, "America/Los_Angeles",
        market_title_aliases=("Las Vegas",),
        high_series_tickers=("KXHIGHTLV",),
        low_series_tickers=("KXLOWTLV",),
    ),
    Location(
        "los-angeles", "Los Angeles", "KLAX", "LAX", "LOX", "CA",
        33.93817, -118.38660, 30, "America/Los_Angeles",
        market_title_aliases=("Los Angeles", "LA"),
        high_series_tickers=("KXHIGHLAX",),
        low_series_tickers=("KXLOWTLAX", "KXLOWLAX"),
    ),
    Location(
        "miami", "Miami", "KMIA", "MIA", "MFL", "FL",
        25.78806, -80.31692, 1, "America/New_York",
        market_title_aliases=("Miami",),
        high_series_tickers=("KXHIGHMIA", "HIGHMIA"),
        low_series_tickers=("KXLOWTMIA", "KXLOWMIA"),
    ),
    Location(
        "minneapolis", "Minneapolis", "KMSP", "MSP", "MPX", "MN",
        44.88523, -93.23132, 255, "America/Chicago",
        market_title_aliases=("Minneapolis", "Minnesota"),
        high_series_tickers=("KXHIGHTMIN",),
        low_series_tickers=("KXLOWTMIN",),
    ),
    Location(
        "new-orleans", "New Orleans", "KMSY", "MSY", "LIX", "LA",
        29.99739, -90.27773, 0, "America/Chicago",
        (
            CliSource("KNEW", end_date="2022-09-30"),
            CliSource("KMSY", start_date="2022-10-01"),
        ),
        market_title_aliases=("New Orleans", "NOLA"),
        high_series_tickers=("KXHIGHTNOLA",),
        low_series_tickers=("KXLOWTNOLA",),
    ),
    Location(
        "new-york", "New York City", "KNYC", "NYC", "OKX", "NY",
        40.77900, -73.96920, 33, "America/New_York",
        bufkit_station_id="KLGA",
        market_title_aliases=("New York City", "New York", "NYC"),
        high_series_tickers=("KXHIGHNY", "HIGHNY"),
        low_series_tickers=("KXLOWTNYC", "KXLOWNY", "KXLOWNYC", "KXMINNYC", "MINNYC"),
    ),
    Location(
        "oklahoma-city", "Oklahoma City", "KOKC", "OKC", "OUN", "OK",
        35.38430, -97.60033, 391, "America/Chicago",
        market_title_aliases=("Oklahoma City", "OKC"),
        high_series_tickers=("KXHIGHTOKC",),
        low_series_tickers=("KXLOWTOKC",),
    ),
    Location(
        "philadelphia", "Philadelphia", "KPHL", "PHL", "PHI", "PA",
        39.87328, -75.22682, 2, "America/New_York",
        market_title_aliases=("Philadelphia",),
        high_series_tickers=("KXHIGHPHIL", "KXPHILHIGH"),
        low_series_tickers=("KXLOWTPHIL", "KXLOWPHIL"),
    ),
    Location(
        "phoenix", "Phoenix", "KPHX", "PHX", "PSR", "AZ",
        33.42779, -112.00366, 338, "America/Phoenix",
        market_title_aliases=("Phoenix",),
        high_series_tickers=("KXHIGHTPHX",),
        low_series_tickers=("KXLOWTPHX",),
    ),
    Location(
        "san-antonio", "San Antonio", "KSAT", "SAT", "EWX", "TX",
        29.54429, -98.48394, 246, "America/Chicago",
        market_title_aliases=("San Antonio", "SATX"),
        high_series_tickers=("KXHIGHTSATX",),
        low_series_tickers=("KXLOWTSATX",),
    ),
    Location(
        "san-francisco", "San Francisco", "KSFO", "SFO", "MTR", "CA",
        37.61961, -122.36561, 2, "America/Los_Angeles",
        market_title_aliases=("San Francisco",),
        high_series_tickers=("KXHIGHTSFO",),
        low_series_tickers=("KXLOWTSFO",),
    ),
    Location(
        "seattle", "Seattle", "KSEA", "SEA", "SEW", "WA",
        47.44467, -122.31442, 115, "America/Los_Angeles",
        market_title_aliases=("Seattle",),
        high_series_tickers=("KXHIGHTSEA",),
        low_series_tickers=("KXLOWTSEA",),
    ),
)

LOCATIONS = {location.slug: location for location in _LOCATIONS}
# Kalshi/NWS daily-temperature contracts use a fixed local-standard-time day.
# These reviewed offsets are data-contract fields, not runtime tzdata lookups.
STANDARD_UTC_OFFSET_HOURS = {
    "atlanta": -5, "austin": -6, "boston": -5, "chicago": -6,
    "dallas": -6, "dc": -5, "denver": -7, "houston": -6,
    "las-vegas": -8, "los-angeles": -8, "miami": -5,
    "minneapolis": -6, "new-orleans": -6, "new-york": -5,
    "oklahoma-city": -6, "philadelphia": -5, "phoenix": -7,
    "san-antonio": -6, "san-francisco": -8, "seattle": -8,
}
if set(STANDARD_UTC_OFFSET_HOURS) != set(LOCATIONS):  # pragma: no cover
    raise RuntimeError("fixed-standard-time offset registry differs from locations")
BY_CLI_CODE = {location.cli_code: location for location in _LOCATIONS}
BY_SERIES_TICKER = {
    ticker: (location, kind)
    for location in _LOCATIONS
    for kind, tickers in (
        ("high", location.high_series_tickers),
        ("low", location.low_series_tickers),
    )
    for ticker in tickers
}


def get_location(value: str) -> Location:
    normalized = value.lower().replace("_", "-")
    if normalized in LOCATIONS:
        return LOCATIONS[normalized]
    for location in _LOCATIONS:
        if value.upper() in {location.station_id, location.cli_code}:
            return location
    choices = ", ".join(LOCATIONS)
    raise ValueError(f"unknown location {value!r}; choose one of: {choices}")
