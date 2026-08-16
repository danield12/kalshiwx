"""Small, auditable probability baseline from NBM probabilistic guidance.

This module deliberately does not claim that raw NBM percentiles are a
calibrated trading model.  It turns the five published QMD temperature
percentiles into a discrete integer-temperature distribution that can be
forward-tested while the larger research models are rebuilt without leakage.

NBP encodes daily minima at 12 UTC and daily maxima at 00 UTC.  A 00 UTC
maximum belongs to the preceding target date.  That convention is documented
by NOAA's NBM text-product card and is kept explicit here rather than inferred
from a station's wall-clock date.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
import math
from typing import Iterable, Mapping, Sequence

from .profitability import bucket_hit


MODEL_ID = "noaa_nbm_qmd_percentiles_v1_uncalibrated"
QUANTILE_ELEMENTS: tuple[tuple[str, float], ...] = (
    ("TXNP1", 0.10),
    ("TXNP2", 0.25),
    ("TXNP5", 0.50),
    ("TXNP7", 0.75),
    ("TXNP9", 0.90),
)


def _utc(value: datetime, field: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True, slots=True)
class NbmExtremeForecast:
    """One station/date/lane distribution extracted from an NBP bulletin."""

    site: str
    station_id: str
    target_date: date
    kind: str
    initialized_at: datetime
    available_at: datetime
    quantiles_f: tuple[float, float, float, float, float]
    source_sha256: str = ""
    model_id: str = MODEL_ID

    def __post_init__(self) -> None:
        if self.kind not in {"high", "low"}:
            raise ValueError("kind must be 'high' or 'low'")
        object.__setattr__(self, "initialized_at", _utc(self.initialized_at, "initialized_at"))
        object.__setattr__(self, "available_at", _utc(self.available_at, "available_at"))
        if self.available_at < self.initialized_at:
            raise ValueError("available_at cannot precede initialized_at")
        _validate_quantiles(self.quantiles_f)

    @property
    def median_f(self) -> float:
        return self.quantiles_f[2]

    def pmf(
        self,
        *,
        spread_inflation: float = 1.25,
        samples: int = 4000,
        minimum_f: int = -40,
        maximum_f: int = 140,
    ) -> dict[int, float]:
        return quantiles_to_integer_pmf(
            self.quantiles_f,
            spread_inflation=spread_inflation,
            samples=samples,
            minimum_f=minimum_f,
            maximum_f=maximum_f,
        )


def _validate_quantiles(values: Sequence[float]) -> None:
    if len(values) != len(QUANTILE_ELEMENTS):
        raise ValueError("exactly five NBM percentiles are required")
    finite = tuple(float(value) for value in values)
    if not all(math.isfinite(value) for value in finite):
        raise ValueError("NBM percentiles must be finite")
    if any(right < left for left, right in zip(finite, finite[1:])):
        raise ValueError("crossing NBM percentiles are not a valid distribution")


def _target_from_valid_time(valid_at: datetime) -> tuple[date, str] | None:
    valid_at = _utc(valid_at, "valid_at")
    if valid_at.minute or valid_at.second or valid_at.microsecond:
        return None
    if valid_at.hour == 12:
        return valid_at.date(), "low"
    if valid_at.hour == 0:
        return valid_at.date() - timedelta(days=1), "high"
    return None


def forecasts_from_nbp_rows(
    rows: Iterable[Mapping[str, object]],
    *,
    captured_at: datetime,
    decision_time: datetime | None = None,
) -> list[NbmExtremeForecast]:
    """Group parsed NBP rows into complete daily high/low forecasts.

    ``captured_at`` is the local receipt time, not a reconstructed upstream
    timestamp.  When ``decision_time`` is supplied, both the bulletin's
    availability proxy and the local receipt must pass the cutoff.  This is the
    prospective anti-lookahead rule.
    """

    captured_at = _utc(captured_at, "captured_at")
    cutoff = None if decision_time is None else _utc(decision_time, "decision_time")
    wanted = {name: probability for name, probability in QUANTILE_ELEMENTS}
    grouped: dict[
        tuple[str, str, date, str, datetime, datetime, str],
        dict[str, float],
    ] = {}

    for row in rows:
        if str(row.get("product", "")).upper() != "NBP":
            continue
        element = str(row.get("element", "")).upper()
        if element not in wanted or bool(row.get("is_missing", False)):
            continue
        valid_at = row.get("valid_at")
        initialized_at = row.get("initialized_at")
        available_at = row.get("upstream_available_at") or row.get("available_at_proxy")
        numeric = row.get("numeric_value")
        if (
            not isinstance(valid_at, datetime)
            or not isinstance(initialized_at, datetime)
            or not isinstance(available_at, datetime)
            or numeric is None
        ):
            continue
        target = _target_from_valid_time(valid_at)
        if target is None:
            continue
        target_date, kind = target
        initialized_at = _utc(initialized_at, "initialized_at")
        available_at = _utc(available_at, "available_at")
        if cutoff is not None and (available_at > cutoff or captured_at > cutoff):
            continue
        key = (
            str(row.get("site", "")),
            str(row.get("station_id", "")),
            target_date,
            kind,
            initialized_at,
            available_at,
            str(row.get("source_sha256", "")),
        )
        grouped.setdefault(key, {})[element] = float(numeric)

    output: list[NbmExtremeForecast] = []
    element_order = tuple(name for name, _ in QUANTILE_ELEMENTS)
    for key, values in grouped.items():
        if any(element not in values for element in element_order):
            continue
        site, station_id, target_date, kind, initialized_at, available_at, checksum = key
        output.append(NbmExtremeForecast(
            site=site,
            station_id=station_id,
            target_date=target_date,
            kind=kind,
            initialized_at=initialized_at,
            available_at=available_at,
            quantiles_f=tuple(values[element] for element in element_order),  # type: ignore[arg-type]
            source_sha256=checksum,
        ))
    return sorted(
        output,
        key=lambda item: (item.target_date, item.site, item.kind, item.initialized_at),
    )


def _interpolate_quantile(
    probability: float,
    probabilities: Sequence[float],
    values: Sequence[float],
) -> float:
    index = bisect_right(probabilities, probability) - 1
    index = max(0, min(index, len(probabilities) - 2))
    left_p, right_p = probabilities[index], probabilities[index + 1]
    weight = (probability - left_p) / (right_p - left_p)
    return values[index] + weight * (values[index + 1] - values[index])


def quantiles_to_integer_pmf(
    quantiles_f: Sequence[float],
    *,
    spread_inflation: float = 1.25,
    samples: int = 4000,
    minimum_f: int = -40,
    maximum_f: int = 140,
) -> dict[int, float]:
    """Convert five NBM percentiles to a deterministic integer PMF.

    The inverse CDF is piecewise linear.  The unobserved 0.1% and 99.9% tails
    are extrapolated from the distance between the median and the 10th/90th
    percentile.  ``spread_inflation`` defaults above one because this baseline
    has not yet been calibrated on resolved Kalshi labels.
    """

    _validate_quantiles(quantiles_f)
    if spread_inflation < 1.0:
        raise ValueError("an unvalidated forecast may not shrink NBM spread")
    if samples < 100:
        raise ValueError("at least 100 deterministic samples are required")
    if minimum_f >= maximum_f:
        raise ValueError("temperature grid is invalid")

    q10, q25, q50, q75, q90 = (float(value) for value in quantiles_f)
    core = tuple(q50 + spread_inflation * (value - q50) for value in (q10, q25, q50, q75, q90))
    lower_extension = max(1.0, 1.41 * max(1.0, q50 - q10) * spread_inflation)
    upper_extension = max(1.0, 1.41 * max(1.0, q90 - q50) * spread_inflation)
    anchors_p = (0.001, 0.10, 0.25, 0.50, 0.75, 0.90, 0.999)
    anchors_v = (core[0] - lower_extension, *core, core[-1] + upper_extension)

    counts = {temperature: 0 for temperature in range(minimum_f, maximum_f + 1)}
    for index in range(samples):
        probability = (index + 0.5) / samples
        continuous = _interpolate_quantile(probability, anchors_p, anchors_v)
        temperature = math.floor(continuous + 0.5)
        temperature = min(maximum_f, max(minimum_f, temperature))
        counts[temperature] += 1
    return {
        temperature: count / samples
        for temperature, count in counts.items()
        if count
    }


def contract_probability(market: Mapping[str, object], pmf: Mapping[int, float]) -> float:
    """Return YES probability for one supported Kalshi temperature bucket."""

    probability = 0.0
    for temperature, mass in pmf.items():
        hit = bucket_hit(dict(market), float(temperature))
        if hit is None:
            raise ValueError("unsupported market strike definition")
        if hit:
            probability += float(mass)
    return min(1.0, max(0.0, probability))


__all__ = [
    "MODEL_ID",
    "NbmExtremeForecast",
    "QUANTILE_ELEMENTS",
    "contract_probability",
    "forecasts_from_nbp_rows",
    "quantiles_to_integer_pmf",
]
