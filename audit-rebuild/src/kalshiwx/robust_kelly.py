"""Uncertainty-aware Kelly sizing for the paper-only execution boundary.

Raw Kelly is log-optimal only when the supplied probability is the true
probability.  A forecast probability is an estimate, so this module keeps raw
Kelly as a diagnostic and computes the deployable fraction from a lower
confidence bound supported by strictly prior calibration observations.

The calibration contract deliberately uses independent target dates rather
than individual thresholds: contracts in one weather event are strongly
dependent and must not be counted as independent trials.  A one-sided 95%
Wilson score bound is fixed before any forward evaluation.  Full Kelly at the
worst probability in that confidence set is the maximum robust Kelly fraction
under this policy; there is no sample-selected fractional-Kelly multiplier.

References:
* Kelly (1956), doi:10.1002/j.1538-7305.1956.tb03809.x
* Wilson (1927), doi:10.1080/01621459.1927.10502953
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import re
from typing import Any, Mapping


ZERO = Decimal("0")
ONE = Decimal("1")
ONE_SIDED_95_Z = Decimal("1.6448536269514722")
CALIBRATION_SCHEMA = "prequential_binomial_calibration_v1"
CALIBRATION_UNIT = "independent_target_date"
MIN_CALIBRATION_SAMPLE_SIZE = 100
MIN_CALIBRATION_WINDOW_DAYS = 60
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class CalibrationError(ValueError):
    """Raised when purported calibration evidence is not auditable."""


def _decimal(value: Any, field: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except Exception as exc:  # Decimal raises several input-specific errors.
        raise CalibrationError(f"{field} must be a decimal number") from exc
    if not result.is_finite():
        raise CalibrationError(f"{field} must be finite")
    return result


def _timestamp(value: Any, field: str) -> datetime:
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise CalibrationError(f"{field} must be an ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise CalibrationError(f"{field} must include a timezone")
    return parsed.astimezone(timezone.utc)


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool):
        raise CalibrationError(f"{field} must be an integer")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise CalibrationError(f"{field} must be an integer") from exc
    if str(value).strip() not in {str(parsed), f"{parsed}.0"}:
        raise CalibrationError(f"{field} must be an integer")
    return parsed


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True, slots=True)
class CalibrationEvidence:
    """Prequential reliability evidence for one forecast-probability bin."""

    schema_version: str
    model_version: str
    as_of: datetime
    window_start: datetime
    window_end: datetime
    source_sha256: str
    unit: str
    sample_size: int
    positive_count: int
    probability_bin_lower: Decimal
    probability_bin_upper: Decimal

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "CalibrationEvidence":
        required = {
            "schema_version",
            "model_version",
            "as_of",
            "window_start",
            "window_end",
            "source_sha256",
            "unit",
            "sample_size",
            "positive_count",
            "probability_bin_lower",
            "probability_bin_upper",
        }
        missing = sorted(required - set(raw))
        unknown = sorted(set(raw) - required)
        if missing:
            raise CalibrationError(
                f"calibration evidence missing field(s): {', '.join(missing)}"
            )
        if unknown:
            raise CalibrationError(
                f"calibration evidence has unknown field(s): {', '.join(unknown)}"
            )
        sample_size = _integer(raw["sample_size"], "calibration.sample_size")
        positive_count = _integer(raw["positive_count"], "calibration.positive_count")
        if sample_size < 0:
            raise CalibrationError("calibration.sample_size cannot be negative")
        if not 0 <= positive_count <= sample_size:
            raise CalibrationError(
                "calibration.positive_count must be between zero and sample_size"
            )
        lower = _decimal(raw["probability_bin_lower"], "calibration.probability_bin_lower")
        upper = _decimal(raw["probability_bin_upper"], "calibration.probability_bin_upper")
        if not ZERO <= lower <= upper <= ONE:
            raise CalibrationError("calibration probability bin must be within [0, 1]")
        source_sha256 = str(raw["source_sha256"]).strip().lower()
        if _SHA256.fullmatch(source_sha256) is None:
            raise CalibrationError("calibration.source_sha256 must be 64 lowercase hex characters")
        as_of = _timestamp(raw["as_of"], "calibration.as_of")
        window_start = _timestamp(raw["window_start"], "calibration.window_start")
        window_end = _timestamp(raw["window_end"], "calibration.window_end")
        if window_end < window_start:
            raise CalibrationError("calibration window_end cannot precede window_start")
        if window_end > as_of:
            raise CalibrationError("calibration window_end cannot follow as_of")
        return cls(
            schema_version=str(raw["schema_version"]).strip(),
            model_version=str(raw["model_version"]).strip(),
            as_of=as_of,
            window_start=window_start,
            window_end=window_end,
            source_sha256=source_sha256,
            unit=str(raw["unit"]).strip(),
            sample_size=sample_size,
            positive_count=positive_count,
            probability_bin_lower=lower,
            probability_bin_upper=upper,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "model_version": self.model_version,
            "as_of": _iso(self.as_of),
            "window_start": _iso(self.window_start),
            "window_end": _iso(self.window_end),
            "source_sha256": self.source_sha256,
            "unit": self.unit,
            "sample_size": self.sample_size,
            "positive_count": self.positive_count,
            "probability_bin_lower": format(self.probability_bin_lower, "f"),
            "probability_bin_upper": format(self.probability_bin_upper, "f"),
        }


def wilson_lower_bound(
    positive_count: int,
    sample_size: int,
    *,
    z_score: Decimal = ONE_SIDED_95_Z,
) -> Decimal:
    """Return the one-sided Wilson score lower bound for a binomial rate."""

    if sample_size <= 0:
        return ZERO
    if not 0 <= positive_count <= sample_size:
        raise ValueError("positive_count must be between zero and sample_size")
    z = Decimal(z_score)
    if z < ONE_SIDED_95_Z:
        raise ValueError("z_score cannot be more aggressive than one-sided 95%")
    with localcontext() as context:
        context.prec = 50
        n = Decimal(sample_size)
        observed = Decimal(positive_count) / n
        z_squared = z * z
        denominator = ONE + z_squared / n
        center = observed + z_squared / (Decimal(2) * n)
        variance = observed * (ONE - observed) / n + z_squared / (Decimal(4) * n * n)
        margin = z * variance.sqrt()
        return max(ZERO, (center - margin) / denominator)


def full_kelly_fraction(probability: Decimal, all_in_cost: Decimal) -> Decimal:
    """Binary Kelly fraction when a winning contract pays one dollar."""

    probability = Decimal(probability)
    all_in_cost = Decimal(all_in_cost)
    if not ZERO <= probability <= ONE:
        raise ValueError("probability must be in [0, 1]")
    if all_in_cost >= ONE:
        return ZERO
    if all_in_cost < ZERO:
        raise ValueError("all_in_cost cannot be negative")
    return max(ZERO, (probability - all_in_cost) / (ONE - all_in_cost))


@dataclass(frozen=True, slots=True)
class RobustKellyAssessment:
    calibration_status: str
    raw_probability: Decimal
    calibrated_rate: Decimal
    probability_lower_bound: Decimal
    raw_net_edge: Decimal
    lower_bound_net_edge: Decimal
    raw_full_kelly_fraction: Decimal
    robust_kelly_fraction: Decimal
    evidence: CalibrationEvidence | None

    @property
    def statistically_supported(self) -> bool:
        return (
            self.calibration_status == "supported"
            and self.lower_bound_net_edge > ZERO
            and self.robust_kelly_fraction > ZERO
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": "wilson_lower_bound_full_kelly_v1",
            "confidence": "one_sided_0.95",
            "z_score": format(ONE_SIDED_95_Z, "f"),
            "calibration_status": self.calibration_status,
            "raw_probability": format(self.raw_probability, "f"),
            "calibrated_rate": format(self.calibrated_rate, "f"),
            "probability_lower_bound": format(self.probability_lower_bound, "f"),
            "raw_net_edge": format(self.raw_net_edge, "f"),
            "lower_bound_net_edge": format(self.lower_bound_net_edge, "f"),
            "raw_full_kelly_fraction": format(self.raw_full_kelly_fraction, "f"),
            "robust_kelly_fraction": format(self.robust_kelly_fraction, "f"),
            "calibration_evidence": self.evidence.to_dict() if self.evidence else None,
        }


def assess_robust_kelly(
    *,
    raw_probability: Decimal,
    all_in_cost: Decimal,
    model_version: str,
    observed_at: datetime,
    evidence: CalibrationEvidence | None,
) -> RobustKellyAssessment:
    """Compute raw and maximum statistically supported robust Kelly fractions."""

    probability = Decimal(raw_probability)
    cost = Decimal(all_in_cost)
    raw_edge = probability - cost
    raw_kelly = full_kelly_fraction(probability, cost)
    status = "supported"
    calibrated_rate = ZERO
    lower = ZERO

    if evidence is None:
        status = "calibration_evidence_missing"
    elif evidence.sample_size == 0:
        status = "no_calibration_sample"
    elif evidence.schema_version != CALIBRATION_SCHEMA:
        status = "calibration_schema_unsupported"
    elif evidence.unit != CALIBRATION_UNIT:
        status = "calibration_unit_not_independent_target_date"
    elif evidence.model_version != model_version:
        status = "calibration_model_mismatch"
    elif evidence.as_of >= observed_at.astimezone(timezone.utc):
        status = "calibration_not_strictly_prior"
    elif evidence.window_end >= observed_at.astimezone(timezone.utc):
        status = "calibration_window_not_strictly_prior"
    elif evidence.sample_size < MIN_CALIBRATION_SAMPLE_SIZE:
        status = "calibration_sample_below_100_independent_target_dates"
    elif (
        evidence.window_end - evidence.window_start
    ).total_seconds() < MIN_CALIBRATION_WINDOW_DAYS * 24 * 60 * 60:
        status = "calibration_window_below_60_days"
    elif not (
        evidence.probability_bin_lower
        <= probability
        <= evidence.probability_bin_upper
    ):
        status = "probability_outside_calibration_bin"
    else:
        calibrated_rate = Decimal(evidence.positive_count) / Decimal(evidence.sample_size)
        lower = wilson_lower_bound(evidence.positive_count, evidence.sample_size)

    lower_edge = lower - cost
    robust_kelly = full_kelly_fraction(lower, cost) if status == "supported" else ZERO
    return RobustKellyAssessment(
        calibration_status=status,
        raw_probability=probability,
        calibrated_rate=calibrated_rate,
        probability_lower_bound=lower,
        raw_net_edge=raw_edge,
        lower_bound_net_edge=lower_edge,
        raw_full_kelly_fraction=raw_kelly,
        robust_kelly_fraction=robust_kelly,
        evidence=evidence,
    )


__all__ = [
    "CALIBRATION_SCHEMA",
    "CALIBRATION_UNIT",
    "CalibrationError",
    "CalibrationEvidence",
    "ONE_SIDED_95_Z",
    "MIN_CALIBRATION_SAMPLE_SIZE",
    "MIN_CALIBRATION_WINDOW_DAYS",
    "RobustKellyAssessment",
    "assess_robust_kelly",
    "full_kelly_fraction",
    "wilson_lower_bound",
]
