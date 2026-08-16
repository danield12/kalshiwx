"""Fixed UTC model/observation configurations requested for KalshiWx."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone


@dataclass(frozen=True)
class Cycle:
    model: str
    initialized_at: datetime


@dataclass(frozen=True)
class Bundle:
    kind: str
    cycles: tuple[Cycle, ...]
    observation_start: datetime
    observation_end: datetime


# Primary-only cycle policy.  Keep ``bundle_for`` unchanged: existing compact
# artifacts were built with that legacy contract and must remain identifiable.
PRIMARY_BUNDLE_POLICY_VERSION = "primary_causal_cycles_v1"
PRIMARY_MODEL_CYCLE_POLICY = {
    "version": PRIMARY_BUNDLE_POLICY_VERSION,
    "high": ["gfs:06Z", "rap:09Z", "hrrr:06Z"],
    "low": ["gfs:prior-18Z", "rap:prior-21Z", "hrrr:prior-18Z"],
    "decision_cutoffs_utc": {"high": "14:00Z", "low": "02:00Z"},
    "availability_rule": (
        "use only the frozen earlier cycles; model initialization is not "
        "receipt-time evidence and HRRR 12Z/00Z archive files were observed "
        "after the decision cutoffs"
    ),
    "prospective_exception": "newer cycle requires ingested_at<=decision_cutoff",
}


def bundle_for(target_date: date, kind: str) -> Bundle:
    midnight = datetime.combine(target_date, time(), timezone.utc)
    if kind == "high":
        return Bundle(
            "high",
            (Cycle("gfs", midnight + timedelta(hours=6)), Cycle("rap", midnight + timedelta(hours=9)), Cycle("hrrr", midnight + timedelta(hours=12))),
            midnight + timedelta(hours=6),
            midnight + timedelta(hours=13),
        )
    if kind == "low":
        prior_midnight = midnight - timedelta(days=1)
        return Bundle(
            "low",
            (
                Cycle("gfs", prior_midnight + timedelta(hours=18)),
                Cycle("rap", prior_midnight + timedelta(hours=21)),
                Cycle("hrrr", midnight),
            ),
            prior_midnight + timedelta(hours=18),
            midnight + timedelta(hours=1),
        )
    raise ValueError("bundle kind must be 'high' or 'low'")


def primary_bundle_for(target_date: date, kind: str) -> Bundle:
    """Return the frozen, cutoff-conservative cycles for primary training."""

    midnight = datetime.combine(target_date, time(), timezone.utc)
    prior_midnight = midnight - timedelta(days=1)
    if kind == "high":
        return Bundle(
            "high",
            (
                Cycle("gfs", midnight + timedelta(hours=6)),
                Cycle("rap", midnight + timedelta(hours=9)),
                Cycle("hrrr", midnight + timedelta(hours=6)),
            ),
            midnight + timedelta(hours=6),
            midnight + timedelta(hours=13),
        )
    if kind == "low":
        return Bundle(
            "low",
            (
                Cycle("gfs", prior_midnight + timedelta(hours=18)),
                Cycle("rap", prior_midnight + timedelta(hours=21)),
                Cycle("hrrr", prior_midnight + timedelta(hours=18)),
            ),
            prior_midnight + timedelta(hours=18),
            midnight + timedelta(hours=1),
        )
    raise ValueError("primary bundle kind must be 'high' or 'low'")
