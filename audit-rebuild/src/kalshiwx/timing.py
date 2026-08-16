"""Forecast-lane and settlement-time helpers.

Chicago's CLIMDW daily temperature period uses the fixed local-standard-time
boundary represented by 06Z. These helpers intentionally do not use the
America/Chicago daylight-saving offset.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone


def chicago_settlement_window(target_date: date) -> tuple[datetime, datetime]:
    midnight = datetime.combine(target_date, time(), timezone.utc)
    start = midnight + timedelta(hours=6)
    return start, start + timedelta(days=1)


def chicago_research_timeline(target_date: date, kind: str) -> tuple[datetime, datetime]:
    settlement_start, settlement_end = chicago_settlement_window(target_date)
    if kind == "high":
        return settlement_start, settlement_end
    if kind == "low":
        return settlement_start - timedelta(hours=12), settlement_end
    raise ValueError("kind must be 'high' or 'low'")


def chicago_decision_time(target_date: date, kind: str) -> datetime:
    midnight = datetime.combine(target_date, time(), timezone.utc)
    if kind == "high":
        return midnight + timedelta(hours=14)
    if kind == "low":
        return midnight + timedelta(hours=2)
    raise ValueError("kind must be 'high' or 'low'")


def hourly_index(valid_at: datetime, timeline_start: datetime, length: int) -> int | None:
    hours = (valid_at - timeline_start).total_seconds() / 3600.0
    rounded = round(hours)
    if abs(hours - rounded) > 1e-6 or not 0 <= rounded < length:
        return None
    return int(rounded)
