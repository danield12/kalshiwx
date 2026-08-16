"""Continuous read-only orchestration for the prospective paper wallet.

The runner polls public GET endpoints, invokes the fixed-time scanner once per
lane, and settles simulated fills from finalized Kalshi results.  It contains
no authenticated client and no live-order operation.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
import fcntl
import json
import os
from pathlib import Path
import time
from typing import Callable, Mapping
from urllib.request import urlopen

from .locations import LOCATIONS
from .paper_engine import PaperLedger
from .public_scanner import atomic_write_scan, fetch_market, scan_public_markets
from .twc_settlements import capture_twc_primary


# The transition is exchange metadata, not a TWC API field.  Keep it next to
# the runner policy without importing the audit module (and its SQLite path).
TWC_LABEL_START = date(2026, 8, 14)
STATE_VERSION = "kalshiwx_paper_runner_v1"


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("runner time must be timezone-aware")
    return value.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return _utc(value).isoformat().replace("+00:00", "Z")


def scheduled_lane(now: datetime, *, window_minutes: int = 10) -> tuple[str, str] | None:
    """Return ``(lane_id, kind)`` during the one fixed daily entry window."""

    now = _utc(now)
    if not 1 <= window_minutes <= 60:
        raise ValueError("window_minutes must be in [1, 60]")
    if now.minute >= window_minutes:
        return None
    if now.hour == 2:
        kind = "low"
    elif now.hour == 14:
        kind = "high"
    else:
        return None
    return f"{now.date().isoformat()}:{kind}", kind


def _default_state() -> dict:
    return {
        "schema_version": STATE_VERSION,
        "completed_lanes": [],
        "completed_twc_dates": [],
        "last_settlement_poll": None,
        "last_twc_poll": None,
    }


def load_state(path: Path) -> dict:
    if not path.exists():
        return _default_state()
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("schema_version") != STATE_VERSION:
        raise ValueError(f"unsupported runner state: {path}")
    return state


def write_state(path: Path, state: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    temporary.write_text(json.dumps(dict(state), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _due(last_value: object, now: datetime, minutes: int) -> bool:
    if not last_value:
        return True
    last = datetime.fromisoformat(str(last_value).replace("Z", "+00:00"))
    return _utc(last) + timedelta(minutes=minutes) <= now


def settle_finalized_positions(
    ledger: PaperLedger,
    *,
    now: datetime,
    market_fetcher: Callable[[str], Mapping[str, object]] = fetch_market,
) -> list[dict]:
    """Settle open paper fills only from Kalshi's public finalized result."""

    now = _utc(now)
    settlements = []
    status = ledger.status()
    for position in (
        *status["open_positions"],
        *status.get("open_research_samples", []),
    ):
        ticker = str(position["market_ticker"])
        market = dict(market_fetcher(ticker))
        result = str(market.get("result", "")).lower()
        if str(market.get("status", "")).lower() != "finalized" or result not in {"yes", "no"}:
            continue
        settlements.append(ledger.settle(
            ticker,
            result,
            effective_at=now,
            settlement_source="kalshi_public_api_finalized",
            metadata={
                "result": result,
                "expiration_value": market.get("expiration_value"),
                "market_updated_time": market.get("updated_time"),
            },
        ))
    return settlements


def capture_due_twc_label(
    *,
    now: datetime,
    archive_dir: Path,
    state: dict,
    opener: Callable = urlopen,
) -> dict | None:
    """Poll yesterday's TWC report until all supported stations are official."""

    now = _utc(now)
    target = now.date() - timedelta(days=1)
    if target < TWC_LABEL_START or target.isoformat() in state["completed_twc_dates"]:
        return None
    result = capture_twc_primary(target, archive_dir, captured_at=now, opener=opener)
    supported = {location.station_id for location in LOCATIONS.values()}
    official = {
        record.station_id
        for record in result.records
        if record.is_official and record.station_id in supported
    }
    if official == supported:
        state["completed_twc_dates"] = sorted({
            *state["completed_twc_dates"], target.isoformat(),
        })
    return {
        "target_date": target.isoformat(),
        "official_supported": len(official),
        "supported_total": len(supported),
        "new_first_official": len(result.labels.accepted),
        "conflicts": len(result.labels.conflicts),
        "checksum_sha256": result.checksum_sha256,
    }


def run_iteration(
    *,
    ledger: PaperLedger,
    data_dir: Path,
    now: datetime | None = None,
    state_path: Path | None = None,
    settlement_poll_minutes: int = 5,
    twc_poll_minutes: int = 30,
    market_fetcher: Callable[[str], Mapping[str, object]] = fetch_market,
    twc_opener: Callable = urlopen,
) -> dict:
    """Run one idempotent paper-bot iteration and persist its schedule state."""

    current = _utc(now or datetime.now(timezone.utc))
    data_dir = Path(data_dir)
    state_path = state_path or data_dir / "runner-state.json"
    state = load_state(state_path)
    ledger_identity = str(ledger.path.resolve())
    if state.get("ledger") not in {None, ledger_identity}:
        raise ValueError(
            "runner state belongs to a different paper ledger; use a separate data directory"
        )
    state["ledger"] = ledger_identity
    summary: dict[str, object] = {
        "observed_at": _iso(current),
        "mode": "paper_only",
        "settlements": [],
        "scan": None,
        "twc_capture": None,
    }

    if _due(state.get("last_settlement_poll"), current, settlement_poll_minutes):
        summary["settlements"] = settle_finalized_positions(
            ledger, now=current, market_fetcher=market_fetcher,
        )
        state["last_settlement_poll"] = _iso(current)

    lane = scheduled_lane(current)
    if lane is not None:
        lane_id, kind = lane
        if lane_id not in state["completed_lanes"]:
            scan = scan_public_markets(now=current, kinds=(kind,))
            scan_path = data_dir / "scans" / f"{lane_id.replace(':', '_')}_{scan.scan_id[:12]}.json"
            atomic_write_scan(scan_path, scan)
            # A partial catalog/market/forecast scan is not an investable
            # cross-section. Preserve it for diagnosis but make no decision
            # until the complete lane succeeds.
            decisions = [] if scan.errors else [
                ledger.evaluate(candidate).to_dict() for candidate in scan.candidates
            ]
            summary["scan"] = {
                "lane_id": lane_id,
                "path": str(scan_path),
                "candidate_count": len(scan.candidates),
                "accepted": sum(bool(value["accepted"]) for value in decisions),
                "research_sampled": sum(
                    bool(value.get("research_sampled")) for value in decisions
                ),
                "decisions": decisions,
                "errors": list(scan.errors),
            }
            if not scan.errors:
                state["completed_lanes"] = sorted({*state["completed_lanes"], lane_id})

    if _due(state.get("last_twc_poll"), current, twc_poll_minutes):
        summary["twc_capture"] = capture_due_twc_label(
            now=current,
            archive_dir=data_dir / "twc-settlements",
            state=state,
            opener=twc_opener,
        )
        state["last_twc_poll"] = _iso(current)

    write_state(state_path, state)
    summary["status"] = ledger.status()
    return summary


def append_runner_log(path: Path, value: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(dict(value), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def run_forever(
    *,
    ledger: PaperLedger,
    data_dir: Path,
    interval_seconds: int = 60,
) -> None:
    """Run until interrupted while holding a single-process file lock."""

    if not 15 <= interval_seconds <= 60:
        raise ValueError("interval_seconds must be in [15, 60]")
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / "runner.lock"
    with lock_path.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another paper runner already holds the lock") from error
        lock.write(str(os.getpid()))
        lock.flush()
        while True:
            try:
                summary = run_iteration(ledger=ledger, data_dir=data_dir)
            except Exception as error:  # daemon stays alive but makes failures auditable
                summary = {
                    "observed_at": _iso(datetime.now(timezone.utc)),
                    "mode": "paper_only",
                    "error": f"{type(error).__name__}: {error}",
                }
            append_runner_log(data_dir / "runner.jsonl", summary)
            time.sleep(interval_seconds)


__all__ = [
    "append_runner_log",
    "capture_due_twc_label",
    "load_state",
    "run_forever",
    "run_iteration",
    "scheduled_lane",
    "settle_finalized_positions",
    "write_state",
]
