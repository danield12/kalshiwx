"""Produce the frozen point-in-time PMF artifact from trained OOS predictions.

Bridges the streaming-temporal trainer's ``oos_pmf_predictions.parquet`` to the
market replay evaluator's ``kalshiwx_point_in_time_temperature_pmf_v1`` input.

Every emitted event is validated through the evaluator's own
``parse_pmf_event`` before the artifact is written, so the consumer's parser is
the schema authority.  Timestamp semantics for archived sources follow the
frozen cycle policy, which explicitly declines receipt-time claims for
historical archive files: source event times are true model initializations,
and availability/ingestion/issue use a single declared conservative proxy of
one minute before the frozen decision cutoff — asserting only what the
precommitted cycle selection already establishes (all inputs were available
before the decision), never a fabricated receipt instant.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from kalshiwx.market_replay_evaluator import (  # noqa: E402
    PMF_SCHEMA_VERSION,
    decision_timestamp,
    parse_pmf_event,
)
from kalshiwx.streaming_temporal import PROTOCOL_SCHEMA_VERSION, PROTOCOL_SHA256  # noqa: E402

UTC = timezone.utc
DEFAULT_FOLDS = ("fold-2024", "fold-2025plus")
AVAILABILITY_PROXY_SECONDS = 60
TIMESTAMP_SEMANTICS = (
    "historical_archive_replay: source_event_ts is the true precommitted model "
    "initialization; available/ingested/issue timestamps use the declared "
    "conservative proxy of decision cutoff minus "
    f"{AVAILABILITY_PROXY_SECONDS}s because the frozen cycle policy "
    "establishes pre-decision availability while refusing receipt-time claims "
    "for archive files"
)


def _iso(value: datetime) -> str:
    return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_source_index(chunks_dir: Path) -> dict:
    """Index per-lane-date BUFKIT evidence from verified chunk manifests."""

    index: dict[tuple[str, str, str], list[dict]] = {}
    files = sorted(chunks_dir.glob("*.json"))
    if not files:
        raise SystemExit(f"no chunk manifests under {chunks_dir}")
    for path in files:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for record in payload.get("model_sources", ()):
            key = (
                str(record["site"]), str(record["target_date"]),
                str(record["target_kind"]),
            )
            index.setdefault(key, []).append({
                "name": (
                    f"{record['model']}:{record['initialized_at']}:"
                    f"{record['expected_filename']}"
                ),
                "initialized_at": str(record["initialized_at"]),
                "sha256": str(record["raw_sha256"]).lower(),
                "bytes": int(record["raw_byte_count"]),
            })
    return index


def build_events(
    pmf: pd.DataFrame, sources: dict, folds: tuple[str, ...],
) -> tuple[list[dict], dict]:
    events = []
    skipped = {"fold": 0, "missing_sources": 0}
    for row in pmf.itertuples():
        if str(row.fold) not in folds:
            skipped["fold"] += 1
            continue
        site, kind = str(row.site), str(row.kind)
        target_date = str(row.date)[:10]
        assets_raw = sources.get((site, target_date, kind))
        if not assets_raw:
            skipped["missing_sources"] += 1
            continue
        decision = datetime.fromtimestamp(
            decision_timestamp(target_date, kind), tz=UTC,
        )
        proxy = decision - timedelta(seconds=AVAILABILITY_PROXY_SECONDS)
        assets = []
        for asset in sorted(assets_raw, key=lambda item: item["name"]):
            initialized = datetime.fromisoformat(asset["initialized_at"])
            assets.append({
                "name": asset["name"],
                "source_event_ts": _iso(initialized),
                "available_ts": _iso(proxy),
                "ingested_ts": _iso(proxy),
                "sha256": asset["sha256"],
                "bytes": asset["bytes"],
            })
        evidence_cutoff = max(
            datetime.fromisoformat(asset["initialized_at"])
            for asset in assets_raw
        )
        events.append({
            "location": site,
            "kind": kind,
            "target_date": target_date,
            "model_version": (
                f"{PROTOCOL_SCHEMA_VERSION}:{PROTOCOL_SHA256[:16]}"
            ),
            "decision_ts": _iso(decision),
            "model_fit_cutoff_ts": str(
                row.model_label_availability_cutoff_utc
            ),
            "evidence_cutoff_ts": _iso(evidence_cutoff),
            "forecast_issue_ts": _iso(proxy),
            "forecast_available_ts": _iso(proxy),
            "support_f": [float(v) for v in row.temperature_grid_f],
            "probabilities": [float(v) for v in row.probability_mass],
            "source_assets": assets,
            "fold": str(row.fold),
            "timestamp_semantics": TIMESTAMP_SEMANTICS,
        })
    return events, skipped


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pmf-parquet", required=True, type=Path)
    parser.add_argument("--chunks-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--folds", default=",".join(DEFAULT_FOLDS),
        help="comma-separated OOS folds to emit (default excludes the "
        "stack-fit and calibration-fit folds)",
    )
    args = parser.parse_args()
    folds = tuple(part for part in args.folds.split(",") if part)

    pmf = pd.read_parquet(args.pmf_parquet)
    sources = load_source_index(args.chunks_dir)
    events, skipped = build_events(pmf, sources, folds)
    if not events:
        raise SystemExit("no PMF events produced; check folds and inputs")

    # The consumer's parser is the schema authority: every event must load
    # cleanly before the artifact exists on disk.
    for event in events:
        parse_pmf_event(event)

    payload = {
        "schema_version": PMF_SCHEMA_VERSION,
        "producer": "produce_point_in_time_pmfs",
        "protocol_schema_version": PROTOCOL_SCHEMA_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "folds": list(folds),
        "timestamp_semantics": TIMESTAMP_SEMANTICS,
        "pmf_parquet": {
            "path": str(args.pmf_parquet),
            "sha256": hashlib.sha256(
                args.pmf_parquet.read_bytes()
            ).hexdigest(),
        },
        "event_count": len(events),
        "skipped": skipped,
        "events": events,
    }
    body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(body, encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({
        "output": str(args.output),
        "events": len(events),
        "skipped": skipped,
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
