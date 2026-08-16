"""Command-line entry point."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
import json
from pathlib import Path
import sys

from .archive import ArchiveClient, MODELS
from .bufkit import parse, parse_surface
from .bundles import bundle_for
from .completeness import (
    OBSERVATION_REQUIRED_HOURS,
    OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION,
    assess_observation_window,
    validate_model_component,
    validate_observation_window,
)
from .database import (
    connect,
    record_observation_quality,
    record_sample_status,
    record_observation_file,
    replace_profiles,
    replace_surface_forecasts,
    sample_is_complete,
    upsert_grid,
    upsert_labels,
    upsert_run,
)
from .kalshi import discover_temperature_series
from .locations import LOCATIONS, get_location
from .observations import ObservationClient


def initialization(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use an ISO time such as 2026-07-03T04:00Z") from error
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    parsed = parsed.astimezone(timezone.utc)
    if parsed.minute or parsed.second or parsed.microsecond:
        raise argparse.ArgumentTypeError("initialization must be exactly on an hour")
    return parsed


def day(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use YYYY-MM-DD") from error


def point(value: str) -> tuple[str, float, float]:
    try:
        name, coordinates = value.split("=", 1)
        lat_text, lon_text = coordinates.split(",", 1)
        lat, lon = float(lat_text), float(lon_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("use NAME=LAT,LON") from error
    if not name or not -90 <= lat <= 90 or not -180 <= lon <= 180:
        raise argparse.ArgumentTypeError("point name/coordinates are invalid")
    return name, lat, lon


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Build Kalshi daily-temperature model verification datasets")
    commands = result.add_subparsers(dest="command", required=True)

    catalog = commands.add_parser("catalog", help="list Kalshi NWS daily-temperature series and stations")
    catalog.add_argument("--json", action="store_true")

    archive = commands.add_parser("archive", help="archive one model initialization for arbitrary points")
    archive.add_argument("--init", required=True, type=initialization)
    archive.add_argument("--point", required=True, action="append", type=point)
    archive.add_argument("--model", action="append", choices=MODELS, dest="models")
    _storage_arguments(archive)

    labels = commands.add_parser("labels", help="download parsed final NWS CLI high/low labels")
    labels.add_argument("--location", required=True)
    labels.add_argument("--start-year", required=True, type=int)
    labels.add_argument("--end-year", required=True, type=int)
    _storage_arguments(labels, model_options=False)

    observations = commands.add_parser("observations", help="download ASOS/METAR observations for a UTC window")
    observations.add_argument("--location", required=True)
    observations.add_argument("--start", required=True, type=initialization)
    observations.add_argument("--end", required=True, type=initialization)
    _storage_arguments(observations, model_options=False)

    bundle = commands.add_parser("bundle", help="download the fixed high/low cycle bundle for one UTC date")
    bundle.add_argument("--location", required=True)
    bundle.add_argument("--date", required=True, type=day, dest="target_date")
    bundle.add_argument("--kind", choices=("high", "low", "both"), default="both")
    bundle.add_argument("--skip-observations", action="store_true")
    _storage_arguments(bundle)

    backfill = commands.add_parser(
        "backfill",
        help="download a strict synchronized date range for one or all settlement locations",
    )
    backfill.add_argument("--start-date", required=True, type=day)
    backfill.add_argument("--end-date", required=True, type=day)
    backfill.add_argument("--location", action="append", help="repeat to select locations; defaults to all")
    backfill.add_argument(
        "--download-workers",
        type=int,
        default=4,
        help="station samples acquired concurrently (default: 4; try 6-8 on a fast connection)",
    )
    _storage_arguments(backfill)

    coverage = commands.add_parser("coverage", help="report complete samples and globally synchronized dates")
    coverage.add_argument("--location", action="append", help="repeat to select locations; defaults to all")
    coverage.add_argument("--start-date", type=day)
    coverage.add_argument("--end-date", type=day)
    coverage.add_argument("--database", type=Path, default=Path("data/kalshiwx.sqlite3"))
    return result


def _storage_arguments(target: argparse.ArgumentParser, model_options: bool = True) -> None:
    target.add_argument("--database", type=Path, default=Path("data/kalshiwx.sqlite3"))
    target.add_argument("--archive-dir", type=Path, default=Path("data/archive"))
    if model_options:
        target.add_argument("--workers", type=int, default=16)
        target.add_argument("--base-url", default="https://mtarchive.geol.iastate.edu", help=argparse.SUPPRESS)


def run_catalog(args: argparse.Namespace) -> int:
    series = discover_temperature_series()
    by_location: dict[str, list[dict]] = {}
    for item in series:
        by_location.setdefault(item["location"], []).append(item)
    rows = [{**location.as_dict(), "series": by_location.get(location.slug, [])} for location in LOCATIONS.values()]
    if args.json:
        print(json.dumps(rows, indent=2))
        return 0
    print("location\tstation\tlatitude\tlongitude\ttimezone\thigh_series\tlow_series")
    for row in rows:
        highs = ",".join(item["series_ticker"] for item in row["series"] if item["kind"] == "high")
        lows = ",".join(item["series_ticker"] for item in row["series"] if item["kind"] == "low")
        print(f'{row["slug"]}\t{row["station_id"]}\t{row["latitude"]:.5f}\t{row["longitude"]:.5f}\t{row["timezone"]}\t{highs}\t{lows}')
    return 0


def run_archive(args: argparse.Namespace) -> int:
    client = ArchiveClient(args.base_url, args.workers)
    models = args.models or list(MODELS)
    total = 0
    with connect(args.database) as db:
        grid_ids = {name: upsert_grid(db, name, lat, lon) for name, lat, lon in args.point}
        coordinates = [(lat, lon) for _, lat, lon in args.point]
        for model in models:
            candidates = client.nearest(args.init, model, coordinates)
            run_id = upsert_run(db, model, args.init.isoformat(), client.model_url(args.init, model))
            cache = {}
            for (name, _, _), candidate in zip(args.point, candidates):
                if candidate.filename not in cache:
                    path = args.archive_dir / "bufkit" / f"{args.init:%Y%m%d%H}" / model / candidate.filename
                    text = client.download(args.init, model, candidate.filename, path).decode("ascii", "replace")
                    cache[candidate.filename] = (
                        parse(text, 24, candidate.station.station_id),
                        parse_surface(text, args.init, 24),
                        path,
                    )
                profiles, surfaces, path = cache[candidate.filename]
                total += replace_profiles(db, run_id, grid_ids[name], profiles, candidate.distance_km, str(path))
                replace_surface_forecasts(db, run_id, grid_ids[name], surfaces)
    print(f"Stored {total} vertical levels in {args.database}")
    return 0


def run_labels(args: argparse.Namespace) -> int:
    if args.end_year < args.start_year:
        raise ValueError("end year must not precede start year")
    location = get_location(args.location)
    client = ObservationClient()
    total = 0
    with connect(args.database) as db:
        grid_id = upsert_grid(db, location.slug, location.latitude, location.longitude)
        for year in range(args.start_year, args.end_year + 1):
            path = args.archive_dir / "cli" / location.station_id / f"{year}.json"
            rows = client.cli_year(location, year, path)
            total += upsert_labels(db, grid_id, rows)
            print(f"{location.slug} {year}: {len(rows)} CLI labels", file=sys.stderr)
    print(f"Stored {total} high/low labels")
    return 0


def run_observations(args: argparse.Namespace) -> int:
    location = get_location(args.location)
    client = ObservationClient()
    path = args.archive_dir / "observations" / location.station_id / f"{args.start:%Y%m%d%H}_{args.end:%Y%m%d%H}.csv"
    rows = client.surface_window(location, args.start, args.end, path)
    with connect(args.database) as db:
        grid_id = upsert_grid(db, location.slug, location.latitude, location.longitude)
        record_observation_file(db, grid_id, "custom", args.start.isoformat(), args.end.isoformat(), str(path), len(rows))
    print(f"Stored {len(rows)} observations in {path}")
    return 0


def run_bundle(args: argparse.Namespace) -> int:
    location = get_location(args.location)
    kinds = ("high", "low") if args.kind == "both" else (args.kind,)
    model_client = ArchiveClient(args.base_url, args.workers)
    observation_client = ObservationClient()
    total_levels = 0
    with connect(args.database) as db:
        grid_id = upsert_grid(db, location.slug, location.latitude, location.longitude)
        for kind in kinds:
            bundle = bundle_for(args.target_date, kind)
            for cycle in bundle.cycles:
                candidate = model_client.station_candidate(
                    cycle.initialized_at, cycle.model, location.bufkit_station, location.latitude, location.longitude
                )
                path = args.archive_dir / "bufkit" / f"{cycle.initialized_at:%Y%m%d%H}" / cycle.model / candidate.filename
                text = model_client.download(cycle.initialized_at, cycle.model, candidate.filename, path).decode("ascii", "replace")
                profiles = parse(text, 24, candidate.station.station_id)
                surfaces = parse_surface(text, cycle.initialized_at, 24)
                validate_model_component(profiles, surfaces, cycle.initialized_at)
                run_id = upsert_run(db, cycle.model, cycle.initialized_at.isoformat(), model_client.model_url(cycle.initialized_at, cycle.model))
                levels = replace_profiles(db, run_id, grid_id, profiles, candidate.distance_km, str(path))
                replace_surface_forecasts(db, run_id, grid_id, surfaces)
                total_levels += levels
                print(
                    f"{kind} {cycle.model} {cycle.initialized_at:%Y-%m-%d %HZ}: "
                    f"{candidate.filename}, {candidate.distance_km:.1f} km, {len(profiles)} profiles, {levels} levels",
                    file=sys.stderr,
                )
            if not args.skip_observations:
                obs_path = (
                    args.archive_dir / "observations" / location.station_id
                    / f"{bundle.observation_start:%Y%m%d%H}_{bundle.observation_end:%Y%m%d%H}.csv"
                )
                rows = observation_client.surface_window(location, bundle.observation_start, bundle.observation_end, obs_path)
                validate_observation_window(rows, bundle.observation_start, bundle.observation_end)
                record_observation_file(
                    db, grid_id, kind, bundle.observation_start.isoformat(), bundle.observation_end.isoformat(), str(obs_path), len(rows)
                )
                print(f"{kind}: {len(rows)} surface observations", file=sys.stderr)
        label_path = args.archive_dir / "cli" / location.station_id / f"{args.target_date.year}.json"
        labels = observation_client.cli_year(location, args.target_date.year, label_path)
        upsert_labels(db, grid_id, labels)
        label = next((row for row in labels if row["valid"] == args.target_date.isoformat()), None)
        if not label or label.get("high") is None or label.get("low") is None:
            raise RuntimeError(f"no complete CLI high/low label for {location.slug} on {args.target_date}")
        if args.kind == "both" and not args.skip_observations:
            record_sample_status(db, grid_id, args.target_date.isoformat(), True, 6, 8, 8)
    print(f"Stored {total_levels} model levels for {location.slug} on {args.target_date}")
    return 0


def _selected_locations(values: list[str] | None):
    if not values:
        return list(LOCATIONS.values())
    selected = []
    seen = set()
    for value in values:
        location = get_location(value)
        if location.slug not in seen:
            selected.append(location)
            seen.add(location.slug)
    return selected


def _dates(start: date, end: date) -> list[date]:
    if end < start:
        raise ValueError("end date must not precede start date")
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def _observation_path(archive_dir, location, bundle):
    return (
        archive_dir
        / "observations"
        / location.station_id
        / f"{bundle.observation_start:%Y%m%d%H}_{bundle.observation_end:%Y%m%d%H}.csv"
    )


def _acquire_complete_sample(
    location,
    target_date,
    model_client,
    observation_client,
    archive_dir,
    prepared_observations=None,
    minimum_observation_hours=OBSERVATION_REQUIRED_HOURS,
    maximum_missing_observation_hours=0,
):
    model_payloads = []
    observation_payloads = []
    observation_hours = {}
    observation_quality = {}
    for kind in ("high", "low"):
        bundle = bundle_for(target_date, kind)
        for cycle in bundle.cycles:
            candidate = model_client.station_candidate(
                cycle.initialized_at,
                cycle.model,
                location.bufkit_station,
                location.latitude,
                location.longitude,
            )
            path = archive_dir / "bufkit" / f"{cycle.initialized_at:%Y%m%d%H}" / cycle.model / candidate.filename
            text = model_client.download(
                cycle.initialized_at, cycle.model, candidate.filename, path
            ).decode("ascii", "replace")
            profiles = parse(text, 24, candidate.station.station_id)
            surfaces = parse_surface(text, cycle.initialized_at, 24)
            validate_model_component(profiles, surfaces, cycle.initialized_at)
            model_payloads.append((cycle, candidate, path, profiles, surfaces))
        obs_path = _observation_path(archive_dir, location, bundle)
        if prepared_observations is None:
            rows = observation_client.surface_window(
                location, bundle.observation_start, bundle.observation_end, obs_path
            )
            assessment = assess_observation_window(
                rows,
                bundle.observation_start,
                bundle.observation_end,
                cutoff=bundle.observation_end + timedelta(hours=1),
            )
            if not assessment.accepts(
                minimum_numeric_hours=minimum_observation_hours,
                maximum_missing_hours=maximum_missing_observation_hours,
            ):
                validate_observation_window(
                    rows,
                    bundle.observation_start,
                    bundle.observation_end,
                    minimum_numeric_hours=minimum_observation_hours,
                    maximum_missing_hours=maximum_missing_observation_hours,
                    cutoff=bundle.observation_end + timedelta(hours=1),
                )
        else:
            rows, assessment = prepared_observations[kind]
        observation_hours[kind] = assessment.numeric_hours
        observation_quality[kind] = assessment
        observation_payloads.append((kind, bundle, obs_path, rows))
    return model_payloads, observation_payloads, observation_hours, observation_quality


def run_backfill(args: argparse.Namespace) -> int:
    locations = _selected_locations(args.location)
    target_dates = _dates(args.start_date, args.end_date)
    years = range(args.start_date.year, args.end_date.year + 1)
    model_client = ArchiveClient(args.base_url, args.workers)
    observation_client = ObservationClient()
    minimum_observation_hours = int(getattr(
        args, "minimum_observation_hours", OBSERVATION_REQUIRED_HOURS,
    ))
    maximum_missing_observation_hours = int(getattr(
        args, "maximum_missing_observation_hours", 0,
    ))
    observation_policy_version = str(getattr(
        args, "observation_policy_version", "strict_complete_hourly_v1",
    ))
    if not 0 <= minimum_observation_hours <= OBSERVATION_REQUIRED_HOURS:
        raise ValueError("minimum observation hours is outside the fixed 8-hour window")
    if not 0 <= maximum_missing_observation_hours <= OBSERVATION_REQUIRED_HOURS:
        raise ValueError("maximum missing observation hours is outside the fixed 8-hour window")
    if args.download_workers < 1:
        raise ValueError("download workers must be at least 1")
    complete = failed = skipped = 0
    with connect(args.database) as db:
        grid_ids = {
            location.slug: upsert_grid(
                db, location.slug, location.latitude, location.longitude
            )
            for location in locations
        }
        labels_by_location = {}
        for location in locations:
            labels = {}
            for year in years:
                path = args.archive_dir / "cli" / location.station_id / f"{year}.json"
                rows = observation_client.cli_year(location, year, path)
                upsert_labels(db, grid_ids[location.slug], rows)
                labels.update({row["valid"]: row for row in rows})
            labels_by_location[location.slug] = labels
        db.commit()

        missing_labels: set[tuple[str, str]] = set()
        for target_date in target_dates:
            key = target_date.isoformat()
            missing = [
                location.slug
                for location in locations
                if (label := labels_by_location[location.slug].get(key)) is None
                or label.get("high") is None
                or label.get("low") is None
            ]
            if missing:
                failed += len(missing)
                for slug in missing:
                    missing_labels.add((slug, key))
                    record_sample_status(
                        db,
                        grid_ids[slug],
                        key,
                        False,
                        failure_reason="missing numeric CLI high/low label",
                    )
                print(
                    f"{key}: MISSING_DATA for CLI label at {', '.join(missing)}; "
                    "continuing other stations",
                    file=sys.stderr,
                )
        db.commit()

        with ThreadPoolExecutor(max_workers=args.download_workers) as pool:
            for target_date in target_dates:
                key = target_date.isoformat()
                pending = []
                for location in locations:
                    grid_id = grid_ids[location.slug]
                    if (location.slug, key) in missing_labels:
                        continue
                    if sample_is_complete(db, grid_id, key):
                        skipped += 1
                    else:
                        pending.append(location)
                prepared = {location.slug: {} for location in pending}
                observation_failures = {}
                observation_assessments = {location.slug: {} for location in pending}
                for kind in ("high", "low"):
                    active = [
                        location
                        for location in pending
                        if location.slug not in observation_failures
                    ]
                    if not active:
                        break
                    bundle = bundle_for(target_date, kind)
                    destinations = {
                        location.slug: _observation_path(
                            args.archive_dir, location, bundle
                        )
                        for location in active
                    }
                    try:
                        rows_by_location = observation_client.surface_windows(
                            active,
                            bundle.observation_start,
                            bundle.observation_end,
                            destinations,
                        )
                    except (OSError, RuntimeError, ValueError) as error:
                        for location in active:
                            observation_failures[location.slug] = (
                                f"{kind} observation batch failed: {error}"
                            )
                        continue
                    for location in active:
                        rows = rows_by_location[location.slug]
                        assessment = assess_observation_window(
                            rows,
                            bundle.observation_start,
                            bundle.observation_end,
                            cutoff=bundle.observation_end + timedelta(hours=1),
                        )
                        observation_assessments[location.slug][kind] = assessment
                        try:
                            validate_observation_window(
                                rows,
                                bundle.observation_start,
                                bundle.observation_end,
                                minimum_numeric_hours=minimum_observation_hours,
                                maximum_missing_hours=maximum_missing_observation_hours,
                                cutoff=bundle.observation_end + timedelta(hours=1),
                            )
                            prepared[location.slug][kind] = (rows, assessment)
                        except ValueError as error:
                            observation_failures[location.slug] = str(error)
                if observation_failures:
                    for location in pending:
                        reason = observation_failures.get(location.slug)
                        if reason is None:
                            continue
                        for kind, assessment in observation_assessments[location.slug].items():
                            record_observation_quality(
                                db,
                                grid_ids[location.slug],
                                key,
                                kind,
                                policy_version=observation_policy_version,
                                required_hours=assessment.required_hours,
                                numeric_hours=assessment.numeric_hours,
                                missing_bins=tuple(
                                    item.isoformat() for item in assessment.missing_bins
                                ),
                                temperature_source_policy_version=(
                                    OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION
                                ),
                                temperature_sources=assessment.temperature_sources,
                                report_valid_times=tuple(
                                    item.isoformat() if item is not None else None
                                    for item in assessment.report_valid_times
                                ),
                                temperature_provenance=(
                                    assessment.temperature_provenance
                                ),
                                accepted=assessment.accepts(
                                    minimum_numeric_hours=minimum_observation_hours,
                                    maximum_missing_hours=(
                                        maximum_missing_observation_hours
                                    ),
                                ),
                            )
                        record_sample_status(
                            db,
                            grid_ids[location.slug],
                            key,
                            False,
                            failure_reason=reason[:1000],
                        )
                        failed += 1
                        print(
                            f"{key} {location.slug}: MISSING_DATA: {reason}",
                            file=sys.stderr,
                        )
                    db.commit()
                    pending = [
                        location
                        for location in pending
                        if location.slug not in observation_failures
                    ]
                futures = {
                    pool.submit(
                        _acquire_complete_sample,
                        location,
                        target_date,
                        model_client,
                        observation_client,
                        args.archive_dir,
                        prepared[location.slug],
                        minimum_observation_hours,
                        maximum_missing_observation_hours,
                    ): location
                    for location in pending
                }
                for future in as_completed(futures):
                    location = futures[future]
                    grid_id = grid_ids[location.slug]
                    try:
                        models, observations, hours, quality = future.result()
                        for cycle, candidate, path, profiles, surfaces in models:
                            run_id = upsert_run(
                                db,
                                cycle.model,
                                cycle.initialized_at.isoformat(),
                                model_client.model_url(cycle.initialized_at, cycle.model),
                            )
                            replace_profiles(
                                db,
                                run_id,
                                grid_id,
                                profiles,
                                candidate.distance_km,
                                str(path),
                            )
                            replace_surface_forecasts(db, run_id, grid_id, surfaces)
                        for kind, bundle, path, rows in observations:
                            record_observation_file(
                                db,
                                grid_id,
                                kind,
                                bundle.observation_start.isoformat(),
                                bundle.observation_end.isoformat(),
                                str(path),
                                len(rows),
                            )
                            assessment = quality[kind]
                            record_observation_quality(
                                db,
                                grid_id,
                                key,
                                kind,
                                policy_version=observation_policy_version,
                                required_hours=assessment.required_hours,
                                numeric_hours=assessment.numeric_hours,
                                missing_bins=tuple(
                                    item.isoformat() for item in assessment.missing_bins
                                ),
                                temperature_source_policy_version=(
                                    OBSERVATION_TEMPERATURE_SOURCE_POLICY_VERSION
                                ),
                                temperature_sources=assessment.temperature_sources,
                                report_valid_times=tuple(
                                    item.isoformat() if item is not None else None
                                    for item in assessment.report_valid_times
                                ),
                                temperature_provenance=(
                                    assessment.temperature_provenance
                                ),
                                accepted=True,
                            )
                        record_sample_status(
                            db,
                            grid_id,
                            key,
                            True,
                            model_components=len(models),
                            high_observation_hours=hours["high"],
                            low_observation_hours=hours["low"],
                        )
                        db.commit()
                        complete += 1
                        print(f"{key} {location.slug}: OK", file=sys.stderr)
                    except (OSError, RuntimeError, ValueError) as error:
                        db.rollback()
                        record_sample_status(
                            db, grid_id, key, False, failure_reason=str(error)[:1000]
                        )
                        db.commit()
                        failed += 1
                        print(
                            f"{key} {location.slug}: MISSING_DATA: {error}",
                            file=sys.stderr,
                        )
    print(
        f"Backfill finished: {complete} complete, {skipped} already complete, "
        f"{failed} incomplete; database={args.database}"
    )
    return 0 if failed == 0 else 2


def run_coverage(args: argparse.Namespace) -> int:
    locations = _selected_locations(args.location)
    clauses = ["g.name IN (" + ",".join("?" for _ in locations) + ")"]
    parameters: list[object] = [location.slug for location in locations]
    if args.start_date:
        clauses.append("s.target_date >= ?")
        parameters.append(args.start_date.isoformat())
    if args.end_date:
        clauses.append("s.target_date <= ?")
        parameters.append(args.end_date.isoformat())
    where = " AND ".join(clauses)
    with connect(args.database) as db:
        rows = db.execute(
            "SELECT g.name, "
            "sum(CASE WHEN s.data_flag='OK' THEN 1 ELSE 0 END), "
            "sum(CASE WHEN s.data_flag='MISSING_DATA' THEN 1 ELSE 0 END), "
            "min(CASE WHEN s.data_flag='OK' THEN s.target_date END), "
            "max(CASE WHEN s.data_flag='OK' THEN s.target_date END) "
            "FROM dataset_samples s JOIN grids g ON g.id=s.grid_id "
            f"WHERE {where} "
            "GROUP BY g.name ORDER BY g.name",
            parameters,
        ).fetchall()
        global_dates = db.execute(
            "SELECT count(*) FROM ("
            "SELECT s.target_date FROM dataset_samples s JOIN grids g ON g.id=s.grid_id "
            f"WHERE s.status='complete' AND s.data_flag='OK' AND {where} "
            "GROUP BY s.target_date "
            "HAVING count(DISTINCT g.name)=?"
            ")",
            [*parameters, len(locations)],
        ).fetchone()[0]
    found = {row[0]: row[1:] for row in rows}
    print("location\tcomplete_days\tmissing_data_days\tfirst_date\tlast_date")
    for location in locations:
        count, missing, first, last = found.get(
            location.slug, (0, 0, None, None)
        )
        print(
            f"{location.slug}\t{count}\t{missing}\t{first or ''}\t{last or ''}"
        )
    print(f"globally_synchronized_dates\t{global_dates}")
    return 0


def main() -> None:
    args = parser().parse_args()
    actions = {
        "catalog": run_catalog,
        "archive": run_archive,
        "labels": run_labels,
        "observations": run_observations,
        "bundle": run_bundle,
        "backfill": run_backfill,
        "coverage": run_coverage,
    }
    try:
        raise SystemExit(actions[args.command](args))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
