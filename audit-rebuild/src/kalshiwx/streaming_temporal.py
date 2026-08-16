"""Frozen, weather-only training path for the compact streaming core.

The primary model deliberately excludes archived ASOS values because the
historical files preserve observation-valid time but not original receipt time.
It consumes only precommitted BUFKIT cycles, deterministic calendar/timeline
fields, availability masks, and the numerical-weather baseline.  It has no
market-data or order-submission dependency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta, timezone
import gc
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
from typing import Iterable, Mapping, Sequence

import numpy as np

from .chicago_features import PRIMARY_SITE_SCHEMA_VERSION
from .locations import LOCATIONS
from .stacking import nonnegative_stacking_weights, stacked_prediction
from .streaming_primary import (
    MATERIALIZATION_SCHEMA_VERSION,
    MATERIALIZED_DATASET_SCHEMA_VERSION,
    PRIMARY_FEATURE_NAMES,
    PRIMARY_POLICY,
    STREAM_SCHEMA_VERSION,
    validate_primary_tensor_structure,
    verify_primary_corpus_policy,
    verify_primary_root_identity,
)


UTC = timezone.utc
# v6: label selector policy revised to v8 (heading-site patterns corrected
# against the measured archive vocabulary; DC matched zero products under
# v7).  Features, folds, models, and calibration are unchanged.
PROTOCOL_SCHEMA_VERSION = "kalshiwx_streaming_temporal_primary_protocol_v6"
READINESS_SCHEMA_VERSION = "kalshiwx_streaming_temporal_primary_readiness_v6"
TRAINING_SCHEMA_VERSION = "kalshiwx_streaming_temporal_primary_training_v5"
CACHE_SCHEMA_VERSION = "kalshiwx_streaming_temporal_primary_cache_v5"
TEMPERATURE_GRID_F = np.arange(-80.0, 151.0, dtype=np.float64)
ASOS_FEATURES = ("asos_tmpf", "asos_available")
SUMMARY_STATISTICS = ("mean", "minimum", "maximum", "first", "last", "change", "coverage")
SELECTED_PRESSURE_LEVELS_HPA = (975, 925, 850, 700, 500)
DECISION_HOURS_UTC = {"high": 14, "low": 2}
LABEL_AVAILABLE_AT_FORMAT = "%Y-%m-%dT%H:%M:%SZ"
LABEL_AVAILABLE_AT_PATTERN = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$"
)
LABEL_SOURCE_TIER = str(PRIMARY_POLICY["label_provider_policy"]["source_tier"])
LABEL_EXCHANGE_EXACT = bool(
    PRIMARY_POLICY["label_provider_policy"]["exchange_exact"]
)


@dataclass(frozen=True, slots=True)
class WeatherFold:
    name: str
    train_end: str
    evaluation_start: str
    evaluation_end: str
    role: str
    minimum_train_rows: int = 500
    minimum_evaluation_rows: int = 300


FOLDS = (
    WeatherFold(
        "fold-2022", "2021-12-31", "2022-01-01", "2022-12-31",
        "fit_nonnegative_stack_weights_not_evaluation",
    ),
    WeatherFold(
        "fold-2023", "2022-12-31", "2023-01-01", "2023-12-31",
        "fit_gaussian_pmf_calibration_not_evaluation",
    ),
    WeatherFold(
        "fold-2024", "2023-12-31", "2024-01-01", "2024-12-31",
        "frozen_weather_and_pmf_validation",
    ),
    WeatherFold(
        "fold-2025plus", "2024-12-31", "2025-01-01", "9999-12-31",
        "historical_evaluation_not_blind_due_prior_inspection",
        minimum_evaluation_rows=180,
    ),
)


FROZEN_PROTOCOL: dict[str, object] = {
    "schema_version": PROTOCOL_SCHEMA_VERSION,
    "created_before_full_training": True,
    "research_only": True,
    "live_orders": False,
    "lanes": {"sites": list(LOCATIONS), "targets": ["high", "low"], "count": 40},
    "source": {
        "family": "verified BUFKIT plus authenticated raw-final-CLI primary tensors",
        "base_schema_version": PRIMARY_SITE_SCHEMA_VERSION,
        "primary_corpus_policy_required": True,
        "cycles": PRIMARY_POLICY["model_cycle_policy"],
        "horizons": PRIMARY_POLICY["model_horizon_policy"],
        "label_provider": PRIMARY_POLICY["label_provider_policy"],
        "label_archive": PRIMARY_POLICY["label_archive_policy"],
        "market_features_allowed": False,
        "legacy_learned_outputs_allowed": False,
        "historical_asos_primary_policy": "absent_from_primary_source_and_tensor",
        "historical_asos_reason": (
            "archive records observation-valid time but not original receipt time; "
            "valid-before-cutoff is not proof of availability"
        ),
        "prospective_asos_gate": "require ingested_at <= decision cutoff",
        "prospective_asos_is_separate_challenger": True,
    },
    "selected_temporal_features": {
        "all_surface_channels": True,
        "profile_pressure_levels_hpa": list(SELECTED_PRESSURE_LEVELS_HPA),
        "profile_variables": "all canonical variables at selected levels",
        "model_availability_masks": ["gfs_available", "rap_available", "hrrr_available"],
        "deterministic_context": [
            "day_sin", "day_cos", "settlement_window", "hours_from_settlement_start",
        ],
        "excluded": list(ASOS_FEATURES),
    },
    "target": "NWS CLI proxy integer daily high or low temperature F",
    "target_availability": {
        "required_dataset_field": "label_available_at",
        "source_tier": LABEL_SOURCE_TIER,
        "exchange_exact": LABEL_EXCHANGE_EXACT,
        "settlement_limitation": (
            "the NWS CLI label is an expiration-bounded proxy and is not an "
            "exchange-authenticated Kalshi settlement result"
        ),
        "representation": "canonical UTC YYYY-MM-DDTHH:MM:SSZ",
        "training_gate": (
            "label_available_at must be at or before the first evaluation or "
            "application decision cutoff"
        ),
        "decision_hours_utc": dict(DECISION_HOURS_UTC),
        "embargo": (
            "exclude the target date immediately preceding evaluation_start; "
            "latest permitted target is evaluation_start minus two days"
        ),
        "evaluation_labels": (
            "must have authenticated eventual availability but may become "
            "available after their retrospective prediction cutoff"
        ),
    },
    "target_transform": "residual_from_three-model_extreme_mean_baseline",
    "components": {
        "baseline": "mean of precommitted GFS/RAP/HRRR daily extremes",
        "xgboost": {
            "scope": "one model per site/high-low lane",
            "summaries": list(SUMMARY_STATISTICS),
            "n_estimators": 400,
            "max_depth": 4,
            "learning_rate": 0.025,
            "min_child_weight": 8.0,
            "subsample": 0.85,
            "colsample_bytree": 0.75,
            "reg_alpha": 0.25,
            "reg_lambda": 12.0,
            "tree_method": "hist",
            "seed": 42,
        },
        "temporal_cnn": {
            "scope": "one pooled model per high-low target with site embedding",
            "mask_encoding": (
                "concatenate normalized values, finite-value masks, and one "
                "timestep-valid padding mask"
            ),
            "variable_length_batching": "right-pad with NaN; exclude padding from pooling",
            "pooling": "valid-timestep masked mean and maximum",
            "temporal_width": 32,
            "site_embedding_dim": 8,
            "head_width": 32,
            "kernel_size": 3,
            "dropout": 0.10,
            "epochs": 30,
            "batch_size": 256,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
            "lane_weighting": "equal total loss weight per site lane",
            "early_stopping": False,
            "seed": 42,
        },
    },
    "folds": [asdict(value) for value in FOLDS],
    "stack": {
        "components": ["baseline", "xgboost", "temporal_cnn"],
        "constraint": "nonnegative weights summing to one",
        "fit_data": "fold-2022 predictions only",
        "first_valid_application": "fold-2023",
    },
    "pmf_calibration": {
        "method": "lane_gaussian_stacked_residual",
        "bias": "mean residual",
        "sigma": "sample standard deviation with fixed 1.0 F floor",
        "fit_data": "fold-2023 stacked predictions only",
        "first_valid_application": "fold-2024",
        "integer_support_f": [int(TEMPERATURE_GRID_F[0]), int(TEMPERATURE_GRID_F[-1])],
    },
    "selection_policy": (
        "no hyperparameter, target-transform, stack, calibration, market-edge, "
        "or Kelly threshold is selected from 2024+ outcomes"
    ),
}


def canonical_json(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def canonical_hash(value: object) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


FROZEN_PROTOCOL_SHA256 = "7fd7c41982175fde4685321f1bb4e27736a359f129ecca940f54046503f74a58"
PROTOCOL_SHA256 = canonical_hash(FROZEN_PROTOCOL)
if PROTOCOL_SHA256 != FROZEN_PROTOCOL_SHA256:  # pragma: no cover - import-time guard
    raise RuntimeError(
        "the frozen streaming-temporal protocol changed without an explicit "
        f"schema/version review: calculated {PROTOCOL_SHA256}"
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _resolve_record_path(value: str, manifest_path: Path) -> Path:
    candidate = Path(value)
    if candidate.exists():
        return candidate
    joined = manifest_path.parent / candidate
    return joined


def selected_temporal_feature(name: str) -> bool:
    """Frozen feature allowlist; ASOS archive fields fail closed."""

    name = str(name)
    if name in ASOS_FEATURES:
        return False
    if "_surface_" in name:
        return True
    profile = re.fullmatch(r"(?:gfs|rap|hrrr)_profile_[A-Z0-9]+_(\d+)hpa", name)
    if profile:
        return int(profile.group(1)) in SELECTED_PRESSURE_LEVELS_HPA
    return name in {
        "gfs_available", "rap_available", "hrrr_available",
        "day_sin", "day_cos", "settlement_window", "hours_from_settlement_start",
    }


def selected_feature_indices(feature_names: Sequence[str]) -> tuple[np.ndarray, tuple[str, ...]]:
    names = tuple(map(str, feature_names))
    if names != PRIMARY_FEATURE_NAMES:
        raise ValueError("primary temporal feature schema differs from exact allowlist")
    indices = np.asarray(
        [index for index, name in enumerate(names) if selected_temporal_feature(name)],
        dtype=np.int64,
    )
    selected = tuple(names[index] for index in indices)
    if not len(indices) or any(name in selected for name in ASOS_FEATURES):
        raise ValueError("frozen temporal feature selection is invalid")
    for required in ("gfs_available", "rap_available", "hrrr_available"):
        if required not in selected:
            raise ValueError(f"required model availability mask is absent: {required}")
    return indices, selected


def _expected_lane_keys() -> tuple[str, ...]:
    return tuple(f"{site}/{kind}" for site in LOCATIONS for kind in ("high", "low"))


def _canonical_label_available_at(
    values: np.ndarray | Sequence[str], *, expected_rows: int | None = None,
) -> np.ndarray:
    """Validate and return authenticated CLI availability as canonical UTC text."""

    raw = np.asarray(values)
    if raw.ndim != 1:
        raise ValueError("label_available_at must be a one-dimensional array")
    if raw.dtype.kind != "U" or raw.dtype.itemsize != np.dtype("U20").itemsize:
        raise ValueError("label_available_at must use fixed-width Unicode U20 strings")
    if expected_rows is not None and raw.shape != (int(expected_rows),):
        raise ValueError("label_available_at row count differs from lane rows")
    canonical = np.asarray(raw, dtype=str)
    for value in canonical.tolist():
        if not LABEL_AVAILABLE_AT_PATTERN.fullmatch(value):
            raise ValueError(
                "label_available_at is not canonical UTC YYYY-MM-DDTHH:MM:SSZ"
            )
        try:
            parsed = datetime.strptime(value, LABEL_AVAILABLE_AT_FORMAT).replace(
                tzinfo=UTC,
            )
        except ValueError as error:
            raise ValueError(
                "label_available_at contains an invalid UTC timestamp"
            ) from error
        if parsed.strftime(LABEL_AVAILABLE_AT_FORMAT) != value:
            raise ValueError("label_available_at UTC timestamp is not canonical")
    return canonical


def _validate_label_source_contract(
    source_tier: object, exchange_exact: object,
) -> None:
    tier = np.asarray(source_tier)
    exact = np.asarray(exchange_exact)
    if tier.shape != () or tier.dtype.kind != "U" or str(tier) != LABEL_SOURCE_TIER:
        raise ValueError("label source tier differs from the frozen NWS CLI proxy")
    if (
        exact.shape != () or exact.dtype != np.dtype(bool)
        or bool(exact.item()) is not LABEL_EXCHANGE_EXACT
    ):
        raise ValueError("exchange-exact label flag differs from the frozen proxy")


def lane_decision_cutoff(target_date: str | date, kind: str) -> datetime:
    """Return the precommitted fixed UTC decision for a lane target date."""

    if kind not in DECISION_HOURS_UTC:
        raise ValueError(f"unsupported target kind: {kind}")
    if isinstance(target_date, date):
        target = target_date
    else:
        value = str(target_date)
        try:
            target = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("target date is not a valid calendar date") from error
        if target.isoformat() != value:
            raise ValueError("target date is not canonical YYYY-MM-DD")
    return datetime(
        target.year, target.month, target.day,
        DECISION_HOURS_UTC[kind], tzinfo=UTC,
    )


def _training_selection(
    dates: np.ndarray | Sequence[str],
    label_available_at: np.ndarray | Sequence[str],
    *,
    configured_train_end: str,
    application_start: str,
    kind: str,
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply the label-availability gate and one-target-date embargo."""

    target_dates = np.asarray(dates, dtype=str)
    if target_dates.ndim != 1:
        raise ValueError("target dates must be a one-dimensional array")
    for value in target_dates.tolist():
        try:
            parsed_target = date.fromisoformat(value)
        except ValueError as error:
            raise ValueError("target dates contain an invalid calendar date") from error
        if parsed_target.isoformat() != value:
            raise ValueError("target dates are not canonical YYYY-MM-DD")
    available = _canonical_label_available_at(
        label_available_at, expected_rows=len(target_dates),
    )
    application_text = str(application_start)
    configured_end_text = str(configured_train_end)
    application_date = lane_decision_cutoff(application_text, kind).date()
    try:
        configured_end = date.fromisoformat(configured_end_text)
    except ValueError as error:
        raise ValueError("configured train end is not a valid calendar date") from error
    if configured_end.isoformat() != configured_end_text:
        raise ValueError("configured train end is not canonical YYYY-MM-DD")
    # A prediction at application_start may not train on the immediately
    # preceding target date.  Therefore Jan 1 has a latest target of Dec 30.
    embargo_end = application_date - timedelta(days=2)
    permitted_end = min(configured_end, embargo_end)
    decision_cutoff = lane_decision_cutoff(application_date, kind)
    decision_text = decision_cutoff.strftime(LABEL_AVAILABLE_AT_FORMAT)
    mask = (target_dates <= permitted_end.isoformat()) & (available <= decision_text)
    selected_dates = target_dates[mask]
    selected_available = available[mask]
    metadata: dict[str, object] = {
        "configured_train_end": configured_end.isoformat(),
        "application_start": application_date.isoformat(),
        "application_decision_cutoff_utc": decision_text,
        "one_target_date_embargo": True,
        "latest_permitted_target_date": permitted_end.isoformat(),
        "label_availability_gate": "label_available_at <= application_decision_cutoff_utc",
        "train_rows": int(mask.sum()),
        "latest_training_target_date": (
            max(selected_dates.tolist()) if len(selected_dates) else None
        ),
        "latest_training_label_available_at": (
            max(selected_available.tolist()) if len(selected_available) else None
        ),
    }
    return mask, metadata


def _fold_selection(
    dates: np.ndarray | Sequence[str],
    label_available_at: np.ndarray | Sequence[str],
    fold: WeatherFold,
    kind: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    values = np.asarray(dates, dtype=str)
    train, metadata = _training_selection(
        values, label_available_at,
        configured_train_end=fold.train_end,
        application_start=fold.evaluation_start,
        kind=kind,
    )
    evaluation = (
        (values >= fold.evaluation_start) & (values <= fold.evaluation_end)
    )
    return train, evaluation, metadata


def _fold_masks(
    dates: np.ndarray | Sequence[str],
    label_available_at: np.ndarray | Sequence[str],
    fold: WeatherFold,
    kind: str,
) -> tuple[np.ndarray, np.ndarray]:
    train, evaluation, _metadata = _fold_selection(
        dates, label_available_at, fold, kind,
    )
    return train, evaluation


def _outcome_availability_manifest_policy() -> dict[str, object]:
    return {
        "required_dataset_field": "label_available_at",
        "canonical_utc_format": "YYYY-MM-DDTHH:MM:SSZ",
        "label_source_tier": LABEL_SOURCE_TIER,
        "label_exchange_exact": LABEL_EXCHANGE_EXACT,
        "decision_hours_utc": dict(DECISION_HOURS_UTC),
        "one_target_date_embargo": True,
        "model_fit_boundaries_persisted_in": [
            "model checkpoints", "oos_point_predictions.parquet",
            "stack_weights.json", "pmf_calibration.json",
        ],
    }


def _version_pair(value: str) -> tuple[int, int]:
    match = re.match(r"^(\d+)\.(\d+)", value)
    return (int(match.group(1)), int(match.group(2))) if match else (0, 0)


def training_runtime_report() -> dict[str, object]:
    """Check the frozen CPU trainer's direct runtime dependencies."""

    requirements = {
        "numpy": "1.26", "scipy": "1.12", "scikit-learn": "1.4",
        "xgboost": "2.0", "torch": "2.2", "pandas": "2.2", "pyarrow": "19.0",
    }
    versions: dict[str, str | None] = {}
    errors: list[str] = []
    for package, minimum in requirements.items():
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = None
        versions[package] = installed
        if installed is None:
            errors.append(f"training dependency is missing: {package}>={minimum}")
        elif _version_pair(installed) < _version_pair(minimum):
            errors.append(
                f"training dependency is too old: {package} {installed} < {minimum}"
            )
    mps_built = mps_available = False
    if versions.get("torch") is not None:
        try:
            import torch

            mps_built = bool(torch.backends.mps.is_built())
            mps_available = bool(torch.backends.mps.is_available())
        except (ImportError, RuntimeError) as error:
            errors.append(f"Torch CPU runtime cannot initialize: {error}")
    return {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "supported_training_device": "cpu",
        "mps_built_diagnostic_only": mps_built,
        "mps_available_diagnostic_only": mps_available,
        "mps_used": False,
        "versions": versions,
        "errors": errors,
    }


def _smoke_ignorable_readiness_error(message: str) -> bool:
    """Return true only for the two gates a partial smoke may relax."""

    return (
        message.startswith("streaming source is not complete:")
        or message == "materialization is a partial non-evaluative archive"
        or bool(re.search(
            r": fold-[^:]+ (?:training|evaluation) rows \d+ < \d+$",
            message,
        ))
    )


def _terminal_empty_lane_record(
    record: Mapping[str, object], *, dates: np.ndarray,
) -> bool:
    """Recognize a materializer-authenticated lane with no usable label rows.

    Empty lanes are never training-ready.  A partial, explicitly
    non-evaluative smoke may skip one only when the materializer recorded the
    exact terminal sparse-lane accounting contract.  This keeps an empty or
    corrupt ordinary dataset from being silently treated as a quarantine.
    """

    return bool(
        len(dates) == 0
        and record.get("status") == "no_evaluable_samples"
        and record.get("samples") == 0
        and record.get("input_shards") == 0
        and record.get("first_date") is None
        and record.get("last_date") is None
    )


def check_streaming_temporal_readiness(
    materialization_manifest: Path,
    *,
    require_complete_source: bool = True,
    require_fold_counts: bool = True,
    allow_partial_archive_non_evaluative: bool = False,
) -> dict[str, object]:
    """Verify the real materialized tensors and every chronological split."""

    materialization_manifest = Path(materialization_manifest)
    errors: list[str] = []
    lanes: dict[str, object] = {}
    source_summary: dict[str, object] = {}
    runtime = training_runtime_report()
    errors.extend(str(error) for error in runtime["errors"])
    try:
        materialized = json.loads(materialization_manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        return {
            "schema_version": READINESS_SCHEMA_VERSION,
            "ready": False,
            "training_ready": False,
            "partial_archive_non_evaluative": False,
            "waived_aggregate_gates": [],
            "masked_observation_gaps": [],
            "protocol_sha256": PROTOCOL_SHA256,
            "errors": [f"materialization manifest is unreadable: {error}"],
        }
    if materialized.get("schema_version") != MATERIALIZATION_SCHEMA_VERSION:
        errors.append("unsupported materialization schema")
    materialized_policy = materialized.get("primary_corpus_policy")
    materialized_policy_hash = materialized.get("primary_corpus_policy_sha256")
    if not isinstance(materialized_policy, dict):
        errors.append("materialization primary corpus policy is missing")
        materialized_policy = {}
    else:
        try:
            _verified_policy, verified_policy_hash = verify_primary_corpus_policy(
                materialized_policy, expected_sites=tuple(LOCATIONS),
            )
        except RuntimeError as error:
            errors.append(str(error))
        else:
            if verified_policy_hash != materialized_policy_hash:
                errors.append("materialization primary corpus policy hash differs")
    source_snapshot_immutable = (
        materialized.get("streaming_manifest_snapshot_immutable") is True
    )
    live_manifest_value = materialized.get("streaming_live_manifest_path")
    live_manifest_hash_at_materialization = materialized.get(
        "streaming_live_manifest_sha256_at_materialization"
    )
    if not source_snapshot_immutable:
        errors.append("materialization does not reference an immutable source snapshot")
    if not isinstance(live_manifest_value, str) or not live_manifest_value:
        errors.append("materialization omits the live source manifest provenance path")
    materialized_partial = materialized.get("partial_archive") is True
    if materialized.get("label_source_tier") != LABEL_SOURCE_TIER:
        errors.append("materialization label source tier differs")
    if materialized.get("label_exchange_exact") is not LABEL_EXCHANGE_EXACT:
        errors.append("materialization exchange-exact label flag differs")
    partial_archive_non_evaluative = bool(
        allow_partial_archive_non_evaluative
        and materialized_partial
    )
    if materialized_partial:
        errors.append("materialization is a partial non-evaluative archive")
    waived_aggregate_gates: list[str] = []
    masked_gaps: list[dict[str, object]] = []
    source_path = _resolve_record_path(
        str(materialized.get("streaming_manifest", "")), materialization_manifest,
    )
    live_manifest_path = _resolve_record_path(
        str(live_manifest_value or ""), materialization_manifest,
    )
    if source_path.resolve() == live_manifest_path.resolve():
        errors.append("materialization source snapshot aliases the live manifest")
    if (
        live_manifest_hash_at_materialization
        != materialized.get("streaming_manifest_sha256")
    ):
        errors.append(
            "source snapshot hash differs from live-manifest hash at materialization"
        )
    if not source_path.is_file():
        errors.append(f"source streaming manifest is missing: {source_path}")
        source = {}
    else:
        expected = materialized.get("streaming_manifest_sha256")
        actual = sha256_file(source_path)
        if actual != expected:
            errors.append("source streaming manifest checksum changed after materialization")
        try:
            source = json.loads(source_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            source = {}
            errors.append(f"source streaming manifest is invalid: {error}")
    if source:
        try:
            source_config, source_policy = verify_primary_root_identity(source)
        except RuntimeError as error:
            source_config = None
            source_policy = {}
            errors.append(str(error))
        configured_sites = tuple(map(str, source.get("config", {}).get("sites", ())))
        if configured_sites != tuple(LOCATIONS):
            errors.append("streaming source does not declare the frozen 20-site ordering")
        if source.get("identity_hash") != materialized.get("config_identity_hash"):
            errors.append("materialization/source configuration identity differs")
        if source_policy != materialized_policy:
            errors.append("source/materialization primary corpus policy differs")
        if require_complete_source and source.get("status") != "complete":
            errors.append(f"streaming source is not complete: {source.get('status')}")
        source_summary = {
            "path": str(source_path),
            "sha256": sha256_file(source_path),
            "snapshot_immutable": source_snapshot_immutable,
            "live_manifest_path": str(live_manifest_value),
            "live_manifest_sha256_at_materialization": (
                live_manifest_hash_at_materialization
            ),
            "schema_version": source.get("schema_version"),
            "identity_hash": source.get("identity_hash"),
            "status": source.get("status"),
            "start_date": source.get("config", {}).get("start_date"),
            "end_date": source.get("config", {}).get("end_date"),
            "chunks": len(source.get("chunks", {})),
        }

    records = materialized.get("datasets", {})
    expected_keys = set(_expected_lane_keys())
    if set(records) != expected_keys:
        errors.append(
            f"materialization lane coverage differs: expected 40, found {len(records)}"
        )
    kind_schema: dict[str, tuple[str, ...]] = {}
    for key in _expected_lane_keys():
        site, kind = key.split("/", 1)
        record = records.get(key)
        if not isinstance(record, dict):
            errors.append(f"missing materialized lane: {key}")
            continue
        path = _resolve_record_path(str(record.get("path", "")), materialization_manifest)
        lane_errors: list[str] = []
        if not path.is_file():
            lane_errors.append(f"dataset is missing: {path}")
        elif path.stat().st_size != int(record.get("byte_count", -1)):
            lane_errors.append("dataset byte count differs from manifest")
        elif sha256_file(path) != record.get("sha256"):
            lane_errors.append("dataset checksum differs from manifest")
        if not lane_errors:
            try:
                with np.load(path, allow_pickle=False) as values:
                    required = {
                        "dates", "label_available_at", "sequence", "target",
                        "baseline", "feature_names",
                        "schema_version", "site", "target_kind",
                        "streaming_dataset_schema_version",
                        "primary_corpus_policy_json",
                        "primary_corpus_policy_sha256",
                        "label_source_tier", "label_exchange_exact",
                    }
                    missing = required - set(values.files)
                    if missing:
                        lane_errors.append(f"arrays are missing: {sorted(missing)}")
                    else:
                        dates = np.asarray(values["dates"], dtype=str)
                        try:
                            label_available_at = _canonical_label_available_at(
                                values["label_available_at"], expected_rows=len(dates),
                            )
                        except ValueError as error:
                            label_available_at = np.asarray([], dtype=str)
                            lane_errors.append(str(error))
                        sequence = np.asarray(values["sequence"])
                        target = np.asarray(values["target"], dtype=np.float64)
                        baseline = np.asarray(values["baseline"], dtype=np.float64)
                        names = tuple(map(str, values["feature_names"].tolist()))
                        if str(values["schema_version"]) != PRIMARY_SITE_SCHEMA_VERSION:
                            lane_errors.append("base feature schema differs")
                        if str(values["site"]) != site:
                            lane_errors.append("dataset site identity differs")
                        if str(values["target_kind"]) != kind:
                            lane_errors.append("dataset target kind differs")
                        try:
                            _validate_label_source_contract(
                                values["label_source_tier"],
                                values["label_exchange_exact"],
                            )
                        except ValueError as error:
                            lane_errors.append(str(error))
                        if str(values["streaming_dataset_schema_version"]) != (
                            MATERIALIZED_DATASET_SCHEMA_VERSION
                        ):
                            lane_errors.append("streaming dataset schema differs")
                        try:
                            dataset_policy = json.loads(str(
                                values["primary_corpus_policy_json"]
                            ))
                        except (ValueError, json.JSONDecodeError):
                            lane_errors.append("dataset primary policy payload is invalid")
                        else:
                            if dataset_policy != materialized_policy:
                                lane_errors.append("dataset primary corpus policy differs")
                            if str(values["primary_corpus_policy_sha256"]) != (
                                materialized_policy_hash
                            ):
                                lane_errors.append(
                                    "dataset primary corpus policy hash differs"
                                )
                        if any(name in ASOS_FEATURES for name in names):
                            lane_errors.append("dataset contains forbidden ASOS channel")
                        if names != PRIMARY_FEATURE_NAMES:
                            lane_errors.append(
                                "dataset primary feature schema differs from exact allowlist"
                            )
                        if (
                            sequence.ndim != 3 or sequence.shape[0] != len(dates)
                            or target.shape != (len(dates),) or baseline.shape != (len(dates),)
                            or sequence.shape[2] != len(names)
                        ):
                            lane_errors.append("dataset tensor shapes are incompatible")
                        terminal_empty = _terminal_empty_lane_record(
                            record, dates=dates,
                        )
                        expected_status = "ready" if len(dates) else "no_evaluable_samples"
                        if (
                            record.get("samples") != len(dates)
                            or record.get("first_date")
                            != (str(dates[0]) if len(dates) else None)
                            or record.get("last_date")
                            != (str(dates[-1]) if len(dates) else None)
                            or record.get("status") != expected_status
                            or (
                                len(dates) > 0
                                and (
                                    type(record.get("input_shards")) is not int
                                    or int(record["input_shards"]) < 1
                                )
                            )
                        ):
                            lane_errors.append(
                                "materialized lane accounting differs from dataset"
                            )
                        if not len(dates):
                            if not (
                                partial_archive_non_evaluative and terminal_empty
                            ):
                                lane_errors.append("lane has no evaluable samples")
                        elif (
                            dates.tolist() != sorted(dates.tolist())
                            or len(set(dates)) != len(dates)
                        ):
                            lane_errors.append("dates are duplicated or unsorted")
                        if not np.all(np.isfinite(target)) or not np.all(np.isfinite(baseline)):
                            lane_errors.append("target or baseline is nonfinite")
                        if np.isinf(sequence).any():
                            lane_errors.append("sequence contains infinity")
                        if not np.allclose(target, np.rint(target), rtol=0.0, atol=1e-6):
                            lane_errors.append("settlement targets are not integer temperatures")
                        if target.size and (target.min() < TEMPERATURE_GRID_F[0] or target.max() > TEMPERATURE_GRID_F[-1]):
                            lane_errors.append("target lies outside frozen PMF support")
                        try:
                            _indices, selected = selected_feature_indices(names)
                        except ValueError as error:
                            lane_errors.append(str(error))
                            selected = ()
                        try:
                            validate_primary_tensor_structure(
                                site=site, kind=kind,
                                dates=dates.tolist(), sequence=sequence,
                                feature_names=names,
                            )
                        except ValueError as error:
                            lane_errors.append(str(error))
                        # Exact half-open lengths vary by fixed standard-time
                        # zone: high 24/25/26, low 36/37/38. The pooled CNN
                        # right-pads only after readiness verifies each source.
                        schema = names
                        previous = kind_schema.get(kind)
                        if previous is None:
                            kind_schema[kind] = schema
                        elif previous != schema:
                            lane_errors.append(f"{kind} temporal schema differs across sites")
                        counts = {}
                        if len(label_available_at) == len(dates):
                            for fold in FOLDS:
                                train, evaluation, selection = _fold_selection(
                                    dates, label_available_at, fold, kind,
                                )
                                counts[fold.name] = {
                                    "train": int(train.sum()),
                                    "evaluation": int(evaluation.sum()),
                                    "training_selection": selection,
                                }
                                if require_fold_counts and int(train.sum()) < fold.minimum_train_rows:
                                    lane_errors.append(
                                        f"{fold.name} training rows {int(train.sum())} < {fold.minimum_train_rows}"
                                    )
                                if require_fold_counts and int(evaluation.sum()) < fold.minimum_evaluation_rows:
                                    lane_errors.append(
                                        f"{fold.name} evaluation rows {int(evaluation.sum())} < {fold.minimum_evaluation_rows}"
                                    )
                        lanes[key] = {
                            "path": str(path),
                            "sha256": record.get("sha256"),
                            "samples": len(dates),
                            "first_date": str(dates[0]) if len(dates) else None,
                            "last_date": str(dates[-1]) if len(dates) else None,
                            "first_label_available_at": (
                                min(label_available_at.tolist())
                                if len(label_available_at) else None
                            ),
                            "last_label_available_at": (
                                max(label_available_at.tolist())
                                if len(label_available_at) else None
                            ),
                            "timeline_steps": int(sequence.shape[1]) if sequence.ndim == 3 else None,
                            "source_features": len(names),
                            "selected_features": len(selected),
                            "finite_fraction": float(np.isfinite(sequence).mean()) if sequence.size else 0.0,
                            "status": record.get("status"),
                            "smoke_skipped_terminal_quarantine": bool(
                                partial_archive_non_evaluative and terminal_empty
                            ),
                            "fold_counts": counts,
                            "errors": lane_errors,
                        }
            except (OSError, ValueError, KeyError) as error:
                lane_errors.append(f"dataset cannot be verified without pickle: {error}")
        if lane_errors:
            errors.extend(f"{key}: {message}" for message in lane_errors)
            lanes.setdefault(key, {"path": str(path), "errors": lane_errors})
    ready = (
        not errors and len(lanes) == 40 and not partial_archive_non_evaluative
    )
    return {
        "schema_version": READINESS_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "ready": ready,
        "training_ready": ready,
        "partial_archive_non_evaluative": partial_archive_non_evaluative,
        "waived_aggregate_gates": waived_aggregate_gates,
        "masked_observation_gaps": masked_gaps,
        # A smoke may waive only archive completion and fold row minima, and
        # may skip a materializer-authenticated terminal empty lane. It still
        # fails on a changed source checksum, missing lane, schema drift,
        # identity mismatch, forbidden ASOS channel, or corrupt tensor.
        "smoke_compatible": bool(
            len(lanes) == 40
            and all(_smoke_ignorable_readiness_error(error) for error in errors)
        ),
        "protocol_sha256": PROTOCOL_SHA256,
        "historical_asos_primary_policy": "absent_from_primary_source_and_tensor",
        "runtime": runtime,
        "materialization_manifest": str(materialization_manifest),
        "materialization_manifest_sha256": sha256_file(materialization_manifest),
        "source": source_summary,
        "lanes": lanes,
        "errors": errors,
    }


@dataclass(slots=True)
class TemporalLane:
    site: str
    kind: str
    dates: np.ndarray
    label_available_at: np.ndarray
    target: np.ndarray
    baseline: np.ndarray
    sequence: np.ndarray
    selected_names: tuple[str, ...]
    source_path: Path
    source_sha256: str
    cache_path: Path
    cache_sha256: str


def build_temporal_cache(
    dataset_path: Path,
    cache_dir: Path,
    *,
    site: str,
    kind: str,
    source_sha256: str | None = None,
) -> TemporalLane:
    """Create/reuse a safe memory-mapped selected-channel cache for one lane."""

    dataset_path, cache_dir = Path(dataset_path), Path(cache_dir)
    try:
        before_stat = dataset_path.stat()
    except OSError as error:
        raise ValueError(f"canonical dataset is unreadable: {dataset_path}") from error
    current_hash = sha256_file(dataset_path)
    if source_sha256 is not None and source_sha256 != current_hash:
        raise ValueError(
            f"canonical dataset current checksum differs from readiness: {dataset_path}"
        )
    source_sha256 = current_hash
    with np.load(dataset_path, allow_pickle=False) as values:
        required = {
            "dates", "label_available_at", "sequence", "target", "baseline",
            "feature_names", "schema_version", "site", "target_kind",
            "streaming_dataset_schema_version", "primary_corpus_policy_json",
            "primary_corpus_policy_sha256", "label_source_tier",
            "label_exchange_exact",
        }
        missing = required - set(values.files)
        if missing:
            raise ValueError(
                f"canonical dataset identity fields are missing: {sorted(missing)}"
            )
        try:
            _validate_label_source_contract(
                values["label_source_tier"], values["label_exchange_exact"],
            )
        except ValueError as error:
            raise ValueError(
                f"canonical dataset label source contract is invalid: {dataset_path}"
            ) from error
        try:
            dataset_policy = json.loads(str(
                values["primary_corpus_policy_json"]
            ))
            policy_sites = tuple(
                str(item["slug"]) for item in dataset_policy["location_contracts"]
            )
            _verified_policy, dataset_policy_hash = verify_primary_corpus_policy(
                dataset_policy, expected_sites=policy_sites,
            )
        except (KeyError, TypeError, ValueError, json.JSONDecodeError, RuntimeError) as error:
            raise ValueError(
                f"canonical dataset corpus policy is invalid: {dataset_path}"
            ) from error
        if (
            str(values["schema_version"]) != PRIMARY_SITE_SCHEMA_VERSION
            or str(values["site"]) != site
            or str(values["target_kind"]) != kind
            or str(values["streaming_dataset_schema_version"])
            != MATERIALIZED_DATASET_SCHEMA_VERSION
            or str(values["primary_corpus_policy_sha256"])
            != dataset_policy_hash
            or any(
                str(name) in ASOS_FEATURES
                for name in values["feature_names"].tolist()
            )
            or tuple(map(str, values["feature_names"].tolist()))
            != PRIMARY_FEATURE_NAMES
        ):
            raise ValueError(f"canonical dataset identity differs: {dataset_path}")
        dates = np.asarray(values["dates"], dtype=str).copy()
        try:
            label_available_at = _canonical_label_available_at(
                values["label_available_at"], expected_rows=len(dates),
            ).copy()
        except (KeyError, ValueError) as error:
            raise ValueError(
                f"canonical dataset label availability is invalid: {dataset_path}"
            ) from error
        target = np.asarray(values["target"], dtype=np.float32).copy()
        baseline = np.asarray(values["baseline"], dtype=np.float32).copy()
        names = tuple(map(str, values["feature_names"].tolist()))
        indices, selected = selected_feature_indices(names)
        tail_shape = (int(values["sequence"].shape[1]), len(indices))
    after_identity_stat = dataset_path.stat()
    if (
        (before_stat.st_dev, before_stat.st_ino, before_stat.st_size,
         before_stat.st_mtime_ns)
        != (after_identity_stat.st_dev, after_identity_stat.st_ino,
            after_identity_stat.st_size, after_identity_stat.st_mtime_ns)
        or sha256_file(dataset_path) != source_sha256
    ):
        raise ValueError(
            f"canonical dataset changed while reading identity: {dataset_path}"
        )
    identity = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "protocol_sha256": PROTOCOL_SHA256,
        "source_path": str(dataset_path),
        "source_sha256": source_sha256,
        "primary_corpus_policy_sha256": dataset_policy_hash,
        "site": site,
        "kind": kind,
        "rows": len(dates),
        "label_available_at_sha256": canonical_hash(
            label_available_at.tolist()
        ),
        "label_source_tier": LABEL_SOURCE_TIER,
        "label_exchange_exact": LABEL_EXCHANGE_EXACT,
        "tail_shape": list(tail_shape),
        "selected_feature_names": list(selected),
        "historical_asos_primary_policy": "absent_from_primary_source_and_tensor",
    }
    fingerprint = canonical_hash(identity)
    root = cache_dir / site / kind
    root.mkdir(parents=True, exist_ok=True)
    cache_path = root / f"{fingerprint[:20]}.npy"
    manifest_path = root / f"{fingerprint[:20]}.json"
    reusable = False
    if cache_path.is_file() and manifest_path.is_file():
        try:
            record = json.loads(manifest_path.read_text(encoding="utf-8"))
            cached = np.load(cache_path, mmap_mode="r", allow_pickle=False)
            reusable = bool(
                record.get("identity") == identity
                and record.get("cache_sha256") == sha256_file(cache_path)
                and cached.shape == (len(dates), *tail_shape)
                and cached.dtype == np.dtype(np.float32)
                and not np.isinf(cached).any()
            )
        except (OSError, ValueError, json.JSONDecodeError):
            reusable = False
    if not reusable:
        temporary = cache_path.with_suffix(".part.npy")
        temporary.unlink(missing_ok=True)
        mapped = np.lib.format.open_memmap(
            temporary, mode="w+", dtype=np.float32,
            shape=(len(dates), *tail_shape),
        )
        with np.load(dataset_path, allow_pickle=False) as values:
            source = values["sequence"]
            for start in range(0, len(dates), 64):
                stop = min(len(dates), start + 64)
                chunk = np.asarray(source[start:stop, :, indices], dtype=np.float32)
                if np.isinf(chunk).any():
                    raise ValueError(f"source sequence contains infinity: {dataset_path}")
                mapped[start:stop] = chunk
        mapped.flush()
        del mapped
        after_copy_stat = dataset_path.stat()
        if (
            (before_stat.st_dev, before_stat.st_ino, before_stat.st_size,
             before_stat.st_mtime_ns)
            != (after_copy_stat.st_dev, after_copy_stat.st_ino,
                after_copy_stat.st_size, after_copy_stat.st_mtime_ns)
            or sha256_file(dataset_path) != source_sha256
        ):
            temporary.unlink(missing_ok=True)
            raise ValueError(
                f"canonical dataset changed while building cache: {dataset_path}"
            )
        os.replace(temporary, cache_path)
        record = {
            "identity": identity,
            "cache_path": str(cache_path),
            "cache_bytes": cache_path.stat().st_size,
            "cache_sha256": sha256_file(cache_path),
            "created_at": datetime.now(UTC).isoformat(),
        }
        atomic_json(manifest_path, record)
    else:
        record = json.loads(manifest_path.read_text(encoding="utf-8"))
    sequence = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    return TemporalLane(
        site, kind, dates, label_available_at, target, baseline, sequence, selected,
        dataset_path, source_sha256, cache_path, str(record["cache_sha256"]),
    )


def summarize_temporal_sequence(sequence: np.ndarray) -> np.ndarray:
    """Deterministic mask-aware summaries for per-lane XGBoost."""

    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim != 3:
        raise ValueError("temporal sequence must have sample,time,feature axes")
    finite = np.isfinite(values)
    count = finite.sum(axis=1)
    clean = np.where(finite, values, 0.0)
    mean = clean.sum(axis=1) / np.maximum(count, 1)
    minimum = np.where(finite, values, np.inf).min(axis=1)
    maximum = np.where(finite, values, -np.inf).max(axis=1)
    first_index = np.argmax(finite, axis=1)
    last_index = values.shape[1] - 1 - np.argmax(finite[:, ::-1, :], axis=1)
    rows = np.arange(len(values))[:, None]
    columns = np.arange(values.shape[2])[None, :]
    first = values[rows, first_index, columns]
    last = values[rows, last_index, columns]
    present = count > 0
    for statistic in (mean, minimum, maximum, first, last):
        statistic[~present] = np.nan
    change = last - first
    coverage = count / values.shape[1]
    return np.stack(
        (mean, minimum, maximum, first, last, change, coverage), axis=2,
    ).reshape(len(values), -1).astype(np.float32)


def summary_feature_names(selected_names: Sequence[str]) -> tuple[str, ...]:
    return tuple(
        f"{name}__{statistic}"
        for name in selected_names for statistic in SUMMARY_STATISTICS
    ) + ("weather_baseline_f", "day_sin", "day_cos")


def xgboost_matrix(lane: TemporalLane) -> tuple[np.ndarray, tuple[str, ...]]:
    summary = summarize_temporal_sequence(lane.sequence)
    days = np.asarray([
        date.fromisoformat(str(value)).timetuple().tm_yday for value in lane.dates
    ])
    angle = 2.0 * np.pi * days / 365.25
    matrix = np.column_stack((
        summary, lane.baseline, np.sin(angle), np.cos(angle),
    )).astype(np.float32)
    return matrix, summary_feature_names(lane.selected_names)


def _lane_records(lanes: Sequence[TemporalLane], masks: Sequence[np.ndarray]):
    records = []
    lane_counts = [int(np.asarray(mask, dtype=bool).sum()) for mask in masks]
    if not all(lane_counts):
        raise ValueError("pooled temporal selection contains an empty lane")
    total = sum(lane_counts)
    for lane_index, (lane, mask, count) in enumerate(zip(lanes, masks, lane_counts, strict=True)):
        weight = total / (len(lanes) * count)
        records.extend(
            (lane_index, int(row), float(weight))
            for row in np.flatnonzero(np.asarray(mask, dtype=bool))
        )
    return records


def fit_input_normalization(
    lanes: Sequence[TemporalLane], train_masks: Sequence[np.ndarray],
) -> dict[str, np.ndarray | float]:
    """Fit channel/target moments using only a fold's training dates."""

    channels = len(lanes[0].selected_names)
    total = np.zeros(channels, dtype=np.float64)
    squared = np.zeros(channels, dtype=np.float64)
    count = np.zeros(channels, dtype=np.int64)
    residuals = []
    baselines = []
    for lane, mask in zip(lanes, train_masks, strict=True):
        if lane.selected_names != lanes[0].selected_names:
            raise ValueError("pooled temporal selected feature schema differs")
        indices = np.flatnonzero(mask)
        for start in range(0, len(indices), 256):
            chunk = np.asarray(lane.sequence[indices[start:start + 256]], dtype=np.float32)
            finite = np.isfinite(chunk)
            clean = np.where(finite, chunk, 0.0)
            total += clean.sum(axis=(0, 1), dtype=np.float64)
            squared += np.square(clean).sum(axis=(0, 1), dtype=np.float64)
            count += finite.sum(axis=(0, 1), dtype=np.int64)
        residuals.append((lane.target[mask] - lane.baseline[mask]).astype(np.float64))
        baselines.append(lane.baseline[mask].astype(np.float64))
    observed = count > 0
    mean = np.divide(total, count, out=np.zeros_like(total), where=observed)
    second = np.divide(squared, count, out=np.ones_like(squared), where=observed)
    variance = np.maximum(second - np.square(mean), 1e-6)
    variance[~observed] = 1.0
    residual = np.concatenate(residuals)
    baseline = np.concatenate(baselines)
    return {
        "input_mean": mean.astype(np.float32),
        "input_scale": np.sqrt(variance).astype(np.float32),
        "input_observed": observed,
        "residual_mean": float(residual.mean()),
        "residual_scale": float(max(residual.std(), 1e-3)),
        "baseline_mean": float(baseline.mean()),
        "baseline_scale": float(max(baseline.std(), 1e-3)),
    }


def _pad_temporal_batch(
    sequences: Sequence[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Right-pad variable local-time horizons and return a validity mask."""

    rows = tuple(np.asarray(value, dtype=np.float32) for value in sequences)
    if not rows or any(value.ndim != 2 or value.shape[0] < 1 for value in rows):
        raise ValueError("temporal batch contains an empty or non-matrix sequence")
    channels = rows[0].shape[1]
    if any(value.shape[1] != channels for value in rows):
        raise ValueError("temporal batch channel schemas differ")
    maximum = max(value.shape[0] for value in rows)
    padded = np.full((len(rows), maximum, channels), np.nan, dtype=np.float32)
    valid = np.zeros((len(rows), maximum), dtype=bool)
    for index, value in enumerate(rows):
        padded[index, :value.shape[0]] = value
        valid[index, :value.shape[0]] = True
    return padded, valid


def make_temporal_cnn(
    input_channels: int,
    input_mean: np.ndarray,
    input_scale: np.ndarray,
    *,
    site_count: int = 20,
):
    """Construct the frozen small mask-aware CPU temporal network."""

    import torch
    from torch import nn

    config = FROZEN_PROTOCOL["components"]["temporal_cnn"]

    class CompactTemporalCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("input_mean", torch.as_tensor(input_mean, dtype=torch.float32))
            self.register_buffer("input_scale", torch.as_tensor(input_scale, dtype=torch.float32))
            width = int(config["temporal_width"])
            kernel = int(config["kernel_size"])
            self.encoder = nn.Sequential(
                nn.Conv1d(input_channels * 2 + 1, width, kernel, padding=kernel // 2),
                nn.GELU(),
                nn.Conv1d(width, width, kernel, padding=kernel // 2),
                nn.GELU(),
            )
            self.site_embedding = nn.Embedding(site_count, int(config["site_embedding_dim"]))
            fusion = width * 2 + int(config["site_embedding_dim"]) + 3
            self.head = nn.Sequential(
                nn.Linear(fusion, int(config["head_width"])),
                nn.GELU(),
                nn.Dropout(float(config["dropout"])),
                nn.Linear(int(config["head_width"]), 1),
            )

        def forward(
            self, values, timestep_valid, site_index, baseline_scaled, seasonal,
        ):
            timestep_valid = timestep_valid.bool()
            available = torch.isfinite(values) & timestep_valid[:, :, None]
            normalized = torch.where(
                available,
                (values - self.input_mean) / self.input_scale,
                torch.zeros_like(values),
            )
            encoded = self.encoder(torch.cat((
                normalized, available.float(), timestep_valid[:, :, None].float(),
            ), dim=2).transpose(1, 2))
            valid = timestep_valid[:, None, :]
            mean = (encoded * valid).sum(dim=2) / valid.sum(dim=2).clamp_min(1)
            maximum = encoded.masked_fill(~valid, -torch.inf).amax(dim=2)
            pooled = torch.cat((mean, maximum), dim=1)
            fusion = torch.cat((
                pooled, self.site_embedding(site_index), baseline_scaled[:, None], seasonal,
            ), dim=1)
            return self.head(fusion).squeeze(1)

    return CompactTemporalCNN()


def gaussian_integer_pmf(mean: float, bias: float, sigma: float) -> np.ndarray:
    from scipy.special import ndtr

    sigma = max(1.0, float(sigma))
    center = float(mean) + float(bias)
    mass = (
        ndtr((TEMPERATURE_GRID_F + 0.5 - center) / sigma)
        - ndtr((TEMPERATURE_GRID_F - 0.5 - center) / sigma)
    )
    total = float(mass.sum())
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Gaussian integer PMF has invalid mass")
    return np.asarray(mass / total, dtype=np.float64)


def temperature_pmf_scores(
    targets: Sequence[float], pmfs: Sequence[Sequence[float]],
) -> dict[str, float]:
    log_loss, crps = [], []
    for target, values in zip(targets, pmfs, strict=True):
        probability = np.asarray(values, dtype=np.float64)
        index = int(round(float(target) - TEMPERATURE_GRID_F[0]))
        if not 0 <= index < len(TEMPERATURE_GRID_F):
            raise ValueError("target lies outside temperature grid")
        log_loss.append(-math.log(max(1e-12, float(probability[index]))))
        observed = (TEMPERATURE_GRID_F >= float(target)).astype(np.float64)
        crps.append(float(np.square(np.cumsum(probability) - observed).sum()))
    return {
        "temperature_log_loss": float(np.mean(log_loss)),
        "temperature_crps_f": float(np.mean(crps)),
    }


def artifact_inventory(root: Path, *, exclude: Iterable[Path] = ()) -> list[dict[str, object]]:
    root = Path(root)
    excluded = {Path(value).resolve() for value in exclude}
    output = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.resolve() not in excluded and not path.name.endswith(".part"):
            output.append({
                "path": path.relative_to(root).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    return output


def smoke_streaming_temporal(
    materialization_manifest: Path,
    cache_dir: Path,
) -> dict[str, object]:
    """Exercise real tensors, summaries and a forward pass without fitting."""

    import torch

    # Run the full check so the report cannot accidentally call a partial
    # archive training-ready.  Only the two explicitly smoke-relaxable errors
    # are ignored below.
    readiness = check_streaming_temporal_readiness(
        materialization_manifest,
        allow_partial_archive_non_evaluative=True,
    )
    structural_errors = [
        error for error in readiness.get("errors", ())
        if not _smoke_ignorable_readiness_error(error)
    ]
    if structural_errors:
        raise ValueError(f"partial materialization is not smoke-compatible: {structural_errors[:3]}")
    lanes = []
    skipped_terminal_quarantines: list[str] = []
    for key in _expected_lane_keys():
        site, kind = key.split("/")
        record = readiness["lanes"][key]
        if record.get("smoke_skipped_terminal_quarantine") is True:
            skipped_terminal_quarantines.append(key)
            continue
        lanes.append(build_temporal_cache(
            Path(record["path"]), cache_dir,
            site=site, kind=kind, source_sha256=str(record["sha256"]),
        ))
    high = [lane for lane in lanes if lane.kind == "high"]
    if not high or not any(lane.kind == "low" for lane in lanes):
        raise ValueError("partial materialization has no active high/low smoke lanes")
    masks = [np.ones(len(lane.dates), dtype=bool) for lane in high]
    normalization = fit_input_normalization(high, masks)
    model = make_temporal_cnn(
        len(high[0].selected_names),
        normalization["input_mean"], normalization["input_scale"],
    )
    model.eval()
    # Exercise every authentic high-lane timeline length without depending on
    # fixed site indices that may be terminally quarantined in a sparse pilot.
    chosen_by_length: dict[int, TemporalLane] = {}
    for lane in high:
        chosen_by_length.setdefault(int(lane.sequence.shape[1]), lane)
    chosen = tuple(chosen_by_length[length] for length in sorted(chosen_by_length))
    samples, timestep_valid = _pad_temporal_batch([
        np.asarray(lane.sequence[0], dtype=np.float32) for lane in chosen
    ])
    baselines = np.asarray([lane.baseline[0] for lane in chosen], dtype=np.float32)
    baseline_scaled = (
        baselines - normalization["baseline_mean"]
    ) / normalization["baseline_scale"]
    seasonal = []
    for lane in chosen:
        day = date.fromisoformat(str(lane.dates[0])).timetuple().tm_yday
        angle = 2.0 * math.pi * day / 365.25
        seasonal.append((math.sin(angle), math.cos(angle)))
    with torch.no_grad():
        output = model(
            torch.as_tensor(samples), torch.as_tensor(timestep_valid),
            torch.as_tensor([tuple(LOCATIONS).index(lane.site) for lane in chosen]),
            torch.as_tensor(baseline_scaled, dtype=torch.float32),
            torch.as_tensor(seasonal, dtype=torch.float32),
        ).numpy()
    summary = summarize_temporal_sequence(high[0].sequence)
    return {
        "schema_version": "kalshiwx_streaming_temporal_smoke_v4",
        "created_at": datetime.now(UTC).isoformat(),
        "real_data_only": True,
        "model_fitted": False,
        "model_artifact_written": False,
        "protocol_sha256": PROTOCOL_SHA256,
        "materialization_manifest": readiness["materialization_manifest"],
        "materialization_manifest_sha256": readiness[
            "materialization_manifest_sha256"
        ],
        "streaming_source_snapshot": readiness["source"]["path"],
        "streaming_source_snapshot_sha256": readiness["source"]["sha256"],
        "streaming_source_snapshot_immutable": readiness["source"][
            "snapshot_immutable"
        ],
        "streaming_live_manifest_path": readiness["source"][
            "live_manifest_path"
        ],
        "streaming_live_manifest_sha256_at_materialization": readiness[
            "source"
        ]["live_manifest_sha256_at_materialization"],
        "streaming_source_identity_hash": readiness["source"]["identity_hash"],
        "declared_lanes": len(_expected_lane_keys()),
        "exercised_lanes": len(lanes),
        "skipped_terminal_quarantine_lanes": skipped_terminal_quarantines,
        # Backward-compatible count, now explicitly the number exercised.
        "lanes": len(lanes),
        "dates_per_lane": {f"{lane.site}/{lane.kind}": len(lane.dates) for lane in lanes},
        "selected_features": len(high[0].selected_names),
        "high_timeline_steps": int(high[0].sequence.shape[1]),
        "low_timeline_steps": int(next(lane for lane in lanes if lane.kind == "low").sequence.shape[1]),
        "high_timeline_steps_observed": sorted({
            int(lane.sequence.shape[1]) for lane in lanes if lane.kind == "high"
        }),
        "low_timeline_steps_observed": sorted({
            int(lane.sequence.shape[1]) for lane in lanes if lane.kind == "low"
        }),
        "variable_length_right_padding_exercised": len({
            int(lane.sequence.shape[1]) for lane in lanes
        }) > 2,
        "xgboost_summary_shape": list(summary.shape),
        "cnn_forward_shape": list(output.shape),
        "cnn_forward_finite": bool(np.isfinite(output).all()),
        "historical_asos_primary_policy": "absent_from_primary_source_and_tensor",
        "source_ready_for_full_training": bool(readiness["ready"]),
        "partial_archive_non_evaluative": bool(
            readiness["partial_archive_non_evaluative"]
        ),
        "waived_aggregate_gates": readiness["waived_aggregate_gates"],
        "masked_observation_gaps": readiness["masked_observation_gaps"],
    }


def _atomic_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def _verified_checkpoint(record_path: Path, identity: Mapping[str, object]):
    if not record_path.is_file():
        return None
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if record.get("identity") != dict(identity):
        raise RuntimeError(
            f"checkpoint belongs to a different frozen run: {record_path}; "
            "use a separate output directory"
        )
    for artifact in record.get("artifacts", ()):
        path = Path(str(artifact["path"]))
        if (
            not path.is_file()
            or path.stat().st_size != int(artifact["bytes"])
            or sha256_file(path) != artifact["sha256"]
        ):
            return None
    return record


def _artifact(path: Path) -> dict[str, object]:
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def fit_lane_xgboost_fold(
    lane: TemporalLane,
    matrix: np.ndarray,
    feature_names: Sequence[str],
    fold: WeatherFold,
    output_dir: Path,
    *,
    threads: int = 10,
) -> np.ndarray:
    """Fit/reuse one native per-lane XGBoost residual model."""

    import xgboost as xgb

    if threads < 1:
        raise ValueError("XGBoost threads must be positive")
    train, evaluation, training_selection = _fold_selection(
        lane.dates, lane.label_available_at, fold, lane.kind,
    )
    if int(train.sum()) < fold.minimum_train_rows or int(evaluation.sum()) < fold.minimum_evaluation_rows:
        raise ValueError(f"{lane.site}/{lane.kind} is not ready for {fold.name}")
    root = Path(output_dir) / "models" / fold.name / "xgboost" / lane.site / lane.kind
    model_path = root / "model.ubj"
    predictions_path = root / "evaluation_predictions.npz"
    record_path = root / "checkpoint.json"
    identity = {
        "schema_version": "kalshiwx_streaming_temporal_xgboost_checkpoint_v3",
        "protocol_sha256": PROTOCOL_SHA256,
        "source_sha256": lane.source_sha256,
        "cache_sha256": lane.cache_sha256,
        "feature_schema_sha256": canonical_hash(list(feature_names)),
        "site": lane.site,
        "kind": lane.kind,
        "fold": asdict(fold),
        "training_selection": training_selection,
        "label_available_at_sha256": canonical_hash(
            lane.label_available_at.tolist()
        ),
        "threads": int(threads),
    }
    record = _verified_checkpoint(record_path, identity)
    if record is not None:
        with np.load(predictions_path, allow_pickle=False) as saved:
            required = {
                "dates", "prediction", "actual", "baseline",
                "label_available_at", "protocol_sha256",
            }
            if required - set(saved.files):
                raise RuntimeError(f"XGBoost checkpoint arrays changed: {record_path}")
            dates = np.asarray(saved["dates"], dtype=str)
            prediction = np.asarray(saved["prediction"], dtype=np.float32)
            actual = np.asarray(saved["actual"], dtype=np.float32)
            baseline = np.asarray(saved["baseline"], dtype=np.float32)
            try:
                availability = _canonical_label_available_at(
                    saved["label_available_at"], expected_rows=len(dates),
                )
            except ValueError as error:
                raise RuntimeError(
                    f"XGBoost checkpoint availability changed: {record_path}"
                ) from error
            expected_dates = lane.dates[evaluation]
            expected_availability = lane.label_available_at[evaluation]
            if (
                dates.tolist() != expected_dates.tolist()
                or availability.tolist() != expected_availability.tolist()
                or prediction.shape != (len(dates),)
                or actual.shape != (len(dates),)
                or baseline.shape != (len(dates),)
                or not np.isfinite(prediction).all()
                or not np.isfinite(actual).all()
                or not np.isfinite(baseline).all()
                or not np.array_equal(actual, lane.target[evaluation])
                or not np.array_equal(baseline, lane.baseline[evaluation])
                or str(saved["protocol_sha256"]) != PROTOCOL_SHA256
            ):
                raise RuntimeError(f"XGBoost checkpoint payload changed: {record_path}")
            return prediction

    config = FROZEN_PROTOCOL["components"]["xgboost"]
    residual = lane.target - lane.baseline
    # Use XGBoost's native API rather than the sklearn wrapper.  Besides keeping
    # serialization unambiguously native, this avoids the wrapper's asynchronous
    # array-interface conversion pool, which can survive interpreter shutdown on
    # Python 3.13 / XGBoost 3.x after a larger pytest run.
    dtrain = xgb.DMatrix(
        matrix[train], label=residual[train],
        feature_names=list(feature_names), nthread=threads,
    )
    devaluation = xgb.DMatrix(
        matrix[evaluation], feature_names=list(feature_names), nthread=threads,
    )
    booster = xgb.train(
        {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "tree_method": str(config["tree_method"]),
            "max_depth": int(config["max_depth"]),
            "eta": float(config["learning_rate"]),
            "min_child_weight": float(config["min_child_weight"]),
            "subsample": float(config["subsample"]),
            "colsample_bytree": float(config["colsample_bytree"]),
            "alpha": float(config["reg_alpha"]),
            "lambda": float(config["reg_lambda"]),
            "seed": int(config["seed"]),
            "nthread": int(threads),
            "verbosity": 0,
        },
        dtrain,
        num_boost_round=int(config["n_estimators"]),
    )
    prediction = lane.baseline[evaluation] + booster.predict(devaluation)
    root.mkdir(parents=True, exist_ok=True)
    temporary_model = root / "model.part.ubj"
    booster.save_model(temporary_model)
    os.replace(temporary_model, model_path)
    # Release native matrices before fitting the next lane.  This both caps peak
    # memory and prevents native worker state accumulating across 160 fits.
    del booster, devaluation, dtrain
    gc.collect()
    _atomic_npz(
        predictions_path,
        dates=lane.dates[evaluation], prediction=np.asarray(prediction, dtype=np.float32),
        actual=lane.target[evaluation], baseline=lane.baseline[evaluation],
        label_available_at=lane.label_available_at[evaluation],
        protocol_sha256=np.asarray(PROTOCOL_SHA256),
    )
    record = {
        "identity": identity,
        "created_at": datetime.now(UTC).isoformat(),
        "train_rows": int(train.sum()),
        "evaluation_rows": int(evaluation.sum()),
        "train_start": str(lane.dates[train][0]),
        "train_end": str(lane.dates[train][-1]),
        "evaluation_start": str(lane.dates[evaluation][0]),
        "evaluation_end": str(lane.dates[evaluation][-1]),
        "training_selection": training_selection,
        "artifacts": [_artifact(model_path), _artifact(predictions_path)],
    }
    atomic_json(record_path, record)
    return np.asarray(prediction, dtype=np.float32)


def fit_pooled_cnn_fold(
    lanes: Sequence[TemporalLane],
    fold: WeatherFold,
    output_dir: Path,
    *,
    torch_threads: int = 8,
) -> dict[tuple[str, str, str], float]:
    """Fit/reuse one pooled high or low temporal CNN on CPU."""

    import torch
    from torch.utils.data import DataLoader, Dataset

    lanes = tuple(lanes)
    if not lanes or len({lane.kind for lane in lanes}) != 1:
        raise ValueError("pooled CNN lanes must contain one nonempty target kind")
    if tuple(lane.site for lane in lanes) != tuple(LOCATIONS):
        raise ValueError("pooled CNN requires the frozen 20-site ordering")
    if torch_threads < 1:
        raise ValueError("Torch threads must be positive")
    kind = lanes[0].kind
    selections = tuple(
        _fold_selection(lane.dates, lane.label_available_at, fold, lane.kind)
        for lane in lanes
    )
    train_masks = tuple(value[0] for value in selections)
    evaluation_masks = tuple(value[1] for value in selections)
    training_selections = tuple(value[2] for value in selections)
    for lane, train, evaluation in zip(lanes, train_masks, evaluation_masks, strict=True):
        if int(train.sum()) < fold.minimum_train_rows or int(evaluation.sum()) < fold.minimum_evaluation_rows:
            raise ValueError(f"{lane.site}/{kind} is not ready for pooled {fold.name}")
    root = Path(output_dir) / "models" / fold.name / "temporal_cnn" / kind
    state_path = root / "state.npz"
    normalization_path = root / "normalization.npz"
    predictions_path = root / "evaluation_predictions.npz"
    record_path = root / "checkpoint.json"
    identity = {
        "schema_version": "kalshiwx_streaming_temporal_cnn_checkpoint_v3",
        "protocol_sha256": PROTOCOL_SHA256,
        "sources": [
            {"site": lane.site, "sha256": lane.source_sha256, "cache_sha256": lane.cache_sha256}
            for lane in lanes
        ],
        "selected_features_sha256": canonical_hash(list(lanes[0].selected_names)),
        "kind": kind,
        "fold": asdict(fold),
        "training_selections": [
            {"site": lane.site, **selection}
            for lane, selection in zip(lanes, training_selections, strict=True)
        ],
        "torch_threads": int(torch_threads),
    }
    record = _verified_checkpoint(record_path, identity)
    if record is not None:
        with np.load(predictions_path, allow_pickle=False) as saved:
            required = {
                "sites", "dates", "label_available_at", "prediction",
                "protocol_sha256",
            }
            if required - set(saved.files):
                raise RuntimeError(f"CNN checkpoint arrays changed: {record_path}")
            sites = saved["sites"].astype(str)
            dates = saved["dates"].astype(str)
            try:
                availability = _canonical_label_available_at(
                    saved["label_available_at"], expected_rows=len(dates),
                )
            except ValueError as error:
                raise RuntimeError(
                    f"CNN checkpoint availability changed: {record_path}"
                ) from error
            values = saved["prediction"].astype(np.float32)
            expected_sites = np.concatenate([
                np.full(int(mask.sum()), lane.site, dtype=str)
                for lane, mask in zip(lanes, evaluation_masks, strict=True)
            ])
            expected_dates = np.concatenate([
                lane.dates[mask]
                for lane, mask in zip(lanes, evaluation_masks, strict=True)
            ])
            expected_availability = np.concatenate([
                lane.label_available_at[mask]
                for lane, mask in zip(lanes, evaluation_masks, strict=True)
            ])
            if (
                sites.tolist() != expected_sites.tolist()
                or dates.tolist() != expected_dates.tolist()
                or availability.tolist() != expected_availability.tolist()
                or values.shape != (len(dates),)
                or not np.isfinite(values).all()
                or str(saved["protocol_sha256"]) != PROTOCOL_SHA256
            ):
                raise RuntimeError(f"CNN checkpoint payload changed: {record_path}")
            return {
                (str(site), kind, str(target_date)): float(value)
                for site, target_date, value in zip(sites, dates, values, strict=True)
            }

    normalization = fit_input_normalization(lanes, train_masks)
    train_records = _lane_records(lanes, train_masks)
    config = FROZEN_PROTOCOL["components"]["temporal_cnn"]

    class TrainingRows(Dataset):
        def __len__(self):
            return len(train_records)

        def __getitem__(self, item):
            lane_index, row, weight = train_records[item]
            lane = lanes[lane_index]
            target_day = date.fromisoformat(str(lane.dates[row]))
            angle = 2.0 * math.pi * target_day.timetuple().tm_yday / 365.25
            return (
                np.array(lane.sequence[row], dtype=np.float32, copy=True),
                np.int64(lane_index),
                np.float32((lane.baseline[row] - normalization["baseline_mean"]) / normalization["baseline_scale"]),
                np.asarray((math.sin(angle), math.cos(angle)), dtype=np.float32),
                np.float32(
                    ((lane.target[row] - lane.baseline[row]) - normalization["residual_mean"])
                    / normalization["residual_scale"]
                ),
                np.float32(weight),
            )

    def collate_training_rows(batch):
        values, timestep_valid = _pad_temporal_batch([item[0] for item in batch])
        return (
            torch.as_tensor(values),
            torch.as_tensor(timestep_valid),
            torch.as_tensor([item[1] for item in batch], dtype=torch.int64),
            torch.as_tensor([item[2] for item in batch], dtype=torch.float32),
            torch.as_tensor(np.stack([item[3] for item in batch]), dtype=torch.float32),
            torch.as_tensor([item[4] for item in batch], dtype=torch.float32),
            torch.as_tensor([item[5] for item in batch], dtype=torch.float32),
        )

    torch.manual_seed(int(config["seed"]))
    np.random.seed(int(config["seed"]))
    torch.set_num_threads(torch_threads)
    torch.use_deterministic_algorithms(True)
    model = make_temporal_cnn(
        len(lanes[0].selected_names),
        normalization["input_mean"], normalization["input_scale"],
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    generator = torch.Generator().manual_seed(int(config["seed"]))
    loader = DataLoader(
        TrainingRows(), batch_size=int(config["batch_size"]), shuffle=True,
        num_workers=0, generator=generator, collate_fn=collate_training_rows,
    )
    model.train()
    loss_history = []
    for epoch in range(1, int(config["epochs"]) + 1):
        loss_total, weight_total = 0.0, 0.0
        for (
            values, timestep_valid, site_index, baseline_scaled, seasonal,
            target_scaled, weight,
        ) in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                values, timestep_valid, site_index, baseline_scaled, seasonal,
            )
            loss = (weight * torch.square(prediction - target_scaled)).sum() / weight.sum()
            loss.backward()
            optimizer.step()
            loss_total += float((weight * torch.square(prediction.detach() - target_scaled)).sum())
            weight_total += float(weight.sum())
        loss_history.append(loss_total / weight_total)
        print(
            f"[temporal-cnn] {fold.name} {kind} epoch {epoch:02d}/"
            f"{config['epochs']}: weighted_mse={loss_history[-1]:.6f}",
            flush=True,
        )

    model.eval()
    predicted_sites, predicted_dates, predicted_availability, predicted_values = [], [], [], []
    with torch.no_grad():
        for lane_index, (lane, evaluation) in enumerate(zip(lanes, evaluation_masks, strict=True)):
            indices = np.flatnonzero(evaluation)
            for start in range(0, len(indices), int(config["batch_size"])):
                selected = indices[start:start + int(config["batch_size"])]
                values = torch.as_tensor(
                    np.array(lane.sequence[selected], dtype=np.float32, copy=True),
                )
                baseline = lane.baseline[selected]
                baseline_scaled = torch.as_tensor(
                    (baseline - normalization["baseline_mean"]) / normalization["baseline_scale"],
                    dtype=torch.float32,
                )
                seasonal = []
                for target_date in lane.dates[selected]:
                    day = date.fromisoformat(str(target_date)).timetuple().tm_yday
                    angle = 2.0 * math.pi * day / 365.25
                    seasonal.append((math.sin(angle), math.cos(angle)))
                standardized = model(
                    values,
                    torch.ones(values.shape[:2], dtype=torch.bool),
                    torch.full((len(selected),), lane_index, dtype=torch.int64),
                    baseline_scaled,
                    torch.as_tensor(seasonal, dtype=torch.float32),
                ).numpy()
                prediction = baseline + (
                    standardized * normalization["residual_scale"]
                    + normalization["residual_mean"]
                )
                predicted_sites.extend([lane.site] * len(selected))
                predicted_dates.extend(lane.dates[selected].tolist())
                predicted_availability.extend(
                    lane.label_available_at[selected].tolist()
                )
                predicted_values.extend(map(float, prediction))

    root.mkdir(parents=True, exist_ok=True)
    state = {
        key: tensor.detach().cpu().numpy()
        for key, tensor in model.state_dict().items()
    }
    _atomic_npz(
        state_path, **state,
        protocol_sha256=np.asarray(PROTOCOL_SHA256),
        architecture=np.asarray("compact_variable_length_masked_temporal_cnn_v3"),
    )
    _atomic_npz(
        normalization_path,
        input_mean=normalization["input_mean"], input_scale=normalization["input_scale"],
        input_observed=normalization["input_observed"],
        residual_mean=np.asarray(normalization["residual_mean"]),
        residual_scale=np.asarray(normalization["residual_scale"]),
        baseline_mean=np.asarray(normalization["baseline_mean"]),
        baseline_scale=np.asarray(normalization["baseline_scale"]),
        selected_feature_names=np.asarray(lanes[0].selected_names),
    )
    _atomic_npz(
        predictions_path,
        sites=np.asarray(predicted_sites), dates=np.asarray(predicted_dates),
        label_available_at=np.asarray(predicted_availability),
        prediction=np.asarray(predicted_values, dtype=np.float32),
        protocol_sha256=np.asarray(PROTOCOL_SHA256),
    )
    record = {
        "identity": identity,
        "created_at": datetime.now(UTC).isoformat(),
        "train_rows": len(train_records),
        "evaluation_rows": len(predicted_values),
        "epochs": int(config["epochs"]),
        "loss_history": loss_history,
        "safe_state_format": "numeric_npz_no_pickle",
        "training_selections": [
            {"site": lane.site, **selection}
            for lane, selection in zip(lanes, training_selections, strict=True)
        ],
        "artifacts": [
            _artifact(state_path), _artifact(normalization_path), _artifact(predictions_path),
        ],
    }
    atomic_json(record_path, record)
    return {
        (str(site), kind, str(target_date)): float(value)
        for site, target_date, value in zip(
            predicted_sites, predicted_dates, predicted_values, strict=True,
        )
    }


def _write_parquet_atomic(frame, path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temporary, compression="zstd")
    os.replace(temporary, path)


def train_streaming_temporal(
    materialization_manifest: Path,
    output_dir: Path,
    *,
    cache_dir: Path | None = None,
    xgboost_threads: int = 10,
    torch_threads: int = 8,
) -> dict[str, object]:
    """Train the complete frozen 40-lane weather stack and calibrated PMFs."""

    import pandas as pd

    materialization_manifest, output_dir = Path(materialization_manifest), Path(output_dir)
    cache_dir = Path(cache_dir or (output_dir / "cache"))
    readiness = check_streaming_temporal_readiness(materialization_manifest)
    if not readiness.get("ready"):
        raise ValueError(
            f"streaming temporal corpus is not ready ({len(readiness.get('errors', ())) } errors); "
            "run check_streaming_temporal_readiness first"
        )
    expected_fold_training_selections = {
        fold.name: {
            key: readiness["lanes"][key]["fold_counts"][fold.name][
                "training_selection"
            ]
            for key in _expected_lane_keys()
        }
        for fold in FOLDS
    }
    expected_outcome_availability_policy = (
        _outcome_availability_manifest_policy()
    )
    existing_manifest = output_dir / "manifest.json"
    if existing_manifest.exists():
        existing = json.loads(existing_manifest.read_text(encoding="utf-8"))
        if (
            existing.get("protocol_sha256") == PROTOCOL_SHA256
            and existing.get("materialization_manifest_sha256")
            == readiness["materialization_manifest_sha256"]
            and existing.get("schema_version") == TRAINING_SCHEMA_VERSION
            and existing.get("outcome_availability_policy")
            == expected_outcome_availability_policy
            and existing.get("fold_training_selections")
            == expected_fold_training_selections
        ):
            for artifact in existing.get("artifacts", ()):
                path = output_dir / str(artifact["path"])
                if (
                    not path.is_file()
                    or path.stat().st_size != int(artifact["bytes"])
                    or sha256_file(path) != artifact["sha256"]
                ):
                    raise RuntimeError(f"completed training artifact failed verification: {path}")
            return existing
        raise RuntimeError("output directory contains another completed training identity")
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "protocol.json", {
        "protocol_sha256": PROTOCOL_SHA256, "protocol": FROZEN_PROTOCOL,
    })
    atomic_json(output_dir / "readiness.json", readiness)

    lanes = []
    for key in _expected_lane_keys():
        site, kind = key.split("/")
        record = readiness["lanes"][key]
        lanes.append(build_temporal_cache(
            Path(record["path"]), cache_dir, site=site, kind=kind,
            source_sha256=str(record["sha256"]),
        ))
    by_key = {(lane.site, lane.kind): lane for lane in lanes}
    matrices: dict[tuple[str, str], tuple[np.ndarray, tuple[str, ...]]] = {}
    for lane in lanes:
        print(f"[summary] {lane.site}/{lane.kind}", flush=True)
        matrices[(lane.site, lane.kind)] = xgboost_matrix(lane)

    rows = []
    for fold in FOLDS:
        print(f"[fold] {fold.name}: {fold.role}", flush=True)
        xgb_predictions = {}
        for lane in lanes:
            matrix, feature_names = matrices[(lane.site, lane.kind)]
            xgb_predictions[(lane.site, lane.kind)] = fit_lane_xgboost_fold(
                lane, matrix, feature_names, fold, output_dir,
                threads=xgboost_threads,
            )
        cnn_predictions = {}
        for kind in ("high", "low"):
            selected_lanes = tuple(by_key[(site, kind)] for site in LOCATIONS)
            cnn_predictions.update(fit_pooled_cnn_fold(
                selected_lanes, fold, output_dir, torch_threads=torch_threads,
            ))
        for lane in lanes:
            _train, evaluation, model_training_selection = _fold_selection(
                lane.dates, lane.label_available_at, fold, lane.kind,
            )
            dates = lane.dates[evaluation]
            xgb = xgb_predictions[(lane.site, lane.kind)]
            for position, target_date in enumerate(dates):
                cnn_key = (lane.site, lane.kind, str(target_date))
                if cnn_key not in cnn_predictions:
                    raise RuntimeError(f"pooled CNN prediction is missing: {cnn_key}")
                rows.append({
                    "date": str(target_date), "site": lane.site, "kind": lane.kind,
                    "label_available_at": str(
                        lane.label_available_at[evaluation][position]
                    ),
                    "actual_f": float(lane.target[evaluation][position]),
                    "baseline_f": float(lane.baseline[evaluation][position]),
                    "xgboost_f": float(xgb[position]),
                    "temporal_cnn_f": float(cnn_predictions[cnn_key]),
                    "fold": fold.name, "fold_role": fold.role,
                    "train_end": fold.train_end,
                    "model_fit_decision_cutoff_utc": model_training_selection[
                        "application_decision_cutoff_utc"
                    ],
                    "model_latest_training_target_date": model_training_selection[
                        "latest_training_target_date"
                    ],
                    "model_latest_training_label_available_at": model_training_selection[
                        "latest_training_label_available_at"
                    ],
                    "source_dataset_sha256": lane.source_sha256,
                    "protocol_sha256": PROTOCOL_SHA256,
                })
    point = pd.DataFrame(rows).sort_values(["date", "site", "kind"]).reset_index(drop=True)
    if point.duplicated(["date", "site", "kind"]).any():
        raise RuntimeError("point prediction output contains duplicate lane dates")

    component_columns = ("baseline_f", "xgboost_f", "temporal_cnn_f")
    stack_manifest = {
        "schema_version": "kalshiwx_streaming_temporal_stack_v2",
        "protocol_sha256": PROTOCOL_SHA256,
        "fit_fold": "fold-2022",
        "components": list(component_columns),
        "lanes": {},
    }
    for site in LOCATIONS:
        for kind in ("high", "low"):
            selected = point[
                (point.site == site) & (point.kind == kind) & (point.fold == "fold-2022")
            ].copy()
            fit_mask, fit_selection = _training_selection(
                selected.date.to_numpy(dtype=str),
                selected.label_available_at.to_numpy(dtype=str),
                configured_train_end="2022-12-31",
                application_start="2023-01-01",
                kind=kind,
            )
            selected = selected.loc[fit_mask]
            weights = nonnegative_stacking_weights(
                selected[list(component_columns)].to_numpy(dtype=np.float64),
                selected.actual_f.to_numpy(dtype=np.float64),
            )
            stack_manifest["lanes"][f"{site}/{kind}"] = {
                "weights": {
                    name: float(value)
                    for name, value in zip(component_columns, weights, strict=True)
                },
                "fit_rows": len(selected),
                "training_selection": fit_selection,
                "first_valid_application": "fold-2023",
            }
            mask = (point.site == site) & (point.kind == kind)
            point.loc[mask, "stacked_f"] = stacked_prediction(
                point.loc[mask, list(component_columns)].to_numpy(dtype=np.float64), weights,
            )
    point["stack_weights_oos"] = point.fold != "fold-2022"
    stack_path = output_dir / "stack_weights.json"
    atomic_json(stack_path, stack_manifest)

    calibration = {
        "schema_version": "kalshiwx_streaming_temporal_pmf_calibration_v2",
        "protocol_sha256": PROTOCOL_SHA256,
        "fit_fold": "fold-2023",
        "method": "Gaussian stacked residual with fixed 1.0 F sigma floor",
        "lanes": {},
    }
    for site in LOCATIONS:
        for kind in ("high", "low"):
            selected = point[
                (point.site == site) & (point.kind == kind) & (point.fold == "fold-2023")
            ].copy()
            fit_mask, fit_selection = _training_selection(
                selected.date.to_numpy(dtype=str),
                selected.label_available_at.to_numpy(dtype=str),
                configured_train_end="2023-12-31",
                application_start="2024-01-01",
                kind=kind,
            )
            selected = selected.loc[fit_mask]
            if not selected.stack_weights_oos.all() or len(selected) < 300:
                raise RuntimeError(f"PMF calibration rows are not valid: {site}/{kind}")
            residual = selected.actual_f.to_numpy() - selected.stacked_f.to_numpy()
            calibration["lanes"][f"{site}/{kind}"] = {
                "bias_f": float(residual.mean()),
                "sigma_f": float(max(residual.std(ddof=1), 1.0)),
                "fit_rows": len(selected),
                "fit_start": str(selected.date.min()),
                "fit_end": str(selected.date.max()),
                "training_selection": fit_selection,
                "first_valid_application": "fold-2024",
            }
    calibration_path = output_dir / "pmf_calibration.json"
    atomic_json(calibration_path, calibration)

    pmf_rows = []
    for row in point.itertuples(index=False):
        if row.fold not in {"fold-2024", "fold-2025plus"}:
            continue
        parameters = calibration["lanes"][f"{row.site}/{row.kind}"]
        mass = gaussian_integer_pmf(row.stacked_f, parameters["bias_f"], parameters["sigma_f"])
        pmf_rows.append({
            "date": row.date, "site": row.site, "kind": row.kind,
            "label_available_at": row.label_available_at,
            "actual_f": row.actual_f, "stacked_mean_f": row.stacked_f,
            "calibrated_mean_f": row.stacked_f + parameters["bias_f"],
            "calibrated_sigma_f": parameters["sigma_f"],
            "temperature_grid_f": TEMPERATURE_GRID_F.astype(np.int16).tolist(),
            "probability_mass": mass.tolist(),
            "fold": row.fold, "fold_role": row.fold_role,
            "model_configured_train_end": row.train_end,
            "model_train_end": row.model_latest_training_target_date,
            "model_label_availability_cutoff_utc": (
                row.model_fit_decision_cutoff_utc
            ),
            "model_latest_training_label_available_at": (
                row.model_latest_training_label_available_at
            ),
            "stack_fit_fold": "fold-2022", "pmf_calibration_fit_fold": "fold-2023",
            "point_model_oos": True, "stack_weights_oos": True, "pmf_calibration_oos": True,
            "historical_asos_primary_policy": "absent_from_primary_source_and_tensor",
            "protocol_sha256": PROTOCOL_SHA256,
        })
    pmf = pd.DataFrame(pmf_rows).sort_values(["date", "site", "kind"]).reset_index(drop=True)
    point_path = output_dir / "oos_point_predictions.parquet"
    pmf_path = output_dir / "oos_pmf_predictions.parquet"
    _write_parquet_atomic(point, point_path)
    _write_parquet_atomic(pmf, pmf_path)
    metrics = {}
    for fold in ("fold-2024", "fold-2025plus"):
        selected = pmf[pmf.fold == fold]
        metrics[fold] = {
            "rows": len(selected),
            "point_rmse_f": float(np.sqrt(np.mean(np.square(
                selected.actual_f.to_numpy() - selected.calibrated_mean_f.to_numpy()
            )))),
            "pmf": temperature_pmf_scores(
                selected.actual_f.to_numpy(), selected.probability_mass.tolist(),
            ),
            "role": str(selected.fold_role.iloc[0]) if len(selected) else None,
        }
    metrics_path = output_dir / "metrics.json"
    atomic_json(metrics_path, {
        "schema_version": "kalshiwx_streaming_temporal_metrics_v2",
        "protocol_sha256": PROTOCOL_SHA256,
        "metrics": metrics,
        "no_market_or_profitability_selection": True,
    })
    manifest_path = output_dir / "manifest.json"
    manifest = {
        "schema_version": TRAINING_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "research_only": True,
        "live_orders": False,
        "protocol_sha256": PROTOCOL_SHA256,
        "materialization_manifest": str(materialization_manifest),
        "materialization_manifest_sha256": readiness["materialization_manifest_sha256"],
        "streaming_source_identity_hash": readiness["source"]["identity_hash"],
        "historical_asos_primary_policy": "absent_from_primary_source_and_tensor",
        "weather_only": True,
        "market_features_used": False,
        "legacy_learned_outputs_used": False,
        "outcome_availability_policy": expected_outcome_availability_policy,
        "lane_count": 40,
        "fold_training_selections": expected_fold_training_selections,
        "point_predictions": _artifact(point_path),
        "pmf_predictions": _artifact(pmf_path),
        "stack_weights": _artifact(stack_path),
        "pmf_calibration": _artifact(calibration_path),
        "metrics": _artifact(metrics_path),
        "prospective_candidate_models": {
            "fold": "fold-2025plus",
            "latest_permitted_training_target": "2024-12-30",
            "training_labels_must_be_available_by": {
                "high": "2025-01-01T14:00:00Z",
                "low": "2025-01-01T02:00:00Z",
            },
            "note": "frozen models were historically evaluated on 2025+ before prospective use",
        },
        "artifacts": artifact_inventory(output_dir, exclude=(manifest_path,)),
    }
    atomic_json(manifest_path, manifest)
    return manifest


__all__ = [
    "ASOS_FEATURES", "DECISION_HOURS_UTC", "FOLDS", "FROZEN_PROTOCOL",
    "FROZEN_PROTOCOL_SHA256",
    "PROTOCOL_SHA256",
    "READINESS_SCHEMA_VERSION", "SUMMARY_STATISTICS", "TEMPERATURE_GRID_F",
    "TRAINING_SCHEMA_VERSION", "TemporalLane", "WeatherFold", "artifact_inventory",
    "atomic_json", "build_temporal_cache", "canonical_hash",
    "check_streaming_temporal_readiness", "fit_input_normalization",
    "fit_lane_xgboost_fold", "fit_pooled_cnn_fold",
    "gaussian_integer_pmf", "lane_decision_cutoff", "make_temporal_cnn",
    "selected_feature_indices",
    "selected_temporal_feature", "sha256_file", "smoke_streaming_temporal",
    "summarize_temporal_sequence", "summary_feature_names", "temperature_pmf_scores",
    "train_streaming_temporal", "training_runtime_report", "xgboost_matrix",
]
