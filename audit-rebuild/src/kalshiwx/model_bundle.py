"""Fail-closed contract for prospective paper-inference model bundles.

This module verifies identities and bytes before a framework-specific loader is
allowed to deserialize a checkpoint.  In particular, it never calls
``torch.load`` or ``joblib.load``: both formats can execute code while loading,
so inference code must first obtain the verified paths returned here and must
still use only artifacts produced by a trusted training environment.

The contract deliberately describes the full predictor proposed by this
repository (XGBoost + city CNN + stacking + probability calibration).  It does
not turn the uncalibrated NBM shadow baseline into a trained model and it does
not permit live execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Iterable, Mapping


MODEL_BUNDLE_SCHEMA_VERSION = "kalshiwx_prospective_model_bundle_v1"
PAPER_ONLY_MODE = "prospective_paper_only"
ARTIFACT_ROLES = frozenset({
    "feature_schema",
    "xgboost_predictor",
    "cnn_predictor",
    "stacking_weights",
    "probability_calibrator",
    "decision_policy",
})
LANE_COMPONENTS = MappingProxyType({
    "xgboost_artifact_id": "xgboost_predictor",
    "cnn_artifact_id": "cnn_predictor",
    "stacking_artifact_id": "stacking_weights",
    "calibration_artifact_id": "probability_calibrator",
})
CALIBRATION_METRICS = frozenset({
    "temperature_log_loss",
    "temperature_crps_f",
    "market_brier",
})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_IDENTIFIER = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,127}")
_LANE = re.compile(r"[a-z0-9][a-z0-9-]*/(?:high|low)")


@dataclass(frozen=True, slots=True)
class VerifiedArtifact:
    """One checksum-verified file in a model bundle."""

    artifact_id: str
    role: str
    path: Path
    sha256: str
    bytes: int


@dataclass(frozen=True, slots=True)
class VerifiedModelBundle:
    """Validated identities and paths; no model has been deserialized."""

    manifest_path: Path
    bundle_id: str
    feature_schema_id: str
    lanes: tuple[str, ...]
    chronology: Mapping[str, str]
    calibration: Mapping[str, Mapping[str, object]]
    artifacts: tuple[VerifiedArtifact, ...]

    def artifact(self, artifact_id: str) -> VerifiedArtifact:
        matches = [item for item in self.artifacts if item.artifact_id == artifact_id]
        if len(matches) != 1:
            raise KeyError(artifact_id)
        return matches[0]


def _object(value: object, field: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    return value


def _exact_keys(
    value: Mapping[str, object], expected: Iterable[str], field: str,
) -> None:
    expected_set = set(expected)
    actual = set(value)
    if actual != expected_set:
        missing = sorted(expected_set - actual)
        extra = sorted(actual - expected_set)
        raise ValueError(
            f"{field} fields are invalid: missing={missing}, extra={extra}"
        )


def _identifier(value: object, field: str) -> str:
    result = str(value) if isinstance(value, str) else ""
    if _IDENTIFIER.fullmatch(result) is None:
        raise ValueError(f"{field} is not a valid identifier")
    return result


def _date(value: object, field: str) -> date:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as error:
        raise ValueError(f"{field} must be an ISO date") from error
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be a canonical ISO date")
    return parsed


def _finite_nonnegative(value: object, field: str) -> float:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError(f"{field} must be a finite nonnegative number")
    return float(value)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_artifacts(
    records: object, *, bundle_root: Path,
) -> tuple[tuple[VerifiedArtifact, ...], dict[str, VerifiedArtifact]]:
    if not isinstance(records, list) or not records:
        raise ValueError("artifacts must be a nonempty list")
    artifacts: list[VerifiedArtifact] = []
    by_id: dict[str, VerifiedArtifact] = {}
    used_paths: set[Path] = set()
    for index, raw in enumerate(records):
        field = f"artifacts[{index}]"
        record = _object(raw, field)
        _exact_keys(record, ("id", "role", "path", "sha256", "bytes"), field)
        artifact_id = _identifier(record["id"], f"{field}.id")
        if artifact_id in by_id:
            raise ValueError(f"duplicate artifact id: {artifact_id}")
        role = record["role"]
        if not isinstance(role, str) or role not in ARTIFACT_ROLES:
            raise ValueError(f"{field}.role is unsupported")
        relative_text = record["path"]
        if not isinstance(relative_text, str) or not relative_text:
            raise ValueError(f"{field}.path must be a relative path")
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"{field}.path must stay inside the bundle")
        resolved = (bundle_root / relative).resolve()
        try:
            resolved.relative_to(bundle_root)
        except ValueError as error:
            raise ValueError(f"{field}.path escapes the bundle") from error
        if resolved in used_paths:
            raise ValueError(f"duplicate artifact path: {relative_text}")
        if not resolved.is_file():
            raise ValueError(f"artifact is missing or not a file: {relative_text}")
        expected_bytes = record["bytes"]
        if (
            not isinstance(expected_bytes, int)
            or isinstance(expected_bytes, bool)
            or expected_bytes <= 0
        ):
            raise ValueError(f"{field}.bytes must be a positive integer")
        if resolved.stat().st_size != expected_bytes:
            raise ValueError(f"artifact size mismatch: {relative_text}")
        expected_hash = record["sha256"]
        if not isinstance(expected_hash, str) or _SHA256.fullmatch(expected_hash) is None:
            raise ValueError(f"{field}.sha256 must be a lowercase SHA-256 digest")
        actual_hash = _sha256(resolved)
        if actual_hash != expected_hash:
            raise ValueError(f"artifact checksum mismatch: {relative_text}")
        artifact = VerifiedArtifact(
            artifact_id=artifact_id,
            role=role,
            path=resolved,
            sha256=actual_hash,
            bytes=expected_bytes,
        )
        artifacts.append(artifact)
        by_id[artifact_id] = artifact
        used_paths.add(resolved)
    return tuple(artifacts), by_id


def _artifact_with_role(
    by_id: Mapping[str, VerifiedArtifact], artifact_id: object, role: str, field: str,
) -> VerifiedArtifact:
    identifier = _identifier(artifact_id, field)
    artifact = by_id.get(identifier)
    if artifact is None:
        raise ValueError(f"{field} references a missing artifact: {identifier}")
    if artifact.role != role:
        raise ValueError(
            f"{field} references role {artifact.role!r}; expected {role!r}"
        )
    return artifact


def _validate_feature_schema(
    raw: object, *, by_id: Mapping[str, VerifiedArtifact],
) -> str:
    metadata = _object(raw, "feature_schema")
    _exact_keys(metadata, ("id", "artifact_id"), "feature_schema")
    schema_id = _identifier(metadata["id"], "feature_schema.id")
    artifact = _artifact_with_role(
        by_id,
        metadata["artifact_id"],
        "feature_schema",
        "feature_schema.artifact_id",
    )
    try:
        payload = json.loads(artifact.path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("feature-schema artifact must be valid UTF-8 JSON") from error
    if not isinstance(payload, dict) or payload.get("schema_id") != schema_id:
        raise ValueError("feature-schema artifact identity mismatch")
    return schema_id


def _validate_chronology(raw: object) -> dict[str, str]:
    chronology = _object(raw, "chronology")
    keys = (
        "artifact_fit_end",
        "policy_selection_end",
        "blind_evaluation_start",
        "blind_evaluation_end",
        "prospective_start",
    )
    _exact_keys(chronology, keys, "chronology")
    parsed = {key: _date(chronology[key], f"chronology.{key}") for key in keys}
    blind_start = parsed["blind_evaluation_start"]
    if parsed["artifact_fit_end"] >= blind_start:
        raise ValueError("artifact fit must end before blind evaluation starts")
    if parsed["policy_selection_end"] >= blind_start:
        raise ValueError("policy selection must end before blind evaluation starts")
    if parsed["blind_evaluation_end"] < blind_start:
        raise ValueError("blind evaluation end precedes its start")
    if parsed["prospective_start"] <= parsed["blind_evaluation_end"]:
        raise ValueError("prospective start must follow blind evaluation")
    return {key: parsed[key].isoformat() for key in keys}


def _validate_prediction_contract(raw: object) -> None:
    contract = _object(raw, "prediction_contract")
    _exact_keys(
        contract,
        ("output", "temperature_grid_f", "mass_tolerance"),
        "prediction_contract",
    )
    if contract["output"] != "integer_temperature_pmf":
        raise ValueError("prediction output must be integer_temperature_pmf")
    grid = _object(contract["temperature_grid_f"], "prediction_contract.temperature_grid_f")
    _exact_keys(grid, ("minimum", "maximum", "step"), "prediction_contract.temperature_grid_f")
    for key in ("minimum", "maximum", "step"):
        if not isinstance(grid[key], int) or isinstance(grid[key], bool):
            raise ValueError(f"prediction_contract.temperature_grid_f.{key} must be an integer")
    if grid["minimum"] >= grid["maximum"] or grid["step"] != 1:
        raise ValueError("temperature grid must be ascending in one-degree steps")
    tolerance = contract["mass_tolerance"]
    if (
        not isinstance(tolerance, (int, float))
        or isinstance(tolerance, bool)
        or not math.isfinite(float(tolerance))
        or not 0.0 < float(tolerance) <= 1e-3
    ):
        raise ValueError("prediction mass_tolerance must be in (0, 0.001]")


def _validate_lanes(
    raw: object, *, by_id: Mapping[str, VerifiedArtifact],
) -> tuple[tuple[str, ...], dict[str, dict[str, str]]]:
    lanes = _object(raw, "lanes")
    if not lanes:
        raise ValueError("lanes must not be empty")
    validated: dict[str, dict[str, str]] = {}
    for lane, raw_components in lanes.items():
        if not isinstance(lane, str) or _LANE.fullmatch(lane) is None:
            raise ValueError(f"invalid lane identity: {lane!r}")
        components = _object(raw_components, f"lanes.{lane}")
        _exact_keys(components, LANE_COMPONENTS, f"lanes.{lane}")
        validated[lane] = {}
        for field, role in LANE_COMPONENTS.items():
            artifact = _artifact_with_role(
                by_id, components[field], role, f"lanes.{lane}.{field}"
            )
            validated[lane][field] = artifact.artifact_id
    return tuple(sorted(validated)), validated


def _validate_calibration(
    raw: object,
    *,
    lanes: tuple[str, ...],
    lane_components: Mapping[str, Mapping[str, str]],
    chronology: Mapping[str, str],
) -> dict[str, Mapping[str, object]]:
    calibration = _object(raw, "calibration")
    if set(calibration) != set(lanes):
        missing = sorted(set(lanes) - set(calibration))
        extra = sorted(set(calibration) - set(lanes))
        raise ValueError(
            f"calibration lane coverage is invalid: missing={missing}, extra={extra}"
        )
    fields = (
        "method",
        "artifact_id",
        "fit_start",
        "fit_end",
        "sample_count",
        "selection_end",
        "out_of_fold_evaluation_end",
        "out_of_fold_sample_count",
        "metrics",
    )
    artifact_fit_end = date.fromisoformat(chronology["artifact_fit_end"])
    policy_selection_end = date.fromisoformat(chronology["policy_selection_end"])
    validated: dict[str, Mapping[str, object]] = {}
    for lane in lanes:
        record = _object(calibration[lane], f"calibration.{lane}")
        _exact_keys(record, fields, f"calibration.{lane}")
        method = _identifier(record["method"], f"calibration.{lane}.method")
        artifact_id = _identifier(
            record["artifact_id"], f"calibration.{lane}.artifact_id"
        )
        if artifact_id != lane_components[lane]["calibration_artifact_id"]:
            raise ValueError(f"calibration artifact identity mismatch for {lane}")
        fit_start = _date(record["fit_start"], f"calibration.{lane}.fit_start")
        fit_end = _date(record["fit_end"], f"calibration.{lane}.fit_end")
        selection_end = _date(
            record["selection_end"], f"calibration.{lane}.selection_end"
        )
        oof_end = _date(
            record["out_of_fold_evaluation_end"],
            f"calibration.{lane}.out_of_fold_evaluation_end",
        )
        if fit_start > fit_end or fit_end > artifact_fit_end:
            raise ValueError(f"calibration fit dates are invalid for {lane}")
        if selection_end > policy_selection_end or oof_end > policy_selection_end:
            raise ValueError(f"calibration selection/evaluation leaks for {lane}")
        for count_field in ("sample_count", "out_of_fold_sample_count"):
            count = record[count_field]
            if not isinstance(count, int) or isinstance(count, bool) or count < 30:
                raise ValueError(
                    f"calibration.{lane}.{count_field} must be at least 30"
                )
        metrics = _object(record["metrics"], f"calibration.{lane}.metrics")
        _exact_keys(metrics, CALIBRATION_METRICS, f"calibration.{lane}.metrics")
        validated_metrics = {
            key: _finite_nonnegative(
                metrics[key], f"calibration.{lane}.metrics.{key}"
            )
            for key in sorted(CALIBRATION_METRICS)
        }
        validated[lane] = MappingProxyType({
            "method": method,
            "artifact_id": artifact_id,
            "fit_start": fit_start.isoformat(),
            "fit_end": fit_end.isoformat(),
            "sample_count": record["sample_count"],
            "selection_end": selection_end.isoformat(),
            "out_of_fold_evaluation_end": oof_end.isoformat(),
            "out_of_fold_sample_count": record["out_of_fold_sample_count"],
            "metrics": MappingProxyType(validated_metrics),
        })
    return validated


def load_model_bundle(
    manifest_path: Path,
    *,
    expected_feature_schema_id: str | None = None,
    expected_lanes: Iterable[str] | None = None,
) -> VerifiedModelBundle:
    """Verify a frozen paper-inference model bundle and return trusted paths.

    All manifest fields are strict.  Unknown schema versions, missing
    calibration evidence, path traversal, symlink escapes, byte-size changes,
    and checksum changes are rejected.  This function does not deserialize the
    model files and does not expose any live-trading mode.
    """

    manifest_path = Path(manifest_path).resolve()
    if not manifest_path.is_file():
        raise ValueError(f"model-bundle manifest is missing: {manifest_path}")
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid model-bundle manifest {manifest_path}: {error}") from error
    manifest = _object(payload, "model bundle")
    top_fields = (
        "schema_version",
        "bundle_id",
        "mode",
        "feature_schema",
        "decision_policy_artifact_id",
        "chronology",
        "prediction_contract",
        "lanes",
        "calibration",
        "artifacts",
    )
    _exact_keys(manifest, top_fields, "model bundle")
    if manifest["schema_version"] != MODEL_BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported model-bundle schema")
    if manifest["mode"] != PAPER_ONLY_MODE:
        raise ValueError("model bundle must be prospective_paper_only")
    bundle_id = _identifier(manifest["bundle_id"], "bundle_id")
    bundle_root = manifest_path.parent.resolve()
    artifacts, by_id = _load_artifacts(manifest["artifacts"], bundle_root=bundle_root)
    feature_schema_id = _validate_feature_schema(
        manifest["feature_schema"], by_id=by_id
    )
    if (
        expected_feature_schema_id is not None
        and feature_schema_id != expected_feature_schema_id
    ):
        raise ValueError(
            "model-bundle feature schema does not match the inference service"
        )
    _artifact_with_role(
        by_id,
        manifest["decision_policy_artifact_id"],
        "decision_policy",
        "decision_policy_artifact_id",
    )
    chronology = _validate_chronology(manifest["chronology"])
    _validate_prediction_contract(manifest["prediction_contract"])
    lanes, lane_components = _validate_lanes(manifest["lanes"], by_id=by_id)
    if expected_lanes is not None:
        expected = tuple(sorted(set(expected_lanes)))
        if lanes != expected:
            raise ValueError(
                f"model-bundle lane coverage mismatch: expected={expected}, actual={lanes}"
            )
    calibration = _validate_calibration(
        manifest["calibration"],
        lanes=lanes,
        lane_components=lane_components,
        chronology=chronology,
    )
    referenced = {
        _object(manifest["feature_schema"], "feature_schema")["artifact_id"],
        manifest["decision_policy_artifact_id"],
        *(
            artifact_id
            for components in lane_components.values()
            for artifact_id in components.values()
        ),
    }
    unreferenced = sorted(set(by_id) - set(referenced))
    if unreferenced:
        raise ValueError(f"model bundle contains unreferenced artifacts: {unreferenced}")
    return VerifiedModelBundle(
        manifest_path=manifest_path,
        bundle_id=bundle_id,
        feature_schema_id=feature_schema_id,
        lanes=lanes,
        chronology=MappingProxyType(dict(chronology)),
        calibration=MappingProxyType(calibration),
        artifacts=artifacts,
    )


__all__ = [
    "ARTIFACT_ROLES",
    "CALIBRATION_METRICS",
    "LANE_COMPONENTS",
    "MODEL_BUNDLE_SCHEMA_VERSION",
    "PAPER_ONLY_MODE",
    "VerifiedArtifact",
    "VerifiedModelBundle",
    "load_model_bundle",
]
