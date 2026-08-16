"""Safe audit and chronological retraining helpers for the legacy bot store.

This module never deserializes the legacy ``joblib``/pickle artifacts.  The
only accepted training input is the typed Parquet feature store, and every
fitted XGBoost model is written with XGBoost's native model serializer.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence

import numpy as np


LEGACY_AUDIT_SCHEMA = "kalshiwx_legacy_feature_store_audit_v1"
LEGACY_OOS_SCHEMA = "kalshiwx_legacy_chronological_oos_v2"

# Point-in-time market columns and raw numerical-ensemble fields.  These
# deliberately exclude predictions made by the legacy full-sample weather
# models and any edge calculated from those predictions.
SAFE_NUMERIC_FEATURES = (
    "bin_low",
    "bin_high",
    "yes_bid_close_dollars",
    "yes_ask_close_dollars",
    "price_close_dollars",
    "mid_price_dollars",
    "spread_dollars",
    "price_change_dollars",
    "intrabar_range_ratio",
    "volume_fp",
    "open_interest_fp",
    "hours_to_close",
    "hours_since_open",
    "local_hour",
    "forecast_available",
    "ens_mean",
    "ens_std",
    "ens_p05",
    "ens_p10",
    "ens_p25",
    "ens_p75",
    "ens_p90",
    "ens_p95",
    "ens_range",
    "ens_iqr",
    "ens_skew",
    "ens_kurtosis",
    "trade_count_1h",
    "trade_volume_1h",
    "trade_avg_size_1h",
    "trade_yes_vwap_1h",
    "trade_last_yes_price_1h",
    "trade_yes_std_1h",
    "trade_yes_taker_share_1h",
    "ob_yes_best_bid",
    "ob_no_best_bid",
    "ob_yes_depth_3",
    "ob_no_depth_3",
    "ob_depth_imbalance",
)
SAFE_CATEGORICAL_FEATURES = ("city", "temp_type", "tail_type")
CONTAMINATED_FEATURES = (
    "raw_mean",
    "corrected_temp",
    "uncertainty",
    "base_model_prob",
    "base_fee_edge_yes",
    "base_fee_edge_no",
)

_INTERIOR_TITLE = re.compile(
    r"\bbe\s+(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)\s*°",
    re.IGNORECASE,
)
_UNDER_TITLE = re.compile(r"\bbe\s*<\s*(-?\d+(?:\.\d+)?)\s*°", re.IGNORECASE)
_OVER_TITLE = re.compile(r"\bbe\s*>\s*(-?\d+(?:\.\d+)?)\s*°", re.IGNORECASE)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_hash(value: object) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def contract_latent_bounds(
    title: str,
    tail_type: str,
    bin_low: float | None,
    bin_high: float | None,
) -> tuple[float, float, str]:
    """Convert an integer-settlement title into continuous latent bounds.

    Kalshi titles such as ``38-39°`` refer to the two reported integer values.
    Under conventional nearest-integer reporting that corresponds to the
    latent interval ``[37.5, 39.5)``.  The legacy parser instead represented
    that title as ``[38.5, 39.5)``, dropping half the contract support.
    """

    title = str(title or "")
    interior = _INTERIOR_TITLE.search(title)
    if interior:
        low, high = map(float, interior.groups())
        if high < low:
            raise ValueError(f"invalid interior title bounds: {title!r}")
        return low - 0.5, high + 0.5, "title_integer_range"
    under = _UNDER_TITLE.search(title)
    if under:
        return float("-inf"), float(under.group(1)) - 0.5, "title_integer_under"
    over = _OVER_TITLE.search(title)
    if over:
        return float(over.group(1)) + 0.5, float("inf"), "title_integer_over"

    # Fail-soft fallback for research rows whose title is absent.  It is
    # explicitly marked so a consumer can reject it.
    tail = str(tail_type or "").lower()
    low = float(bin_low) if bin_low is not None and math.isfinite(float(bin_low)) else float("-inf")
    high = float(bin_high) if bin_high is not None and math.isfinite(float(bin_high)) else float("inf")
    if tail == "under":
        low = float("-inf")
    elif tail == "over":
        high = float("inf")
    if not low < high:
        raise ValueError("contract bounds are empty")
    return low, high, "legacy_metadata_fallback"


def normal_interval_probability(
    mean: float,
    sigma: float,
    low: float,
    high: float,
    *,
    sigma_floor: float = 2.5,
) -> float:
    """Return an uncalibrated raw-ensemble probability for one contract."""

    from scipy.special import ndtr

    if not all(math.isfinite(value) for value in (mean, sigma)):
        return float("nan")
    scale = max(float(sigma), float(sigma_floor))
    lower = 0.0 if low == float("-inf") else float(ndtr((low - mean) / scale))
    upper = 1.0 if high == float("inf") else float(ndtr((high - mean) / scale))
    return float(np.clip(upper - lower, 1e-6, 1.0 - 1e-6))


def raw_gefs_probabilities(frame, *, sigma_floor: float = 2.5) -> tuple[np.ndarray, list[str]]:
    """Calculate title-correct probabilities without loading legacy models."""

    output = np.full(len(frame), np.nan, dtype=np.float64)
    sources: list[str] = [""] * len(frame)
    for position, row in enumerate(frame.itertuples(index=False)):
        values = row._asdict()
        try:
            low, high, source = contract_latent_bounds(
                values.get("title", ""), values.get("tail_type", ""),
                values.get("bin_low"), values.get("bin_high"),
            )
            output[position] = normal_interval_probability(
                float(values.get("ens_mean", float("nan"))),
                float(values.get("ens_std", float("nan"))),
                low, high, sigma_floor=sigma_floor,
            )
            sources[position] = source
        except (TypeError, ValueError, OverflowError):
            sources[position] = "invalid"
    return output, sources


def _datetime_range(values) -> tuple[str | None, str | None]:
    parsed = values.dropna()
    if parsed.empty:
        return None, None
    return str(parsed.min()), str(parsed.max())


def exclude_nonbinary_settlement_events(frame):
    """Fail closed on scalar/fractional settlements.

    A scalar weather event can contain contract payouts such as 0.99 and 0.01.
    Treating those as binary class labels changes both the target and economic
    payoff, so the entire event is excluded from classifier training and OOS
    output rather than partially retaining its zero/one contracts.
    """

    import pandas as pd

    outcome = pd.to_numeric(frame["yes_outcome"], errors="coerce")
    invalid_row = outcome.isna() | ~outcome.isin([0.0, 1.0])
    invalid_events = sorted(
        frame.loc[invalid_row, "event_ticker"].dropna().astype(str).unique(),
    )
    excluded = frame[frame["event_ticker"].astype(str).isin(invalid_events)]
    kept = frame[~frame["event_ticker"].astype(str).isin(invalid_events)].copy()
    report = {
        "policy": "exclude_entire_event_if_any_contract_has_nonbinary_settlement",
        "events": invalid_events,
        "event_count": len(invalid_events),
        "rows": int(len(excluded)),
        "tickers": int(excluded["ticker"].nunique()),
        "fractional_values": sorted(
            float(value) for value in outcome[invalid_row].dropna().unique()
        ),
    }
    return kept, report


def _model_inventory(model_dir: Path) -> dict[str, object]:
    model_dir = Path(model_dir)
    files = sorted(model_dir.glob("*")) if model_dir.exists() else []
    joblib_files = [path for path in files if path.suffix == ".joblib"]
    member_pattern = re.compile(r"(.+?)(?:_(tmin))?_ens(\d+)_model\.joblib$")
    meta_pattern = re.compile(r"(.+?)(?:_(tmin))?_ens_meta\.joblib$")
    lanes: dict[str, dict[str, object]] = {}
    for path in joblib_files:
        member = member_pattern.fullmatch(path.name)
        meta = meta_pattern.fullmatch(path.name)
        if member:
            city, low_tag, index = member.groups()
            lane = f"{city}/{'tmin' if low_tag else 'tmax'}"
            lanes.setdefault(lane, {"members": [], "meta": False})["members"].append(int(index))
        elif meta:
            city, low_tag = meta.groups()
            lane = f"{city}/{'tmin' if low_tag else 'tmax'}"
            lanes.setdefault(lane, {"members": [], "meta": False})["meta"] = True
    for lane in lanes.values():
        lane["members"] = sorted(lane["members"])
        lane["complete_10_member_ensemble"] = (
            lane["members"] == list(range(10)) and bool(lane["meta"])
        )

    fingerprints = []
    for path in joblib_files:
        with path.open("rb") as stream:
            head = stream.read(4096)
        fingerprints.append({
            "name": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "pickle_protocol_header": head[:2].hex(),
            "declared_type_hint": (
                "XGBClassifier" if b"XGBClassifier" in head
                else "XGBRegressor" if b"XGBRegressor" in head
                else "metadata_or_unknown"
            ),
            "deserialized": False,
        })
    return {
        "file_count": len(files),
        "joblib_count": len(joblib_files),
        "native_deserialization_performed": False,
        "warning": "joblib/pickle can execute code and was not loaded",
        "lanes": lanes,
        "complete_10_member_lanes": sum(
            bool(value["complete_10_member_ensemble"])
            for value in lanes.values()
        ),
        "files": fingerprints,
    }


def audit_legacy_feature_store(
    dataset: Path,
    *,
    legacy_root: Path | None = None,
    model_dir: Path | None = None,
) -> dict[str, object]:
    """Audit typed data and artifact inventory without unpickling models."""

    import pyarrow.parquet as pq

    dataset = Path(dataset)
    parquet = pq.ParquetFile(dataset)
    wanted = [
        name for name in (
            "ticker", "event_ticker", "snapshot_time", "target_date", "city",
            "temp_type", "yes_outcome", "forecast_available", "base_model_prob",
            "source_tier",
        ) if name in parquet.schema_arrow.names
    ]
    frame = parquet.read(columns=wanted).to_pandas()
    target_dates = frame["target_date"].astype(str)
    snapshots = frame["snapshot_time"]
    key_duplicates = int(frame.duplicated(["ticker", "snapshot_time"]).sum())
    fractional_outcomes = sorted(
        float(value) for value in frame["yes_outcome"].dropna().unique()
        if float(value) not in (0.0, 1.0)
    )
    _binary_frame, settlement_exclusions = exclude_nonbinary_settlement_events(frame)
    source_counts = {
        str(key): int(value)
        for key, value in frame.get("source_tier", []).value_counts(dropna=False).items()
    }

    root = Path(legacy_root) if legacy_root else dataset.parent.parent
    sources: dict[str, object] = {}
    for name in ("build_research_feature_store.py", "train_research_strategy.py", "bias_model.py"):
        path = root / name
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="replace")
            sources[name] = {
                "sha256": sha256_file(path),
                "manager_loads_saved_weather_models": "manager.load_all()" in text,
                "daily_expanding_market_folds": "_build_walkforward_folds" in text,
                "retrospective_best_edge_per_ticker": "keep highest edge per ticker" in text,
                "non_chronological_group_kfold": "GroupKFold" in text,
                "final_full_sample_fit": (
                    "final_model = _fit_model(X, y)" in text
                    or "Final model on bootstrap subsample" in text
                ),
            }

    inventory = _model_inventory(model_dir or (root / "models"))
    return {
        "schema_version": LEGACY_AUDIT_SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "path": str(dataset),
            "bytes": dataset.stat().st_size,
            "sha256": sha256_file(dataset),
            "parquet_created_by": parquet.metadata.created_by,
            "row_groups": parquet.metadata.num_row_groups,
            "rows": parquet.metadata.num_rows,
            "columns": parquet.schema_arrow.names,
            "target_date_start": target_dates.min(),
            "target_date_end": target_dates.max(),
            "target_date_count": int(target_dates.nunique()),
            "snapshot_time_start": _datetime_range(snapshots)[0],
            "snapshot_time_end": _datetime_range(snapshots)[1],
            "tickers": int(frame["ticker"].nunique()),
            "events": int(frame["event_ticker"].nunique()),
            "cities": sorted(str(value) for value in frame["city"].dropna().unique()),
            "lanes": sorted(
                f"{city}/{kind}"
                for city, kind in frame[["city", "temp_type"]].drop_duplicates().itertuples(index=False)
            ),
            "duplicate_ticker_snapshot_keys": key_duplicates,
            "fractional_outcome_values": fractional_outcomes,
            "nonbinary_settlement_exclusions": settlement_exclusions,
            "forecast_unavailable_rows": int((frame["forecast_available"] != 1).sum()),
            "source_tier_counts": source_counts,
        },
        "legacy_models": inventory,
        "source_evidence": sources,
        "findings": {
            "saved_weather_artifacts_have_training_cutoff_metadata": False,
            "saved_weather_artifacts_are_safe_native_model_format": False,
            "feature_store_weather_predictions_are_independent_oos": False,
            "why_weather_predictions_are_contaminated": (
                "the feature builder loads saved weather models, while those final models "
                "were fit on the full available weather sample; GroupKFold by year is not "
                "an expanding time split"
            ),
            "legacy_strategy_snapshot_is_precommitted": False,
            "why_strategy_timing_is_contaminated": (
                "each strategy retrospectively keeps the highest-edge hourly row per ticker"
            ),
            "stored_contract_bounds_match_integer_titles": False,
            "example_contract_bound_problem": (
                "an interior title such as 38-39F is stored as [38.5,39.5), "
                "which omits one of its two settlement integers"
            ),
            "safe_retraining_columns": list(SAFE_NUMERIC_FEATURES + SAFE_CATEGORICAL_FEATURES),
            "excluded_contaminated_columns": list(CONTAMINATED_FEATURES),
            "safe_retraining_status": (
                "strictly-prior market-model folds using raw GEFS and market fields; "
                "saved learned weather-model outputs are excluded"
            ),
            "raw_gefs_availability_status": (
                "source code identifies the previous-day 00Z GEFS run, and all stored "
                "snapshots are after a conservative +6h availability proxy; individual "
                "cache files do not embed run/issue/download provenance"
            ),
            "fully_nested_learned_weather_and_market_oos_available": False,
        },
    }


@dataclass(frozen=True, slots=True)
class ChronologicalTrainingConfig:
    min_train_dates: int = 14
    calibration_dates: int = 3
    outcome_embargo_dates: int = 1
    n_estimators: int = 600
    max_depth: int = 6
    learning_rate: float = 0.03
    min_child_weight: float = 8.0
    subsample: float = 0.85
    colsample_bytree: float = 0.85
    reg_alpha: float = 0.25
    reg_lambda: float = 8.0
    n_jobs: int = 10
    seed: int = 42
    raw_gefs_sigma_floor_f: float = 2.5

    def __post_init__(self) -> None:
        if self.min_train_dates < 4:
            raise ValueError("min_train_dates must be at least four")
        if not 1 <= self.calibration_dates < self.min_train_dates:
            raise ValueError("calibration_dates must be within the prior-date window")
        if self.outcome_embargo_dates < 1:
            raise ValueError("at least one target date must be embargoed")
        if min(self.n_estimators, self.max_depth, self.n_jobs) < 1:
            raise ValueError("model size and jobs must be positive")
        if self.raw_gefs_sigma_floor_f <= 0:
            raise ValueError("raw GEFS sigma floor must be positive")


def chronological_folds(
    dates: Iterable[str], min_train_dates: int, outcome_embargo_dates: int = 1,
) -> tuple[dict[str, object], ...]:
    """Return folds whose labels are conservatively known before test rows.

    Rows for target date D begin during D-1, before D-1's weather outcome is
    known.  The immediately preceding target date is therefore embargoed from
    every prediction for D.  This is deliberately stricter than splitting on
    target date alone.
    """

    ordered = sorted(set(str(value) for value in dates))
    if outcome_embargo_dates < 1:
        raise ValueError("at least one target date must be embargoed")
    first_test = min_train_dates + outcome_embargo_dates
    if len(ordered) <= first_test:
        raise ValueError("not enough dates for a chronological test fold")
    return tuple({
        "fold": index - first_test + 1,
        "prior_dates": ordered[:index - outcome_embargo_dates],
        "embargo_dates": ordered[index - outcome_embargo_dates:index],
        "test_date": ordered[index],
    } for index in range(first_test, len(ordered)))


def per_ticker_weights(tickers: Sequence[str]) -> np.ndarray:
    values, counts = np.unique(np.asarray(tickers, dtype=str), return_counts=True)
    lookup = dict(zip(values, counts, strict=True))
    result = np.asarray([1.0 / lookup[str(value)] for value in tickers], dtype=np.float64)
    return result * (len(result) / result.sum())


def build_safe_feature_matrix(frame, raw_probability: np.ndarray):
    """Build a deterministic matrix while excluding contaminated columns."""

    import pandas as pd

    numeric = pd.DataFrame(index=frame.index)
    for name in SAFE_NUMERIC_FEATURES:
        numeric[name] = pd.to_numeric(
            frame[name] if name in frame else np.nan, errors="coerce",
        )
    numeric["raw_gefs_probability"] = raw_probability
    categorical = pd.DataFrame(index=frame.index)
    vocabularies: dict[str, list[str]] = {}
    for name in SAFE_CATEGORICAL_FEATURES:
        values = frame[name].fillna("").astype(str) if name in frame else pd.Series("", index=frame.index)
        vocabulary = sorted(values.unique())
        vocabularies[name] = vocabulary
        for value in vocabulary:
            categorical[f"{name}={value}"] = (values == value).astype(np.float32)
    matrix = pd.concat((numeric, categorical), axis=1)
    matrix = matrix.replace([np.inf, -np.inf], np.nan).astype(np.float32)
    return matrix.to_numpy(), list(matrix.columns), vocabularies


def normalize_complete_event_curves(predictions, expected_contracts: Mapping[str, int]):
    """Add mutually-exclusive probabilities only for complete event curves."""

    import pandas as pd

    result = predictions.copy()
    group_keys = ["event_ticker", "snapshot_time", "target_date"]
    grouped = result.groupby(group_keys, sort=False, dropna=False)
    result["curve_expected_contracts"] = (
        result["event_ticker"].astype(str).map(expected_contracts).astype("Int64")
    )
    result["curve_present_contracts"] = grouped["ticker"].transform("nunique").astype("Int64")
    result["complete_contract_curve"] = (
        result["curve_expected_contracts"].notna()
        & (result["curve_present_contracts"] == result["curve_expected_contracts"])
    )
    for source, destination in (
        ("ml_probability", "ml_probability_curve_normalized"),
        ("base_probability", "base_probability_curve_normalized"),
        ("mid_price_dollars", "market_mid_probability_curve_normalized"),
    ):
        numeric = pd.to_numeric(result[source], errors="coerce")
        sums = numeric.groupby(
            [result[name] for name in group_keys], sort=False, dropna=False,
        ).transform("sum")
        counts = numeric.notna().groupby(
            [result[name] for name in group_keys], sort=False, dropna=False,
        ).transform("sum")
        valid = (
            result["complete_contract_curve"]
            & (counts == result["curve_expected_contracts"])
            & sums.notna()
            & (sums > 0.0)
        )
        result[destination] = np.where(valid, numeric / sums, np.nan)
    return result


def _fit_platt(probability: np.ndarray, target: np.ndarray, weights: np.ndarray) -> dict[str, object]:
    from sklearn.linear_model import LogisticRegression

    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    if len(np.unique(target)) < 2:
        return {"method": "identity_one_class", "coefficient": 1.0, "intercept": 0.0}
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    calibrator.fit(logits, target, sample_weight=weights)
    return {
        "method": "strictly_prior_platt_logit",
        "coefficient": float(calibrator.coef_[0, 0]),
        "intercept": float(calibrator.intercept_[0]),
    }


def _apply_platt(probability: np.ndarray, calibration: Mapping[str, object]) -> np.ndarray:
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    transformed = float(calibration["coefficient"]) * logits + float(calibration["intercept"])
    return 1.0 / (1.0 + np.exp(-np.clip(transformed, -40.0, 40.0)))


def train_legacy_chronological(
    dataset: Path,
    output_dir: Path,
    *,
    config: ChronologicalTrainingConfig = ChronologicalTrainingConfig(),
    max_folds: int | None = None,
) -> dict[str, object]:
    """Fit expanding, strictly prior market models and write row-level OOS data."""

    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    import xgboost as xgb

    dataset, output_dir = Path(dataset), Path(output_dir)
    source_hash = sha256_file(dataset)
    frame = pq.read_table(dataset).to_pandas()
    required = {
        "ticker", "event_ticker", "snapshot_time", "target_date", "title",
        "temp_type", "tail_type", "bin_low", "bin_high", "yes_outcome",
        "ens_mean", "ens_std",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"legacy feature store is missing columns: {missing}")
    if frame.duplicated(["ticker", "snapshot_time"]).any():
        raise ValueError("legacy feature store has duplicate ticker/snapshot keys")
    frame["target_date"] = frame["target_date"].astype(str)
    frame["snapshot_time"] = pd.to_datetime(frame["snapshot_time"], utc=True)
    frame, settlement_exclusions = exclude_nonbinary_settlement_events(frame)
    if frame.empty:
        raise ValueError("no binary-settlement events remain after exclusions")
    frame = frame.sort_values(
        ["target_date", "ticker", "snapshot_time"], kind="stable",
    ).reset_index(drop=True)
    expected_curve_contracts = {
        str(event): int(count)
        for event, count in frame.groupby("event_ticker")["ticker"].nunique().items()
    }
    raw_probability, bound_sources = raw_gefs_probabilities(
        frame, sigma_floor=config.raw_gefs_sigma_floor_f,
    )
    features, feature_names, vocabularies = build_safe_feature_matrix(
        frame, raw_probability,
    )
    target = (pd.to_numeric(frame["yes_outcome"], errors="coerce") >= 0.5).astype(np.int8).to_numpy()
    dates = frame["target_date"].to_numpy(dtype=str)
    folds = chronological_folds(
        dates, config.min_train_dates, config.outcome_embargo_dates,
    )
    if max_folds is not None:
        if max_folds < 1:
            raise ValueError("max_folds must be positive")
        folds = folds[:max_folds]

    feature_schema_hash = canonical_hash({
        "features": feature_names,
        "vocabularies": vocabularies,
        "excluded": CONTAMINATED_FEATURES,
        "settlement_label_policy": settlement_exclusions["policy"],
    })
    run_identity = {
        "schema_version": LEGACY_OOS_SCHEMA,
        "dataset_sha256": source_hash,
        "feature_schema_sha256": feature_schema_hash,
        "config": asdict(config),
    }
    model_version = canonical_hash(run_identity)[:20]
    model_root = output_dir / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    prediction_frames = []
    fold_records = []
    fold_log = output_dir / "folds.jsonl"
    fold_log.parent.mkdir(parents=True, exist_ok=True)
    temporary_log = fold_log.with_name(fold_log.name + ".part")
    with temporary_log.open("w", encoding="utf-8") as log_stream:
        for fold in folds:
            prior_dates = list(fold["prior_dates"])
            embargo_dates = list(fold["embargo_dates"])
            calibration_dates = prior_dates[-config.calibration_dates:]
            model_dates = prior_dates[:-config.calibration_dates]
            test_date = str(fold["test_date"])
            model_mask = np.isin(dates, model_dates)
            calibration_mask = np.isin(dates, calibration_dates)
            test_mask = dates == test_date
            if not (model_mask.any() and calibration_mask.any() and test_mask.any()):
                raise ValueError(f"empty chronological split for {test_date}")
            if (
                max(model_dates) >= min(calibration_dates)
                or max(calibration_dates) >= min(embargo_dates)
                or max(embargo_dates) >= test_date
            ):
                raise ValueError(f"non-chronological fold for {test_date}")
            if len(np.unique(target[model_mask])) < 2:
                raise ValueError(f"training split has one class for {test_date}")

            model = xgb.XGBClassifier(
                n_estimators=config.n_estimators,
                max_depth=config.max_depth,
                learning_rate=config.learning_rate,
                min_child_weight=config.min_child_weight,
                subsample=config.subsample,
                colsample_bytree=config.colsample_bytree,
                reg_alpha=config.reg_alpha,
                reg_lambda=config.reg_lambda,
                objective="binary:logistic",
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=config.n_jobs,
                random_state=config.seed,
            )
            model_weights = per_ticker_weights(frame.loc[model_mask, "ticker"].astype(str))
            model.fit(features[model_mask], target[model_mask], sample_weight=model_weights)
            calibration_raw = model.predict_proba(features[calibration_mask])[:, 1]
            calibration = _fit_platt(
                calibration_raw,
                target[calibration_mask],
                per_ticker_weights(frame.loc[calibration_mask, "ticker"].astype(str)),
            )
            test_raw = model.predict_proba(features[test_mask])[:, 1]
            test_probability = _apply_platt(test_raw, calibration)

            fold_name = f"fold-{int(fold['fold']):03d}-{test_date}"
            model_path = model_root / f"{fold_name}.ubj"
            calibration_path = model_root / f"{fold_name}-calibration.json"
            model.save_model(model_path)
            atomic_json(calibration_path, calibration)
            selected = frame.loc[test_mask].copy()
            selected["row_key_schema"] = "ticker+snapshot_time+target_date"
            selected["source_dataset_sha256"] = source_hash
            selected["model_version"] = model_version
            selected["feature_schema_sha256"] = feature_schema_hash
            selected["fold_id"] = int(fold["fold"])
            selected["model_train_start_date"] = min(model_dates)
            selected["model_train_end_date"] = max(model_dates)
            selected["calibration_start_date"] = min(calibration_dates)
            selected["calibration_end_date"] = max(calibration_dates)
            selected["fold_evidence_cutoff_date"] = max(calibration_dates)
            selected["outcome_embargo_dates"] = ",".join(embargo_dates)
            selected["model_train_date_count"] = len(model_dates)
            selected["model_train_rows"] = int(model_mask.sum())
            selected["calibration_rows"] = int(calibration_mask.sum())
            selected["base_probability"] = raw_probability[test_mask]
            selected["base_probability_method"] = "raw_gefs_gaussian_uncalibrated_title_corrected"
            selected["contract_bound_source"] = np.asarray(bound_sources, dtype=object)[test_mask]
            selected["ml_probability_uncalibrated"] = test_raw
            selected["ml_probability"] = test_probability
            selected["ml_calibration_method"] = calibration["method"]
            selected["market_model_oos_status"] = "strictly_prior_expanding_fold"
            selected["weather_input_status"] = (
                "raw_previous_day_00z_gefs_nominally_prior_provenance_unverified"
            )
            selected["fully_nested_learned_weather_market_oos"] = False
            selected["stored_legacy_base_probability_status"] = (
                "full_sample_weather_model_contaminated_diagnostic_only"
            )
            selected["stored_legacy_base_probability_contaminated"] = selected.get(
                "base_model_prob", np.nan,
            )
            selected["actual_yes"] = target[test_mask]
            keep = [
                "ticker", "event_ticker", "series_ticker", "snapshot_time",
                "target_date", "city", "temp_type", "tail_type", "title",
                "bin_low", "bin_high", "yes_bid_close_dollars",
                "yes_ask_close_dollars", "price_close_dollars",
                "mid_price_dollars", "spread_dollars", "volume_fp",
                "open_interest_fp", "hours_to_close", "source_tier",
                "actual_yes", "yes_outcome", "base_probability",
                "base_probability_method", "contract_bound_source",
                "stored_legacy_base_probability_contaminated",
                "stored_legacy_base_probability_status",
                "ml_probability_uncalibrated", "ml_probability",
                "ml_calibration_method", "market_model_oos_status",
                "weather_input_status", "fully_nested_learned_weather_market_oos",
                "row_key_schema", "model_version",
                "feature_schema_sha256", "source_dataset_sha256", "fold_id",
                "model_train_start_date", "model_train_end_date",
                "calibration_start_date", "calibration_end_date",
                "fold_evidence_cutoff_date", "outcome_embargo_dates",
                "model_train_date_count",
                "model_train_rows", "calibration_rows",
            ]
            selected = selected[[name for name in keep if name in selected]]
            prediction_frames.append(selected)
            record = {
                "fold_id": int(fold["fold"]),
                "test_date": test_date,
                "model_train_start_date": min(model_dates),
                "model_train_end_date": max(model_dates),
                "calibration_start_date": min(calibration_dates),
                "calibration_end_date": max(calibration_dates),
                "outcome_embargo_dates": embargo_dates,
                "model_train_dates": len(model_dates),
                "model_train_rows": int(model_mask.sum()),
                "calibration_rows": int(calibration_mask.sum()),
                "test_rows": int(test_mask.sum()),
                "test_tickers": int(frame.loc[test_mask, "ticker"].nunique()),
                "model_file": str(model_path),
                "model_sha256": sha256_file(model_path),
                "calibration_file": str(calibration_path),
                "calibration_sha256": sha256_file(calibration_path),
                "calibration": calibration,
            }
            fold_records.append(record)
            log_stream.write(json.dumps(record, sort_keys=True) + "\n")
            log_stream.flush()
            print(
                f"[legacy-fold] {test_date}: train={record['model_train_rows']} "
                f"cal={record['calibration_rows']} test={record['test_rows']}",
                flush=True,
            )
    os.replace(temporary_log, fold_log)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions = normalize_complete_event_curves(
        predictions, expected_curve_contracts,
    )
    if predictions.duplicated(["ticker", "snapshot_time", "target_date"]).any():
        raise ValueError("OOS output has duplicate row keys")
    if not (
        predictions["model_train_end_date"] < predictions["calibration_start_date"]
    ).all() or not (
        predictions["calibration_end_date"] < predictions["target_date"]
    ).all():
        raise ValueError("OOS output chronology validation failed")
    prediction_path = output_dir / "oos_predictions.parquet"
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_prediction = prediction_path.with_name(prediction_path.name + ".part")
    table = pa.Table.from_pandas(predictions, preserve_index=False)
    pq.write_table(table, temporary_prediction, compression="zstd")
    os.replace(temporary_prediction, prediction_path)
    manifest = {
        **run_identity,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "source_dataset": str(dataset),
        "output": str(prediction_path),
        "output_rows": len(predictions),
        "output_tickers": int(predictions["ticker"].nunique()),
        "output_target_date_start": str(predictions["target_date"].min()),
        "output_target_date_end": str(predictions["target_date"].max()),
        "output_target_date_count": int(predictions["target_date"].nunique()),
        "complete_curve_rows": int(predictions["complete_contract_curve"].sum()),
        "incomplete_curve_rows": int((~predictions["complete_contract_curve"]).sum()),
        "output_sha256": sha256_file(prediction_path),
        "fold_log": str(fold_log),
        "fold_log_sha256": sha256_file(fold_log),
        "fold_count": len(fold_records),
        "feature_names": feature_names,
        "categorical_vocabularies": vocabularies,
        "excluded_contaminated_features": list(CONTAMINATED_FEATURES),
        "nonbinary_settlement_exclusions": settlement_exclusions,
        "base_probability": {
            "method": "raw_gefs_gaussian_uncalibrated_title_corrected",
            "sigma_floor_f": config.raw_gefs_sigma_floor_f,
            "warning": "diagnostic baseline; not calibrated enough for Kelly sizing",
        },
        "probability_consumption": {
            "required_column": "ml_probability_curve_normalized",
            "required_guard": "complete_contract_curve == true",
            "warning": (
                "bare ml_probability is a calibrated binary-contract output; "
                "it is not guaranteed to sum to one across an event"
            ),
        },
        "market_model": {
            "method": "expanding_xgboost_with_strictly_prior_platt_calibration",
            "sample_weighting": "equal_total_weight_per_ticker",
            "saved_format": "xgboost_native_ubj",
            "weather_input_status": (
                "raw previous-day 00Z GEFS is nominally prior to every stored snapshot; "
                "per-file run/issue/download provenance is not embedded"
            ),
            "excluded_leaked_weather_outputs": True,
            "fully_nested_learned_weather_and_market_oos": False,
        },
        "folds": fold_records,
    }
    atomic_json(output_dir / "manifest.json", manifest)
    return manifest


__all__ = [
    "CONTAMINATED_FEATURES",
    "ChronologicalTrainingConfig",
    "SAFE_CATEGORICAL_FEATURES",
    "SAFE_NUMERIC_FEATURES",
    "audit_legacy_feature_store",
    "build_safe_feature_matrix",
    "chronological_folds",
    "contract_latent_bounds",
    "exclude_nonbinary_settlement_events",
    "normal_interval_probability",
    "normalize_complete_event_curves",
    "raw_gefs_probabilities",
    "train_legacy_chronological",
]
