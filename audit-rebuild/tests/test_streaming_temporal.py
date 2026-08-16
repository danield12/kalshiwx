from datetime import date, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from kalshiwx.chicago_features import (
    PRIMARY_SITE_SCHEMA_VERSION,
    primary_feature_names,
)
from kalshiwx.locations import LOCATIONS
from kalshiwx.streaming_primary import (
    MATERIALIZATION_SCHEMA_VERSION,
    MATERIALIZED_DATASET_SCHEMA_VERSION,
    PRIMARY_POLICY,
    STREAM_SCHEMA_VERSION,
    StreamingPrimaryConfig,
    _expected_primary_tensor_structure,
)
from kalshiwx.streaming_temporal import (
    ASOS_FEATURES,
    FROZEN_PROTOCOL,
    FROZEN_PROTOCOL_SHA256,
    PROTOCOL_SHA256,
    _fold_selection,
    _pad_temporal_batch,
    TemporalLane,
    WeatherFold,
    build_temporal_cache,
    canonical_hash,
    check_streaming_temporal_readiness,
    fit_input_normalization,
    fit_lane_xgboost_fold,
    gaussian_integer_pmf,
    lane_decision_cutoff,
    make_temporal_cnn,
    selected_feature_indices,
    sha256_file,
    smoke_streaming_temporal,
    summarize_temporal_sequence,
    temperature_pmf_scores,
    training_runtime_report,
    xgboost_matrix,
)


def write_dataset(
    path: Path, site: str, dates, sequence, target=None, baseline=None, kind="high",
    corpus_policy=None, label_available_at=None,
    label_source_tier="NWS_CLI_proxy", label_exchange_exact=False,
):
    dates = np.asarray(dates)
    if label_available_at is None:
        label_available_at = np.asarray([
            (
                date.fromisoformat(str(value)) + timedelta(days=1)
            ).isoformat() + "T00:00:00Z"
            for value in dates
        ])
    target = np.asarray(target if target is not None else np.arange(len(dates)) + 50, dtype=np.float32)
    baseline = np.asarray(baseline if baseline is not None else target - 1, dtype=np.float32)
    corpus_policy = corpus_policy or full_primary_config().corpus_policy()
    policy_sha256 = canonical_hash(corpus_policy)
    np.savez_compressed(
        path,
        dates=dates,
        label_available_at=np.asarray(label_available_at),
        sequence=np.asarray(sequence, dtype=np.float32),
        target=target,
        baseline=baseline,
        feature_names=np.asarray(primary_feature_names()),
        schema_version=np.asarray(PRIMARY_SITE_SCHEMA_VERSION),
        site=np.asarray(site),
        target_kind=np.asarray(kind),
        streaming_dataset_schema_version=np.asarray(
            MATERIALIZED_DATASET_SCHEMA_VERSION
        ),
        primary_corpus_policy_json=np.asarray(json.dumps(corpus_policy, sort_keys=True)),
        primary_corpus_policy_sha256=np.asarray(policy_sha256),
        label_source_tier=np.asarray(label_source_tier),
        label_exchange_exact=np.asarray(label_exchange_exact),
    )


def full_primary_config(target=date(2020, 1, 1)):
    return StreamingPrimaryConfig(
        target, target, locations=tuple(LOCATIONS.values()),
    )


def canonical_source_payload(target=date(2020, 1, 1)):
    config = full_primary_config(target)
    chunks = {
        chunk.chunk_id: {"status": "verified"}
        for chunk in config.chunks()
    }
    return config, {
        "schema_version": STREAM_SCHEMA_VERSION,
        "identity_hash": config.identity_hash,
        "status": "complete",
        "config": config.identity(),
        "chunks": chunks,
    }


def primary_sequence(site, kind, target=date(2020, 1, 1)):
    names = primary_feature_names()
    expected = _expected_primary_tensor_structure(site, kind, target)
    row = np.full((expected["length"], len(names)), np.nan, dtype=np.float32)
    for model in ("gfs", "rap", "hrrr"):
        mask = np.asarray(expected["model_masks"][model], dtype=np.float32)
        row[:, names.index(f"{model}_available")] = mask
        row[mask == 1, names.index(f"{model}_surface_T2MS")] = 280.0
    row[:, names.index("settlement_window")] = expected["settlement_window"]
    row[:, names.index("hours_from_settlement_start")] = expected[
        "hours_from_settlement_start"
    ]
    angle = 2.0 * np.pi * target.timetuple().tm_yday / 365.25
    row[:, names.index("day_sin")] = np.sin(angle)
    row[:, names.index("day_cos")] = np.cos(angle)
    return row[None, :, :]


def immutable_source_provenance(source: Path, live: Path):
    return {
        "streaming_manifest_snapshot_immutable": True,
        "streaming_live_manifest_path": str(live),
        "streaming_live_manifest_sha256_at_materialization": sha256_file(source),
    }


class FrozenProtocolTests(unittest.TestCase):
    def test_protocol_identity_and_no_market_or_legacy_weather_inputs(self):
        self.assertEqual(PROTOCOL_SHA256, canonical_hash(FROZEN_PROTOCOL))
        self.assertEqual(PROTOCOL_SHA256, FROZEN_PROTOCOL_SHA256)
        self.assertTrue(FROZEN_PROTOCOL["created_before_full_training"])
        self.assertFalse(FROZEN_PROTOCOL["source"]["market_features_allowed"])
        self.assertFalse(FROZEN_PROTOCOL["source"]["legacy_learned_outputs_allowed"])
        self.assertEqual(
            FROZEN_PROTOCOL["source"]["historical_asos_primary_policy"],
            "absent_from_primary_source_and_tensor",
        )
        self.assertEqual(FROZEN_PROTOCOL["lanes"]["count"], 40)

    def test_runtime_preflight_is_cpu_and_declared_dependencies_are_present(self):
        report = training_runtime_report()
        self.assertEqual(report["supported_training_device"], "cpu")
        self.assertFalse(report["mps_used"])
        self.assertEqual(report["errors"], [])

    def test_feature_selection_excludes_archived_asos_and_reduces_profiles(self):
        indices, selected = selected_feature_indices(primary_feature_names())
        self.assertEqual(len(indices), 166)
        self.assertTrue(set(ASOS_FEATURES).isdisjoint(selected))
        self.assertIn("gfs_profile_TMPC_850hpa", selected)
        self.assertNotIn("gfs_profile_TMPC_800hpa", selected)
        self.assertIn("hrrr_available", selected)


class TemporalTransformTests(unittest.TestCase):
    def test_fold_selection_requires_available_label_and_embargoes_december_31(self):
        fold = WeatherFold(
            "jan1-low", "2022-12-31", "2023-01-01", "2023-01-02", "test",
            minimum_train_rows=1, minimum_evaluation_rows=1,
        )
        dates = np.asarray([
            "2022-12-29", "2022-12-30", "2022-12-31", "2023-01-01",
        ])
        available = np.asarray([
            "2023-01-01T02:00:01Z",  # Too late for the 02Z application.
            "2023-01-01T02:00:00Z",  # Exact cutoff is permitted.
            "2022-12-31T20:00:00Z",  # Known, but embargoed by target date.
            "2023-01-02T12:00:00Z",
        ])
        train, evaluation, metadata = _fold_selection(
            dates, available, fold, "low",
        )
        self.assertEqual(train.tolist(), [False, True, False, False])
        self.assertEqual(evaluation.tolist(), [False, False, False, True])
        self.assertEqual(
            metadata["application_decision_cutoff_utc"],
            "2023-01-01T02:00:00Z",
        )
        self.assertEqual(metadata["latest_permitted_target_date"], "2022-12-30")
        self.assertEqual(metadata["latest_training_target_date"], "2022-12-30")
        self.assertEqual(
            metadata["latest_training_label_available_at"],
            "2023-01-01T02:00:00Z",
        )

    def test_lane_decision_cutoffs_are_exact_utc(self):
        self.assertEqual(
            lane_decision_cutoff("2024-01-01", "high").isoformat(),
            "2024-01-01T14:00:00+00:00",
        )
        self.assertEqual(
            lane_decision_cutoff("2024-01-01", "low").isoformat(),
            "2024-01-01T02:00:00+00:00",
        )
        with self.assertRaisesRegex(ValueError, "canonical YYYY-MM-DD"):
            lane_decision_cutoff("2024-W01-1", "low")

    def test_variable_local_horizons_are_right_padded_without_fill_or_truncation(self):
        for lengths in ((25, 26, 27), (37, 38, 39)):
            sequences = [
                np.full((length, 2), index + 1, dtype=np.float32)
                for index, length in enumerate(lengths)
            ]
            padded, valid = _pad_temporal_batch(sequences)
            self.assertEqual(padded.shape, (3, max(lengths), 2))
            self.assertEqual(valid.sum(axis=1).tolist(), list(lengths))
            for index, length in enumerate(lengths):
                self.assertTrue(np.array_equal(padded[index, :length], sequences[index]))
                self.assertTrue(np.isnan(padded[index, length:]).all())
                self.assertFalse(valid[index, length:].any())

    def test_mask_aware_summaries_include_coverage_and_change(self):
        sequence = np.asarray([
            [[1.0, np.nan], [3.0, 2.0], [np.nan, 4.0]],
        ], dtype=np.float32)
        summary = summarize_temporal_sequence(sequence).reshape(1, 2, 7)
        self.assertTrue(np.allclose(
            summary[0, 0], [2.0, 1.0, 3.0, 1.0, 3.0, 2.0, 2.0 / 3.0],
            equal_nan=True,
        ))
        self.assertTrue(np.allclose(
            summary[0, 1], [3.0, 2.0, 4.0, 2.0, 4.0, 2.0, 2.0 / 3.0],
            equal_nan=True,
        ))

    def test_cache_excludes_asos_and_is_checksum_reusable(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "lane.npz"
            names = primary_feature_names()
            values = np.full((2, 3, len(names)), np.nan, dtype=np.float32)
            values[:, :, names.index("gfs_surface_T2MS")] = 10.0
            write_dataset(dataset, "chicago", ["2020-01-01", "2020-01-02"], values)
            first = build_temporal_cache(dataset, root / "cache", site="chicago", kind="high")
            second = build_temporal_cache(dataset, root / "cache", site="chicago", kind="high")
            self.assertEqual(first.cache_sha256, second.cache_sha256)
            self.assertEqual(first.sequence.shape, (2, 3, 166))
            self.assertTrue(set(ASOS_FEATURES).isdisjoint(first.selected_names))
            self.assertTrue(set(ASOS_FEATURES).isdisjoint(first.selected_names))

    def test_cache_rejects_dataset_mutated_after_readiness_hash(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "lane.npz"
            names = primary_feature_names()
            values = np.full((1, 2, len(names)), np.nan, dtype=np.float32)
            write_dataset(dataset, "chicago", ["2020-01-01"], values)
            readiness_hash = sha256_file(dataset)
            write_dataset(
                dataset, "chicago", ["2020-01-01"], values,
                target=np.asarray([99], dtype=np.float32),
            )
            with self.assertRaisesRegex(ValueError, "differs from readiness"):
                build_temporal_cache(
                    dataset, root / "cache", site="chicago", kind="high",
                    source_sha256=readiness_hash,
                )

    def test_cache_rejects_missing_or_noncanonical_label_availability(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "lane.npz"
            values = np.full((1, 2, len(primary_feature_names())), np.nan, dtype=np.float32)
            for invalid in (
                np.asarray(["2020-01-02T00:00:00"]),
                np.asarray(["2020-01-02T00:00:00+00:00"]),
                np.asarray(["2020-02-30T00:00:00Z"]),
                np.asarray([b"2020-01-02T00:00:00Z"]),
            ):
                write_dataset(
                    dataset, "chicago", ["2020-01-01"], values,
                    label_available_at=invalid,
                )
                with self.assertRaisesRegex(ValueError, "label availability is invalid"):
                    build_temporal_cache(
                        dataset, root / "cache", site="chicago", kind="high",
                    )

    def test_cache_rejects_forged_label_source_tier_or_exchange_flag(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "lane.npz"
            values = np.full((1, 2, len(primary_feature_names())), np.nan, dtype=np.float32)
            for source_tier, exchange_exact in (
                ("Kalshi_exchange", False),
                ("NWS_CLI_proxy", True),
                ("NWS_CLI_proxy", 0),
            ):
                write_dataset(
                    dataset, "chicago", ["2020-01-01"], values,
                    label_source_tier=source_tier,
                    label_exchange_exact=exchange_exact,
                )
                with self.assertRaisesRegex(ValueError, "source contract is invalid"):
                    build_temporal_cache(
                        dataset, root / "cache", site="chicago", kind="high",
                    )

    def test_input_normalization_handles_permanently_missing_channel(self):
        lane = TemporalLane(
            "chicago", "high", np.asarray(["2020-01-01", "2020-01-02"]),
            np.asarray(["2020-01-02T00:00:00Z", "2020-01-03T00:00:00Z"]),
            np.asarray([50, 51], dtype=np.float32),
            np.asarray([49, 50], dtype=np.float32),
            np.asarray([[[1, np.nan]], [[3, np.nan]]], dtype=np.float32),
            ("observed", "never"), Path("x"), "a", Path("y"), "b",
        )
        result = fit_input_normalization([lane], [np.ones(2, dtype=bool)])
        self.assertEqual(result["input_observed"].tolist(), [True, False])
        self.assertEqual(result["input_mean"].tolist(), [2.0, 0.0])
        self.assertEqual(result["input_scale"].tolist(), [1.0, 1.0])

    def test_temporal_cnn_forward_is_finite_with_missing_values(self):
        import torch

        model = make_temporal_cnn(
            3, np.asarray([1, 2, 3], dtype=np.float32),
            np.asarray([1, 2, 1], dtype=np.float32), site_count=20,
        )
        values = torch.tensor([
            [[1.0, float("nan"), 4.0], [2.0, 3.0, float("nan")]],
            [[float("nan"), 2.0, 3.0], [1.0, 2.0, 3.0]],
        ])
        output = model(
            values, torch.tensor([[True, True], [True, False]]),
            torch.tensor([0, 19]), torch.tensor([0.1, -0.2]),
            torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
        )
        self.assertEqual(tuple(output.shape), (2,))
        self.assertTrue(torch.isfinite(output).all())

    def test_masked_pooling_output_is_invariant_to_padding_values(self):
        import torch

        torch.manual_seed(42)
        model = make_temporal_cnn(
            2, np.asarray([0, 0], dtype=np.float32),
            np.asarray([1, 1], dtype=np.float32), site_count=20,
        )
        model.eval()
        values = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
        valid = torch.tensor([[True, True, False]])
        changed = values.clone()
        changed[:, 2] = torch.tensor([99999.0, -99999.0])
        arguments = (
            valid, torch.tensor([0]), torch.tensor([0.0]),
            torch.tensor([[0.0, 1.0]]),
        )
        with torch.no_grad():
            first = model(values, *arguments)
            second = model(changed, *arguments)
        self.assertTrue(torch.equal(first, second))


class ReadinessTests(unittest.TestCase):
    def test_structural_readiness_verifies_all_40_hashed_lanes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "stream.json"
            config, source_payload = canonical_source_payload()
            source.write_text(json.dumps(source_payload))
            live = root / "live-stream.json"
            live.write_bytes(source.read_bytes())
            records = {}
            for site in LOCATIONS:
                for kind in ("high", "low"):
                    path = root / f"{site}-{kind}.npz"
                    write_dataset(
                        path, site, ["2020-01-01"],
                        primary_sequence(site, kind), kind=kind,
                        corpus_policy=config.corpus_policy(),
                    )
                    records[f"{site}/{kind}"] = {
                        "path": str(path), "byte_count": path.stat().st_size,
                        "sha256": sha256_file(path),
                        "samples": 1, "first_date": "2020-01-01",
                        "last_date": "2020-01-01", "input_shards": 1,
                        "status": "ready",
                    }
            materialized = root / "materialized.json"
            materialized.write_text(json.dumps({
                "schema_version": MATERIALIZATION_SCHEMA_VERSION,
                "streaming_manifest": str(source),
                "streaming_manifest_sha256": sha256_file(source),
                **immutable_source_provenance(source, live),
                "config_identity_hash": config.identity_hash,
                "primary_corpus_policy": config.corpus_policy(),
                "primary_corpus_policy_sha256": canonical_hash(
                    config.corpus_policy()
                ),
                "label_source_tier": "NWS_CLI_proxy",
                "label_exchange_exact": False,
                "partial_archive": False,
                "datasets": records,
            }))
            report = check_streaming_temporal_readiness(
                materialized, require_complete_source=True, require_fold_counts=False,
            )
            self.assertTrue(report["ready"], report["errors"][:3])
            self.assertTrue(report["smoke_compatible"])
            self.assertEqual(len(report["lanes"]), 40)
            self.assertEqual(report["lanes"]["atlanta/high"]["timeline_steps"], 24)
            self.assertEqual(report["lanes"]["denver/high"]["timeline_steps"], 25)
            self.assertEqual(
                report["lanes"]["san-francisco/high"]["timeline_steps"], 26,
            )
            self.assertEqual(report["lanes"]["chicago/low"]["timeline_steps"], 36)
            self.assertEqual(report["lanes"]["phoenix/low"]["timeline_steps"], 37)
            self.assertEqual(
                report["lanes"]["san-francisco/low"]["timeline_steps"], 38,
            )
            smoke_report = smoke_streaming_temporal(materialized, root / "cache")
            self.assertEqual(
                smoke_report["materialization_manifest_sha256"],
                sha256_file(materialized),
            )
            self.assertEqual(
                smoke_report["streaming_source_snapshot_sha256"],
                sha256_file(source),
            )
            self.assertTrue(smoke_report["streaming_source_snapshot_immutable"])

            # Advancing the live source does not mutate or invalidate the
            # immutable source snapshot used by this report.
            live.write_text(live.read_text() + "\n")
            after_live_advance = check_streaming_temporal_readiness(
                materialized, require_complete_source=True,
                require_fold_counts=False,
            )
            self.assertTrue(after_live_advance["ready"])

            mutable = json.loads(materialized.read_text())
            mutable["streaming_manifest_snapshot_immutable"] = False
            materialized.write_text(json.dumps(mutable))
            mutable_report = check_streaming_temporal_readiness(
                materialized, require_complete_source=False,
                require_fold_counts=False,
            )
            self.assertFalse(mutable_report["smoke_compatible"])
            self.assertTrue(any(
                "immutable source snapshot" in error
                for error in mutable_report["errors"]
            ))
            mutable["streaming_manifest_snapshot_immutable"] = True
            materialized.write_text(json.dumps(mutable))

            partial = json.loads(materialized.read_text())
            partial["partial_archive"] = True
            source_payload = json.loads(source.read_text())
            source_payload["status"] = "partial"
            source.write_text(json.dumps(source_payload))
            partial["streaming_manifest_sha256"] = sha256_file(source)
            partial["streaming_live_manifest_sha256_at_materialization"] = (
                sha256_file(source)
            )
            quarantined = {
                "dallas/high", "dallas/low", "dc/high", "dc/low",
                "oklahoma-city/high", "oklahoma-city/low",
            }
            for key in quarantined:
                site, kind = key.split("/")
                path = Path(partial["datasets"][key]["path"])
                expected = _expected_primary_tensor_structure(
                    site, kind, date(2020, 1, 1),
                )
                write_dataset(
                    path, site, [],
                    np.empty(
                        (0, expected["length"], len(primary_feature_names())),
                        dtype=np.float32,
                    ),
                    target=np.empty((0,), dtype=np.float32),
                    baseline=np.empty((0,), dtype=np.float32), kind=kind,
                    corpus_policy=config.corpus_policy(),
                    label_available_at=np.empty((0,), dtype="U20"),
                )
                partial["datasets"][key].update({
                    "byte_count": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "samples": 0, "first_date": None, "last_date": None,
                    "input_shards": 0, "status": "no_evaluable_samples",
                })
            materialized.write_text(json.dumps(partial))
            strict = check_streaming_temporal_readiness(
                materialized,
                require_complete_source=False,
                require_fold_counts=False,
            )
            self.assertFalse(strict["training_ready"])
            self.assertFalse(strict["partial_archive_non_evaluative"])
            self.assertTrue(any(
                "partial non-evaluative archive" in error
                for error in strict["errors"]
            ))
            smoke = check_streaming_temporal_readiness(
                materialized,
                require_complete_source=False,
                require_fold_counts=False,
                allow_partial_archive_non_evaluative=True,
            )
            self.assertFalse(smoke["training_ready"])
            self.assertTrue(smoke["partial_archive_non_evaluative"])
            self.assertTrue(smoke["smoke_compatible"], smoke["errors"])
            self.assertEqual(smoke["masked_observation_gaps"], [])
            self.assertEqual(sum(
                lane["smoke_skipped_terminal_quarantine"]
                for lane in smoke["lanes"].values()
            ), 6)
            sparse_smoke = smoke_streaming_temporal(materialized, root / "sparse-cache")
            self.assertEqual(sparse_smoke["declared_lanes"], 40)
            self.assertEqual(sparse_smoke["exercised_lanes"], 34)
            self.assertEqual(
                set(sparse_smoke["skipped_terminal_quarantine_lanes"]),
                quarantined,
            )
            self.assertFalse(sparse_smoke["source_ready_for_full_training"])
            self.assertFalse(sparse_smoke["model_fitted"])

            # Relaxed smoke never relaxes source integrity.
            source.write_text(source.read_text() + "\n")
            changed = check_streaming_temporal_readiness(
                materialized,
                require_complete_source=False,
                require_fold_counts=False,
            )
            self.assertFalse(changed["ready"])
            self.assertFalse(changed["smoke_compatible"])
            self.assertTrue(any(
                "source streaming manifest checksum changed" in error
                for error in changed["errors"]
            ))

    def test_full_readiness_rejects_short_folds(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "stream.json"
            config, source_payload = canonical_source_payload()
            source.write_text(json.dumps(source_payload))
            live = root / "live-stream.json"
            live.write_bytes(source.read_bytes())
            records = {}
            for site in LOCATIONS:
                for kind in ("high", "low"):
                    path = root / f"{site}-{kind}.npz"
                    write_dataset(
                        path, site, ["2020-01-01"],
                        primary_sequence(site, kind), kind=kind,
                        corpus_policy=config.corpus_policy(),
                    )
                    records[f"{site}/{kind}"] = {
                        "path": str(path), "byte_count": path.stat().st_size,
                        "sha256": sha256_file(path),
                        "samples": 1, "first_date": "2020-01-01",
                        "last_date": "2020-01-01", "input_shards": 1,
                        "status": "ready",
                    }
            materialized = root / "materialized.json"
            materialized.write_text(json.dumps({
                "schema_version": MATERIALIZATION_SCHEMA_VERSION,
                "streaming_manifest": str(source),
                "streaming_manifest_sha256": sha256_file(source),
                **immutable_source_provenance(source, live),
                "config_identity_hash": config.identity_hash,
                "primary_corpus_policy": config.corpus_policy(),
                "primary_corpus_policy_sha256": canonical_hash(
                    config.corpus_policy()
                ),
                "label_source_tier": "NWS_CLI_proxy",
                "label_exchange_exact": False,
                "partial_archive": False,
                "datasets": records,
            }))
            report = check_streaming_temporal_readiness(materialized)
            self.assertFalse(report["ready"])
            self.assertTrue(any("training rows" in error for error in report["errors"]))


class ModelArtifactTests(unittest.TestCase):
    def test_native_xgboost_fold_writes_and_reuses_hashed_checkpoint(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dates = np.asarray([
                (date(2020, 1, 1) + timedelta(days=value)).isoformat()
                for value in range(30)
            ])
            rng = np.random.default_rng(42)
            sequence = rng.normal(size=(30, 3, 2)).astype(np.float32)
            baseline = np.linspace(30, 60, 30).astype(np.float32)
            target = baseline + 0.5 * sequence[:, :, 0].mean(axis=1)
            label_available_at = np.asarray([
                (
                    date.fromisoformat(str(value)) + timedelta(days=1)
                ).isoformat() + "T00:00:00Z"
                for value in dates
            ])
            lane = TemporalLane(
                "chicago", "high", dates, label_available_at,
                target, baseline, sequence,
                ("a", "b"), Path("source"), "a" * 64,
                Path("cache"), "b" * 64,
            )
            matrix, names = xgboost_matrix(lane)
            fold = WeatherFold(
                "smoke", dates[19], dates[20], dates[-1], "test",
                minimum_train_rows=19, minimum_evaluation_rows=10,
            )
            # Exercise native serialization/checkpointing without spending the
            # frozen production model's 400-tree budget in a unit test.
            with patch.dict(
                FROZEN_PROTOCOL["components"]["xgboost"],
                {"n_estimators": 2},
            ):
                first = fit_lane_xgboost_fold(lane, matrix, names, fold, root, threads=1)
                second = fit_lane_xgboost_fold(lane, matrix, names, fold, root, threads=1)
            self.assertTrue(np.array_equal(first, second))
            self.assertEqual(first.shape, (10,))
            model = root / "models/smoke/xgboost/chicago/high/model.ubj"
            checkpoint = root / "models/smoke/xgboost/chicago/high/checkpoint.json"
            self.assertTrue(model.is_file())
            self.assertTrue(checkpoint.is_file())
            self.assertNotIn("pickle", checkpoint.read_text().lower())
            record = json.loads(checkpoint.read_text())
            selection = record["training_selection"]
            self.assertEqual(selection["latest_permitted_target_date"], dates[18])
            self.assertEqual(selection["latest_training_target_date"], dates[18])
            self.assertEqual(
                selection["latest_training_label_available_at"],
                "2020-01-20T00:00:00Z",
            )
            self.assertEqual(
                selection["application_decision_cutoff_utc"],
                "2020-01-21T14:00:00Z",
            )

    def test_gaussian_pmf_is_normalized_and_scores_exact_targets(self):
        pmf = gaussian_integer_pmf(50.0, 0.0, 2.0)
        self.assertAlmostEqual(float(pmf.sum()), 1.0, places=12)
        self.assertEqual(int(np.argmax(pmf)) - 80, 50)
        scores = temperature_pmf_scores([50.0], [pmf])
        self.assertTrue(np.isfinite(scores["temperature_log_loss"]))
        self.assertTrue(np.isfinite(scores["temperature_crps_f"]))


if __name__ == "__main__":
    unittest.main()
