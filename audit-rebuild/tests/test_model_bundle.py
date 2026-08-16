from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from kalshiwx.model_bundle import (
    MODEL_BUNDLE_SCHEMA_VERSION,
    PAPER_ONLY_MODE,
    load_model_bundle,
)


class ModelBundleTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        files = {
            "feature_schema": ("feature_schema", b'{"schema_id":"wx-features-v1"}\n'),
            "xgboost": ("xgboost_predictor", b"trusted xgboost fixture"),
            "cnn": ("cnn_predictor", b"trusted cnn fixture"),
            "stack": ("stacking_weights", b'{"weights":[0.4,0.6]}\n'),
            "calibrator": ("probability_calibrator", b"trusted calibrator fixture"),
            "policy": ("decision_policy", b'{"edge_threshold":0.08}\n'),
        }
        artifacts = []
        for artifact_id, (role, content) in files.items():
            path = self.root / f"{artifact_id}.bin"
            path.write_bytes(content)
            artifacts.append({
                "id": artifact_id,
                "role": role,
                "path": path.name,
                "sha256": hashlib.sha256(content).hexdigest(),
                "bytes": len(content),
            })
        self.payload = {
            "schema_version": MODEL_BUNDLE_SCHEMA_VERSION,
            "bundle_id": "fixture-2026-01",
            "mode": PAPER_ONLY_MODE,
            "feature_schema": {
                "id": "wx-features-v1",
                "artifact_id": "feature_schema",
            },
            "decision_policy_artifact_id": "policy",
            "chronology": {
                "artifact_fit_end": "2024-12-31",
                "policy_selection_end": "2024-12-31",
                "blind_evaluation_start": "2025-01-01",
                "blind_evaluation_end": "2025-12-31",
                "prospective_start": "2026-01-01",
            },
            "prediction_contract": {
                "output": "integer_temperature_pmf",
                "temperature_grid_f": {
                    "minimum": -40,
                    "maximum": 140,
                    "step": 1,
                },
                "mass_tolerance": 1e-6,
            },
            "lanes": {
                "atlanta/high": {
                    "xgboost_artifact_id": "xgboost",
                    "cnn_artifact_id": "cnn",
                    "stacking_artifact_id": "stack",
                    "calibration_artifact_id": "calibrator",
                },
            },
            "calibration": {
                "atlanta/high": {
                    "method": "conditional_empirical",
                    "artifact_id": "calibrator",
                    "fit_start": "2014-01-01",
                    "fit_end": "2024-12-31",
                    "sample_count": 2000,
                    "selection_end": "2023-12-31",
                    "out_of_fold_evaluation_end": "2024-12-31",
                    "out_of_fold_sample_count": 300,
                    "metrics": {
                        "temperature_log_loss": 2.1,
                        "temperature_crps_f": 1.5,
                        "market_brier": 0.16,
                    },
                },
            },
            "artifacts": artifacts,
        }

    def tearDown(self):
        self.temporary.cleanup()

    def write_manifest(self, payload=None) -> Path:
        path = self.root / "model-bundle.json"
        path.write_text(json.dumps(payload or self.payload), encoding="utf-8")
        return path

    def test_valid_bundle_verifies_all_bytes_without_deserializing_models(self):
        bundle = load_model_bundle(
            self.write_manifest(),
            expected_feature_schema_id="wx-features-v1",
            expected_lanes=("atlanta/high",),
        )
        self.assertEqual(bundle.bundle_id, "fixture-2026-01")
        self.assertEqual(bundle.lanes, ("atlanta/high",))
        self.assertEqual(bundle.artifact("cnn").path, (self.root / "cnn.bin").resolve())
        self.assertEqual(len(bundle.artifacts), 6)

    def test_missing_checksum_metadata_fails_closed(self):
        payload = deepcopy(self.payload)
        del payload["artifacts"][0]["sha256"]
        with self.assertRaisesRegex(ValueError, "fields are invalid"):
            load_model_bundle(self.write_manifest(payload))

    def test_modified_checkpoint_fails_closed(self):
        path = self.root / "cnn.bin"
        path.write_bytes(path.read_bytes() + b" tampered")
        with self.assertRaisesRegex(ValueError, "size mismatch"):
            load_model_bundle(self.write_manifest())

    def test_feature_schema_identity_mismatch_fails_closed(self):
        payload = deepcopy(self.payload)
        payload["feature_schema"]["id"] = "different-features-v2"
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            load_model_bundle(self.write_manifest(payload))

    def test_missing_lane_calibration_fails_closed(self):
        payload = deepcopy(self.payload)
        payload["calibration"] = {}
        with self.assertRaisesRegex(ValueError, "calibration lane coverage"):
            load_model_bundle(self.write_manifest(payload))

    def test_contaminated_chronology_fails_closed(self):
        payload = deepcopy(self.payload)
        payload["chronology"]["policy_selection_end"] = "2025-01-01"
        with self.assertRaisesRegex(ValueError, "policy selection must end"):
            load_model_bundle(self.write_manifest(payload))

    def test_path_traversal_fails_before_opening_external_artifact(self):
        payload = deepcopy(self.payload)
        payload["artifacts"][1]["path"] = "../xgboost.bin"
        with self.assertRaisesRegex(ValueError, "stay inside"):
            load_model_bundle(self.write_manifest(payload))

    def test_live_mode_is_not_part_of_the_contract(self):
        payload = deepcopy(self.payload)
        payload["mode"] = "live"
        with self.assertRaisesRegex(ValueError, "prospective_paper_only"):
            load_model_bundle(self.write_manifest(payload))

    def test_unreferenced_artifacts_fail_closed(self):
        extra = self.root / "extra.bin"
        extra.write_bytes(b"extra")
        payload = deepcopy(self.payload)
        payload["artifacts"].append({
            "id": "extra",
            "role": "decision_policy",
            "path": extra.name,
            "sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
            "bytes": extra.stat().st_size,
        })
        with self.assertRaisesRegex(ValueError, "unreferenced artifacts"):
            load_model_bundle(self.write_manifest(payload))


if __name__ == "__main__":
    unittest.main()
