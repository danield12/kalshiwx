from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from produce_point_in_time_pmfs import build_events, load_source_index  # noqa: E402
from kalshiwx.market_replay_evaluator import parse_pmf_event  # noqa: E402


def pmf_frame(fold="fold-2024"):
    grid = list(range(-80, 151))
    mass = np.zeros(len(grid))
    mass[grid.index(75)] = 0.6
    mass[grid.index(76)] = 0.4
    return pd.DataFrame([{
        "site": "atlanta", "kind": "high", "date": "2024-06-05",
        "fold": fold,
        "temperature_grid_f": grid,
        "probability_mass": mass.tolist(),
        "model_label_availability_cutoff_utc": "2023-12-31T00:00:00Z",
    }])


def chunk_manifest(directory: Path):
    payload = {
        "model_sources": [
            {
                "site": "atlanta", "target_date": "2024-06-05",
                "target_kind": "high", "model": model,
                "initialized_at": f"2024-06-05T0{hour}:00:00+00:00",
                "expected_filename": f"{model}_katl.buf",
                "raw_sha256": "a" * 64, "raw_byte_count": 1000 + hour,
            }
            for model, hour in (("gfs", 6), ("rap", 9), ("hrrr", 6))
        ],
    }
    (directory / "20240605-20240611.json").write_text(json.dumps(payload))


class ProducePmfArtifactTests(unittest.TestCase):
    def test_events_round_trip_through_evaluator_parser(self):
        with TemporaryDirectory() as temporary:
            chunks = Path(temporary)
            chunk_manifest(chunks)
            events, skipped = build_events(
                pmf_frame(), load_source_index(chunks), ("fold-2024",),
            )
            self.assertEqual(len(events), 1)
            self.assertEqual(skipped, {"fold": 0, "missing_sources": 0})
            parsed = parse_pmf_event(events[0])
            self.assertEqual(parsed.location, "atlanta")
            self.assertEqual(parsed.kind, "high")
            self.assertEqual(parsed.source_asset_count, 3)
            self.assertAlmostEqual(sum(parsed.probabilities), 1.0)

    def test_non_oos_folds_are_excluded(self):
        with TemporaryDirectory() as temporary:
            chunks = Path(temporary)
            chunk_manifest(chunks)
            events, skipped = build_events(
                pmf_frame(fold="fold-2022"), load_source_index(chunks),
                ("fold-2024", "fold-2025plus"),
            )
            self.assertEqual(events, [])
            self.assertEqual(skipped["fold"], 1)

    def test_missing_source_evidence_is_skipped_not_invented(self):
        with TemporaryDirectory() as temporary:
            chunks = Path(temporary)
            (chunks / "20240605-20240611.json").write_text(
                json.dumps({"model_sources": []})
            )
            events, skipped = build_events(
                pmf_frame(), load_source_index(chunks), ("fold-2024",),
            )
            self.assertEqual(events, [])
            self.assertEqual(skipped["missing_sources"], 1)


if __name__ == "__main__":
    unittest.main()
