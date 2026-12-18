import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stats17 import CALLS, LABELS, WIDTHS, SEEDS, summarize, validate_row


def receipt(seed, index, *, rewards=None, phase="confirmation"):
    rewards = [1, 0, 0, 0, 0, 0, 0, 0] if rewards is None else rewards
    lengths = [1] * 8
    tokens = sum(lengths)
    payload = {name: width * tokens for name, width in WIDTHS.items()}
    calls = {name: rate * tokens for name, rate in CALLS.items()}
    coefficients = [(value - sum(rewards) / 8) / 7 for value in rewards]
    gram = np.eye(len(LABELS), dtype=float).tolist()
    return {
        "phase": phase,
        "seed": seed,
        "index": index,
        "split_index": 761 + SEEDS.index(seed) * 48 + index,
        "semantic_id": f"sid-{seed}-{index}",
        "rewards": rewards,
        "lengths": lengths,
        "valid_tokens": tokens,
        "smoke_coefficients": False,
        "coefficients": coefficients,
        "elapsed_s": 0.1,
        "sample_s": 0.05,
        "gram_s": 0.05,
        "serialization_s": 0.01,
        "payload_bytes": payload,
        "auxiliary_calls": calls,
        "conditional_resamples": 23 * tokens,
        "wire_bytes": 328 * tokens,
        "audit_replica_bytes": 36 * tokens,
        "audit_json_bytes": 1,
        "labels": list(LABELS),
        "gram": gram,
    }


class Stats17Tests(unittest.TestCase):
    def test_validation_and_complete_bootstrap(self):
        rows = [receipt(seed, index) for seed in SEEDS for index in range(48)]
        validate_row(rows[0])
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "analysis"
            summary = summarize(rows, out)
            self.assertEqual(summary["status"], "COMPLETE")
            self.assertEqual(summary["groups"], 144)
            self.assertEqual(summary["bootstrap"]["draws"], 5000)
            self.assertEqual(summary["comparisons"]["confirmation"]["C23_vs_MC6"]["valid_resamples"], 5000)
            self.assertTrue((out / "bootstrap.csv").exists())
            self.assertTrue((out / "diagnostics.csv").exists())

    def test_incomplete_is_unresolved_and_does_not_bootstrap(self):
        rows = [receipt(seed, index) for seed in SEEDS for index in range(2)]
        with tempfile.TemporaryDirectory() as directory:
            summary = summarize(rows, Path(directory) / "analysis")
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertEqual(summary["primary"]["decision"], "UNRESOLVED")
            self.assertEqual(summary["bootstrap"]["draws"], 0)

    def test_rejects_all_zero_confirmation_seed(self):
        rows = [receipt(seed, index) for seed in SEEDS for index in range(48)]
        rows[0]["rewards"] = [0] * 8
        rows[0]["coefficients"] = [0.0] * 8
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                summarize(rows, Path(directory) / "analysis")

    def test_refuses_existing_output(self):
        rows = [receipt(seed, 0) for seed in SEEDS]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "analysis"
            out.mkdir()
            with self.assertRaises(FileExistsError):
                summarize(rows, out)


if __name__ == "__main__":
    unittest.main()
