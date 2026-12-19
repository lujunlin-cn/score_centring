import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stats17 import CALLS, LABELS, WIDTHS, SEEDS, _primary, summarize, validate_row

MANIFEST = json.loads((Path(__file__).resolve().parents[1] / ".." / "diagnostics" / "confirmation_inputs.json").read_bytes())
CONFIRMATION_IDS = [row["semantic_id"] for row in MANIFEST["questions"]]


def receipt(seed, index, *, rewards=None, phase="confirmation"):
    rewards = [1, 0, 0, 0, 0, 0, 0, 0] if rewards is None else rewards
    lengths = [1] * 8
    tokens = sum(lengths)
    payload = {name: width * tokens for name, width in WIDTHS.items()}
    calls = {name: rate * tokens for name, rate in CALLS.items()}
    coefficients = [(value - sum(rewards) / 8) / 7 for value in rewards]
    gram = np.eye(len(LABELS), dtype=float)
    if len(set(rewards)) == 1:
        gram.fill(0)
    return {
        "phase": phase,
        "seed": seed,
        "index": index,
        "split_index": 761 + SEEDS.index(seed) * 48 + index,
        "semantic_id": CONFIRMATION_IDS[SEEDS.index(seed) * 48 + index] if phase == "confirmation" else f"sid-{seed}-{index}",
        "manifest_digest": "2648d035ab94ec32118fefab0c2fc38ce8a819e55d525f98fcf53928008920c4" if phase == "confirmation" else None,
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
        "gram": gram.tolist(),
    }


class Stats17Tests(unittest.TestCase):
    def confirmation(self, candidate, difference, mixed=48):
        rows = []
        for seed in SEEDS:
            for index in range(48):
                if seed == SEEDS[0] and index >= mixed:
                    rows.append(receipt(seed, index, rewards=[0] * 8))
                    continue
                row = receipt(seed, index)
                # Diagonal Gram: direct MSE includes one unit of L0 energy.
                for replica in range(2):
                    for name, energy in (("MC6", 19), ("C23", candidate - 1),
                                         ("DMC6", 20), ("DC23", difference)):
                        column = LABELS.index(f"{name}.{replica}")
                        row["gram"][column][column] = energy
                rows.append(row)
        with tempfile.TemporaryDirectory() as directory:
            return summarize(rows, Path(directory) / "analysis")["primary"]

    def test_mixed_gate_is_per_seed(self):
        low = self.confirmation(10, 10, mixed=7)
        self.assertEqual(low["decision"], "UNRESOLVED")
        self.assertIn("too_few_mixed_groups", low["reasons"])
        self.assertEqual(self.confirmation(10, 10, mixed=8)["decision"], "PASS_PRIMARY")

    def test_both_paths_must_support_the_same_frozen_decision(self):
        for direct, difference, expected in [
            (21, 21, "REVERSED"), (20, 20, "BELOW_TARGET"),
            (19, 19, "UNRESOLVED"), (18, 18, "PASS_PRIMARY"),
            (18, 19.5, "UNRESOLVED"), (18, 21, "UNRESOLVED"),
        ]:
            with self.subTest(direct=direct, difference=difference):
                result = self.confirmation(direct, difference)
                self.assertEqual(result["decision"], expected)
                self.assertEqual(result["path_flip"], difference == 21 and direct == 18)

    def test_resampling_denominators_and_seed_deletions(self):
        valid = dict(gain=0.20, ci95=[0.06, 0.4], valid_resamples=4750,
                     seed_gains=[-0.1, 0.3, 0.4], leave_one_seed=[0.3, 0.1, 0.2],
                     invalid_group_deletions=0)
        for change, expected in [
            ({}, "PASS_PRIMARY"),
            ({"valid_resamples": 4749}, "UNRESOLVED"),
            ({"seed_gains": [None, 0.3, 0.4]}, "UNRESOLVED"),
            ({"seed_gains": [0.0, -0.1, 0.4]}, "UNRESOLVED"),
            ({"leave_one_seed": [0.3, 0.0, 0.2]}, "UNRESOLVED"),
        ]:
            with self.subTest(change=change):
                comparison = {**valid, **change}
                paths = {"C23_vs_MC6": comparison, "DC23_vs_DMC6": comparison}
                result = _primary("confirmation", True, paths, [{"mixed": 8}] * 3)
                self.assertEqual(result["decision"], expected)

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
        rows = [receipt(seed, index, rewards=[0] * 8 if seed == SEEDS[0] else None)
                for seed in SEEDS for index in range(48)]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "All-zero rewards for entire confirmation seed"):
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
