"""Synthetic checks for the offline v1.2 numerical review."""
import csv
from fractions import Fraction as F
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import numerical_sensitivity as review


class NumericalTests(unittest.TestCase):
    def test_radii_are_conservative_both_ways(self):
        for ratio in (F(5, 4), F(1, 2), F(1), F(19, 20)):
            for target in (F(0), F(1, 20)):
                values = review.boundary(1-ratio, target)
                for kind, exponent in (("relative_energy", 1), ("relative_vector", 2)):
                    delta = F(values[kind])
                    factor = ((1+delta)/(1-delta))**exponent
                    goal = max(ratio, 1-target)/min(ratio, 1-target)
                    self.assertLessEqual(factor, goal)
                    self.assertAlmostEqual(float(factor), float(goal), places=14)
        self.assertIsNone(review.boundary(None, F(0)))
        self.assertEqual(review.boundary(F(1), F(0)), {"fixed_at_one": True})

    def test_affine_interval_envelope(self):
        samples = [F(i, 31) for i in range(-17, 9)] + [None]
        lo, hi = review.interval(samples)
        for scale in (F(3, 2), F(2, 3)):
            mapped = [1-(1-x)*scale if x is not None else None for x in samples]
            self.assertEqual(review.interval(mapped), [1-(1-lo)*scale, 1-(1-hi)*scale])
        self.assertIsNone(review.interval([None]))

    def test_active_decision_boundaries(self):
        seeds = [F(1, 10), F(-1, 10), F(1, 100)]
        deletes = [F(1, 20)]*3
        for bounds, expected in (([-2, -1], "REVERSE"), ([-1, 0], "BELOW_TARGET"),
                                 ([-1, F(1, 20)], "UNRESOLVED"), ([F(1, 10), F(1, 5)], "SUPPORTED")):
            decision, _ = review.decision_radii(bounds, seeds, deletes)
            self.assertEqual(decision, expected)
        _, active = review.decision_radii([F(1, 10), F(1, 5)], seeds, deletes)
        self.assertEqual(active["median_seed_to_zero"], review.boundary(F(1, 100), F(0)))
        self.assertEqual(review.decision_radii([F(1, 10), 1], seeds, [0, *deletes[1:]])[0], "UNRESOLVED")

    def test_zero_and_incomplete(self):
        zero = review.Group("zero", F(0), F(0), False)
        self.assertIsNone(review.point([[zero]]))
        with self.assertRaisesRegex(ValueError, "complete confirmation"):
            review.paired_draws([[zero]*32, [zero]*32, [zero]*31])
        with self.assertRaisesRegex(ValueError, "differs"):
            review.deviations([.3], [F(1, 5)])

    def test_full_table_replay_and_tamper(self):
        rows = [[review.Group(f"{s}/{j}", F(2*j+4+s), F(j+3+s), True)
                 for j in range(32)] for s in range(3)]
        # Reconstruct independently with a dense table and conventional floating-point indexing.
        rng = np.random.default_rng(20261216)
        idx = rng.integers(32, size=(5000, 3, 32), dtype=np.int64)
        pairs = np.array([[(float(r.g), float(r.mc)) for r in group] for group in rows])
        draws = pairs[np.arange(3)[None, :, None], idx].mean(axis=(1, 2))
        gains = 1-draws[:, 0]/draws[:, 1]
        deletes = review.delete_one(rows)
        leaves = [float(v) for k, v in deletes.items() if k[0] == "seed"]
        groups = [float(v) for k, v in deletes.items() if k[0] == "group"]
        comparison = dict(valid_resamples=5000, ci95=np.quantile(gains, [.025, .975]).tolist(),
                          leave_one_seed=leaves, leave_one_group_range=[min(groups), max(groups)],
                          invalid_group_deletions=0)
        summary = dict(comparisons=dict(confirm=dict(G_vs_MC=comparison)),
                       primary=dict(statistical_decision="REVERSE"),
                       bootstrap=dict(generator="PCG64", seed=20261216, draws=5000,
                                      indices_sha256=review.audit.BOOTSTRAP_PIN))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            with (folder/"bootstrap.csv").open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(["draw", "G_vs_MC"])
                writer.writerows(enumerate(gains))
            with (folder/"sensitivity.csv").open("w", newline="", encoding="utf8") as f:
                writer = csv.writer(f)
                writer.writerow(["delete", "seed", "index", "semantic_id", "G_vs_MC"])
                writer.writerows([*k, float(x)] for k, x in deletes.items())
            check = review.confirm_analysis(rows, summary, folder, 3)
            self.assertTrue(check["arithmetic_decision_agrees"])
            self.assertEqual(check["absolute_errors"]["bootstrap"]["compared"], 5000)
            self.assertEqual(check["absolute_errors"]["sensitivity"]["compared"], 99)
            self.assertGreater(check["relative_radius_lower_bounds"]["relative_vector"], 0)
            comparison["ci95"][1] += .01
            with self.assertRaisesRegex(ValueError, "differs"):
                review.confirm_analysis(rows, summary, folder, 3)


if __name__ == "__main__":
    unittest.main()
