"""Recompute from code/ with python -m unittest -v test_stats12."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from input12 import SEEDS, cases
import stats12 as stats


def receipt(seed, phase, index, sid, mc=1.0, g=0.5, mixed=True):
    # Opposite replicas give a negative unbiased estimate of squared bias.
    # Non-diagonal Gram, deliberately permuted relative to the implementation.
    labels = list(reversed(stats.LABELS))
    vectors = []
    for label in labels:
        name = label.split(".")[0]
        value = {"MC": mc, "G": g, "TOP32": 3, "L0": 7}.get(name, 1.)
        vectors.append([math.sqrt(value) * (-1 if label.endswith(".1") else 1), 0.])
    data = np.array(vectors) if mixed else np.zeros_like(vectors)
    # Eight tokens: 10 x 18-bit draws = 23 bytes, 14 x 18-bit draws = 32 bytes.
    payload = dict(MC=32, P=96, Ptail=96, G=32, J=96, C24=24, C32=32, MC24=23, MC32=32,
                   TOP32=3072)
    return dict(seed=seed, phase=phase, index=index, semantic_id=sid, labels=labels,
                gram=(data @ data.T).tolist(), rewards=[int(mixed)] + [0] * 7,
                lengths=[1] * 8, valid_tokens=8, payload_bytes=payload,
                elapsed_s=10., sample_s=2., gram_s=4.)


def study(mixed=32, mc=(1., 1., 1.), g=(.5, .5, .5)):
    return [receipt(seed, phase, index, question["semantic_id"], mc[i], g[i], index < mixed)
            for phase in ("cal", "confirm") for i, seed in enumerate(SEEDS)
            for index, question in enumerate(cases(seed, phase))]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class Stats12Tests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "analysis"

    def test_full_study_calibration_separate_and_bytes_counted_for_constant_rewards(self):
        rows = study(mixed=8, mc=(1., 4., 9.), g=(.25, 1., 4.))
        for row in rows:
            if row["phase"] == "cal":
                row["gram"] = np.zeros((18, 18)).tolist()
        result = stats.summarize(reversed(rows), self.out, numerical_margin=.001)
        self.assertEqual(result, json.loads((self.out / "summary.json").read_bytes()))
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["primary"]["decision"], "SUPPORTED")
        self.assertEqual(result["equal_wall_clock"], "UNRESOLVED")
        self.assertEqual(result["payload_totals"]["MC24"], 120 * 23)
        self.assertEqual(result["payload_totals"]["C24"], 120 * 24)
        self.assertEqual(result["total_valid_tokens"], 120 * 8)
        self.assertEqual(result["coverage"][-1]["mixed"], 8)
        self.assertEqual(result["coverage"][-1]["elapsed_s"], 320)
        self.assertIsNone(result["comparisons"]["cal"]["G_vs_MC"]["gain"])
        endpoint = result["comparisons"]["confirm"]["G_vs_MC"]
        self.assertAlmostEqual(endpoint["gain"], 1 - 5.25 / 14)
        self.assertAlmostEqual(endpoint["seed_sd"], np.std([.75, .75, 5 / 9], ddof=1))
        self.assertEqual(endpoint["valid_resamples"], 5000)
        self.assertEqual(endpoint["leave_one_seed"][-1], .75)
        self.assertEqual(result["comparisons"]["confirm"]["P_vs_MC"]["ci95"], [0., 0.])

        # Independent scalar recomputation from binary mixed-group indicator draws.
        rng = np.random.Generator(np.random.PCG64(20261216))
        mixed = (rng.integers(32, size=(5000, 3, 32)) < 8).sum(axis=2)
        ratios = 1 - (mixed @ [.25, 1., 4.]) / (mixed @ [1., 4., 9.])
        np.testing.assert_allclose(endpoint["ci95"], np.percentile(ratios, [2.5, 97.5]))
        samples = read_csv(self.out / "bootstrap.csv")
        np.testing.assert_allclose([float(r["G_vs_MC"]) for r in samples], ratios)
        sensitivity = read_csv(self.out / "sensitivity.csv")
        self.assertEqual(len(sensitivity), 3 + 96)
        first = next(r for r in sensitivity if r["delete"] == "group")
        self.assertAlmostEqual(float(first["G_vs_MC"]),
                               1 - (.25 * 7 / 31 + 5 * 8 / 32) / (7 / 31 + 13 * 8 / 32))
        methods = {r["method"]: r for r in read_csv(self.out / "metrics.csv")
                   if r["phase"] == "confirm" and r["seed"] == str(SEEDS[0])}
        self.assertEqual(float(methods["L0"]["mse"]), 0.)
        self.assertAlmostEqual(float(methods["L0"]["reference_norm2"]), 7 / 4)
        self.assertAlmostEqual(float(methods["MC"]["mse_over_l0_energy"]), 1 / 7)
        self.assertAlmostEqual(float(methods["G"]["mse_over_l0_energy"]), .25 / 7)
        combined = next(r for r in read_csv(self.out / "metrics.csv")
                        if r["phase"] == "confirm" and r["seed"] == "all" and r["method"] == "G")
        self.assertAlmostEqual(float(combined["mse_over_l0_energy"]), 5.25 / 21)
        self.assertAlmostEqual(float(combined["variance_ci_low"]), 2 * float(combined["mse_ci_low"]))
        self.assertAlmostEqual(float(combined["bias2_ci_high"]), -float(combined["mse_ci_low"]))
        zero = next(r for r in read_csv(self.out / "groups.csv") if r["phase"] == "cal")
        self.assertEqual(zero["mse_over_l0_energy"], "")
        self.assertEqual(float(methods["MC"]["bias2"]), -.25)
        self.assertEqual(float(methods["P"]["variance"]), .5)
        self.assertEqual(float(methods["TOP32"]["variance"]), 0.)
        with self.assertRaises(FileExistsError):
            stats.summarize([], self.out)

    def test_partial_output_and_no_bootstrap_until_complete(self):
        for index, rows in enumerate(([], study()[:1], study()[:-1])):
            folder = self.out / str(index)
            summary = stats.summarize(rows, folder)
            self.assertEqual(summary["status"], "PARTIAL")
            self.assertEqual(summary["primary"]["decision"], "UNRESOLVED")
            self.assertIn("incomplete_coverage", summary["primary"]["reasons"])
            self.assertEqual(summary["bootstrap"]["draws"], 0)
            self.assertEqual(len(read_csv(folder / "groups.csv")), len(rows) * len(stats.METHODS))
            self.assertFalse(read_csv(folder / "bootstrap.csv"))

    def test_invalid_denominator_mixed_gate_and_numerics(self):
        for i, (rows, margin, reason) in enumerate((
                (study(mc=(0., 0., 0.)), 0., "invalid_denominator"),
                (study(mixed=7), 0., "insufficient_mixed_groups"),
                (study(), .46, "numerically_sensitive"),
                (study(), None, "numerical_review_pending"))):
            summary = stats.summarize(rows, self.out / str(i), numerical_margin=margin)
            self.assertEqual(summary["primary"]["decision"], "UNRESOLVED")
            self.assertIn(reason, summary["primary"]["reasons"])

    def test_strict_thresholds(self):
        endpoint = dict(ci95=[.06, .07], seed_gains=[.07, .08, -.01],
                        leave_one_seed=[.01, .02, .07], gain=.065,
                        invalid_group_deletions=0, valid_resamples=4750)
        coverage = [dict(phase="confirm", complete=True, mixed=8)]
        self.assertEqual(stats._decision(endpoint, coverage, 0.)["decision"], "SUPPORTED")
        endpoint["valid_resamples"] = 4749
        self.assertEqual(stats._decision(endpoint, coverage, 0.)["decision"], "UNRESOLVED")
        for bounds, expected in (([.05, .07], "UNRESOLVED"), ([.01, .05], "UNRESOLVED"),
                                 ([.01, .04], "BELOW_TARGET"), ([-.1, -.02], "REVERSE")):
            self.assertEqual(stats._classify(dict(endpoint, ci95=bounds), 0.), expected)
        self.assertEqual(stats._classify(dict(endpoint, seed_gains=[0., 0., .1]), 0.), "UNRESOLVED")
        self.assertEqual(stats._classify(dict(endpoint, leave_one_seed=[.1, 0., .2]), 0.), "UNRESOLVED")

    def test_corrupt_receipts_fail_before_publication(self):
        row = study()[0]
        for changed in ([row, row], [dict(row, index=1)], [dict(row, rewards=[0] * 8)],
                        [dict(row, labels=["L0"])], [dict(row, gram=[[math.inf]])],
                        [dict(row, payload_bytes=dict(row["payload_bytes"], MC24=24))],
                        [dict(row, valid_tokens=7)], [dict(row, lengths=[1] * 7)]):
            with self.assertRaises(ValueError):
                stats.summarize(changed, self.out)
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
