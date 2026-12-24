"""Unit tests for the independent v0.6 statistical aggregator."""
from pathlib import Path
import csv
import importlib.util
import tempfile
import unittest
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "code" / "analysis06.py"
SPEC = importlib.util.spec_from_file_location("analysis06", MODULE)
analysis06 = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(analysis06)


def fixture(seed: int, index: int):
    base = 1.0 + index / 100.0 + seed % 10 / 1000.0
    risk = {"MC6": base, "C1": base * 0.9, "C2": base * 0.8,
            "C5": base * 0.7, "C11": base * 0.6, "C23": base * 0.5,
            "U": base * 0.4}
    return {
        "seed": seed, "index": index, "semantic_id": f"q-{seed}-{index}",
        "mixed_rewards": True, "valid_tokens": 10,
        "summary": {
            "risk": risk, "B": base * 0.4,
            "within": {str(m): base / (m + 1) for m in (0, 1, 2, 5, 11, 23)},
            "cross": {str(m): 0.01 * base for m in (0, 1, 2, 5, 11, 23)},
        },
        "cost": {"elapsed_s": 1.0, "sample_s": 0.2, "encode_s": 0.1,
                 "serialization_s": 0.05, "decode_s": 0.2, "backward_s": 0.4,
                 "gram_s": 0.1, "trajectory_positions": 10,
                 "conditional_redraws": 460, "auxiliary_draws": 120,
                 "peak_hbm_bytes": 1000, "wire_bytes": 120},
    }


class Analysis06Tests(unittest.TestCase):
    def _input(self):
        return {seed: [fixture(seed, index) for index in range(24)]
                for seed in analysis06.SEEDS}

    def test_writes_complete_bundle_and_receipt(self):
        with tempfile.TemporaryDirectory() as temp:
            receipt = analysis06.write_analysis(Path(temp), self._input())
            self.assertEqual(receipt["state"], "COMPLETE")
            self.assertEqual(receipt["bootstrap_draws"], 5000)
            self.assertEqual(receipt["bootstrap_shape"], [5000, 3, 24])
            self.assertEqual(receipt["bootstrap_indices_sha256"],
                             "06f9da94297c86b5edd5cac667637dfc7ef7fb6d21c420a43caec46ed7c5886e")
            for name in ("screening_results.csv", "metrics.csv", "bootstrap.csv",
                         "costs.csv", "report.md"):
                self.assertTrue((Path(temp) / name).is_file(), name)
                self.assertIn(name, receipt["files"])
            lines = (Path(temp) / "bootstrap.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1 + 5000 * 37)
            report = (Path(temp) / "report.md").read_text(encoding="utf-8")
            self.assertIn("descriptive", report)

    def test_reproducible_bootstrap_hash(self):
        values = self._input()
        with tempfile.TemporaryDirectory() as left, tempfile.TemporaryDirectory() as right:
            first = analysis06.write_analysis(Path(left), values)
            second = analysis06.write_analysis(Path(right), values)
            self.assertEqual(first["bootstrap_indices_sha256"], second["bootstrap_indices_sha256"])
            self.assertEqual(first["files"]["metrics.csv"], second["files"]["metrics.csv"])
            self.assertEqual((Path(left) / "bootstrap.csv").read_bytes(),
                             (Path(right) / "bootstrap.csv").read_bytes())

    def test_rejects_missing_seed_or_bad_question_count(self):
        values = self._input()
        first, second, _ = analysis06.SEEDS
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                analysis06.write_analysis(Path(temp), {first: values[first]})
            values[first][0]["semantic_id"] = values[second][23]["semantic_id"]
            with self.assertRaises(ValueError):
                analysis06.write_analysis(Path(temp), values)
            values[first] = values[first][1:]
            with self.assertRaises(ValueError):
                analysis06.write_analysis(Path(temp), values)

    def test_paired_reduction_uses_ratio_of_means_even_with_constant_groups(self):
        data = self._input()
        baseline = np.zeros((3, 24))
        candidate = np.zeros_like(baseline)
        baseline[:, :2] = [[1, 100], [2, 50], [10, 5]]
        candidate[:, :2] = [[1, 1], [1, 10], [5, 1]]
        for i, seed in enumerate(analysis06.SEEDS):
            for j, record in enumerate(data[seed]):
                b, c = baseline[i, j], candidate[i, j]
                record["mixed_rewards"] = b > 0
                summary = record["summary"]
                summary["risk"] = {name: b for name in analysis06.METHODS}
                summary["risk"].update(C23=c, U=0.0)
                summary["B"] = 0.0
                summary["within"] = {str(m): c if m == 23 else b for m in analysis06.PREFIXES}
                summary["cross"] = {str(m): 0.0 for m in analysis06.PREFIXES}
        with tempfile.TemporaryDirectory() as temp:
            analysis06.write_analysis(Path(temp), data)
            with (Path(temp) / "metrics.csv").open(encoding="utf-8") as stream:
                metrics = {(row["metric"], row["seed"]): row for row in csv.DictReader(stream)}
            with (Path(temp) / "bootstrap.csv").open(encoding="utf-8") as stream:
                first = next(row for row in csv.DictReader(stream)
                             if row["metric"] == "reduction_C23_vs_MC6")
        name = "reduction_C23_vs_MC6"
        row = metrics[name, "POOLED"]
        expected = 1 - candidate.sum() / baseline.sum()
        self.assertAlmostEqual(float(row["estimate"]), expected)
        self.assertAlmostEqual(float(metrics["ratio_23", "POOLED"]["estimate"]), 1 - expected)
        self.assertAlmostEqual(float(row["across_seed_sd"]),
                               np.std(1 - candidate.sum(1) / baseline.sum(1), ddof=1))
        picks = np.random.Generator(np.random.PCG64(20261224)).integers(
            0, 24, size=(5000, 3, 24), dtype=np.int64)
        sums = np.stack([np.take(block, picks[:, i]).sum(1)
                         for i, block in enumerate(baseline)])
        targets = np.stack([np.take(block, picks[:, i]).sum(1)
                            for i, block in enumerate(candidate)])
        valid = sums.sum(0) > 0
        draws = 1 - targets.sum(0)[valid] / sums.sum(0)[valid]
        self.assertAlmostEqual(float(first["pooled"]), draws[0])
        self.assertEqual(int(row["bootstrap_valid"]), int(valid.sum()))
        np.testing.assert_allclose([float(row["ci_low"]), float(row["ci_high"])],
                                   np.quantile(draws, [0.025, 0.975], method="linear"))
        for i, seed in enumerate(analysis06.SEEDS):
            self.assertEqual(int(metrics[name, str(seed)]["bootstrap_valid"]),
                             int((sums[i] > 0).sum()))

    def test_zero_baseline_is_reported_without_division(self):
        values = self._input()
        for seed in analysis06.SEEDS:
            for record in values[seed]:
                record["summary"]["risk"]["MC6"] = 0.0
                record["summary"]["risk"]["C23"] = 0.0
                record["summary"]["within"]["0"] = 0.0
        with tempfile.TemporaryDirectory() as temp:
            receipt = analysis06.write_analysis(Path(temp), values)
            metrics = (Path(temp) / "metrics.csv").read_text(encoding="utf-8")
            self.assertIn("ratio_0,2026121401,,", metrics)
            self.assertIn("reduction_C23_vs_MC6,POOLED,,", metrics)
            self.assertNotIn("nan", metrics.lower())
            self.assertEqual(receipt["state"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
