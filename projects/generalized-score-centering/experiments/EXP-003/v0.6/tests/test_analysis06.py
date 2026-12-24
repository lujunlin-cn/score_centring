"""Unit tests for the independent v0.6 statistical aggregator."""
from pathlib import Path
import importlib.util
import tempfile
import unittest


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
            self.assertEqual(len(receipt["bootstrap_indices_sha256"]), 64)
            for name in ("screening_results.csv", "metrics.csv", "bootstrap.csv",
                         "costs.csv", "report.md"):
                self.assertTrue((Path(temp) / name).is_file(), name)
                self.assertIn(name, receipt["files"])
            lines = (Path(temp) / "bootstrap.csv").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1 + 5000 * (len(analysis06._metric_names()) + 12))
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
        with self.assertRaises(ValueError):
            analysis06.write_analysis(Path(tempfile.mkdtemp()), {analysis06.SEEDS[0]: values[analysis06.SEEDS[0]]})
        values[analysis06.SEEDS[0]] = values[analysis06.SEEDS[0]][:-1]
        with self.assertRaises(ValueError):
            analysis06.write_analysis(Path(tempfile.mkdtemp()), values)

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
            self.assertEqual(receipt["state"], "COMPLETE")


if __name__ == "__main__":
    unittest.main()
