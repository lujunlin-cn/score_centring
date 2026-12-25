"""Regression checks for paired, clipped, single-message diagnostics."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r1


class R1Tests(unittest.TestCase):
    def test_scale_clip_and_sign(self):
        raw = np.array([[6., 8.], [0., 1.]])
        actual = r1.sgd_metrics(raw @ raw.T, 1, 28)
        ref, estimate = raw / 2
        ref_update = -0.01 * ref / (5 + 1e-6)
        update = -0.01 * estimate
        self.assertAlmostEqual(actual["gradient_mse"], np.sum((ref - estimate)**2))
        self.assertAlmostEqual(actual["update_mse"], np.sum((ref_update - update)**2), places=16)
        self.assertAlmostEqual(actual["direction_cosine"], 0.8)
        self.assertAlmostEqual(actual["linearized_loss_change"], ref @ update)
        self.assertAlmostEqual(actual["linearized_loss_change_l0"], ref @ ref_update)
        self.assertAlmostEqual(actual["update_norm_relative_error"],
                               1 - np.linalg.norm(update) / np.linalg.norm(ref_update))

    def test_zero_norm_and_paired_estimands(self):
        rows = []
        for seed in r1.SEEDS:
            for index in range(r1.GROUPS):
                vectors = np.zeros((len(r1.LABELS), 2))
                mixed = index <= r1.SEEDS.index(seed)
                if mixed:
                    vectors[0] = [1, 0]
                    vectors[1] = [1, 1]
                    vectors[2] = [1, -1]
                    vectors[5] = vectors[6] = [1, 0]
                rows.append(dict(seed=seed, index=index, semantic_id="test", phase="test",
                                 split_index=index, mixed=mixed, trace_sha256="", packets_sha256="",
                                 gram=vectors @ vectors.T, valid_tokens=140))
        packets, groups, metrics = r1.reduce_metrics(rows)
        self.assertEqual(len(packets), 576)
        self.assertEqual(len(groups), 288)
        self.assertAlmostEqual(groups[0]["update_mse"], 1e-6)
        self.assertEqual(groups[1]["update_mse"], 0)
        self.assertIsNone(groups[2]["direction_cosine"])
        self.assertIsNone(groups[2]["update_norm_relative_error"])
        self.assertEqual(groups[2]["update_mse"], 0)
        self.assertEqual(metrics[-2]["direction_cosine_groups"], 6)
        self.assertAlmostEqual(metrics[-2]["direction_cosine"], 1 / math.sqrt(2))
        self.assertAlmostEqual(metrics[-2]["update_mse"], 1e-6 * 6 / 144)

    def test_paired_draws_and_zero_denominator(self):
        groups = [dict(update_mse=scale * (i + 1))
                  for i in range(144) for scale in (1.0, 0.25)]
        contrast, draws = r1.compare(groups)
        self.assertEqual(contrast["indices_sha256"],
                         "58e2edd34dd7aca51a6912807c08bee21b22265e65ee6cb999a5a5b7e587d72f")
        self.assertEqual(len(draws), 5000)
        self.assertEqual(contrast["ci95"], [0.75, 0.75])
        undefined, _ = r1.compare([dict(update_mse=0)] * 288)
        self.assertIsNone(undefined["gain"])
        self.assertIsNone(undefined["ci95"])
        self.assertEqual(undefined["invalid_resamples"], 5000)

    def test_unpinned_input_rejected_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "bad.tar.gz"
            output = Path(tmp) / "run"
            source.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                r1.run(source, output)
            self.assertFalse(output.exists())
            output.mkdir()
            with self.assertRaises(FileExistsError):
                r1.run(source, output)


if __name__ == "__main__":
    unittest.main()
