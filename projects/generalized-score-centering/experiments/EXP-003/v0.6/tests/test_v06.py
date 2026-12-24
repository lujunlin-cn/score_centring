"""CPU tests for exact message decoding, risk identities, and frozen edge cases."""
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

from nested_messages import METHODS, dense, score_rows
import run as run_module
from run import risk_reductions, summarize_gram


class V06Tests(unittest.TestCase):
    def test_full_parameter_risk_decomposition_uses_correct_cross_term(self):
        base = np.asarray([1.0, -0.5, 0.25, 0.75])
        vectors = [base]
        vectors.extend((base + np.asarray([0.1, 0.0, -0.1, 0.0]),
                        base + np.asarray([-0.1, 0.0, 0.1, 0.0])))
        vectors.extend((base + np.asarray([0.0, 0.2, 0.0, -0.1]),
                        base + np.asarray([0.0, -0.2, 0.0, 0.1])))
        for m in (1, 2, 5, 11, 23):
            scale = 1 / (m + 1)
            for replica in (0, 1):
                direction = 1 if replica == 0 else -1
                vectors.append(vectors[3 + replica] + direction * scale
                               * np.asarray([0.05, -0.03, 0.08, 0.01]))
        gram = np.asarray(vectors) @ np.asarray(vectors).T
        result = summarize_gram(gram, mixed=True)
        self.assertEqual(len(METHODS), 15)
        self.assertGreater(result["W0"], 0)
        self.assertEqual(set(result["identity_residual"].values()), {0.0})
        expected_cross = []
        for replica in (0, 1):
            c = vectors[METHODS.index("C1." + str(replica))]
            u = vectors[METHODS.index("U." + str(replica))]
            expected_cross.append(float((c - u) @ (u - base)))
        self.assertAlmostEqual(result["cross"]["1"], sum(expected_cross) / 2, places=12)
        self.assertAlmostEqual(result["ratios"]["0"], 1.0, places=12)
        self.assertAlmostEqual(result["deviation"]["23"],
                               result["ratios"]["23"] - 1 / 24, places=12)

    def test_constant_reward_has_zero_gram_and_undefined_ratio(self):
        result = summarize_gram(np.zeros((15, 15)), mixed=False)
        self.assertEqual(result["B"], 0.0)
        self.assertTrue(all(value == 0.0 for value in result["risk"].values()))
        self.assertTrue(all(value == 0.0 for value in result["within"].values()))
        self.assertTrue(all(value is None for value in result["ratios"].values()))

    def test_l0_is_full_vocabulary_score_and_dense_weights_each_response(self):
        fake_codec = types.ModuleType("packet_codec")
        fake_codec.decode_packet = lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("L0 must not decode a compact packet"))
        actions = np.asarray([2, 0], dtype=np.int64)
        probability = np.asarray([[0.1, 0.2, 0.3, 0.4],
                                  [0.4, 0.3, 0.2, 0.1]], dtype=np.float64)
        with patch.dict(sys.modules, {"packet_codec": fake_codec}):
            scores = score_rows("L0", actions, {}, None, None, None, 4,
                                raw_rows=probability)
            np.testing.assert_allclose(scores[0], [-0.1, -0.2, 0.7, -0.4], atol=1e-7)
            np.testing.assert_allclose(scores[1], [0.6, -0.3, -0.2, -0.1], atol=1e-7)
            weights = dense("L0", actions, {}, None, None, None,
                            np.asarray([0, 3]), np.asarray([0.5, -0.25]),
                            steps=2, vocab=4, raw_rows=probability)
        np.testing.assert_allclose(weights[0, 0], scores[0] * 0.5, atol=1e-7)
        np.testing.assert_allclose(weights[1, 1], scores[1] * -0.25, atol=1e-7)
        self.assertTrue(np.all(weights[[0, 1], [1, 0]] == 0))

    def test_conditional_packet_decoder_builds_center_from_count_and_draw_sums(self):
        fake_codec = types.ModuleType("packet_codec")
        decoded = {b"a" * 12: ((0, 1), (2, 4), (1, 5)),
                   b"b" * 12: ((0, 1), (2, 4), (4, 2))}
        fake_codec.decode_packet = lambda packet, **kwargs: decoded[packet]
        fake_messages = types.ModuleType("messages")
        fake_messages.ORACLE = np.dtype([("ids", "<i4", (6,)), ("weights", "<f8", (6,))])
        with patch.dict(sys.modules, {"packet_codec": fake_codec, "messages": fake_messages}):
            first = score_rows("C1.0", np.asarray([0, 1]),
                               {"C1.0": b"a" * 12 + b"b" * 12},
                               None, None, None, 4)
        np.testing.assert_allclose(first[0], [0.75, -0.75, 0, 0], atol=1e-7)
        np.testing.assert_allclose(first[1], [-0.5, 0.5, 0, 0], atol=1e-7)

    def test_nonfinite_and_indefinite_grams_fail(self):
        bad = np.eye(15)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            summarize_gram(bad, mixed=True)
        indefinite = np.eye(15)
        indefinite[0, 1] = indefinite[1, 0] = 2
        with self.assertRaises(ValueError):
            summarize_gram(indefinite, mixed=True)

    def test_total_risk_reduction_is_undefined_when_baseline_is_zero(self):
        self.assertAlmostEqual(
            risk_reductions({"R_MC6": 4.0, "R_C1": 3.0, "R_C2": 2.0,
                             "R_C5": 1.0, "R_C11": 0.5, "R_C23": 0.25})[
                                 "reduction_C23_vs_MC6"],
            0.9375,
        )
        self.assertTrue(all(value is None for value in risk_reductions(
            {"R_MC6": 0.0, "R_C1": 0.0, "R_C2": 0.0, "R_C5": 0.0,
             "R_C11": 0.0, "R_C23": 0.0}).values()))

    def test_finalizer_emits_seed_paired_bootstrap_and_complete_manifest(self):
        class FileLock:
            LOCK_EX = 1

            @staticmethod
            def flock(_stream, _operation):
                return None

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root = root / "v05"
            seeds = run_module.SEEDS
            for seed in seeds:
                seed_root = root / "run-001" / str(seed)
                seed_root.mkdir(parents=True)
                (seed_root / "identity.json").write_text(
                    '{"seed":' + str(seed) + ',"model_sha256":"fixture"}', encoding="utf-8")
                row_hashes = []
                for index in range(24):
                    group = seed_root / f"group_{index:03d}"
                    group.mkdir()
                    (group / "group.json").write_text("fixture\n", encoding="utf-8")
                    row_hashes.append(run_module.file_hash(group / "group.json"))
                    source_group = source_root / str(seed) / f"group_{index:03d}"
                    source_group.mkdir(parents=True)
                    (source_group / "row.json").write_text("source fixture\n", encoding="utf-8")
                run_module.write_json_atomic(seed_root / "complete.json", dict(
                    seed=seed, groups=24, identity_sha256=run_module.file_hash(seed_root / "identity.json"),
                    rows=row_hashes))

            def fake_verify(folder, identity, question, model_hash):
                index = int(folder.name[-3:])
                base = 1.0 + index / 100
                risk = {"MC6": base, "C1": base * 0.7, "C2": base * 0.6,
                        "C5": base * 0.5, "C11": base * 0.4, "C23": base * 0.3,
                        "U": base * 0.2}
                within = {str(m): base / (m + 1) for m in (0, 1, 2, 5, 11, 23)}
                return dict(seed=identity["seed"], index=index,
                            semantic_id=f"fixture-{identity['seed']}-{index}",
                            mixed_rewards=True, valid_tokens=10,
                            summary=dict(risk=risk, within=within,
                                         cross={str(m): 0.01 for m in (0, 1, 2, 5, 11, 23)},
                                         B=base * 0.2),
                            cost=dict(elapsed_s=1.0, decode_s=0.1, backward_s=0.7,
                                      gram_s=0.2, conditional_redraws=460,
                                      auxiliary_draws=120, added_nested_message_bytes=1200,
                                      peak_hbm_bytes=1024))

            questions = lambda seed: [{"semantic_id": f"fixture-{seed}-{index}"}
                                      for index in range(24)]
            with (patch.object(run_module, "RUN_ROOT", root),
                  patch.object(run_module, "V05_ROOT", source_root),
                  patch.object(run_module, "questions", questions),
                  patch.object(run_module, "verify_group", fake_verify),
                  patch.object(run_module, "fcntl", FileLock),
                  patch.object(run_module, "BOOTSTRAP_DRAWS", 7)):
                result = run_module.finalize_all("run-001")

            self.assertEqual(result["state"], "COMPLETE")
            manifest = __import__("json").loads((root / "run-001/run_manifest.json").read_text())
            self.assertEqual(manifest["bootstrap_draws"], 5000)
            self.assertEqual(manifest["bootstrap_shape"], [5000, 3, 24])
            with (root / "run-001/bootstrap.csv").open(encoding="utf-8") as stream:
                rows = list(__import__("csv").DictReader(stream))
            self.assertEqual(len(rows), 5000 * 37)
            self.assertEqual((root / "run-001/report.md").read_text(encoding="utf-8")
                             .startswith("# EXP-003 v0.6"), True)


if __name__ == "__main__":
    unittest.main()
