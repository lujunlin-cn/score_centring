"""CPU tests for exact message decoding, risk identities, and frozen edge cases."""
from pathlib import Path
import sys
import tempfile
import json
import unittest
from unittest.mock import patch

import numpy as np

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

sys.path.insert(1, str(CODE.parents[2] / "EXP-002/v1.4/code"))
from nested_messages import METHODS, PREFIXES, conditional_score, nested_histograms
from messages import encode, score, dense
from packet_codec import decode_packet, encode_packet
import run as run_module
from run import summarize_gram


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

    def test_l0_uses_reference_and_correct_response_weights(self):
        values = np.ones((2, 151936), dtype=np.float32)
        output = dense("L0", {"L0": values}, np.array([0, 1]), {}, np.array([0, 3]),
                       np.array([0.5, -0.25]), 2)
        np.testing.assert_array_equal(output[:, :, 0], [[0.5, 0], [0, -0.25]])

    def test_real_wire_replay_and_nested_endpoints(self):
        raw = np.full((17, 256), 1e-6, dtype=np.float32)
        raw[:, :4] = [0.2, 0.6, 0.15, 0.05]
        raw /= raw.sum(axis=1, keepdims=True)
        offsets = np.arange(17)[::-1]
        actions = np.arange(17) % 4
        key = "a" * 64
        wire, audit = encode(raw, offsets, key)
        prefixes, ids, counts, stream, replay, packed = nested_histograms(raw, offsets, key, wire)
        self.assertEqual(replay, audit)
        self.assertEqual(stream, audit["aux_sha256"])
        for replica in (0, 1):
            for m in PREFIXES[1:]:
                label = f"C{m}.{replica}"
                self.assertEqual(len(packed[label]), 12 * len(raw))
                for row in range(len(raw)):
                    packet = packed[label][row*12:row*12+12]
                    support, observed, summed = decode_packet(packet, vocab=256, copies=m)
                    n = len(support)
                    self.assertEqual(support, tuple(ids[row, replica, :n]))
                    self.assertEqual(observed, tuple(counts[row, replica, :n]))
                    self.assertEqual(summed, tuple(prefixes[row, replica, PREFIXES.index(m), :n]))
            last = f"C23.{replica}"
            self.assertEqual(packed[last], wire[last])
            np.testing.assert_array_equal(conditional_score(last, actions, packed[last], 256),
                                          score(last, actions, wire, vocab=256))
        for label in ("TOP32", "U.1", "MC6.0", "C23.1"):
            damaged = dict(wire)
            damaged[label] = wire[label][:-1]
            with self.assertRaises(ValueError):
                nested_histograms(raw, offsets, key, damaged)

    def test_worker_weights_all_fifteen_directions_from_public_messages(self):
        from engine import weighted_score, partition
        from messages import VOCAB

        raw = np.full((2, VOCAB), 1e-8, dtype=np.float32)
        raw[:, :3] = [0.6, 0.3, 0.1]
        raw /= raw.sum(axis=1, keepdims=True)
        actions = np.array([1, 2])
        active = np.array([0, 3])
        factors = np.array([.125, -.25])
        key = "3" * 64
        wire, _ = encode(raw, active, key)
        prefixes, ids, counts, _, _, packed = nested_histograms(raw, active, key, wire)
        reference = np.arange(2 * VOCAB, dtype=np.float32).reshape(2, VOCAB)
        for rank, columns in enumerate(partition(15)):
            for column in columns:
                name = METHODS[column]
                direct = {"L0": reference} if rank == 0 else {}
                packet = {} if name == "L0" else {name: (wire | packed)[name]}
                actual = weighted_score(name, direct, actions, packet, active, factors, 2)
                if name == "L0":
                    expected = reference
                elif name.startswith("C"):
                    m = int(name.split(".")[0][1:])
                    replica = int(name[-1])
                    expected = np.zeros_like(raw, dtype=np.float64)
                    for row in range(2):
                        hit = ids[row, replica]
                        total = counts[row, replica] + prefixes[row, replica, PREFIXES.index(m)]
                        expected[row, hit[hit >= 0]] = -total[hit >= 0].astype(float) / (6 * (1 + m))
                        expected[row, actions[row]] += 1
                else:
                    expected = score(name, actions, wire)
                padded = np.zeros((4, VOCAB), dtype=np.float32)
                padded[active] = expected.astype(np.float32) * factors[:, None]
                np.testing.assert_array_equal(actual.reshape(4, VOCAB), padded)

    def test_conditional_decoder(self):
        payload = b"".join(encode_packet((0, 1), (2, 4), sums, vocab=4, copies=1)
                           for sums in ((1, 5), (4, 2)))
        decoded = conditional_score("C1.0", np.array([0, 1]), payload, 4)
        np.testing.assert_array_equal(decoded, [[.75, -.75, 0, 0], [-.5, .5, 0, 0]])

    def test_nonfinite_and_indefinite_grams_fail(self):
        bad = np.eye(15)
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            summarize_gram(bad, mixed=True)
        indefinite = np.eye(15)
        indefinite[0, 1] = indefinite[1, 0] = 2
        with self.assertRaises(ValueError):
            summarize_gram(indefinite, mixed=True)

    def test_incomplete_seeds_and_idempotent_publication(self):
        from test_analysis06 import fixture

        with tempfile.TemporaryDirectory() as temp, patch.dict(sys.modules, {"fcntl": unittest.mock.Mock()}):
            parent = Path(temp)
            for seed in run_module.SEEDS:
                result = run_module.finalize_all(parent, "run-001", "release", "commit")
                self.assertEqual(result["state"], "WAITING_FOR_SEEDS")
                self.assertFalse((parent / "run_manifest.json").exists())
                run_module.publish(parent / str(seed) / "complete.json", {"seed": seed})
            records = {s: [fixture(s, i) for i in range(24)] for s in run_module.SEEDS}
            with patch.object(run_module, "load_completed", return_value=records):
                result = run_module.finalize_all(parent, "run-001", "release", "commit")
                self.assertEqual(result, run_module.finalize_all(parent, "run-001", "release", "commit"))
                self.assertEqual(result["state"], "COMPLETE")
                manifest = json.loads((parent / "run_manifest.json").read_bytes())
                self.assertEqual(manifest["bootstrap_shape"], [5000, 3, 24])
                (parent / "metrics.csv").write_text("damaged")
                with self.assertRaises(ValueError):
                    run_module.finalize_all(parent, "run-001", "release", "commit")

    def test_missing_prefix_and_inconsistent_workers(self):
        with tempfile.TemporaryDirectory() as temp:
            (Path(temp) / "group_001").mkdir()
            with self.assertRaises(ValueError):
                run_module.load_prefix(Path(temp), {"indices": list(range(24))}, None)
        trace = dict(rewards=[0, 1] * 4, outcomes=[{"tokens": [1]}] * 8)
        workers = [dict(rank=i, directions=list(methods), parameter_count=run_module.PARAMETERS,
                        tensor_count=443, signature="a"*64, vjp_count=16*len(methods),
                        parity=[dict(mode="same_weights", checked=2, passed=True, max_error=2e-6)
                                for _ in range(4)]) for i, methods in enumerate((METHODS[:7], METHODS[7:]))]
        run_module.verify_workers(workers, trace)
        workers[1]["parity"][2]["max_error"] = 2.00001e-6
        with self.assertRaises(ArithmeticError):
            run_module.verify_workers(workers, trace)


if __name__ == "__main__":
    unittest.main()
