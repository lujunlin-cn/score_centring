"""Real receipt checker with deterministic two-lane CPU probabilities."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


ROOT = Path(__file__).resolve().parents[1]
EXP002 = ROOT.parents[1] / "EXP-002"
SOURCES = [ROOT / "code", EXP002 / "v1.1/code", EXP002 / "v0.6/code",
           EXP002 / "v0.6/engineering"]
with patch.object(sys, "path", [*map(str, SOURCES), *sys.path]):
    import gram11  # stage14.verify_inputs imports the pinned verifier lazily.
    import parity14


def sha(tensor):
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def trace_for(batch, step=2):
    ids, raw, lengths = batch
    sums = raw.double().sum(-1, keepdim=True)
    q = raw.double() / sums
    part = dict(shape=list(raw.shape), lengths=lengths, raw_sha256=sha(raw),
                effective_sha256=sha(q.float()),
                normalization_error=(sums.squeeze(-1) - 1).tolist(),
                rounding_error=(q - q.float()).abs().amax(-1).tolist())
    pair = [dict(tokens=ids[:n, col, 0].tolist(), q_sha256=sha(raw[:n, col]))
            for col, n in enumerate(lengths)]
    outcomes = [deepcopy(item) for _ in range(4) for item in pair]
    serialized = json.dumps([o["q_sha256"] for o in outcomes], separators=(",", ":"))
    return dict(step=step, width=2, normalization=[deepcopy(part) for _ in range(4)],
                outcomes=outcomes, q_sha256=hashlib.sha256(serialized.encode()).hexdigest(),
                advantages=[0.] * 8)


class Parity14Test(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.enterContext(patch.object(parity14, "VOCAB_SIZE", 4))
        self.ids = torch.arange(20).reshape(10, 2, 1) % 4
        self.raw = torch.full((10, 2, 4), 0.25)
        self.batch = (self.ids, self.raw, [3, 10])
        self.logits = torch.zeros((2, 10, 4), dtype=torch.bfloat16)

    def test_exact_parity_and_eos_mask(self):
        self.logits[0, 3:, 1] = 20  # Only positions after lane zero's EOS.
        proof = parity14.compare_rows(self.logits.split(1, 1), self.batch,
                                      trace_for(self.batch, 1), 3, same_weights=True)
        self.assertEqual(proof["checked"], 13)
        self.assertTrue(proof["passed"])
        self.assertEqual(proof["mode"], "same_weights")
        self.assertEqual(proof["max_error"], 0.)
        for name in ("kl_qp", "tv_qp", "log_ratio", "mean_abs_log_ratio"):
            self.assertAlmostEqual(proof[name], 0., places=14)

    def test_same_weight_threshold_at_last_token(self):
        for shift in (1.95e-6, 2.05e-6):
            with self.subTest(shift=shift):
                self.raw[-1, 1, :2] = torch.tensor([0.25 + shift, 0.25 - shift])
                trace = trace_for(self.batch, 1)
                proof = parity14.compare_rows([self.logits], self.batch, trace, 0, same_weights=True)
                self.assertEqual(proof["passed"], shift < 2e-6)
                self.assertAlmostEqual(proof["max_error"], shift, delta=2e-8)
                with self.assertRaises(ValueError):
                    parity14.compare_rows([self.logits], self.batch, trace, 0, same_weights=False)

    def test_drift_token_weighted_against_scalar_reference(self):
        self.raw[:, 0] = torch.tensor([0.125, 0.25, 0.5, 0.125])
        self.raw[:, 1] = torch.tensor([0.1, 0.2, 0.3, 0.4])
        self.logits[:, :, 0] = torch.arange(10)
        self.logits[1, :, 1] = 2.
        trace = trace_for(self.batch)
        proof = parity14.compare_rows(self.logits.split((1, 9), 1), self.batch, trace,
                                      2, same_weights=False)
        self.assertTrue(proof["passed"])
        self.assertEqual(proof["mode"], "policy_drift")
        self.assertIsNone(proof["max_error"])
        self.assertGreater(proof["max_policy_gap"], 2e-6)
        reference = []
        for col, length in enumerate(self.batch[2]):
            for t in range(length):
                weights = self.raw[t, col].tolist()
                q = [x / sum(weights) for x in weights]
                scaled = [math.exp(x) for x in self.logits[col, t].tolist()]
                p = [x / sum(scaled) for x in scaled]
                ratio = [math.log(a / b) for a, b in zip(q, p)]
                action = self.ids[t, col, 0].item()
                reference.append((sum(a * r for a, r in zip(q, ratio)),
                                  sum(abs(a - b) for a, b in zip(q, p)) / 2,
                                  ratio[action], abs(ratio[action])))
        self.assertEqual(proof["checked"], len(reference))
        for name, rows in zip(("kl_qp", "tv_qp", "log_ratio", "mean_abs_log_ratio"),
                              zip(*reference), strict=True):
            self.assertAlmostEqual(proof[name], math.fsum(rows) / len(rows), places=13)

    def test_zero_q_and_underflowed_p(self):
        self.raw[:] = torch.tensor([0.5, 0.5, 0., 0.])
        self.ids.zero_()
        self.logits[:] = torch.tensor([0., -1200., -450., 300.])
        proof = parity14.compare_rows([self.logits], self.batch, trace_for(self.batch),
                                      1, same_weights=False)
        self.assertAlmostEqual(proof["kl_qp"], 900 - math.log(2))
        self.assertAlmostEqual(proof["log_ratio"], 300 - math.log(2))
        self.assertEqual(proof["tv_qp"], 1.)
        self.ids[-1, 1, 0] = 3
        with self.assertRaisesRegex(ValueError, "zero behavior mass"):
            parity14.compare_rows([self.logits], self.batch, trace_for(self.batch),
                                  1, same_weights=False)

    def test_changed_receipts_stop_with_updated_weights_and_zero_advantage(self):
        for field in ("effective_sha256", "raw_sha256", "q_sha256", "token", "group", "rounding"):
            with self.subTest(field=field):
                trace = trace_for(self.batch)
                if field == "token":
                    trace["outcomes"][7]["tokens"][-1] += 1
                elif field == "group":
                    trace["q_sha256"] = "a" * 64
                elif field == "q_sha256":
                    trace["outcomes"][7][field] = "b" * 64
                    trace[field] = parity14.digest([item[field] for item in trace["outcomes"]])
                elif field == "rounding":
                    trace["normalization"][3]["rounding_error"][-1][1] = 0.1
                else:
                    trace["normalization"][3][field] = "c" * 64
                with self.assertRaises(ValueError):
                    parity14.compare_rows([self.logits], self.batch, trace, 3, same_weights=False)

    def test_reject_invalid_logits_and_partial_coverage(self):
        trace = trace_for(self.batch)
        for invalid in ([self.logits[:, :-1]], [self.logits, self.logits[:, :1]],
                        [self.logits[:, :, :3]], [self.logits + float("nan")]):
            with self.assertRaises(ValueError):
                parity14.compare_rows(invalid, self.batch, trace, 1, same_weights=False)

    def test_production_width_includes_last_vocabulary_row(self):
        with patch.object(parity14, "VOCAB_SIZE", 151936):
            ids = torch.full((1, 2, 1), 151935)
            raw = torch.full((1, 2, 151936), 1 / 151936)
            batch = (ids, raw, [1, 1])
            logits = torch.zeros((2, 1, 151936), dtype=torch.bfloat16)
            logits[1, 0, -1] = 4
            proof = parity14.compare_rows([logits], batch, trace_for(batch, 1),
                                          0, same_weights=True)
            self.assertFalse(proof["passed"])
            self.assertGreater(proof["max_error"], 2e-6)


if __name__ == "__main__":
    unittest.main()
