"""CPU regressions for packet order, full causal gradients and replay.

Use real wire codecs and the reviewed validation, segmented VJP and Gram
helpers. Substitute a small causal learner and analytic scores for NPU/JAX.
"""
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

try:
    import torch
except ImportError:
    raise unittest.SkipTest("The CPU gradient test requires PyTorch")

EXP = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(EXP / version / "code") for version in ("v1.4", "v1.3", "v1.2")]
import measure14 as measure
from gram11 import _hash
from objective import time_intervals
from packet_codec import decode_packet
from runtime11 import digest
import wires14


KEY = hashlib.sha256(b"fixed group fixture").hexdigest()
LENGTHS = [10, 3, 1, 5, 4, 3, 3, 2]
REWARDS = [1, 0, 0, 1, 0, 1, 0, 0]
VOCAB = 151936


def fixture():
    rng = torch.Generator().manual_seed(311)
    trace = dict(outcomes=[], normalization=[], valid_tokens=sum(LENGTHS),
                 prompt=[13, 29], rewards=REWARDS)
    parts = []
    for index in range(0, 8, 2):
        lengths = LENGTHS[index:index+2]
        steps = max(lengths)
        tokens = torch.randint(0, 500, (steps, 2, 1), generator=rng)
        raw = torch.rand(steps, 2, VOCAB, generator=rng) + 0.01
        # Force repeated auxiliary draws while retaining positive TOP32 masses.
        raw[:, :, :5] *= 60000
        raw /= raw.sum(-1, keepdim=True, dtype=torch.float64)
        sums = raw.double().sum(-1, keepdim=True)
        exact = raw.double() / sums
        normalized = exact.float()
        normalized.raw_rows = raw
        for lane, length in enumerate(lengths):
            tokens[length-1, lane] = 151645
            trace["outcomes"].append(dict(tokens=tokens[:length, lane, 0].tolist(),
                                          q_sha256=_hash(raw[:length, lane])))
        trace["normalization"].append(dict(
            lengths=lengths, shape=list(raw.shape), raw_sha256=_hash(raw),
            effective_sha256=_hash(normalized),
            normalization_error=(sums.squeeze(-1) - 1).tolist(),
            rounding_error=(exact - normalized).abs().amax(-1).tolist()))
        parts.append((tokens, normalized, lengths))
    return trace, parts


def learner_logits(model, prompt, tokens):
    previous = torch.cat((prompt[:, -1].unsqueeze(0), tokens[:-1, :, 0]))
    features = torch.stack((previous % 11, previous % 17), dim=-1).float() / 17
    hidden = torch.tanh(model[0](features)).cumsum(0)
    return model[1](hidden)


def chunks(model, prompt, tokens):
    logits = learner_logits(model, prompt, tokens)
    return [(start, logits[start:stop]) for start, stop in time_intervals(len(tokens))]


def author(logits, actions, q, wire, *, lane, timing):
    """Distinct toy L0 and head scores to exercise only the measurement plumbing."""
    rows = np.arange(len(q))
    direct = -(q / q.sum(axis=1, keepdims=True, dtype=np.float64)).astype(np.float32)
    direct[rows, actions] += 1
    output = {"L0": direct}
    for label in ("TOP32.0", "Ptail.0", "Ptail.1"):
        dtype = wires14.TOP if label == "TOP32.0" else wires14.SINGLE
        ids = np.frombuffer(wire[label], dtype=dtype)["id"].reshape(len(q), -1)
        score = np.zeros_like(logits)
        score[rows, actions] = 1
        score[rows[:, None], ids] -= 1 / ids.shape[1]
        output[label] = score
    return output


def reference(model, trace, parts, folder):
    """Independent response loop, decoding disk bytes and doing one whole-graph VJP."""
    packets = {name: (folder / (name.replace(".", "_") + ".bin")).read_bytes()
               for name in wires14.WIRE_BYTES}
    factors = [(reward - sum(REWARDS) / 8) / 7 for reward in REWARDS]
    gradients = []
    offset = 0
    for index, (tokens, normalized, lengths) in enumerate(parts):
        z = learner_logits(model, torch.tensor([trace["prompt"]] * 2), tokens)
        weights = {name: np.zeros(z.shape, dtype=np.float32) for name in measure.LABELS}
        for lane, length in enumerate(lengths):
            for t in range(length):
                action = int(tokens[t, lane, 0])
                messages = {label: packets[label][offset*width:(offset+1)*width]
                            for label, width in wires14.WIRE_BYTES.items()}
                q = normalized.raw_rows[t, lane, None].numpy()
                heads = author(z[t, lane, None].detach().numpy(), [action], q, messages,
                               lane=lane, timing={})
                scores = {name: value[0] for name, value in heads.items()}
                for method, copies in (("MC6", 0), ("C23", 23)):
                    for replica in (0, 1):
                        label = f"{method}.{replica}"
                        ids, k, extra = decode_packet(messages[label], vocab=VOCAB, copies=copies)
                        v = np.zeros(VOCAB, dtype=np.float64)
                        v[action] = 1
                        v[list(ids)] -= (np.array(k) + extra) / (6 * (1 + copies))
                        scores[label] = v.astype(np.float32)
                        scores["D" + label] = scores[label] - scores["L0"]
                for label, values in scores.items():
                    weights[label][t, lane] = values.astype(np.float64) * factors[2*index + lane]
                offset += 1
        vectors = []
        for label in measure.LABELS:
            grads = torch.autograd.grad(z, tuple(model.parameters()),
                                        torch.from_numpy(weights[label]), retain_graph=True)
            vectors.append(torch.cat([g.flatten() for g in grads]))
        gradients.append(torch.stack(vectors))
    all_rows = sum(gradients).double()
    return (all_rows @ all_rows.T).numpy()


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        cls.trace, cls.parts = fixture()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(44)
            cls.model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False),
                                            torch.nn.Linear(2, VOCAB, bias=False)).eval()

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.base = Path(stack.enter_context(TemporaryDirectory()))
        npu = Mock()
        npu.max_memory_allocated.return_value = 4096
        stack.enter_context(patch.object(torch, "npu", npu, create=True))
        stack.enter_context(patch.object(measure, "_check_models"))
        stack.enter_context(patch.object(measure, "_logits", chunks))
        stack.enter_context(patch.object(measure, "PARAMETERS", sum(
            p.numel() for p in self.model.parameters())))
        self.author = stack.enter_context(patch.object(wires14, "author_scores", side_effect=author))
        if os.name == "nt":
            resource = Mock()
            resource.getrusage.return_value.ru_maxrss = 1
            stack.enter_context(patch.dict(sys.modules, resource=resource))
            stack.enter_context(patch.object(measure, "publish", lambda path, obj:
                                             path.write_text(json.dumps(obj, allow_nan=False))))
        stack.enter_context(redirect_stdout(io.StringIO()))

    def run_group(self, directory, *, rewards=REWARDS, **kwargs):
        return measure.measure([self.model] * 2, dict(self.trace, rewards=rewards), self.parts,
                               KEY, self.base / directory, **kwargs)

    def test_active_rows_and_complete_gradient(self):
        result = self.run_group("initial")
        self.assertEqual(self.author.call_count, 4)
        n = sum(LENGTHS)
        self.assertEqual(result["lengths"], LENGTHS)
        self.assertEqual(result["payload_bytes"], dict(L0=607744*n, MC6=12*n, C23=12*n,
                                                        Ptail=12*n, TOP32=256*n))
        self.assertEqual(result["wire_bytes"], 328*n)
        self.assertEqual(result["audit_replica_bytes"], 36*n)
        self.assertEqual(result["auxiliary_calls"], dict(L0=0, MC6=6*n, C23=6*n, Ptail=n, TOP32=0))
        self.assertEqual(result["conditional_resamples"], 23*n)
        self.assertEqual(result["labels"], list(measure.LABELS))
        for pair in result["timing"]:
            self.assertEqual(set(pair["vjp_s"]), set(measure.LABELS))
        folder = self.base / "initial"
        proof = json.loads((folder / "auxiliary.json").read_bytes())
        self.assertEqual(digest(proof), result["aux_sha256"])
        q = np.concatenate([normalized.raw_rows[:length, lane].numpy()
                            for _, normalized, lengths in self.parts
                            for lane, length in enumerate(lengths)])
        ordered = {label: (folder / (label.replace(".", "_") + ".bin")).read_bytes()
                   for label in wires14.WIRE_BYTES}
        wires14.verify_block(ordered, q, np.arange(n), KEY)
        for filename, expected in proof["payload_sha256"].items():
            self.assertEqual(hashlib.sha256((folder / filename).read_bytes()).hexdigest(), expected)
        expected = reference(self.model, self.trace, self.parts, folder)
        np.testing.assert_allclose(result["gram"], expected, atol=2e-6, rtol=1e-5)
        replay = self.run_group("replay", replay=True)
        self.assertNotIn("gram", replay)
        self.assertEqual(replay["aux_sha256"], result["aux_sha256"])
        self.assertEqual(self.author.call_count, 4)
        with self.assertRaises(ValueError):
            self.run_group("initial", replay=True)

    def test_constant_group_and_explicit_smoke_override(self):
        result = self.run_group("constant", rewards=[0]*8)
        self.assertFalse(result["smoke_coefficients"])
        self.assertEqual(result["coefficients"], [0.] * 8)
        self.assertTrue(np.array_equal(result["gram"], np.zeros((12, 12))))
        self.assertEqual(len(list((self.base / "constant").glob("*.bin"))), 7)
        self.author.assert_not_called()
        smoke = self.run_group("engineering", rewards=[0]*8, smoke=True)
        self.assertTrue(smoke["smoke_coefficients"])
        self.assertEqual(smoke["rewards"], [0]*8)
        self.assertEqual(smoke["coefficients"], [1/8] + [-1/56]*7)
        self.assertGreater(smoke["gram"][0][0], 0)
        self.assertEqual(self.author.call_count, 4)

    def test_failures(self):
        with self.assertRaises(ValueError):
            measure._coefficients([True] * 8, True)
        with self.assertRaises(ValueError):
            measure._reduce({}, {}, np.ones(8))
        with self.assertRaises(ValueError):
            measure._reduce({"L0": torch.ones(5)}, {}, np.zeros(8))
        with self.assertRaises(ValueError):
            measure._save_messages(self.base, [Mock(positions=np.array([0, 0]))], 2)
        self.author.side_effect = ArithmeticError("JAX failure")
        with self.assertRaisesRegex(ArithmeticError, "JAX failure"):
            self.run_group("interrupted")
        self.assertEqual(len(list((self.base / "interrupted").glob("*.bin"))), 7)
        self.assertFalse((self.base / "interrupted" / "auxiliary.json").exists())

    def test_nonfinite_scores_and_padding(self):
        values = np.zeros((3, VOCAB), np.float32)
        values[:, 0] = 1
        rows = np.array([0, 1, 3])
        factors = np.array([-0.125, 0.25])
        dense, _ = measure._dense(values, None, rows, factors, 2)
        np.testing.assert_array_equal(dense[:, :, 0], [[-0.125, 0.25], [0., 0.25]])
        values[0, 0] = np.nan
        with self.assertRaises(ArithmeticError):
            measure._dense(values, None, rows, factors, 2)


if __name__ == "__main__":
    unittest.main()
