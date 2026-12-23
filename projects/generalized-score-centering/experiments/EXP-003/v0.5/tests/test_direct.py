"""Regressions for the direct six-method experiment. No model or accelerator needed."""
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

BASE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(BASE / "code"), str(BASE / "analysis"),
                str(BASE.parents[1] / "EXP-002/v1.4/code")]
from messages import LABELS, conditional_mean, encode, positions, score, top128
from engine import local_gram, partition, sweep
from packet_codec import decode_packet
from stats import validate_gram


class TestDirect(unittest.TestCase):
    def test_all_support_sizes(self):
        for size in range(1, 7):
            masses = tuple(range(1, size + 1))
            weights = [0] * size
            total = 0
            for outcome in product(range(size), repeat=6):
                if len(set(outcome)) != size:
                    continue
                p = prod(masses[i] for i in outcome)
                for k in outcome:
                    weights[k] += p
                total += p
            exact = [float(Fraction(w, 6 * total)) for w in weights]
            np.testing.assert_allclose(conditional_mean(masses), exact, rtol=2e-14)
        np.testing.assert_allclose(conditional_mean([1., 1e-42]), [5/6, 1/6])
        np.testing.assert_allclose(conditional_mean([4, 1, 1, 1, 1])[0], 1/4)

    def test_payload_and_replay(self):
        raw = np.full((3, 256), 1 / 512, dtype=np.float32)
        raw[:, 0] += 0.5
        offsets = np.array([1, 0, 2])
        wire, proof = encode(raw, offsets, "0" * 64)
        self.assertEqual((wire, proof), encode(raw, offsets, "0" * 64))
        self.assertEqual(sum(map(len, wire.values())), 3 * (1328 + 144))
        for rep in range(2):
            for index in range(len(raw)):
                part = slice(12*index, 12*index+12)
                original = decode_packet(wire[f"MC6.{rep}"][part], vocab=256, copies=0)
                pooled = decode_packet(wire[f"C23.{rep}"][part], vocab=256)
                self.assertEqual(original[:2], pooled[:2])
                v = score(f"U.{rep}", np.zeros(len(raw), dtype=int), wire, 256)
                reference = np.zeros(256)
                reference[list(original[0])] = -conditional_mean(raw[index, list(original[0])])
                reference[0] += 1
                np.testing.assert_allclose(v[index], reference, atol=1e-7)
        top, ties = top128(np.full(256, 1/256))
        self.assertEqual(ties, 1)
        np.testing.assert_equal(np.frombuffer(top, dtype="<i4")[::2], np.arange(128))
        active, positions_in_group = positions([4, 2, 1, 3, 2, 2, 2, 2], 1)
        np.testing.assert_equal(active, [0, 1, 3, 5])
        np.testing.assert_equal(positions_in_group, [6, 7, 8, 9])

    def test_full_causal_derivative(self):
        torch.manual_seed(123)
        bottom = torch.nn.Linear(3, 4)
        top = torch.nn.Linear(4, 5)
        x = torch.randn(2, 4, 3)
        values = bottom(x)
        roots = list(values.split([1, 1, 2], 1))
        inputs = [r.detach().requires_grad_() for r in roots]
        outputs = list(top(torch.cat(inputs, dim=1).cumsum(1)).split([1, 1, 2], 1))
        weights = torch.randn(4, 2, 5)
        intervals = [(0, 2), (2, 4)]
        def empty(net):
            return torch.empty(sum(p.numel() for p in net.parameters()))
        lo, hi = empty(bottom), empty(top)
        for turn in range(2):
            adjoints = sweep(top, inputs, outputs, None, weights, intervals, hi, turn == 0)
            sweep(bottom, [], roots, adjoints, None, intervals, lo, turn == 0)
        target = (top(bottom(x).cumsum(1)) * weights.transpose(0, 1)).sum()
        gradients = torch.autograd.grad(target, (*bottom.parameters(), *top.parameters()))
        expected = torch.cat([g.flatten() for g in gradients])
        torch.testing.assert_close(torch.cat([lo, hi]), 2 * expected)

    def test_gram_and_replica_distances(self):
        partition(len(LABELS))
        torch.manual_seed(99)
        values = torch.randn(13, 58)
        gram = local_gram(values[:, :21], 7) + local_gram(values[:, 21:], 5)
        direct = values.double()
        torch.testing.assert_close(torch.from_numpy(gram), direct @ direct.T)
        tested = validate_gram(gram, True)
        self.assertAlmostEqual(tested["W_M"], (direct[3:5] - direct[7:9]).square().sum().item()/2)
        self.assertAlmostEqual(tested["W_C"], (direct[5:7] - direct[7:9]).square().sum().item()/2)
        self.assertEqual(len(tested["diagnostics"]), 4)
        with self.assertRaises(ValueError):
            validate_gram(gram, False)
        validate_gram(np.zeros_like(gram), False)


if __name__ == "__main__":
    unittest.main()
