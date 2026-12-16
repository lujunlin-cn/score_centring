"""Verify full-parameter VJPs and byte alignment without any model checkpoints."""
import hashlib
import unittest

import numpy as np
import torch

import measure12 as measure
from objective import time_intervals


class FullParameterTests(unittest.TestCase):
    def test_unpadded_group_index(self):
        lengths = [3, 1, 4, 7, 2, 1, 4, 2]
        all_rows = []
        for i in range(4):
            keep, positions = measure._positions(lengths, i)
            for row, pos in zip(keep, positions):
                lane = i*2 + int(row%2)
                self.assertLess(row//2, lengths[lane])
                self.assertEqual(pos, sum(lengths[:lane]) + row//2)
            all_rows.extend(positions.tolist())
        self.assertEqual(sorted(all_rows), list(range(sum(lengths))))

    def test_full_causal_two_device_reduction(self):
        torch.manual_seed(331)
        n, v = 21, 43
        key = hashlib.sha256(b"v12 CPU check").hexdigest()
        params = [torch.randn(v, 6, requires_grad=True),
                  torch.randn(6, 6, requires_grad=True)]
        lengths = [21, 19, 15, 17, 21, 20, 19, 18]
        factors = (np.array([0, 1, 0, 1, 0, 0, 0, 1]) - 3/8) / 7
        exact = {}
        branches = [{}, {}]
        for pair in range(4):
            x = torch.randn(n, 2, 6)
            hidden = (x @ params[1]).tanh().cumsum(0)
            logits = hidden @ params[0].T
            chunks = []
            for left, right in time_intervals(n):
                if left == 0:
                    chunks.append((0, logits[:1]))
                    left = 1
                chunks.append((left, logits[left:right]))
            intervals = measure._ranges(chunks, n)
            p = logits.detach().softmax(-1).numpy().reshape(-1, v)
            q = torch.randn(n*2, v).softmax(-1).numpy()
            ids = np.arange(n*2) % v
            active, positions = measure._positions(lengths, pair)
            result = measure._build(q, p, active, positions, key, sum(lengths), 0, len(active))
            blocks = [result[:3]]
            scales = factors[2*pair:2*pair+2]
            for label in (*measure.LABELS, "direct_MC.0", "direct_G.0"):
                direct = label.startswith("direct_")
                method, _, replica = label.removeprefix("direct_").partition(".")
                coeff, _ = measure._dense(q, p, active, scales, ids, blocks,
                                          label.removeprefix("direct_"), direct)
                q0 = q[active].astype(np.float64)
                q0 /= q0.sum(axis=1, keepdims=True)
                expected = np.eye(v)[ids[active]] - q0
                if method != "L0":
                    block = result[2][int(replica)]
                    correction = block.cotangent(method, q[active], p[active])
                    expected = expected + correction if direct else correction
                expected *= scales[active % 2, None]
                actual = coeff.reshape(-1, v)
                np.testing.assert_allclose(actual[active], expected, atol=2e-8, rtol=1e-6)
                self.assertFalse(actual[np.setdiff1d(np.arange(2*n), active)].any())
                dv = measure._vjp(intervals, coeff, params)
                branch = branches[pair%2]
                branch[label] = measure._host_add(branch.get(label), dv)
                wanted = torch.autograd.grad(logits, params, coeff, retain_graph=True)
                flat = torch.cat([d.flatten() for d in wanted])
                exact[label] = exact.get(label, 0) + flat
        labels = list(exact)
        accumulated = {k: branches[0][k] + branches[1][k] for k in labels}
        observed = measure._gram(accumulated, labels, width=73)
        reference = torch.stack(list(exact.values())).double()
        np.testing.assert_allclose(observed, reference @ reference.T, rtol=1.e-5, atol=5.e-6)
        errors = measure._smoke_errors(observed, labels)
        self.assertLess(errors["contrast_mc_relative"], 1.e-5)

    def test_invalid_interval_and_incomplete_gram(self):
        with self.assertRaises(ValueError):
            measure._ranges([(0, torch.ones(8))], 8)
        with self.assertRaises(ValueError):
            measure._gram({"a": torch.ones(4), "b": torch.ones(3)}, ["a", "b"])
        with self.assertRaises(ValueError):
            measure._gram({"a": torch.tensor([float("nan")])}, ["a"])


if __name__ == "__main__":
    unittest.main()
