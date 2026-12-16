"""Regression checks for the engineering two-lane objective and cross-stage global clip."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch


class PairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here = Path(__file__).resolve().parent
        original = here.parents[1]/'EXP-002'
        paths = [here/'ascend-pair', original/'v1.1/code', original/'v0.6/code', original/'v0.6/engineering']
        imports = patch.object(sys, 'path', list(map(str, paths)) + sys.path)
        imports.start()
        cls.addClassCleanup(imports.stop)
        import paired14
        import stage14
        cls.paired = paired14
        cls.stage = stage14

    def test_two_lane_tail_and_full_center(self):
        rng = torch.Generator().manual_seed(779)
        ids = torch.randint(13, (7, 2, 1), generator=rng)
        q = torch.rand((7, 2, 13), generator=rng).softmax(-1).requires_grad_()
        for lengths in ([3, 7], [7, 1], [7, 7]):
            for arm in 'AB':
                with self.subTest(lengths=lengths, arm=arm):
                    z = torch.randn((2, 7, 13), generator=rng, requires_grad=True)
                    chunks = list(z.split((1, 2, 4), dim=1))
                    args = (chunks, ids, lengths, q, [1.25, -.75], arm)
                    scalar = self.stage.loss_terms(*args, vectorized=False)
                    batch = self.stage.loss_terms(*args, vectorized=True)
                    self.assertEqual(len(batch), 7)
                    a = torch.autograd.grad(sum(scalar), z)[0]
                    b = torch.autograd.grad(sum(batch), z)[0]
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
                    expected = torch.zeros_like(z)
                    for lane, weight in enumerate([1.25, -.75]):
                        for pos in range(lengths[lane]):
                            center = z[lane, pos].detach().softmax(-1) if arm == 'A' else q[pos, lane].detach()
                            expected[lane, pos] = center * weight
                            expected[lane, pos, ids[pos, lane, 0]] -= weight
                    torch.testing.assert_close(expected, b, atol=2e-7, rtol=1e-6)
                    self.assertIsNone(q.grad)

    def test_clip_across_all_four_stages(self):
        shards = {}
        reference = []
        for i in range(4):
            values = {}
            for j in range(110 + int(i < 3)):
                p = torch.nn.Parameter(torch.tensor([i + j/100.0]))
                p.grad = torch.tensor([float((i+1)*j)])
                values[f'w_{i}_{j}'] = p
                clone = torch.nn.Parameter(p.detach().clone())
                clone.grad = p.grad.detach().clone().div_(67)
                reference.append(clone)
            shards[i] = values, self.paired.optimizer_for(values)
        original = torch.optim.SGD(reference, lr=.01, foreach=False)
        norm = torch.nn.utils.clip_grad_norm_(reference, 1., error_if_nonfinite=True)
        original.step()
        with patch.object(self.paired, 'COUNT', 443):
            result = self.paired.update(shards, {'valid_tokens': 67})
        self.assertEqual(result['norm'], norm.item())
        self.assertTrue(result['clipped'])
        self.assertGreater(result['delta_l2'], 0.)
        observed = [p for group, _ in shards.values() for p in group.values()]
        for p, ref in zip(observed, reference, strict=True):
            self.assertTrue(torch.equal(p, ref))
            self.assertIsNone(p.grad)

    def test_gate_rejects_damaged_behavior(self):
        import gram11
        raw = torch.tensor([[[.1, .2, .7], [.2, .3, .5]]])
        exact = raw.double()
        sums = exact.sum(-1, keepdim=True)
        exact.div_(sums)
        center = exact.float()
        ids = torch.tensor([[[2], [1]]])
        receipt = dict(lengths=[1, 1], shape=list(raw.shape), raw_sha256=gram11._hash(raw),
                       effective_sha256=gram11._hash(center), normalization_error=(sums.squeeze(-1)-1).tolist(),
                       rounding_error=(exact-center).abs().amax(-1).tolist())
        outcomes = [dict(tokens=[int(ids[0, lane, 0])], q_sha256=gram11._hash(raw[:, lane])) for lane in (0, 1)]
        trace = dict(normalization=[receipt], outcomes=outcomes)
        args = (trace, (ids, raw, [1, 1]), 0)
        self.assertTrue(torch.equal(self.stage.verify_inputs(*args), center))
        ids[0, 1, 0] = 0
        with self.assertRaises(ValueError):
            self.stage.verify_inputs(*args)
        ids[0, 1, 0] = 1
        raw[0, 0, 0] += .01
        with self.assertRaises(ValueError):
            self.stage.verify_inputs(*args)
