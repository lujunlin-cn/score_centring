"""Regression tests against the unmodified TrialLearner.step on CPU."""
from copy import deepcopy
import math
import os
import unittest

if __name__ == '__main__':
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'

import torch
from probe_sgd_cpu import PARAMETERS, TILE, TrialLearner, candidate_step, changes, shapes, tensor_digest


class TestCpuSGD(unittest.TestCase):
    @staticmethod
    def learners():
        generator = torch.Generator().manual_seed(107)
        model = torch.nn.Sequential(torch.nn.Linear(13, 27), torch.nn.Linear(27, 16)).bfloat16()
        with torch.no_grad():
            for p in model.parameters():
                p.uniform_(-0.2, 0.2, generator=generator)
        return TrialLearner(model), TrialLearner(deepcopy(model))

    def compare(self, baseline, candidate, gradients, counts, signal):
        pin = tensor_digest(gradients)
        before = baseline.step(gradients, counts, require_signal=signal)
        after = candidate_step(candidate, gradients, counts, require_signal=signal)
        self.assertEqual(before, after)
        self.assertEqual(before['norm'].hex(), after['norm'].hex())
        self.assertEqual(before['delta_l2'].hex(), after['delta_l2'].hex())
        self.assertEqual(tensor_digest(baseline.master), tensor_digest(candidate.master))
        self.assertEqual(tensor_digest(dict(baseline.model.named_parameters())),
                         tensor_digest(dict(candidate.model.named_parameters())))
        self.assertEqual(baseline.optimizer.state_dict(), candidate.optimizer.state_dict())
        self.assertEqual(pin, tensor_digest(gradients))
        self.assertTrue(all(p.grad is None for p in candidate.master.values()))
        return before

    def test_clipped_unclipped_and_zero_updates(self):
        baseline, candidate = self.learners()
        generator = torch.Generator().manual_seed(101)
        counts = [8, 22, 134, 87, 384, 46, 12, 57]
        for scale in (1., 1000., 0., 0.04, 3., 100.):
            gradients = {key: torch.randn(p.shape, generator=generator).mul_(scale)
                         for key, p in baseline.master.items()}
            info = self.compare(baseline, candidate, gradients, counts, bool(scale))
            self.assertEqual(info['norm'] > 1., scale >= 100)
            if not scale:
                self.assertEqual((info['delta_l2'], info['bf16_changes']), (0., 0))

    def test_tile_boundary(self):
        model = torch.nn.Linear(1025, 1024, bias=False, dtype=torch.bfloat16)
        baseline, candidate = TrialLearner(model), TrialLearner(deepcopy(model))
        gradient = torch.zeros_like(model.weight, dtype=torch.float32)
        gradient.view(-1)[TILE-1:TILE+2] = torch.tensor([128., -64., 32.])
        info = self.compare(baseline, candidate, {'weight': gradient}, [8]*8, True)
        self.assertEqual(info['bf16_changes'], 3)

    def test_low_precision_boundaries_and_noncontiguous_views(self):
        left = torch.tensor([0., -0., 1., 1.00390625, 1.0078125, -1., 1e-41, 0.2, float('nan')])
        right = torch.tensor([-0., 0., 1.00390625, 1.0078125, 1., -1.00390625, 0., 0.2, float('nan')])
        expected = (left.bfloat16() != right.bfloat16()).sum().item()
        for tile in (1, 2, 5, 9, 10):
            self.assertEqual(changes(left.view(3, 3).T, right.view(3, 3).T, torch.bfloat16, tile), expected)

    def test_original_error_behavior(self):
        baseline, candidate = self.learners()
        zeros = {name: torch.zeros_like(p) for name, p in baseline.master.items()}
        bad = {name: torch.full_like(p, float('inf')) for name, p in baseline.master.items()}
        pin = tensor_digest(candidate.master)
        for gradients, counts, error in (({}, [8]*8, ValueError), (bad, [8]*8, RuntimeError),
                                         (zeros, [8]*8, ValueError), (zeros, [8]*7, ValueError),
                                         (zeros, [8]*7+[True], ValueError)):
            with self.assertRaises(error):
                baseline.step(gradients, counts)
            with self.assertRaises(error):
                candidate_step(candidate, gradients, counts)
            self.assertEqual(tensor_digest(candidate.master), pin)

    def test_full_layout_counts(self):
        for model, elements in PARAMETERS.items():
            sizes = shapes(model, True)
            self.assertEqual(len(sizes), 310)
            self.assertEqual(sum(map(math.prod, sizes.values())), elements)


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main()
