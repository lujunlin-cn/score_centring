"""CPU regression for shared history, FP32 summation and empty intervals."""
import unittest

import torch
from torch.utils.checkpoint import checkpoint

from objective import _checkpoint_part, backward_fp32, time_intervals


class TimeReduction(unittest.TestCase):
    def test_checkpoint_retains_history_gradients(self):
        def block(start, end, history, splits):
            k, v = history[0]
            return ((k*v).sum(),), ((k+1, v*2),)

        key = torch.tensor([2., 3.], requires_grad=True)
        value = torch.tensor([4., 5.], requires_grad=True)
        first, past = _checkpoint_part(block, 0, 1, ((key, value),), ())
        second, _ = _checkpoint_part(block, 1, 2, past, ())
        dk, dv = torch.autograd.grad(first[0] + second[0], (key, value))
        torch.testing.assert_close(dk, 3*value)
        torch.testing.assert_close(dv, 3*key+2)

    def test_intervals(self):
        for length in (1, 2, 3, 4, 7, 8, 1024):
            pieces = time_intervals(length)
            self.assertEqual(len(pieces), min(length, 4))
            self.assertEqual([t for lo, hi in pieces for t in range(lo, hi)], list(range(length)))
        with self.assertRaises(ValueError):
            time_intervals(0)

    def test_complete_history_and_accumulation(self):
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.fill_(1.)
        total = {}
        for length in (3, 8):
            x = torch.ones(1, 1, dtype=torch.bfloat16)
            terms = []
            for _ in range(length):
                x = checkpoint(model, x, use_reentrant=False)
                terms.append(x.sum())
            backward_fp32(model, terms, total)
        self.assertEqual(total['weight'].dtype, torch.float32)
        self.assertEqual(total['weight'].item(), 6 + 36)
        self.assertIsNone(model.weight.grad)
