"""CPU regression for shared history, FP32 summation and empty intervals."""
import unittest

import torch
from torch.utils.checkpoint import checkpoint

from objective import backward_fp32, time_intervals


class TimeReduction(unittest.TestCase):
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
