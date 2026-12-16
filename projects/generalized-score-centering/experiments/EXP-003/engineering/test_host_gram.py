"""Use the pinned reduction on CPU to check borrowed tiles, tails and direct sums."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch


class HostGramTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        here = Path(__file__).resolve().parent
        original = here.parents[1] / 'EXP-002'
        paths = [here / 'ascend-pair', original / 'v1.1/code', original / 'v0.6/code',
                 original / 'v0.6/engineering']
        with patch.object(sys, 'path', list(map(str, paths)) + sys.path):
            import gram11
            import host_gram
            cls.release = gram11
            cls.optimized = host_gram
            cls.functions = host_gram.accelerated_reductions()

    def test_exact_gram_cross_and_direct(self):
        matrix, verification = self.functions
        rng = torch.Generator().manual_seed(77)
        tensors = [torch.randn((16, length), generator=rng) for length in (13, 262169, 19)]
        vectors = list(zip(*tensors, strict=True))
        for n in (2, 8, 16):
            reference = self.release.gram_matrix(vectors[:n])
            observed = matrix(vectors[:n])
            np.testing.assert_array_equal(reference, observed)
        for rewards in ([0, 0, 0, 1, 0, 1, 1, 1], [1] * 8):
            self.assertEqual(verification(vectors[:8], observed[:8, :8], rewards),
                             self.release._verification(vectors[:8], reference[:8, :8], rewards))

    def test_borrowed_tail_and_storage(self):
        rows = [[torch.arange(15, dtype=torch.float32) + i] for i in range(8)]
        pieces = self.optimized.tiles(rows, width=8)
        full = next(pieces)
        self.assertTrue(full.is_contiguous())
        self.assertEqual(full.dtype, torch.float64)
        torch.testing.assert_close(full, torch.stack([r[0][:8] for r in rows]).double())
        tail = next(pieces)
        self.assertEqual(full.data_ptr(), tail.data_ptr())
        torch.testing.assert_close(tail, torch.stack([r[0][8:] for r in rows]).double())
        with self.assertRaises(StopIteration):
            next(pieces)

    def test_malformed_parts(self):
        sample = torch.ones(7, dtype=torch.float32)
        for parts in ([[sample]], [[sample]]*7 + [[sample[:5]]], [[sample]]*7 + [[sample.double()]],
                      [[sample]]*7 + [[sample, sample]]):
            with self.assertRaises(ValueError):
                list(self.optimized.tiles(parts, width=4))
