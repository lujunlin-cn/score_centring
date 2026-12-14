"""CPU tests for the Qwen3 reverse-KV candidate and real cache strides."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ordered_attention
from probe_triton_kv import operands
from triton_kv import layout, oracle


class ReverseKVTests(unittest.TestCase):
    def test_rounded_product_group_fold_and_carry(self):
        for steps, history in ((1, 134), (3, 136), (31, 164), (32, 1156)):
            for carry, masked in ((False, False), (True, True)):
                batch = operands(steps, history, carry=carry, masked=masked)
                state, left, right, groups, chunk = batch
                if carry:
                    self.assertEqual(state.stride(1), (history + 32) * 128)
                    original = state.clone()
                self.assertFalse(right.is_contiguous() and steps > 1)
                expected = ordered_attention.accumulate(*batch)
                observed = oracle(*batch)
                self.assertTrue(torch.equal(expected.view(torch.int16), observed.view(torch.int16)))
                if carry:
                    self.assertTrue(torch.equal(original.view(torch.int16), state.view(torch.int16)))

    def test_each_rounding_boundary_is_observable(self):
        state, left, right, groups, chunk = operands(9, 51, carry=True, masked=False)
        expected = oracle(state, left, right, groups, chunk)
        full_product = left.float().unsqueeze(-1) * right.float().unsqueeze(-2)
        rounded = full_product.bfloat16().float()
        folded = (rounded[:, ::2] + rounded[:, 1::2]).bfloat16().float()
        no_product = (full_product[:, ::2] + full_product[:, 1::2]).bfloat16().float()
        no_fold = rounded[:, ::2] + rounded[:, 1::2]
        for values, round_time in ((no_product, True), (no_fold, True), (folded, False)):
            actual = state.float()
            for value in reversed(values.unbind(2)):
                actual = actual + value
                if round_time:
                    actual = actual.bfloat16().float()
            self.assertFalse(torch.equal(actual.bfloat16(), expected))

    def test_incomplete_or_unsupported_layouts(self):
        state, left, right, _, chunk = operands(8, 197)
        for sample in ((state, left, right, 4, chunk), (state, left, right[..., :127], 2, chunk),
                       (state[:, :, :196], left, right, 2, chunk), (state, left.float(), right, 2, chunk)):
            with self.assertRaises(ValueError):
                layout(*sample)

    def test_actual_attention_vjps_with_jagged_history(self):
        torch.manual_seed(34)
        xs = [torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)
              for shape in ((2, 16, 9, 128), (2, 8, 18, 128), (2, 8, 18, 128))]
        q, keys, values = xs
        key, value = keys[:, :, :9], values[:, :, :9]
        contexts = []
        for first, last in ((0, 3), (3, 8), (8, 9)):
            key = torch.cat([key, keys[:, :, 9+first:9+last]], 2)
            value = torch.cat([value, values[:, :, 9+first:9+last]], 2)
            mask = torch.full((1, 1, last-first, 9+last), torch.finfo(torch.bfloat16).min,
                              dtype=torch.bfloat16).triu(diagonal=10+first)
            result, key, value = ordered_attention.ReverseKV.apply(q[:, :, first:last], key, value,
                                                                  mask, 128 ** -0.5, 2, 8, 'both')
            contexts.append(result)
        output = torch.cat(contexts, dim=1)
        for start, stop in ((0, 1), (3, 8), (0, 9)):
            current = output[:, start:stop]
            dy = torch.randn_like(current)
            expected = torch.autograd.grad(current, xs, dy, retain_graph=True)
            with patch.object(ordered_attention, 'accumulate', oracle):
                actual = torch.autograd.grad(current, xs, dy, retain_graph=True)
            for a, b in zip(expected, actual, strict=True):
                self.assertTrue(torch.equal(a.view(torch.int16), b.view(torch.int16)))


if __name__ == '__main__':
    torch.set_num_threads(4)
    unittest.main()
