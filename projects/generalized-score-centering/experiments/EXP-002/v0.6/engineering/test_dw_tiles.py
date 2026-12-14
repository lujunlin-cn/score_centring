"""Offline spatial-slicing oracle and failure checks for the dW-only timing probe."""
import unittest
from unittest.mock import patch

import torch

import probe_dw_tiles as probe
import triton_weight


def tiled_cpu(x, dy, later=None, *, bm, bn, pack, cores, rounding):
    if (pack, cores, rounding) != (1, 48, 'carry'):
        raise ValueError('Changed reverse fold parameters')
    rows, cols = dy.shape[-1], x.shape[-1]
    if rows % bm or cols % bn:
        raise ValueError('Not a complete tile')
    result = torch.empty(rows, cols, dtype=x.dtype)
    for i in range(0, rows, bm):
        for j in range(0, cols, bn):
            initial = None if later is None else later[i:i+bm, j:j+bn]
            part = triton_weight.pair_reference(x[:, :, j:j+bn], dy[:, :, i:i+bm], initial, pack=1)
            result[i:i+bm, j:j+bn].copy_(part)
    return result


class TileTests(unittest.TestCase):
    def test_spatial_tiles_preserve_bits_and_carry(self):
        gen = torch.Generator().manual_seed(2026121102)
        for length in (1, 3, 31, 48, 128):
            x = torch.randn(2, length, 128, generator=gen).bfloat16()
            dy = torch.randn(2, length, 128, generator=gen).bfloat16()
            dy[1, length//2:] = 0
            for later in (None, torch.randn(128, 128, generator=gen).bfloat16()):
                before = None if later is None else later.clone()
                expected = triton_weight.pair_reference(x, dy, later, pack=1)
                for tile in (probe.BASELINE, *probe.CANDIDATES):
                    actual = probe.reducer(tiled_cpu, tile)(x, dy, later)
                    self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))
                    if later is not None:
                        self.assertTrue(torch.equal(later, before))

    def test_actual_instrumentation_restores_functions(self):
        old = triton_weight.triton_vjp
        backward = torch.Tensor.backward
        with patch.object(triton_weight, 'triton_vjp', tiled_cpu):
            for warmup in (True, False):
                with probe.instrument('64x64', warmup) as log:
                    x = torch.ones(2, 3, 128, dtype=torch.bfloat16)
                    later = triton_weight.triton_vjp(x, x)
                    repeated = triton_weight.triton_vjp(x, x, later)
                    self.assertTrue((repeated == 12).all())
                    p = torch.tensor(2., requires_grad=True)
                    for _ in range(8):
                        (p * 3).backward()
                self.assertEqual(log['dw_calls'], 2 if warmup else 0)
                self.assertEqual(log['carry_calls'], 1 if warmup else 0)
                self.assertEqual(len(log['vjp']), 8)
                self.assertTrue(all(t >= 0 for span in log['vjp'] for t in span.values()))
                self.assertEqual(p.grad.item(), 24.)
                self.assertIs(torch.Tensor.backward, backward)
                self.assertIs(triton_weight.triton_vjp, tiled_cpu)
        self.assertIs(triton_weight.triton_vjp, old)

    def test_wrong_tile_or_kernel_failure(self):
        with self.assertRaises(ValueError):
            probe.reducer(tiled_cpu, '128x128')
        old = triton_weight.triton_vjp
        backward = torch.Tensor.backward
        with self.assertRaisesRegex(RuntimeError, 'abort'):
            with probe.instrument('64x64', True):
                raise RuntimeError('abort')
        self.assertIs(triton_weight.triton_vjp, old)
        self.assertIs(torch.Tensor.backward, backward)

    def test_prefix_rejects_changed_q_gradients_or_schedule(self):
        reference = dict(tile='32x64', gradient_sha256='grad', loss_sha256='loss', q_sha256='q',
                         tensors=310, elements=596049920, gradient_norm=0.502, vjp_count=8,
                         dw_calls=6916, carry_calls=5348)
        probe.compare(reference, dict(reference, tile='64x64'), False, True)
        for key in set(reference).difference({'tile'}):
            with self.assertRaises(RuntimeError):
                probe.compare(reference, dict(reference, **{key: 0}), False, True)

    def test_group_requires_four_verified_pairs_and_32_vjps(self):
        reference = dict(tile='32x64', gradient_sha256='grad', norm=1.2, valid_tokens=987,
                         checked_q_pairs=4, vjp_count=32, dw_calls=23842, carry_calls=18640)
        probe.compare(reference, reference, True, True)
        probe.compare(reference, dict(reference, checked_q_pairs=0), True, False)
        for key in set(reference).difference({'tile'}):
            with self.assertRaises(RuntimeError):
                probe.compare(reference, dict(reference, **{key: 0}), True, True)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
