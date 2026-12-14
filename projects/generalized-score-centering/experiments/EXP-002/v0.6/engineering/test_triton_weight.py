"""Dependency-light CPU checks of ordered BF16 projection arithmetic and call boundaries."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from triton_weight import pair_reference, projection_order, torch_reference, triton_vjp
from probe_triton_weight import differences


class Projection(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.v_proj = torch.nn.Linear(16, 32, bias=False)
        self.eval().bfloat16()

    def forward(self, x, *, past_key_values=None):
        return self.v_proj(x)


class ReverseWeightTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261214)

    def test_pair_fold_matches_bf16_mm(self):
        for time in (1, 3, 8, 15, 31, 32, 127, 128):
            x = torch.randn(2, time, 17).bfloat16()
            dy = torch.randn(2, time, 19).bfloat16()
            for later in (None, torch.randn(19, 17).bfloat16()):
                before = later.clone() if later is not None else None
                expected = torch_reference(x, dy, later)
                for pack in (1, 2, 8, 32):
                    actual = pair_reference(x, dy, later, pack=pack)
                    self.assertEqual(differences(actual, expected)['bit_changes'], 0)
                    if later is not None:
                        self.assertTrue(torch.equal(before, later))

    def test_first_ascend_failure_discriminates_accumulation_rounding(self):
        # Rebuild the probe's first operands independently of the candidate.
        generator = torch.Generator().manual_seed(20261214)
        x = torch.randn((2, 3, 256), generator=generator).bfloat16()
        dy = torch.randn((2, 3, 128), generator=generator).bfloat16()
        reference = torch_reference(x, dy)
        updates = (dy.float().unsqueeze(-1) * x.float().unsqueeze(-2)).sum(0).bfloat16().float()
        promoted = torch.zeros_like(reference, dtype=torch.float32)
        rounded = torch.zeros_like(promoted)
        for update in reversed(updates.unbind(0)):
            promoted = promoted + update
            bits = (rounded + update).view(torch.int32)
            rounded = ((bits + 32767 + ((bits >> 16) & 1)) & -65536).view(torch.float32)
        observed = differences(promoted.bfloat16(), reference)
        self.assertEqual(observed['bit_changes'], 7157)
        self.assertEqual(observed['max_abs'], 0.125)
        self.assertEqual(observed['first'], dict(flat=1, expected=1.2109375, actual=1.21875))
        self.assertTrue(torch.equal(rounded, reference.float()))

    def test_integer_rtne_at_ties_on_both_sides_of_zero(self):
        high = torch.arange(-32768, 32768, dtype=torch.int32)[:, None] << 16
        low = torch.tensor([0, 1, 32767, 32768, 32769, 65535], dtype=torch.int32)
        bits = (high | low).reshape(-1)
        bits = bits[torch.isfinite(bits.view(torch.float32))]
        rounded = ((bits + 32767 + ((bits >> 16) & 1)) & -65536).view(torch.float32)
        expected = bits.view(torch.float32).bfloat16().float()
        self.assertTrue(torch.equal(rounded.view(torch.int32), expected.view(torch.int32)))

    def test_nonassociative_rounding(self):
        x = torch.ones(2, 3, 1, dtype=torch.bfloat16)
        dy = torch.tensor([[[1.], [-512.], [512.]], [[0.], [0.], [0.]]], dtype=torch.bfloat16)
        ordered = pair_reference(x, dy)
        self.assertEqual(ordered.item(), 1.)
        self.assertEqual(pair_reference(x, dy.flip(1)).item(), 0.)
        # Round the lane pair before adding the earlier 256.5 contribution.
        x = torch.ones(2, 1, 1, dtype=torch.bfloat16)
        dy = torch.tensor([[[256.]], [[.5]]], dtype=torch.bfloat16)
        carry = torch.tensor([[-256.]], dtype=torch.bfloat16)
        self.assertEqual(pair_reference(x, dy, carry).item(), 0.)
        self.assertEqual((dy.float().sum() + carry.float()).item(), .5)

    def test_repeated_vjp_across_uneven_tiles(self):
        model = Projection()
        inputs = torch.randn(2, 38, 16, dtype=torch.bfloat16, requires_grad=True)
        full = torch.cat([model(row, past_key_values=()) for row in inputs.split(1, 1)], dim=1)
        position_groups = [(0, 3), (3, 8), (8, 27), (27, 38)]
        with projection_order(model, ['v_proj'], vjp=pair_reference, pack=8):
            candidate = torch.cat([model(inputs[:, begin:end], past_key_values=())
                                   for begin, end in position_groups], dim=1)
        self.assertTrue(torch.equal(full, candidate))
        self.assertNotIn('forward', model.v_proj.__dict__)
        self.assertFalse(model._forward_pre_hooks)
        for start, stop in ((0, 5), (8, 17), (17, 38), (0, 38)):
            dy = torch.zeros_like(candidate)
            dy[:, start:stop] = torch.randn_like(dy[:, start:stop])
            params = inputs, model.v_proj.weight
            expected = torch.autograd.grad(full, params, dy, retain_graph=True)
            actual = torch.autograd.grad(candidate, params, dy, retain_graph=True)
            for left, right in zip(expected, actual, strict=True):
                self.assertTrue(torch.equal(left, right))

    def test_untouched_prefill_and_exceptions(self):
        model = Projection()
        x = torch.randn(2, 7, 16).bfloat16()
        expected = model(x)
        with projection_order(model, ['v_proj']):
            self.assertTrue(torch.equal(model(x), expected))
        with self.assertRaises(ValueError):
            with projection_order(model, ['q_proj', 'v_proj']):
                self.fail('Absent projection silently accepted')
        self.assertFalse(model._forward_pre_hooks)
        self.assertNotIn('forward', model.v_proj.__dict__)

    def test_shape_and_device_checks(self):
        x, dy = torch.ones(2, 4, 8).bfloat16(), torch.ones(2, 4, 9).bfloat16()
        for left, right in [(x[:1], dy), (x, dy[:, :3]), (x.float(), dy), (x[:, :0], dy[:, :0])]:
            with self.assertRaises(ValueError):
                pair_reference(left, right)
        with self.assertRaises(ValueError):
            triton_vjp(x, dy)
        with self.assertRaises(ValueError):
            pair_reference(x, dy, torch.ones(9, 7).bfloat16())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
