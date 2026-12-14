"""CPU checks for decode-only ordered reductions and batched VJP candidates."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_forward import decode_layout, tiled_linear
from fast_layout import fast_layout, OrderedMean, TiledDown


class Norm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(64))
        self.variance_epsilon = 1.e-6

    def forward(self, x):
        v = x.float().pow(2).mean(-1, keepdim=True)
        return self.weight * (x.float() * torch.rsqrt(v+self.variance_epsilon)).to(x.dtype)


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.norm = Norm()
        self.model.down_proj = torch.nn.Linear(64, 9, bias=False)
        self.eval()

    def forward(self, x, *, past_key_values=None):
        return self.model.down_proj(self.model.norm(x))


class TestFastLayout(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261211)

    def test_mean_repeated_vjp(self):
        for length in (1, 2, 9, 31, 32, 75, 127, 512):
            x = torch.randn(2, length, 2048, requires_grad=True)
            reference = torch.cat([part.contiguous().mean(-1, keepdim=True) for part in x.split(1, 1)], 1)
            actual = OrderedMean.apply(x, 'token')
            self.assertTrue(torch.equal(reference, actual))
            for _ in range(2):
                grad = torch.randn_like(actual)
                dx, = torch.autograd.grad(actual, x, grad, retain_graph=True)
                expected, = torch.autograd.grad(reference, x, grad, retain_graph=True)
                self.assertTrue(torch.equal(dx, expected))

    def test_tiled_forward_and_both_adjoints(self):
        for length in (3, 7, 32, 37, 128):
            x = torch.randn(2, length, 72, dtype=torch.double, requires_grad=True)
            layer = torch.nn.Linear(72, 18, bias=False).double()
            ref = tiled_linear(layer, 8, x)
            candidate = TiledDown.apply(x, layer.weight)
            self.assertTrue(torch.equal(ref, candidate))
            grad = torch.randn_like(candidate)
            expected = torch.autograd.grad(ref, (x, layer.weight), grad)
            actual = torch.autograd.grad(candidate, (x, layer.weight), grad)
            for a, b in zip(expected, actual, strict=True):
                torch.testing.assert_close(a, b, rtol=1.e-12, atol=1.e-12)

    def test_cached_calls_leave_prefill_and_parameter_identity_intact(self):
        model = Tiny().bfloat16()
        ids = [id(p) for p in model.parameters()]
        for prompt_length in (4, 19, 37, 197):
            prompt = torch.randn(2, prompt_length, 64).bfloat16()
            prefill = model(prompt)
            decode = torch.randn(2, 129, 64).bfloat16()
            with decode_layout(model, 'down8_mean'):
                reference = model(decode, past_key_values=())
            grad = torch.randn_like(reference)
            expected = torch.autograd.grad(reference, tuple(model.parameters()), grad)
            for batch_down in (False, True):
                with fast_layout(model, batch_down=batch_down):
                    self.assertTrue(torch.equal(model(prompt), prefill))
                    result = model(decode, past_key_values=())
                self.assertTrue(torch.equal(result, reference))
                actual = torch.autograd.grad(result, tuple(model.parameters()), grad)
                if not batch_down:
                    self.assertTrue(all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True)))
                self.assertTrue(all(torch.isfinite(a).all() for a in actual))
        self.assertEqual(ids, [id(p) for p in model.parameters()])
        self.assertFalse(model._forward_pre_hooks)
        self.assertNotIn('forward', vars(model.model.down_proj))
        self.assertNotIn('forward', vars(model.model.norm))

    def test_error_restores_original_behavior(self):
        model = Tiny()
        with self.assertRaisesRegex(ValueError, 'unsupported'):
            with fast_layout(model, mean='unsupported'):
                model(torch.randn(2, 3, 64), past_key_values=())
        self.assertFalse(model._forward_pre_hooks)
        self.assertNotIn('forward', vars(model.model.down_proj))
        self.assertNotIn('forward', vars(model.model.norm))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
