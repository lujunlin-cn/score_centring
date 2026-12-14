"""Regression checks for independent linear and RMSNorm input adjoints."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import teacher_logits
from input_shapes import ShapeLinear, ShapeScale
from policy import probabilities
from probe_backward_trace import run, analyze
from probe_block_reference import q_hash
from probe_input_shapes import apply_shapes


class TestInputAdjoints(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90)

    def test_linear_dx_and_dw(self):
        layer = torch.nn.Linear(36, 18, bias=False).double()
        x = torch.randn(2, 17, 36, dtype=torch.double, requires_grad=True)
        dy = torch.randn(2, 17, 18, dtype=torch.double)
        reference = layer(x)
        native = torch.autograd.grad(reference, (x, layer.weight), dy)
        for width in (1, 2, 4, 17):
            actual = ShapeLinear.apply(x, layer.weight, width, layer.forward)
            self.assertTrue(torch.equal(actual, reference))
            grads = torch.autograd.grad(actual, (x, layer.weight), dy)
            self.assertTrue(torch.equal(native[1], grads[1]))
            torch.testing.assert_close(native[0], grads[0], atol=1.e-12, rtol=1.e-12)

    def test_scale_reduction(self):
        for shape in ((2, 9, 64), (2, 9, 4, 16)):
            x = torch.randn(*shape, requires_grad=True)
            scales = torch.randn(*shape[:-1], 1, requires_grad=True)
            dy = torch.randn_like(x)
            y = torch.cat([a.contiguous()*b.contiguous()
                           for a, b in zip(x.split(1, 1), scales.split(1, 1), strict=True)], 1)
            actual = ShapeScale.apply(x, scales, 1)
            self.assertTrue(torch.equal(y, actual))
            ref = torch.autograd.grad(y, (x, scales), dy)
            grads = torch.autograd.grad(actual, (x, scales), dy)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(ref, grads, strict=True)))

    def test_end_to_end_trace(self):
        config = Qwen3Config(num_hidden_layers=3, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128)
        config._attn_implementation = 'eager'
        model = Qwen3ForCausalLM(config).eval().bfloat16()
        prompt = torch.arange(5).repeat(2, 1)
        ids = torch.arange(64).reshape(32, 2, 1)
        factors = torch.tensor([[1., -1.]]*32)
        logits = teacher_logits(model, prompt, ids, 1)
        with torch.no_grad():
            digest = q_hash(torch.stack([probabilities(z) for _, rows in logits for z in rows.unbind()]))
        del logits
        opt = SimpleNamespace(unaligned=False, preset='down8_mean', block=4, chunk=2, which='both',
                              segment=7, arm='A', width=1, norm_width=1, order=[], full_norm=False)
        ref, loss, missing = run(model, prompt, ids, factors, opt, digest)
        self.assertFalse(missing)
        for variant in ('head', 'norm', 'norm_mlp', 'all'):
            with apply_shapes(variant, opt, full_vector=False):
                actual, candloss, missing = run(model, prompt, ids, factors, opt, digest, loss)
            self.assertFalse(missing)
            self.assertTrue(torch.equal(loss, candloss))
            result = analyze(ref, actual, 3)
            self.assertEqual(sum(row['count'] for row in result['gradients'].values()), 0)
        self.assertFalse(model._forward_pre_hooks)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
