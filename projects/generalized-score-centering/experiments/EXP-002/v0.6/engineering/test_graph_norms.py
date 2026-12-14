"""CPU emulation of reusable norm graph buffers, gradients and tail handling."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from graph_norms import ReductionGraphs, _rows, normalize
from input_shapes import rmsnorm
from probe_graph_norms import logits


class Capture:
    def __init__(self, fn, inputs):
        self.inputs = tuple(x.clone() for x in inputs)
        self.outputs = fn(*self.inputs)
        self.graph = SimpleNamespace(replay=lambda: self.outputs.copy_(fn(*self.inputs)))


class TestGraphNorms(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(51)
        config = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                             vocab_size=128, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(config).eval().bfloat16()
        self.bank = ReductionGraphs(self.model, tile=32, capture=Capture)

    def test_reuse_preserves_each_position_and_old_outputs(self):
        for shape in ((64,), (4, 16), (2, 16)):
            for mean in ((False, True) if len(shape) == 1 else (False,)):
                results = []
                for length in (32, 31, 17, 3, 2, 1, 9, 32):
                    x = torch.randn(2, length, *shape)
                    results.append((_rows(x, mean), self.bank.reduce(x, mean=mean)))
                for ref, actual in results:
                    self.assertTrue(torch.equal(ref, actual))

    def test_norm_saved_state_for_multiple_vjps(self):
        layer = self.model.model.layers[0]
        for module, shape in ((layer.input_layernorm, (64,)), (layer.self_attn.q_norm, (4, 16)),
                              (layer.self_attn.k_norm, (2, 16))):
            for length in (3, 11, 32):
                x = torch.randn(2, length, *shape, dtype=torch.bfloat16, requires_grad=True)
                expected = rmsnorm(module, x, 1, len(shape) == 1)
                tested = normalize(module, x, self.bank)
                self.assertTrue(torch.equal(expected, tested))
                for _ in range(3):
                    dy = torch.randn_like(x)
                    ref = torch.autograd.grad(expected, (x, module.weight), dy, retain_graph=True)
                    actual = torch.autograd.grad(tested, (x, module.weight), dy, retain_graph=True)
                    for left, right in zip(ref, actual, strict=True):
                        self.assertTrue(torch.equal(left, right))

    def test_full_model_two_calls_and_tail(self):
        prompt = torch.tensor([[1, 7, 11, 23]]*2)
        params = tuple(self.model.parameters())
        for length in (32, 38):
            ids = torch.randint(0, 127, (length, 2, 1))
            a = torch.cat([x for _, x in logits(self.model, prompt, ids, 32, None)])
            b = torch.cat([x for _, x in logits(self.model, prompt, ids, 32, self.bank)])
            self.assertTrue(torch.equal(a, b))
            for t in (2, length-1):
                ref = torch.autograd.grad(a[t].sum(), params, retain_graph=True)
                actual = torch.autograd.grad(b[t].sum(), params, retain_graph=True)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(ref, actual, strict=True)))
        self.assertGreater(self.bank.calls['sum'], 0)
        self.assertGreater(self.bank.calls['mean'], 0)
        self.assertFalse(self.model._forward_pre_hooks)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
