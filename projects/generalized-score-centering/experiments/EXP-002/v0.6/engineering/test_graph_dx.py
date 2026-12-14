"""CPU emulation of static input/output buffers for both Qwen3 dX probe layouts."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import teacher_logits, loss_terms
from graph_dx import DxGraphs, graph_dx
from graph_norms import ReductionGraphs
from input_shapes import PROJECTIONS, ShapeLinear
from objective import backward_fp32
from probe_graph_dx import layout
from triton_weight import torch_reference


class Capture:
    """Only incoming dX is staged. Real graph replay also reuses the same output memory."""
    def __init__(self, fn, inputs):
        if len(inputs) != 1:
            raise RuntimeError('Expected the activation gradient as the only mutable input')
        self.fn = fn
        self.inputs = [inputs[0].clone()]
        self.outputs = self.fn(*self.inputs)
        self.graph = SimpleNamespace(replay=self.replay)

    def replay(self):
        self.outputs.copy_(self.fn(*self.inputs))

    def __call__(self, incoming):
        self.inputs[0].copy_(incoming)
        self.replay()
        return self.outputs


class TestDx(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261214)
        cfg = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          tie_word_embeddings=True, vocab_size=128, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(cfg).eval().bfloat16()
        self.layer = self.model.model.layers[0].self_attn.k_proj
        self.prompt = torch.arange(5).repeat(2, 1)
        self.ids = torch.randint(0, 128, (128, 2, 1))
        self.factors = torch.tensor([[1., -1.]]*128)
        self.factors[65:, 1] = 0
        self.q = torch.randn(128, 2, 128).softmax(-1).requires_grad_()

    def test_reused_output_and_noncontiguous_tails(self):
        layer = self.layer
        for tile in (8, 16, 32, 128):
            bank = DxGraphs(self.model, tile, families=['k_proj'], capture=Capture)
            saved = []
            for length in (1, 3, 8, 15, 16, 31, 32, 65, 127, 128, 129):
                x = torch.randn(2, length, layer.in_features, dtype=torch.bfloat16, requires_grad=True)
                dy = torch.randn(length, 2, layer.out_features, dtype=torch.bfloat16).transpose(0, 1)
                y = ShapeLinear.apply(x, layer.weight, 4, layer.forward)
                ref, = torch.autograd.grad(y, x, dy)
                saved.append((ref, bank.apply(layer, dy, layer.weight)))
            for ref, actual in saved:
                self.assertTrue(torch.equal(ref.view(torch.int16), actual.view(torch.int16)))
            self.assertGreater(bank.calls['replays'], 0)
            self.assertGreater(bank.calls['eager_mm'], 0)

    def test_project_in_place_and_reject_new_storage(self):
        layer = self.layer
        bank = DxGraphs(self.model, 8, families=['k_proj'], capture=Capture)
        dy = layer.weight.new_ones((2, 8, layer.out_features))
        original = bank.apply(layer, dy, layer.weight)
        with torch.no_grad():
            layer.weight.copy_(torch.zeros_like(layer.weight))
        updated = bank.apply(layer, dy, layer.weight)
        self.assertGreater(original.abs().max().item(), 0)
        self.assertEqual(updated.abs().max().item(), 0)
        layer.weight = torch.nn.Parameter(layer.weight.detach().clone())
        with self.assertRaises(RuntimeError):
            bank.apply(layer, dy, layer.weight)
        with self.assertRaises(RuntimeError), graph_dx(self.model, bank):
            self.fail('Stale graph')
        self.assertFalse(self.model._forward_pre_hooks)

    def gradients(self, args, bank, norms, arm):
        with layout(self.model, args, bank, norms, torch_reference):
            logits = teacher_logits(self.model, self.prompt, self.ids, args.block)
        terms = loss_terms(logits, self.ids, self.q, self.factors, arm, vectorized=arm == 'A')
        losses = torch.stack(terms).detach()
        gradients = {}
        backward_fp32(self.model, terms, gradients)
        self.assertIsNone(self.q.grad)
        self.assertEqual(list(gradients), [name for name, _ in self.model.named_parameters()])
        self.assertFalse(self.model._forward_pre_hooks)
        self.assertNotIn('forward', vars(self.layer))
        return losses, gradients

    def test_paired_full_gradients_and_both_arms(self):
        for large, arm, families, graph_norms in ((True, 'A', PROJECTIONS, False),
                (True, 'A', ('q_proj', 'up_proj'), True), (False, 'A', PROJECTIONS, False),
                (False, 'B', PROJECTIONS, False), (False, 'B', ('lm_head', 'k_proj'), False)):
            with self.subTest(large=large, arm=arm, families=families, graph_norms=graph_norms):
                args = SimpleNamespace(large=large, cap='none' if large else 'all', cap_width=8,
                                       block=32 if large else 128)
                norms = ReductionGraphs(self.model, tile=args.block, capture=Capture) if graph_norms else None
                bank = DxGraphs(self.model, 16, families=families, capture=Capture)
                reference, expected = self.gradients(args, None, norms, arm)
                actual, gradients = self.gradients(args, bank, norms, arm)
                self.assertTrue(torch.equal(actual, reference))
                self.assertGreater(bank.calls['replays'], 0)
                for key in expected:
                    self.assertTrue(torch.equal(gradients[key].view(torch.int32), expected[key].view(torch.int32)), key)

    def test_reject_invalid_layout_and_unordered_head(self):
        for tile in (4, 9, 132):
            with self.assertRaises(ValueError):
                DxGraphs(self.model, tile, capture=Capture)
        bank = DxGraphs(self.model, 16, capture=Capture)
        with self.assertRaises(ValueError), graph_dx(self.model, bank, order=('lm_head',), vjp=torch_reference):
            self.fail('Tied head must use the regular weight VJP')
        with self.assertRaises(ValueError):
            bank.apply(self.layer, torch.ones(1, 16, self.layer.out_features), self.layer.weight)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
