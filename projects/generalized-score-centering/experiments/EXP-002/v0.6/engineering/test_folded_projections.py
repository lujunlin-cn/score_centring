"""Check exact reverse dW order, retained causal VJPs and full mixed-length gradients."""
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import teacher_logits, loss_terms
from folded_projections import ORDERED, folded_projections
from input_shapes import PROJECTIONS
from objective import time_intervals
from ordered_attention import ordered_attention
from triton_projection import projection_shapes
from triton_weight import torch_reference
from wide_replay import forward_caps, families


class FoldTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(281)
        cfg = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=96,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          vocab_size=128, tie_word_embeddings=True, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(cfg).eval().bfloat16()
        self.prompt = torch.arange(5).repeat(2, 1)
        self.tokens = torch.randint(0, 128, (69, 2, 1))
        self.q = torch.randn(69, 2, 128).softmax(-1).requires_grad_()
        self.factors = torch.tensor([[1., -1.]]*69)
        self.factors[35:, 1] = 0
        self.widths = dict.fromkeys(PROJECTIONS, 4)

    def run_case(self, arm, length, limit, reverse=False):
        model = self.model
        counts = {}
        kwargs = dict(order=tuple(ORDERED), dx_widths=self.widths, vjp=torch_reference)
        ctx = folded_projections(model, **kwargs, limit=limit, counts=counts) if limit else projection_shapes(model, **kwargs)
        with forward_caps(model, families('all'), 4), ordered_attention(model), ctx:
            outputs = teacher_logits(model, self.prompt, self.tokens[:length], 9, align=True)
        terms = loss_terms(outputs, self.tokens[:length], self.q[:length], self.factors[:length], arm,
                           vectorized=arm == 'A')
        spans = time_intervals(length)
        if reverse:
            spans = list(reversed(spans)) + [spans[2]]
        summed = {}
        grads = []
        for index, (begin, end) in enumerate(spans):
            model.zero_grad(set_to_none=True)
            loss = torch.stack(terms[begin:end]).sum()
            loss.backward(retain_graph=index+1 < len(spans))
            current = {key: value.grad.detach().clone() for key, value in model.named_parameters()}
            for name, grad in current.items():
                if name in summed:
                    summed[name].add_(grad)
                else:
                    summed[name] = grad.float()
            grads.append(current)
        self.assertFalse(model._forward_pre_hooks)
        self.assertIsNone(self.q.grad)
        self.assertNotIn('forward', vars(model.model.layers[0].self_attn.q_proj))
        return torch.stack(terms).detach(), grads, summed, counts

    def compare(self, length, arm, limits, reverse=False):
        expected, reference, accumulated, _ = self.run_case(arm, length, 0, reverse)
        for limit in limits:
            values, grads, summed, calls = self.run_case(arm, length, limit, reverse)
            self.assertTrue(torch.equal(expected.view(torch.int32), values.view(torch.int32)))
            for i, (a, b) in enumerate(zip(reference, grads, strict=True)):
                self.assertEqual(list(a), list(b))
                for key in a:
                    self.assertTrue(torch.equal(a[key].view(torch.int16), b[key].view(torch.int16)), (i, key, limit))
            for name, gradient in accumulated.items():
                self.assertTrue(torch.equal(gradient.view(torch.int32), summed[name].view(torch.int32)), name)
            if limit > 1 and length > 8:
                self.assertLess(calls['kernel_calls'], calls['original_calls'])
            elif limit == 1:
                self.assertEqual(calls['kernel_calls'], calls['original_calls'])

    def test_unequal_tiles_both_arms_and_chunk_limits(self):
        for arm in ('A', 'B'):
            self.compare(69, arm, (1, 2, 8))

    def test_very_short_and_singleton_tiles(self):
        for length in (1, 3, 8, 11, 32):
            self.compare(length, 'A', (8,))

    def test_repeated_vjp_flushes_before_next_direction(self):
        self.compare(47, 'B', (3, 8), reverse=True)

    def test_reject_changed_learner(self):
        with self.assertRaises(ValueError), folded_projections(self.model, order=tuple(ORDERED),
                dx_widths=dict.fromkeys(PROJECTIONS, 8)):
            self.fail('Incorrect input GEMM width')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
