"""CPU checks for independent family selection and overlapping input/weight VJPs."""
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import teacher_logits, loss_terms
from exact_forward import decode_layout
from gradient_variants import weight_order
from input_shapes import NORMS, PROJECTIONS, input_shapes
from objective import backward_fp32
from ordered_attention import ordered_attention
from probe_triton_projection import FOUR, THREE, SEVEN, widths
from triton_projection import projection_shapes
from triton_weight import pair_reference


class ProjectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(63)
        config = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128)
        config._attn_implementation = 'eager'
        self.model = Qwen3ForCausalLM(config).eval().bfloat16()
        self.prompt = torch.arange(5).repeat(2, 1)
        self.tokens = torch.randint(0, 128, (43, 2, 1))
        self.q = torch.randn(43, 2, 128).softmax(-1).requires_grad_()
        self.factors = torch.tensor([[1., -1.]] * 43)
        self.factors[19:, 1] = 0

    def run_vjp(self, length, arm):
        tokens = self.tokens[:length]
        logits = teacher_logits(self.model, self.prompt, tokens, 8)
        terms = loss_terms(logits, tokens, self.q[:length], self.factors[:length], arm)
        values = torch.stack(terms).detach()
        gradients = {}
        backward_fp32(self.model, terms, gradients)
        self.assertIsNone(self.q.grad)
        return values, gradients

    def test_disjoint_matches_measured_layout(self):
        for arm in ('A', 'B'):
            with ordered_attention(self.model), weight_order(self.model, FOUR, 1), \
                    input_shapes(self.model, projections=THREE, width=4):
                ref, expected = self.run_vjp(43, arm)
            with ordered_attention(self.model), projection_shapes(
                    self.model, order=FOUR, dx_widths=widths(THREE, 4), vjp=pair_reference):
                values, actual = self.run_vjp(43, arm)
            self.assertTrue(torch.equal(ref, values))
            self.assertEqual(list(expected), list(actual))
            for name in expected:
                self.assertTrue(torch.equal(expected[name], actual[name]), name)

    def test_overlap_dx_dw_and_norm_mean_survive_repeated_graphs(self):
        for length in (3, 8, 43):
            with decode_layout(self.model, 'down8_mean'), ordered_attention(self.model), \
                    weight_order(self.model, SEVEN, 1), input_shapes(
                        self.model, projections=('lm_head',), norms=NORMS, width=4, per_token_mean=True):
                ref, expected = self.run_vjp(length, 'A')
            with decode_layout(self.model, 'down8_mean'), ordered_attention(self.model), \
                    projection_shapes(self.model, order=SEVEN, dx_widths=widths(PROJECTIONS, 4),
                                      norms=NORMS, per_token_mean=True, vjp=pair_reference):
                values, actual = self.run_vjp(length, 'A')
            self.assertTrue(torch.equal(ref, values))
            for name in expected:
                self.assertTrue(torch.equal(expected[name], actual[name]), name)
            self.assertFalse(self.model._forward_pre_hooks)
            self.assertNotIn('forward', self.model.model.layers[0].mlp.down_proj.__dict__)

    def test_family_width_overrides_and_errors(self):
        self.assertEqual(widths(['k_proj=1', 'o_proj'], 4), {'k_proj': 1, 'o_proj': 4})
        for choices in (['v_proj=0'], ['v_proj=1', 'v_proj=4'], ['unknown']):
            with self.assertRaises(ValueError):
                widths(choices, 4)
        with self.assertRaises(ValueError):
            with projection_shapes(self.model, order=SEVEN, dx_widths={'q_proj': -1}):
                self.fail('Invalid width')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
