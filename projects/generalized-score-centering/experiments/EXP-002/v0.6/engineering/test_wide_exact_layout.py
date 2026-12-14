"""CPU checks for aligned replay, controlled faults and cached attention VJPs."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import loss_terms, teacher_logits, tiles
import input_shapes
from objective import backward_fp32
import ordered_attention
from probe_wide_first_difference import difference, locate, measure
from wide_exact_layout import attention_class, exact_layout, operators


class ExactLayoutTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3492)
        cfg = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          vocab_size=128, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(cfg).bfloat16().eval()
        self.prompt = torch.arange(5).repeat(2, 1)
        self.tokens = torch.randint(0, 128, (65, 2, 1))

    def test_capped_qk_runs_after_input_shapes_and_restores(self):
        observed = []
        original = input_shapes.rmsnorm

        def record(module, x, **kwargs):
            if x.ndim == 4:
                observed.append(x.shape[1])
            return original(module, x, **kwargs)

        with patch.object(input_shapes, 'rmsnorm', record):
            base, _ = measure(self.model, self.prompt, self.tokens, 4, 'none', 4)
            observed.clear()
            candidate, info = measure(self.model, self.prompt, self.tokens, 9, 'qk+linear+attention', 4)
        self.assertEqual(max(observed), 4)
        self.assertEqual(info['chunks'], [0] + [start for start, _ in tiles(65, 9, True)])
        self.assertEqual(difference(base, candidate)['bit_changes'], 0)
        self.assertFalse(self.model._forward_pre_hooks)
        self.assertTrue(all('forward' not in module.__dict__ for module in self.model.modules()))

    def test_locate_first_fault_at_correct_q_position(self):
        def perturb(_module, _inputs, value):
            if value.shape[1] > 5:
                value = value.clone()
                value[0, 2, 1] += 1
            return value

        handle = self.model.model.layers[0].mlp.gate_proj.register_forward_hook(perturb)
        try:
            ref, baseline = measure(self.model, self.prompt, self.tokens, 4, 'none', 4)
            q, changed = measure(self.model, self.prompt, self.tokens, 9, 'none', 4)
            changed.update(difference(ref, q))
            self.assertEqual(changed['first_q'], 3)
            trace = locate(self.model, self.prompt, self.tokens, baseline, changed, 4)
            self.assertEqual(trace['first']['name'], 'model.layers.0.mlp.gate_proj')
            self.assertEqual(trace['first']['index'], (0, 1))
            self.assertEqual(trace['first']['q_index'], 3)
            self.assertFalse(self.model._forward_pre_hooks)
        finally:
            handle.remove()

    def test_sliced_attention_preserves_later_cache_gradients(self):
        q, k, v = [torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
                   for shape in ((2, 4, 9, 16), (2, 2, 14, 16), (2, 2, 14, 16))]
        mask = torch.full((1, 1, 9, 14), torch.finfo(q.dtype).min, dtype=q.dtype).triu(6)
        args = q, k, v, mask, 0.25, 2, 3, 'both'
        ref = ordered_attention.ReverseKV.apply(*args)
        actual = attention_class(4).apply(*args)
        dy = [torch.randn_like(t) for t in ref]
        for original, candidate in zip(ref, actual, strict=True):
            self.assertTrue(torch.equal(original, candidate))
        expected = torch.autograd.grad(ref, (q, k, v), dy)
        tested = torch.autograd.grad(actual, (q, k, v), dy)
        for original, candidate in zip(expected, tested, strict=True):
            self.assertTrue(torch.equal(original, candidate))

    def test_full_learner_after_context_exit(self):
        original = ordered_attention.ReverseKV
        with exact_layout(self.model, 'all', width=4):
            chunks = teacher_logits(self.model, self.prompt, self.tokens, 9, align=True)
        self.assertIs(original, ordered_attention.ReverseKV)
        factors = torch.tensor([[1., -1.]] * len(self.tokens))
        losses = loss_terms(chunks, self.tokens, None, factors, 'A')
        accumulated = {}
        backward_fp32(self.model, losses, accumulated)
        self.assertEqual(list(accumulated), list(dict(self.model.named_parameters())))
        self.assertTrue(all(torch.isfinite(g).all() for g in accumulated.values()))
        self.assertGreater(sum(float(g.norm()) for g in accumulated.values()), 0.)

    def test_bitwise_probability_check_and_repair_names(self):
        q = torch.zeros((33, 2, 5))
        changed = q.clone()
        changed[32, 1, 3] = -0.
        result = difference(q, changed)
        self.assertEqual(result['first_q'], 32)
        self.assertEqual(result['index'], (1, 3))
        self.assertEqual(result['bit_changes'], 1)
        self.assertEqual(result['max_probability_error'], 0.)
        self.assertEqual(operators('mlp+q_norm'), {'up_proj', 'gate_proj', 'q_norm'})
        with self.assertRaises(ValueError):
            operators('missing')


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
