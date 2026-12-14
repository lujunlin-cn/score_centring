"""CPU checks for the wide-tile forward caps and independent time-interval VJPs."""
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import teacher_logits, loss_terms
from objective import backward_fp32
from probe_wide_replay import schedule
from wide_replay import wide_replay


class WideTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261214)
        cfg = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          vocab_size=128, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(cfg).bfloat16().eval()
        self.prompt = torch.arange(5).repeat(2, 1)
        self.tokens = torch.randint(0, 128, (65, 2, 1))
        self.factors = torch.tensor([[1., -1.]] * 65)

    def test_tiles_reduce_calls_while_retaining_eight_intervals(self):
        for length in (1, 3, 8, 127, 513, 1024):
            original = schedule(length, 32)
            wide = schedule(length, 128)
            self.assertEqual(original['upper_bound_decode_positions'], wide['upper_bound_decode_positions'])
            if length == 1024:
                self.assertEqual(original['upper_bound_decode_visits'], 144)
                self.assertEqual(wide['upper_bound_decode_visits'], 36)
            self.assertEqual([(r['start'], r['stop']) for r in original['intervals']],
                             [(r['start'], r['stop']) for r in wide['intervals']])

    def test_forward_caps_and_finite_full_vector(self):
        for large in (True, False):
            with wide_replay(self.model, large=large, cap='none'):
                logits = teacher_logits(self.model, self.prompt, self.tokens, 4)
            before = torch.cat([values.detach() for _, values in logits])
            with wide_replay(self.model, large=large, cap='all', cap_width=4):
                actual = teacher_logits(self.model, self.prompt, self.tokens, 9)
            after = torch.cat([values.detach() for _, values in actual])
            self.assertTrue(torch.equal(before, after))
            losses = loss_terms(actual, self.tokens, None, self.factors, 'A')
            accumulated = {}
            backward_fp32(self.model, losses, accumulated)
            self.assertEqual(list(accumulated), list(dict(self.model.named_parameters())))
            self.assertTrue(all(torch.isfinite(v).all() for v in accumulated.values()))
            self.assertFalse(self.model._forward_pre_hooks)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
