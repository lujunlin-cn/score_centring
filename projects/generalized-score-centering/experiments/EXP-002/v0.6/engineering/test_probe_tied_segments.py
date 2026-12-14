"""Validate tied source attribution, order, repeatability and deterministic isolation."""
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import teacher_logits, loss_terms
from graph_dx import graph_dx, DxGraphs
from objective import time_intervals
from probe_tied_segments import TiedEdges, observe_segment, deterministic_state, fixed_rows, compare
from test_graph_dx import Capture


class TiedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(183)
        cfg = Qwen3Config(num_hidden_layers=1, hidden_size=64, intermediate_size=128,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          vocab_size=128, tie_word_embeddings=True, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(cfg).bfloat16().eval()

    def test_fixed_rows_keeps_input_order_and_padding(self):
        indices = torch.tensor([[1, 1, 3, 7], [1, 2, 3, 7]])
        values = torch.randn(2, 4, 16).bfloat16()
        expected = torch.zeros(8, 16, dtype=torch.bfloat16)
        for idx, grad in zip(indices.flatten(), values.flatten(0, 1), strict=True):
            if int(idx) != 7:
                expected[int(idx)].add_(grad)
        actual = fixed_rows(indices, values, 7, 8)
        self.assertTrue(torch.equal(actual, expected))

    def test_both_native_and_instrumented_heads(self):
        prompt = torch.tensor([[1, 1, 2, 3]]*2)
        ids = torch.randint(0, 19, (32, 2, 1))
        mask = torch.tensor([[1., -1.]]*32)
        bank = DxGraphs(self.model, 16, capture=Capture)
        support = prompt.flatten().tolist()+ids[:-1].flatten().tolist()
        old = deterministic_state()
        edges = TiedEdges(self.model, support)
        with edges.installed(), graph_dx(self.model, bank):
            logits = teacher_logits(self.model, prompt, ids, 128)
            terms = loss_terms(logits, ids, None, mask, 'A')
            for span in (time_intervals(32)[0], time_intervals(32)[7]):
                tests = observe_segment(self.model, edges, terms, span, ['native', 'deterministic', 'fixed'], 2)
                for mode, runs in tests.items():
                    self.assertEqual(len(runs), 2)
                    self.assertTrue(runs[1]['full_weight_bitwise_repeat'], mode)
                    self.assertFalse(runs[1]['against_first_in_mode']['changes'])
                    self.assertTrue(any(key.startswith('lookup_') for key in runs[0]['edge_order']))
                    self.assertTrue(any(key.startswith('head_') for key in runs[0]['edge_order']))
                    self.assertIsNone(runs[0]['rebuilt_delta'])
                    self.assertEqual(old, deterministic_state())
        self.assertFalse(self.model.model.embed_tokens._forward_hooks)
        self.assertFalse(self.model.lm_head._forward_hooks)

    def test_injected_difference_and_order(self):
        x = torch.zeros(3, 4, dtype=torch.bfloat16)
        y = x.clone()
        y[1, 2] = 1
        report = compare({'head':x, 'lookup':x}, {'lookup':y, 'head':x}, [3, 4, 5])
        self.assertFalse(report['same_edge_order'])
        self.assertEqual(report['changes']['lookup']['token_rows'], [4])


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
