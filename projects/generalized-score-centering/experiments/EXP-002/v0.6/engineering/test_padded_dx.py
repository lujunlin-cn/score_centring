"""Emulate bucket graphs with persistent CPU buffers and distinct live row counts."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block_replay import teacher_logits, loss_terms
from graph_dx import DxGraphs, tiled_dx
from graph_norms import ReductionGraphs
from objective import backward_fp32
from padded_dx import PaddedDx, route
from probe_graph_dx import layout
from probe_padded_dx import candidate
from test_graph_dx import Capture
from triton_weight import torch_reference


class PaddedTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        config = Qwen3Config(num_hidden_layers=1, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                             tie_word_embeddings=True, vocab_size=128, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(config).eval().bfloat16()
        self.layer = self.model.model.layers[0].self_attn.k_proj

    def test_every_time_length_and_allowed_waste(self):
        for buckets in ((16, 32, 64, 128), (16,), (16, 64), (32, 128)):
            for padding in (0, 4, 8, 16):
                for length in range(1, 129):
                    pieces = route(length, buckets, max_padding=padding)
                    self.assertEqual(sum(live for _, live in pieces), length)
                    self.assertLessEqual(sum(width-live for width, live in pieces if width), padding)
                    for idx, (width, live) in enumerate(pieces):
                        if width:
                            self.assertIn(width, buckets)
                            self.assertEqual(live % 4, 0)
                            self.assertLessEqual(live, width)
                        else:
                            self.assertEqual(idx, len(pieces)-1)
                            self.assertEqual(live % 4, length % 4)
        self.assertEqual(route(31), ((32, 28), (0, 3)))
        self.assertEqual(route(67), ((64, 64), (0, 3)))
        self.assertEqual(route(49, max_padding=0), ((32, 32), (16, 16), (0, 1)))
        for invalid in ((8,), (32, 16), (32, 32), ()):
            with self.assertRaises(ValueError):
                route(31, invalid)

    def test_nan_in_unused_slots_and_repeated_replay(self):
        layer = self.layer
        for sizes in ((16, 32, 64, 128), (16,)):
            bank = PaddedDx(self.model, buckets=sizes, families=['k_proj'], capture=Capture)
            saved = []
            for length in range(128, 0, -1):
                for graph in bank.graphs[layer][1].values():
                    graph.inputs[0].fill_(float('nan'))
                dy = torch.randn(length, 2, layer.out_features, dtype=torch.bfloat16).transpose(0, 1)
                expected = tiled_dx(dy, layer.weight).detach()
                actual = bank.apply(layer, dy, layer.weight)
                self.assertTrue(actual.is_contiguous())
                saved.append((expected, actual))
            for ref, actual in saved:
                self.assertTrue(torch.equal(ref.view(torch.int16), actual.view(torch.int16)))
            self.assertEqual(bank.calls['residual_mm'], 96)
            self.assertEqual(bank.calls['live_positions'], 128*129//2)
            self.assertEqual(bank.calls['eager_mm']+bank.calls['live_graph_mm'],
                             sum((length+3)//4 for length in range(1, 129)))

    def test_residual_uses_original_mm_rows(self):
        bank = PaddedDx(self.model, families=['k_proj'], capture=Capture)
        native = torch.mm
        for tail in range(4):
            widths = []

            def record(a, b):
                widths.append(a.shape[0])
                return native(a, b)

            dy = self.layer.weight.new_ones((2, 28+tail, self.layer.out_features))
            with patch.object(torch, 'mm', record):
                bank.apply(self.layer, dy, self.layer.weight)
            self.assertEqual(widths, [8]*8 + ([2*tail] if tail else []))

    def test_reuse_current_128_graph_and_changed_weight(self):
        old = DxGraphs(self.model, 128, families=['k_proj'], capture=Capture)
        bank = PaddedDx(self.model, families=['k_proj'], capture=Capture, reuse=old)
        self.assertIs(bank.graphs[self.layer][1][128], old.graphs[self.layer][1])
        dy = self.layer.weight.new_ones((2, 63, self.layer.out_features))
        with torch.no_grad():
            self.layer.weight.zero_()
        self.assertEqual(bank.apply(self.layer, dy, self.layer.weight).abs().max().item(), 0.)
        self.layer.weight = torch.nn.Parameter(self.layer.weight.detach().clone())
        with self.assertRaises(RuntimeError):
            bank.apply(self.layer, dy, self.layer.weight)

    def test_full_model_real_eight_segments_and_all_arms(self):
        from types import SimpleNamespace
        prompt = torch.arange(4).repeat(2, 1)
        length = 241
        tokens = torch.randint(0, 127, (length, 2, 1))
        factors = torch.tensor([[1., -1.]]*length)
        factors[113:, 1] = 0
        q = torch.randn(length, 2, 128).softmax(-1).requires_grad_()
        base = DxGraphs(self.model, 128, capture=Capture)
        candidate_bank = PaddedDx(self.model, capture=Capture, reuse=base)
        norms = ReductionGraphs(self.model, tile=128, capture=Capture)

        def run(args, arm, bank):
            with layout(self.model, args, bank, norms if args.large else None, torch_reference):
                logits = teacher_logits(self.model, prompt, tokens, 128, align=True)
            terms = loss_terms(logits, tokens, q, factors, arm, vectorized=arm == 'A')
            values = torch.stack(terms).detach()
            acc = {}
            backward_fp32(self.model, terms, acc)
            self.assertIsNone(q.grad)
            self.assertFalse(self.model._forward_pre_hooks)
            return values, acc

        for large, arm in ((True, 'A'), (False, 'A'), (False, 'B')):
            args = SimpleNamespace(large=large, cap='linear' if large else 'all', cap_width=32)
            expected, original = run(args, arm, base if large else None)
            candidate_bank.reset_counts()
            loss, actual = run(args, arm, candidate_bank)
            self.assertTrue(torch.equal(loss, expected))
            self.assertGreater(candidate_bank.calls['replays'], 0)
            self.assertEqual(list(original), list(actual))
            for key in original:
                self.assertTrue(torch.equal(original[key].view(torch.int32), actual[key].view(torch.int32)), key)

    def test_probe_uses_only_selected_learner_and_restores_hooks(self):
        import accelerated_learner as learner
        bank = PaddedDx(self.model, capture=Capture)
        norm = object()
        old = learner._graphs, learner.projection_shapes
        with candidate(self.model, True, bank, norm):
            self.assertEqual(learner._graphs(self.model, bank.device), (norm, bank))
            with self.assertRaises(RuntimeError):
                learner._graphs(None, bank.device)
        with candidate(self.model, False, bank, None):
            with learner.projection_shapes(self.model, order=learner.ORDERED,
                    dx_widths=dict.fromkeys(learner.PROJECTIONS, 4), vjp=torch_reference):
                self.assertIn('forward', vars(self.layer))
        self.assertEqual(old, (learner._graphs, learner.projection_shapes))
        self.assertNotIn('forward', vars(self.layer))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
