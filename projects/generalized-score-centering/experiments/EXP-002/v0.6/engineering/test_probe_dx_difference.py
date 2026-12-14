"""Diagnostic controls for graph replay differences without Ascend dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from test_graph_dx import Capture
from padded_dx import PaddedDx
from probe_dx_difference import Shadow, differences, direct_case, shapes


class DifferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        config = Qwen3Config(num_hidden_layers=1, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                             vocab_size=128, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(config).eval().bfloat16()
        self.layer = self.model.model.layers[0].self_attn.k_proj
        self.bank = PaddedDx(self.model, families=['k_proj'], capture=Capture)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_differences_distinguish_bits_and_values(self):
        for dtype in (torch.float32, torch.bfloat16):
            a = torch.tensor([0., 4., 2., 3.], dtype=dtype)
            b = torch.tensor([-0., 4., 3., 2.], dtype=dtype)
            delta = differences(a, b)
            self.assertEqual(delta['bit_changes'], 3)
            self.assertEqual(delta['signed_zero_changes'], 1)
            self.assertEqual(delta['value_changes'], 2)
            self.assertEqual(delta['first']['flat_index'], 0)
            self.assertAlmostEqual(delta['delta_l2'], 2**.5)
            self.assertEqual(delta['max_abs'], 1.)

    def test_stale_slot_and_exact_tail_report(self):
        for length in (31, 32, 33, 34, 36, 37, 38, 79, 80, 81):
            dy = torch.randn(2, length+1, self.layer.out_features).bfloat16()[:, 1:]
            row = direct_case(self.bank, self.layer, dy)
            self.assertTrue(row['input_unchanged'])
            self.assertEqual(sum(item['bit_changes'] for item in row['checks'].values()), 0)
            self.assertEqual(sum(tile > live for tile, live in row['route']), int(length == 31))

    def test_controlled_graph_corruption_is_attributed_to_graph_and_padding(self):
        dy = torch.randn(2, 31, self.layer.out_features).bfloat16()
        faulty = self.bank.graphs[self.layer][1][32]
        real_replay = faulty.graph.replay

        def corrupt():
            real_replay()
            faulty.outputs[0, 0, 1] = 999

        with patch.object(faulty.graph, 'replay', corrupt):
            record = direct_case(self.bank, self.layer, dy)
        self.assertEqual(record['checks']['eager_repeat']['bit_changes'], 0)
        self.assertEqual(record['checks']['no_padding_vs_eager']['bit_changes'], 0)
        self.assertEqual(record['checks']['graph_vs_eager']['value_changes'], 1)

    def test_shadow_keeps_first_difference(self):
        original = self.bank.apply

        def damaged(layer, incoming, weight):
            result = original(layer, incoming, weight)
            if incoming.shape[1] == 31:
                result[0, 0, 0] = 123
            return result

        with patch.object(self.bank, 'apply', damaged):
            check = Shadow(self.model, self.bank, self.folder)
            for length in (32, 31, 34):
                dy = torch.randn(2, length, self.layer.out_features).bfloat16()
                check(self.layer, dy, self.layer.weight)
            with self.assertRaisesRegex(RuntimeError, 'projection'):
                check.flush()
        row = json.loads((self.folder/'first_projection_difference.json').read_text())
        self.assertEqual(row['index'], 1)
        self.assertEqual(row['delta']['value_changes'], 1)
        bad = torch.load(self.folder/'first_projection_difference.pt', weights_only=True)
        self.assertEqual(float(bad['actual'][0, 0, 0]), 123.)

    def test_changed_embedding_rows_and_real_repeat_capture(self):
        import probe_dx_difference as probe
        left = torch.zeros((10, 3), dtype=torch.bfloat16)
        right = left.clone()
        right[[1, 4, 6], 0] = 1
        report = probe.embedding_rows(left, right, [1, 4, 4, 5])
        self.assertEqual((report['changed_rows'], report['repeated_rows'], report['absent_rows']), (3, 1, 1))
        prompt = [1, 2, 3, 4]
        ids = torch.tensor([prompt]*2)
        def simulate(model, group, pair):
            lookup = model.model.embed_tokens(ids)
            next_tokens = model.model.embed_tokens(ids[:, :2])
            (lookup.float().square().sum()+next_tokens.float().sum()).backward()
            return {}, 1.
        with patch.object(probe, 'group_gradient', simulate):
            result = probe.embedding_control(self.model, (prompt, [], [], []), 0, self.folder)
        self.assertEqual(result['checked'], 2)
        for name in ('decode', 'prompt'):
            self.assertTrue(result['cases'][name]['deterministic'])
            self.assertEqual(len(result['cases'][name]['repeats']), 4)

    def test_real_group_widths_from_eos_lengths(self):
        pairs = [[204, 269], [645, 197], [276, 299], [258, 201]]
        rows = shapes((None, [(range(max(pair)), None, pair) for pair in pairs]))
        self.assertEqual([row['padded'] for row in rows], [[], [], [], [31]])
        self.assertEqual(len({width for row in rows for width in row['widths']}), 10)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
