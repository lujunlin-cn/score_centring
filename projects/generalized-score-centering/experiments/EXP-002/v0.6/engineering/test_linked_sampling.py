"""CPU checks of dispatch, exact KV prefix views, EOS group boundaries and fresh graph data."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fused_rollout
from fused_behavior import FusedDecoder, sample_four
import linked_sampling as linked
from probe_fused_rollout import evidence
import probe_linked_sampling as probe
from policy import seed_for


class Tokenizer:
    eos_token_id = 3

    def decode(self, tokens, **kwargs):
        return '<answer>1+2+3+4</answer>' if len(tokens)%2 else '<answer>1+2+3-4</answer>'


class LinkedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(37)
        config = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48,
                             num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                             num_key_value_heads=2, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        self.prompt = [4, 5, 8]
        self.row = dict(semantic_id='smoke', numbers=[1, 2, 3, 4], target=10, interface='tags')
        self.args = self.model, Tokenizer(), set(range(19)), self.prompt, self.row, 2
        self.enterContext(patch.object(fused_rollout, 'FusedDecoder', side_effect=lambda m: FusedDecoder(
            m, capture=lambda fn, inputs: fn)))

    def equal(self, baseline, candidate):
        reference = evidence(baseline)
        proof = evidence(candidate)
        probe.compare(proof, reference, reference['seeds'])
        for (ids, q, lengths), (other, weights, actual) in zip(baseline[1], candidate[1], strict=True):
            self.assertTrue(torch.equal(ids, other))
            self.assertTrue(torch.equal(q.view(torch.int32), weights.view(torch.int32)))
            self.assertEqual(lengths, actual)

    def test_all_modes_match_existing_fusion_including_padded_rows(self):
        expected = fused_rollout.generate(*self.args, purpose='training')
        for mode in linked.MODES:
            stats = {}
            actual = linked.generate(*self.args, mode=mode, statistics=stats)
            self.equal(expected, actual)
            if mode in ('stream', 'copy'):
                self.assertGreaterEqual(stats['chunks'], 4)
                self.assertGreater(stats['d2h_bytes'], 0)

    def test_lengths_cross_multiple_transfer_chunks_and_1024(self):
        seed = 2026121102
        seeds = [seed_for(seed, 'evaluation', 'smoke', offset) for offset in (0, 2, 4, 6)]
        stops = [(15, 16), (64, 65), (10, None), (96, 113)]
        calls = dict.fromkeys(seeds, 0)

        def draw(q, num_samples, generator):
            key = generator.initial_seed()
            calls[key] += 1
            return torch.tensor([[3 if calls[key] == stop else 4+lane]
                                 for lane, stop in enumerate(stops[seeds.index(key)])])

        with patch.object(torch, 'multinomial', side_effect=draw):
            expected = fused_rollout.generate(*self.args, seed=seed, purpose='evaluation')
            calls = dict.fromkeys(seeds, 0)
            stats = {}
            actual = linked.generate(*self.args, seed=seed, purpose='evaluation', mode='stream', statistics=stats)
        self.assertEqual(list(calls.values()), [16, 80, 1024, 128])
        self.assertEqual(stats['chunks'], 1 + 2 + 16 + 2)
        self.equal(expected, actual)

    def test_recovery_invalidates_cached_sections_and_prompt_lengths(self):
        first = linked.generate(*self.args, mode='slots', purpose='evaluation')
        stats = {}
        with torch.no_grad():
            self.model.lm_head.weight.mul_(1.25)
        second = linked.generate(*self.args, mode='slots', purpose='evaluation', statistics=stats)
        self.assertTrue(stats['capture'])
        self.assertNotEqual(evidence(first)['pairs'], evidence(second)['pairs'])
        kwargs = dict(sampler=self.model, tokenizer=self.args[1], valid=self.args[2], prompt=[2, 1, 6, 8],
                      row=self.row, width=2, purpose='diagnostic')
        result = linked.generate(**kwargs, mode='slots', statistics=stats)
        self.assertFalse(stats['capture'])
        self.equal(fused_rollout.generate(**kwargs), result)

    def test_slots_append_one_timestep_and_hold_original_prefix(self):
        k, v = (torch.randn(8, 2, 5, 4).bfloat16() for _ in range(2))
        slots = linked.PrefixSlots([(k, v)], 7)
        pointer = slots.layers[0].data_ptr()
        for _ in range(2):
            x, y = (torch.randn(8, 2, 1, 4).bfloat16() for _ in range(2))
            new_k, new_v = slots.append(0, x, y)
            k, v = torch.cat((k, x), -2), torch.cat((v, y), -2)
            self.assertTrue(torch.equal(k, new_k))
            self.assertTrue(torch.equal(v, new_v))
            self.assertEqual(slots.layers[0].data_ptr(), pointer)
            slots.length += 1
        with self.assertRaisesRegex(RuntimeError, 'capacity'):
            slots.append(0, x, y)

    def test_linked_graph_holds_upstream_buffers_and_rejects_replacement(self):
        context, residual, cos, sin = (torch.randn(2, 3) for _ in range(4))
        graph = SimpleNamespace(replay=lambda: None)
        with patch.object(torch, 'npu', create=True) as npu:
            npu.NPUGraph.return_value = graph
            section = linked.LinkedSection(lambda a,b,c,d: a+b+c+d, (context, residual, cos, sin))
            section(context, residual, cos, sin)
            with self.assertRaisesRegex(RuntimeError, 'replacement'):
                section(context, residual.clone(), cos, sin)
            section.verify()
            residual.set_(residual.clone())
            with self.assertRaisesRegex(RuntimeError, 'storage'):
                section.verify()

    def test_estimated_workload_and_median_exclude_capture(self):
        model = SimpleNamespace(num_hidden_layers=28, num_key_value_heads=8, head_dim=128, vocab_size=151936)
        work = probe.workload(model, [1]*200, [{'steps': 1024}]*4)
        self.assertEqual(work['avoided_copy_calls'], 3*28*1023)
        self.assertEqual(work['original_kv_cat_calls'], 2*28*1023)
        self.assertGreater(work['logical_kv_cat_output_gib'], 500.*work['logical_slot_write_gib'])
        rows = [dict(mode=mode, seconds=seconds, pass_index=i, tokens=100, peak_gib=2.)
                for mode, timings in [('current', [100., 8., 6.]), ('linked', [1., 3., 4.])]
                for i, seconds in enumerate(timings)]
        self.assertEqual(probe.summary(rows, ['current', 'linked'])['linked']['speedup_vs_current'], 2.)

    def test_detect_different_q_even_when_all_tokens_match(self):
        original = evidence(fused_rollout.generate(*self.args, purpose='training'))
        changed = copy.deepcopy(original)
        changed['pairs'][0]['q_sha256'] = '0'*64
        with self.assertRaisesRegex(RuntimeError, 'FP32 q'):
            probe.compare(changed, original, original['seeds'])


if __name__ == '__main__':
    unittest.main()
