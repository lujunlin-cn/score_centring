"""Regression tests for fused EOS-aware sampling, independent RNGs and graph reuse."""
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import weakref

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import fused_rollout as fused
from fused_behavior import FusedDecoder
from probe_fused_rollout import evidence
from policy import seed_for
from reward_gate import generate


class Tokenizer:
    eos_token_id = 3

    def decode(self, tokens, **options):
        expression = '1+2+3+4' if tokens and tokens[0] % 2 else '1+2+3-4'
        return f'<answer>0</answer><answer>{expression}</answer>'


class RolloutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(110)
        self.config = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                                   num_key_value_heads=2, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(self.config).to(torch.bfloat16).eval()
        self.kwargs = dict(sampler=self.model, tokenizer=Tokenizer(), valid=set(range(19)),
                           prompt=[1, 5, 3], row=dict(semantic_id='row', numbers=[1, 2, 3, 4],
                                                    target=10, interface='tags'), width=2, seed=2026121104)
        self.enterContext(patch.object(fused, 'FusedDecoder', side_effect=lambda m: FusedDecoder(
            m, capture=lambda fn, inputs: fn)))

    def compare(self, purpose, **changes):
        kwargs = dict(self.kwargs, purpose=purpose, **changes)
        ref = generate(**kwargs)
        result = fused.generate(**kwargs)
        self.assertEqual(result[2], [seed_for(kwargs['seed'], purpose, 'row', i) for i in (0, 2, 4, 6)])
        self.assertEqual(evidence(result), evidence(ref))
        for (ids, q, lengths), (other_ids, other_q, other_lengths) in zip(ref[1], result[1], strict=True):
            self.assertEqual(lengths, other_lengths)
            self.assertTrue(torch.equal(ids, other_ids))
            self.assertTrue(torch.equal(q.view(torch.int32), other_q.view(torch.int32)))
        return result

    def test_all_purposes_and_ordered_evidence(self):
        for purpose in ('training', 'reward', 'diagnostic', 'evaluation'):
            self.compare(purpose)

    def test_checkpoint_refresh_and_replacement(self):
        original = self.compare('evaluation')
        session = fused._bind(self.model, 2)
        first = session.decoder
        with torch.no_grad():
            self.model.lm_head.weight.mul_(1.25)
        changed = self.compare('evaluation')
        self.assertIsNot(first, session.decoder)
        self.assertNotEqual(evidence(original)['pairs'], evidence(changed)['pairs'])
        second = session.decoder
        self.model.lm_head.weight = torch.nn.Parameter(self.model.lm_head.weight.detach().clone())
        same = self.compare('evaluation')
        self.assertIsNot(second, session.decoder)
        self.assertEqual(evidence(same), evidence(changed))

    def test_reuse_across_threads_and_no_model_leak(self):
        original = self.compare('training')
        first = fused._bind(self.model, 2).decoder
        with ThreadPoolExecutor(max_workers=2) as pool:
            one = pool.submit(fused.generate, **self.kwargs, purpose='training')
            two = pool.submit(fused.generate, **dict(self.kwargs, prompt=[2, 3]), purpose='diagnostic')
            self.assertEqual(evidence(original), evidence(one.result()))
            self.assertEqual(len(two.result()[0]), 8)
        self.assertIs(first, fused._bind(self.model, 2).decoder)
        ref = weakref.ref(self.model)
        self.kwargs.clear()
        del self.model
        gc.collect()
        self.assertIsNone(ref())

    def test_delayed_pair_and_1024_truncation(self):
        seed = self.kwargs['seed']
        offsets = [seed_for(seed, 'reward', 'row', i) for i in (0, 2, 4, 6)]
        calls = dict.fromkeys(offsets, 0)
        stops = [(2, 5), (13, 17), (7, None), (6, 9)]
        def draw(q, num_samples, generator):
            rng = generator.initial_seed()
            calls[rng] += 1
            ends = stops[offsets.index(rng)]
            return torch.tensor([[3 if calls[rng] == end else 4+lane] for lane, end in enumerate(ends)])
        with patch.object(torch, 'multinomial', side_effect=draw):
            baseline = generate(**self.kwargs)
            calls = dict.fromkeys(offsets, 0)
            fused_result = fused.generate(**self.kwargs)
        self.assertEqual(list(calls.values()), [16, 32, 1024, 16])
        self.assertEqual(evidence(fused_result), evidence(baseline))
        self.assertTrue(fused_result[0][5]['truncated'])
        self.assertEqual([r['reward'] for r in fused_result[0]], [0, 1]*4)

    def test_reject_bad_pair_or_missing_completion(self):
        ids = torch.full((16, 2, 1), 3, dtype=torch.long)
        q = torch.full((16, 2, 19), 1/19, dtype=torch.float32)
        def grade():
            return fused._grade_pair(self.kwargs['tokenizer'], self.kwargs['valid'], self.kwargs['row'], (ids, q))
        q[0, 0, 1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Invalid multinomial'):
            grade()
        q[0, 0, 1] = 1/19
        q = q.repeat(2, 1, 1)
        ids = ids.repeat(2, 1, 1)
        with self.assertRaisesRegex(ValueError, 'termination boundary'):
            grade()
        with patch.object(fused, 'sample_four', return_value=[]):
            with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
                fused.generate(**self.kwargs)
        with self.assertRaisesRegex(ValueError, 'width-two'):
            fused.generate(**dict(self.kwargs, width=4))


if __name__ == '__main__':
    unittest.main()
