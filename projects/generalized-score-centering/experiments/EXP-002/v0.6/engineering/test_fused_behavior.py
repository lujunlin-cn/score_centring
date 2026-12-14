"""CPU shape and RNG checks for the fused four-pair sampler."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'engineering'))
import fused_behavior as fused
from parallel_sampling import Decoder, replay


class FusedSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(99)
        config = Qwen3Config(vocab_size=37, hidden_size=32, intermediate_size=48,
                             num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                             num_key_value_heads=2, attn_implementation='eager')
        cls.model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        cls.prompt = torch.tensor([[4, 2, 8], [4, 2, 8]], dtype=torch.long)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    @torch.no_grad()
    def reference(self, length, seeds):
        decoder = Decoder(self.model, capture=lambda function, inputs: function)
        results = []
        for seed in seeds:
            ids, q = replay(self.model, self.prompt, seed, length, decoder)
            results.append((ids.unsqueeze(-1), q))
        return results

    def test_four_pairs_match_independent_reference(self):
        seeds = [721, 122, 381, 992]
        reference = self.reference(32, seeds)
        decoder = fused.FusedDecoder(self.model, capture=lambda function, inputs: function)
        result = fused.sample_four(self.model, self.prompt, seeds, 32, decoder)
        self.assertEqual(len(result), 4)
        for (ref_ids, ref_q), (ids, q) in zip(reference, result, strict=True):
            self.assertTrue(torch.equal(ids, ref_ids))
            self.assertTrue(torch.equal(q.view(torch.int32), ref_q.view(torch.int32)))
            self.assertEqual(fused.describe((ids, q))['shape'], [32, 2, 37])

    def test_callback_is_once_per_pair_and_no_extra_rows(self):
        seeds = [11, 23, 37, 41]
        callback = []
        decoder = fused.FusedDecoder(self.model, capture=lambda function, inputs: function)
        result = fused.sample_four(self.model, self.prompt, seeds, 17, decoder,
                                   on_pair=lambda index, pair: callback.append((index, pair[0].shape[0])))
        self.assertEqual([index for index, _ in callback], [0, 1, 2, 3])
        self.assertEqual([size for _, size in callback], [17] * 4)
        self.assertEqual([pair[0].shape[0] for pair in result], [17] * 4)

    def test_rejects_malformed_inputs_and_bad_probabilities(self):
        decoder = fused.FusedDecoder(self.model, capture=lambda function, inputs: function)
        with self.assertRaises(ValueError):
            fused.sample_four(self.model, self.prompt[:1], [1, 2, 3, 4], 8, decoder)
        ids = torch.zeros(4, 2, 1, dtype=torch.long)
        q = torch.full((4, 2, 37), 1/37, dtype=torch.float32)
        q[0, 0, 0] = -1
        with self.assertRaisesRegex(ValueError, 'Invalid FP32'):
            fused.describe((ids, q))

    def test_pairwise_eos_boundaries(self):
        seeds = [11, 23, 37, 41]
        calls = dict.fromkeys(seeds, 0)
        ends = [(2, 3), (16, 17), (3, 51), (30, 13)]

        def draw(q, num_samples, generator):
            seed = generator.initial_seed()
            calls[seed] += 1
            self.assertEqual((num_samples, tuple(q.shape)), (1, (2, 37)))
            return torch.tensor([[3 if calls[seed] == end else 5] for end in ends[seeds.index(seed)]])

        decoder = fused.FusedDecoder(self.model, capture=lambda function, inputs: function)
        arrivals = []
        with patch.object(torch, 'multinomial', side_effect=draw):
            actual = fused.sample_four(self.model, self.prompt, seeds, 48, decoder, eos=3,
                                       on_pair=lambda i, _: arrivals.append(i))
        self.assertEqual(list(calls.values()), [16, 32, 48, 32])
        self.assertEqual(arrivals, [0, 1, 3, 2])
        calls = dict.fromkeys(seeds, 0)
        with patch.object(torch, 'multinomial', side_effect=draw):
            reference = self.reference(48, seeds)
        for pair, length in enumerate([16, 32, 48, 32]):
            for expected, observed in zip(reference[pair], actual[pair], strict=True):
                self.assertTrue(torch.equal(expected[:length], observed))

    def test_comparison_detects_differences_in_any_pair_or_lane(self):
        reference = self.reference(4, [51, 49, 29, 37])
        candidate = [(ids.clone(), q.clone()) for ids, q in reference]
        self.assertTrue(all(row['exact'] for row in fused.compare(reference, candidate)))
        candidate[-1][0][3, 1, 0] += 1
        candidate[1][1][2, 0, 7] += 1e-7
        report = fused.compare(reference, candidate)
        self.assertEqual(report[3]['first_token'], [3, 1])
        self.assertEqual(report[1]['first_q'], [2, 0])
        self.assertEqual([r['exact'] for r in report], [True, False, True, False])
        self.assertNotEqual(fused.describe(reference[1])['q_sha256'], fused.describe(candidate[1])['q_sha256'])


if __name__ == '__main__':
    unittest.main()
