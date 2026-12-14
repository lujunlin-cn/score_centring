"""Real Qwen3 CPU controls for the frozen hidden-state diagnostic cache."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import graph_sampling
from initial_cache import InitialCache, reference_distributions
from parallel_sampling import Decoder, replay
from policy import incremental
from probe_initial_cache import probe


class InitialCacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        config = Qwen3Config(vocab_size=67, hidden_size=64, intermediate_size=96,
                             num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=16, attn_implementation='eager')
        self.initial = Qwen3ForCausalLM(config).eval().bfloat16().requires_grad_(False)
        self.learner = deepcopy(self.initial).requires_grad_(True)
        self.prompt = torch.tensor([[3, 4, 5, 6]]*2)
        ids, self.q = replay(self.initial, self.prompt, 239, 17)
        self.ids = ids.unsqueeze(-1)
        self.enterContext(patch.object(graph_sampling, 'Decoder', side_effect=lambda model: Decoder(
            model, capture=lambda fn, inputs: fn)))

    def inputs(self, *, shared=True, length=17):
        rows, past = [], None
        with torch.no_grad():
            for index in range(length):
                logits, past = incremental(self.learner, self.prompt if index == 0 else self.ids[index-1], past)
                rows.append((None, logits))
        return (self.initial, self.learner, self.prompt, self.ids[:length], self.q[:length], rows,
                [(0, 0), (length-1, 1)], shared)

    def test_full_logits_and_conditionals_with_and_without_sites(self):
        summary = probe(self.initial, self.learner, self.prompt, self.ids, self.q, (16, 0), save=lambda *_: None)
        self.assertEqual(summary['site']['reuse']['hits'], 3)
        self.assertEqual(summary['site']['reuse']['misses'], 1)
        self.assertEqual(summary['site']['reuse']['bytes'], 17*2*64*2)

    def test_cache_uses_initial_head_and_independently_replays_changed_learner(self):
        cache = InitialCache(self.initial)
        cache.distributions(*self.inputs())
        with torch.no_grad():
            self.learner.lm_head.weight[7].add_(0.08)
        args = self.inputs(shared=False)
        original, old = reference_distributions(*args)
        with patch.object(self.learner, 'forward', wraps=self.learner.forward) as current:
            actual, new = cache.distributions(*args)
            self.assertEqual(current.call_count, len(self.ids))
        self.assertTrue(torch.equal(original, actual))
        self.assertGreater(float(actual[:, :, 1].max()), 0.)
        for key, values in old.items():
            for previous, repeated in zip(values, new[key], strict=True):
                self.assertTrue(torch.equal(previous, repeated))
        self.assertEqual(cache.hits, 1)
        cache.distributions(*self.inputs(shared=False, length=6))
        self.assertEqual(cache.misses, 2)

    def test_changed_initial_and_corrupt_hidden_are_rejected(self):
        cache = InitialCache(self.initial)
        args = self.inputs()
        cache.distributions(*args)
        with torch.no_grad():
            self.initial.lm_head.weight[2].add_(0.02)
        with self.assertRaisesRegex(RuntimeError, 'Initial weights'):
            cache.distributions(*args)
        cache = InitialCache(self.initial)
        self.learner.load_state_dict(self.initial.state_dict())
        ids, self.q = replay(self.initial, self.prompt, 239, 17)
        self.ids = ids.unsqueeze(-1)
        cache.distributions(*self.inputs())
        entry, = cache.entries.values()
        entry.hidden[-1].zero_()
        with self.assertRaises((RuntimeError, ValueError)):
            cache.distributions(*self.inputs())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
