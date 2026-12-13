"""CPU regression checks for the production EOS, RNG and assembly entry points."""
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
import graph_sampling
import reward_gate
from parallel_sampling import Decoder
from policy import seed_for


class Tokenizer:
    eos_token_id = 3

    def decode(self, tokens, **options):
        return '<answer>1 + 2 + 3 + 4</answer>' if tokens else ''


class GraphSamplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(5)
        self.config = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48,
                                  num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                                  num_key_value_heads=2, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(self.config).to(torch.bfloat16).eval()
        self.prompt = [4, 2, 8]
        # Replace NPU graph capture only. The actual eager attention and projections are executed.
        fake = patch.object(graph_sampling, 'Decoder', side_effect=lambda model: Decoder(
            model, capture=lambda function, inputs: function))
        fake.start()
        self.addCleanup(fake.stop)

    def compare(self, model, prompt, seed, eos=3):
        reference = reward_gate.sample_microbatch(model, prompt, 2, seed, eos)
        result = graph_sampling.sample_microbatch(model, prompt, 2, seed, eos)
        ids, q = result
        self.assertEqual(len(ids) % 16, 0)
        self.assertEqual(ids.shape, (len(ids), 2, 1))
        self.assertEqual(q.shape, (len(ids), 2, self.config.vocab_size))
        self.assertEqual(q.dtype, torch.float32)
        self.assertFalse(q.requires_grad)
        self.assertTrue(torch.equal(reference[0], ids))
        self.assertTrue(torch.equal(reference[1].view(torch.int32), q.view(torch.int32)))
        return ids

    def test_reuse_different_prefixes_and_calling_threads(self):
        first = self.compare(self.model, self.prompt, 721)
        original = graph_sampling._bind(self.model, 2).decoder
        with ThreadPoolExecutor(max_workers=2) as threads:
            other = threads.submit(self.compare, self.model, self.prompt + [7], 122)
            repeat = threads.submit(self.compare, self.model, self.prompt, 721)
            other.result()
            self.assertTrue(torch.equal(first, repeat.result()))
        self.assertIs(graph_sampling._bind(self.model, 2).decoder, original)

    def test_model_lifetime_and_replacement(self):
        second = Qwen3ForCausalLM(self.config).to(torch.bfloat16).eval()
        self.compare(second, self.prompt, 721)
        cached = graph_sampling._bind(second, 2)
        self.assertIsNot(graph_sampling._bind(self.model, 2), cached)
        second.lm_head.weight = torch.nn.Parameter(second.lm_head.weight.detach().clone())
        self.assertIsNot(graph_sampling._bind(second, 2), cached)
        model = weakref.ref(second)
        del second
        gc.collect()
        self.assertIsNone(model())

    def test_early_and_late_eos(self):
        def draws(step):
            return torch.tensor([[3 if step == 1 else 2], [3 if step == 17 else 5]])
        with patch.object(torch, 'multinomial', side_effect=[draws(i) for _ in range(2) for i in range(1, 33)]):
            ids = self.compare(self.model, self.prompt, 721)
            self.assertEqual(len(ids), 32)
            self.assertEqual(ids[:, 0, 0].tolist().index(3), 0)
            self.assertEqual(ids[:, 1, 0].tolist().index(3), 16)

    def test_pressure_length(self):
        self.assertEqual(len(self.compare(self.model, self.prompt, 121, eos=-1)), 1024)

    def test_group_assembly(self):
        row = dict(semantic_id='test_row', numbers=[1, 2, 3, 4], target=10, interface='tags')
        kwargs = dict(sampler=self.model, tokenizer=Tokenizer(), valid=set(range(self.config.vocab_size)),
                      prompt=self.prompt, row=row, width=2, seed=13, purpose='synthetic')
        original = reward_gate.generate(**kwargs)
        other = graph_sampling.generate(**kwargs)
        self.assertEqual(original[0], other[0])
        self.assertEqual(original[2:], other[2:])
        self.assertEqual(other[2], [seed_for(13, 'synthetic', 'test_row', i) for i in range(0, 8, 2)])
        for ref, test in zip(original[1], other[1], strict=True):
            self.assertEqual(ref[2], test[2])
            self.assertTrue(torch.equal(ref[0], test[0]))
            self.assertTrue(torch.equal(ref[1].view(torch.int32), test[1].view(torch.int32)))

    def test_reject_width_and_training_mode(self):
        with self.assertRaises(ValueError):
            graph_sampling.sample_microbatch(self.model, self.prompt, 4, 11, 3)
        with self.assertRaises(ValueError):
            graph_sampling.sample_microbatch(self.model.train(), self.prompt, 2, 11, 3)


if __name__ == '__main__':
    unittest.main()
