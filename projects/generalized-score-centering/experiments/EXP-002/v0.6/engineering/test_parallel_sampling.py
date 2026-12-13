"""Small CPU checks for the eager boundary of the fixed-shape sampling probe."""
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
from parallel_sampling import Decoder, hashes, check_reference, replay


class ReusedOutputs:
    """Emulate an NPU graph overwriting the same output buffers at every step."""
    def __init__(self, function, inputs):
        self.function = function
        self.buffers = function(*inputs)

    def __call__(self, *inputs):
        result = self.function(*inputs)
        if isinstance(result, torch.Tensor):
            return self.buffers.copy_(result)
        for target, source in zip(self.buffers, result, strict=True):
            target.copy_(source)
        return self.buffers


class SamplingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        cfg = Qwen3Config(vocab_size=113, hidden_size=32, intermediate_size=48,
                          num_hidden_layers=2, num_attention_heads=4, head_dim=8,
                          num_key_value_heads=2, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
        self.prompt = torch.tensor([[2, 5, 7], [3, 5, 8]])

    @torch.no_grad()
    def test_repeated_decode(self):
        decoder = Decoder(self.model, capture=lambda function, inputs: function)
        for seed, length in ((10, 8), (11, 32), (10, 8)):
            expected_ids, expected = replay(self.model, self.prompt, seed, length)
            ids, q = replay(self.model, self.prompt, seed, length, decoder)
            self.assertTrue(torch.equal(expected, q))
            self.assertTrue(torch.equal(expected_ids, ids))
            check_reference(ids, hashes(ids, q), expected_ids.tolist(), hashes(expected_ids, expected))

    @torch.no_grad()
    def test_overwritten_graph_outputs(self):
        decoder = Decoder(self.model, capture=ReusedOutputs)
        for prompt in (self.prompt, self.prompt[:, :2].contiguous()):
            expected_ids, expected = replay(self.model, prompt, 172, 32)
            ids, q = replay(self.model, prompt, 172, 32, decoder)
            check_reference(ids, hashes(ids, q), expected_ids.tolist(), hashes(expected_ids, expected))

    def test_corruption_is_rejected(self):
        ids = torch.ones((8, 2), dtype=torch.long)
        weights = torch.ones((8, 2, 113))
        expected = hashes(ids, weights)
        weights[7, 0, 112] += 0.0001
        with self.assertRaises(ValueError):
            check_reference(ids, hashes(ids, weights), ids.tolist(), expected)
        with self.assertRaises(ValueError):
            check_reference(ids+1, expected, ids.tolist(), expected)

    def test_model_mode(self):
        with self.assertRaises(ValueError):
            Decoder(self.model.train())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
