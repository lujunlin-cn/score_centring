from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_backward_trace import analyze, run
from probe_block_reference import q_hash
from block_replay import teacher_logits
from policy import probabilities


class TestTrace(unittest.TestCase):
    def test_capture(self):
        torch.manual_seed(90)
        config = Qwen3Config(num_hidden_layers=3, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128)
        config._attn_implementation = 'eager'
        model = Qwen3ForCausalLM(config).eval().bfloat16()
        prompt = torch.arange(5).repeat(2, 1)
        ids = torch.arange(64).reshape(32, 2, 1)
        factors = torch.tensor([[1., -1.]]*32)
        logits = teacher_logits(model, prompt, ids, 1)
        with torch.no_grad():
            digest = q_hash(torch.stack([probabilities(z) for _, rows in logits for z in rows.unbind()]))
        del logits
        opt = SimpleNamespace(unaligned=False, preset=None, block=4, chunk=2, which='both', segment=7, arm='A')
        ref, loss, missing = run(model, prompt, ids, factors, opt, digest)
        self.assertFalse(missing)
        for opt.which in ('both', 'control', 'eager'):
            actual, candloss, missing = run(model, prompt, ids, factors, opt, digest, loss)
            self.assertFalse(missing)
            self.assertTrue(torch.equal(loss, candloss))
            result = analyze(ref, actual, 3)
            self.assertTrue(result['gradients'])
            if opt.which == 'both':
                self.assertEqual(sum(row['count'] for row in result['gradients'].values()), 0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
