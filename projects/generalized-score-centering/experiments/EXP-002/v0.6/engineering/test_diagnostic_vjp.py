"""Exercise the engineering diagnostic entry point on a tiny BF16 Qwen3 model."""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import transformers
from transformers import DynamicCache, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics
import graph_sampling
import kv_replay
from parallel_sampling import Decoder, replay
from probe_diagnostic_vjp import Comparison, host_vector, paired


class CheckDiagnostics(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12)
        self.workspace = TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.directory = Path(self.workspace.name)

    def test_missing_gradient_and_vector_rejected(self):
        model = torch.nn.Linear(3, 2)
        comparison = Comparison(model, self.directory)
        with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
            comparison.finish()
        with self.assertRaises(ValueError):
            host_vector(comparison.named, [torch.zeros_like(model.weight)], sequence=True)
        with self.assertRaises(ValueError):
            host_vector(comparison.named, [torch.zeros_like(model.weight), None], sequence=True)

    def test_both_raw_and_centered_lanes_and_repeated_ht_pullback(self):
        config = Qwen3Config(vocab_size=64, hidden_size=1024, intermediate_size=64,
                             num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                             head_dim=16, attn_implementation='eager')
        learner = Qwen3ForCausalLM(config).eval().bfloat16()
        sampler = deepcopy(learner).requires_grad_(False)
        prompt = [11, 2, 8, 7]
        ids, q = replay(sampler, torch.tensor([prompt]*2), 138, 8)
        with ExitStack() as stack:
            if transformers.__version__.startswith('4.'):
                # The pinned production release iterates triples. The Windows
                # wheel exposes pairs and the optional sliding field is absent.
                original = DynamicCache.__iter__
                def triples(cache):
                    for item in original(cache):
                        yield item[0], item[1], None
                stack.enter_context(patch.object(DynamicCache, '__iter__', triples))
            # CPU bmm stores [batch*heads, T, D] where NPU stores [batch, heads, T, D].
            class CpuStorage(kv_replay.PrefixStorage):
                def pack(self, tensor):
                    if tensor.ndim == 3 and tensor.shape[0] == self.batch*self.heads:
                        wrapped = super().pack(tensor.unflatten(0, (self.batch, self.heads)))
                        if isinstance(wrapped, tuple):
                            return wrapped
                    return tensor.detach()

                def unpack(self, handle):
                    if isinstance(handle, tuple):
                        return super().unpack(handle).flatten(0, 1)
                    return handle
            stack.enter_context(patch.object(kv_replay, 'PrefixStorage', CpuStorage))
            stack.enter_context(patch.object(graph_sampling, 'Decoder', side_effect=lambda model: Decoder(
                model, capture=lambda fn, inputs: fn)))
            result = paired(learner, sampler, prompt, ids.unsqueeze(-1), q,
                            diagnostics.positions(8, 16)[-1], self.directory)
        self.assertTrue(result['within_tolerance'])
        self.assertTrue(result['repeated_exact'])
        self.assertEqual(len(result['vectors']), 7)
        self.assertEqual(result['conditional']['numerical_parameter_norm']['abs_error'], 0.)
        self.assertTrue((self.directory/'comparison.json').is_file())
        for key, report in result['vectors'].items():
            self.assertEqual(report['delta']['elements'], sum(p.numel() for p in learner.parameters()))
            self.assertTrue((self.directory/f'{key}.json').is_file())


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
