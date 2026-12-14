"""Check independently seeded VJPs and ordered FP32 receipts on CPU."""
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'code')]
from block_replay import teacher_logits, loss_terms
from objective import backward_fp32
from wide_replay import wide_replay
from batched_segments import OrderedSegments, batch_vjp, segment_sets


class SegmentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(99)
        cfg = Qwen3Config(num_hidden_layers=1, hidden_size=64, intermediate_size=128,
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                          vocab_size=128, attn_implementation='eager', tie_word_embeddings=True)
        self.model = Qwen3ForCausalLM(cfg).bfloat16().eval()
        self.prompt = torch.arange(5).repeat(2, 1)
        self.tokens = torch.randint(0, 128, (23, 2, 1))
        self.factors = torch.tensor([[1., -1.]] * 23)
        self.factors[14:, 1] = 0.

    def test_each_bf16_segment_and_ordered_fp32(self):
        for large, arm in ((False, 'A'), (False, 'B'), (True, 'A')):
            taps = []
            handles = [m.register_forward_hook(lambda _m, _args, out: taps.append(out))
                       for m in (self.model.model.embed_tokens, self.model.model.layers[0].input_layernorm)]
            with wide_replay(self.model, large=large, cap='none'):
                chunks = teacher_logits(self.model, self.prompt, self.tokens, 8)
            for handle in handles:
                handle.remove()
            q = torch.cat([chunk.detach() for _, chunk in chunks]).softmax(-1)
            losses = loss_terms(chunks, self.tokens, q, self.factors, arm, vectorized=arm=='A')
            params = (*self.model.parameters(), *taps[:2])
            for width in (2, 4):
                ack = OrderedSegments(self.model, len(losses))
                for group in segment_sets(len(losses), width):
                    actual = batch_vjp(losses, params, group)
                    for i, segment in enumerate(group):
                        expected = batch_vjp(losses, params, (segment,))
                        for a, b in zip(actual, expected, strict=True):
                            self.assertTrue(torch.equal(a[i], b[0]), (segment, a.shape, (a[i]-b[0]).abs().max()))
                    self.assertEqual(ack.accept(group, actual[:-2]), group[-1].ordinal)
                batched = ack.finish()
            ref = {}
            backward_fp32(self.model, losses, ref)
            for key, value in ref.items():
                self.assertTrue(torch.equal(batched[key], value), key)

    def test_receipt_errors(self):
        ack = OrderedSegments(self.model, 23)
        first, second, *_ = segment_sets(23, 2)
        with self.assertRaises(RuntimeError):
            ack.accept(second, ())
        with self.assertRaises(ValueError):
            ack.accept(first, ())
        with self.assertRaises(RuntimeError):
            ack.finish()
        zeros = tuple(torch.zeros_like(p).expand(2, *p.shape) for p in self.model.parameters())
        self.assertEqual(ack.accept(first, zeros), 1)
        with self.assertRaises(RuntimeError):
            ack.accept(first, zeros)
        with self.assertRaises(RuntimeError):
            ack.finish()


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
