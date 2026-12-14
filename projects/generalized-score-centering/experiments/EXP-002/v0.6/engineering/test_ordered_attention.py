"""Exercise BF16 incremental attention, cache edges and repeated VJPs on the CPU."""
from pathlib import Path
import sys
import unittest

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ordered_attention import ordered_attention, ReverseKV


def attention(q, k, v, mode, chunk):
    old_k, old_v = k[:, :, :5], v[:, :, :5]
    rows = []
    for offset in range(0, q.shape[2], chunk):
        current = q[:, :, offset:offset+chunk]
        start = offset + 5
        end = start + current.shape[2]
        old_k = torch.cat((old_k, k[:, :, start:end]), 2)
        old_v = torch.cat((old_v, v[:, :, start:end]), 2)
        mask = torch.full((1, 1, current.shape[2], end), torch.finfo(q.dtype).min,
                          dtype=q.dtype).triu(diagonal=start+1)
        if mode == 'eager':
            scores = current @ repeat_kv(old_k, 2).transpose(2, 3) * 0.25
            weights = (scores+mask).softmax(-1, dtype=torch.float32).to(q.dtype)
            rows.append((weights @ repeat_kv(old_v, 2)).transpose(1, 2).contiguous())
        else:
            ctx, old_k, old_v = ReverseKV.apply(current, old_k, old_v, mask, 0.25, 2, 3, mode)
            rows.append(ctx)
    return torch.cat(rows, 1)


class AttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)

    def test_reverse_order_reproduces_incremental_bf16_kv(self):
        inputs = [torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)
                  for shape in ((2, 4, 19, 16), (2, 2, 24, 16), (2, 2, 24, 16))]
        original = attention(*inputs, 'eager', 1)
        dy = torch.randn_like(original)
        reference = torch.autograd.grad(original, inputs, dy)
        for width in (2, 4, 9, 19):
            tiled = attention(*inputs, 'both', width)
            self.assertTrue(torch.equal(original, tiled))
            gradients = torch.autograd.grad(tiled, inputs, dy)
            for g, ref in zip(gradients, reference, strict=True):
                self.assertTrue(torch.equal(g, ref), f'{width} {float((g-ref).abs().max())}')

    def test_control_preserves_eager_block_vjp(self):
        inputs = [torch.randn(*shape, dtype=torch.bfloat16, requires_grad=True)
                  for shape in ((2, 4, 19, 16), (2, 2, 24, 16), (2, 2, 24, 16))]
        original = attention(*inputs, 'eager', 7)
        tiled = attention(*inputs, 'control', 7)
        self.assertTrue(torch.equal(original, tiled))
        for idx in (17, 4, 11):
            dy = torch.zeros_like(original)
            dy[:, idx] = torch.randn_like(original[:, idx])
            baseline = torch.autograd.grad(original, inputs, dy, retain_graph=True)
            measured = torch.autograd.grad(tiled, inputs, dy, retain_graph=True)
            for ref, g in zip(baseline, measured, strict=True):
                self.assertTrue(torch.equal(ref, g))

    def test_cached_qwen3_model(self):
        config = Qwen3Config(num_hidden_layers=2, hidden_size=64, intermediate_size=128,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16, vocab_size=128)
        config._attn_implementation = 'eager'
        model = Qwen3ForCausalLM(config).eval().bfloat16()
        prompt = torch.arange(5).repeat(2, 1)
        ids = torch.arange(46).reshape(2, 23)

        def run():
            prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
            past = prefill.past_key_values
            rows = []
            for inputs in ids.split(5, 1):
                out = model(input_ids=inputs.contiguous(), past_key_values=past, use_cache=True)
                past = out.past_key_values
                rows.append(out.logits)
            return torch.cat(rows, 1)

        ref = run()
        with ordered_attention(model, chunk=2, which='control'):
            candidate = run()
        self.assertTrue(torch.equal(ref, candidate))
        dy = torch.randn_like(ref)
        params = tuple(model.parameters())
        original = torch.autograd.grad(ref, params, dy)
        measured = torch.autograd.grad(candidate, params, dy)
        for expected, g in zip(original, measured, strict=True):
            self.assertTrue(torch.equal(expected, g))
        with ordered_attention(model, chunk=2, which='both'):
            ordered = run()
        self.assertTrue(torch.equal(ref, ordered))
        gradients = torch.autograd.grad(ordered, params, dy)
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        self.assertFalse(model._forward_pre_hooks)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
