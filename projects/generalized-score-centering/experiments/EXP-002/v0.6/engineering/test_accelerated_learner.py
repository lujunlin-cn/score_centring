"""CPU tests for the paired learner integration and diagnostic graph lifetime."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accelerated_learner as fast
from objective import backward_fp32, objective
from interfaces import advantages


def tiny(width):
    config = Qwen3Config(num_hidden_layers=1, hidden_size=width, intermediate_size=32,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         vocab_size=64, eos_token_id=63)
    config._attn_implementation = 'eager'
    return Qwen3ForCausalLM(config).eval().bfloat16()


class LearnerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.prompt = [1, 4, 8]
        self.inputs = torch.tensor([self.prompt]*2)
        self.rewards = [0, 1, 1, 1, 0, 1, 0, 0]
        self.parts = []
        for lengths in ([4, 19], [1, 2], [3, 3], [2, 1]):
            ids = torch.randint(0, 63, (max(lengths), 2, 1))
            for lane, end in enumerate(lengths):
                ids[end-1, lane] = 63
            q = torch.randn(max(lengths), 2, 64).softmax(-1).requires_grad_()
            self.parts.append((ids, q, list(lengths)))
        eos = patch.object(fast, 'EOS', 63)
        eos.start()
        self.addCleanup(eos.stop)

    def test_full_group_uses_signed_centered_advantages_and_eos_masks(self):
        for width, arm in ((1024, 'A'), (1024, 'B'), (2048, 'A')):
            learner = tiny(width)
            measured, expected = {}, {}
            fast.accumulate_group(learner, self.prompt, self.parts, self.rewards, arm, measured)
            signed = advantages(self.rewards)
            for i, (ids, q, lengths) in enumerate(self.parts):
                outputs = fast.replay(learner, self.inputs, ids, q, None, arm, trace=True)
                terms = []
                for t, (_, logits) in enumerate(outputs):
                    score = objective(logits, ids[t], q[t], arm)
                    terms.append(-sum(score[j]*signed[2*i+j] for j in range(2) if t < lengths[j]))
                backward_fp32(learner, terms, expected)
                self.assertIsNone(q.grad)
            self.assertEqual(list(measured), list(dict(learner.named_parameters())))
            for key, value in measured.items():
                self.assertTrue(torch.equal(value, expected[key]), (width, arm, key))
                self.assertEqual(value.dtype, torch.float32)
                self.assertTrue(torch.isfinite(value).all())
            self.assertFalse(learner._forward_pre_hooks)

    def test_diagnostic_reuses_prefix_graph_and_detaches_q_on_both_models(self):
        ids, q, _ = self.parts[0]
        for width in (1024, 2048):
            learner = tiny(width)
            outputs = fast.replay(learner, self.inputs, ids, q, None, 'B', trace=True)
            scores, logits = outputs[-1]
            self.assertTrue(torch.equal(scores, objective(logits, ids[-1], q[-1], 'B')))
            params = tuple(learner.parameters())
            a = torch.autograd.grad(scores[1], params+(q,), retain_graph=True, allow_unused=True)
            self.assertIsNone(a[-1])
            self.assertTrue(all(t is not None and torch.isfinite(t).all() for t in a[:-1]))
            b = torch.autograd.grad(scores[1], params, retain_graph=True)
            self.assertTrue(all(torch.equal(x, y) for x, y in zip(a[:-1], b, strict=True)))
            raw = torch.autograd.grad(logits[0, 1], params)
            self.assertTrue(all(torch.isfinite(value).all() for value in raw))
            self.assertFalse(learner._forward_pre_hooks)

    def test_rejects_corrupt_last_part_before_any_gradient(self):
        learner = tiny(1024)
        acc = {}
        for field in ('token', 'length', 'q', 'vocabulary', 'trailing_pad'):
            ids, q, lengths = self.parts[-1]
            ids, q, lengths = ids.clone(), q.detach().clone(), list(lengths)
            if field == 'token':
                ids[0, 0] = 63
            if field == 'length':
                lengths[1] = 0
            if field == 'q':
                q[0, 0, 0] = float('nan')
            if field == 'vocabulary':
                q = q[..., :-1]
            if field == 'trailing_pad':
                lengths = [1, 1]
            with self.assertRaises(ValueError):
                parts = self.parts[:-1]+[(ids, q, lengths)]
                fast.accumulate_group(learner, self.prompt, parts, self.rewards, 'B', acc)
            self.assertFalse(acc)

    def test_disallows_training_large_centered_arm(self):
        learner = tiny(2048)
        with self.assertRaises(ValueError):
            fast.accumulate_group(learner, self.prompt, self.parts, self.rewards, 'B', {})


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
