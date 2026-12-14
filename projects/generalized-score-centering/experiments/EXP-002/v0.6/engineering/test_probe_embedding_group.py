"""CPU regression checks for the isolated full-group lookup determinism probe."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
from probe_embedding_group import embedding_control, deterministic_state, verify_pairs, distances
from policy import probabilities


class EmbeddingGroupTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(18)
        self.module = torch.nn.Embedding(7, 4, dtype=torch.bfloat16)
        self.model = SimpleNamespace(model=SimpleNamespace(embed_tokens=self.module))
        self.ids = torch.tensor([[1, 2, 1], [1, 3, 4]])

    def test_only_lookup_vjp_uses_strict_flag(self):
        initial = deterministic_state()
        with embedding_control(self.model, True) as count:
            output = self.module(self.ids)
            self.assertEqual(deterministic_state(), initial)
            for _ in range(8):
                output.sum().backward(retain_graph=True)
                self.assertEqual(deterministic_state(), initial)
        self.assertEqual(count, {'forwards':1, 'starts':8, 'ends':8})
        self.assertFalse(self.module._forward_hooks)
        with embedding_control(self.model, False) as native:
            self.module(self.ids).sum().backward()
        self.assertEqual(native['starts'], 0)

    def test_failure_restores_process_setting_and_hooks(self):
        initial = deterministic_state()
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with embedding_control(self.model, True):
                output = self.module(self.ids)
                def reject(_inputs):
                    self.assertEqual(deterministic_state(), (True, False))
                    raise RuntimeError('injected')
                output.grad_fn.register_prehook(reject)
                output.sum().backward()
        self.assertEqual(deterministic_state(), initial)
        self.assertFalse(self.module._forward_hooks)

    def test_full_q_and_gradient_delta(self):
        logits = torch.randn(3, 2, 7)
        expected = torch.stack([probabilities(row) for row in logits.unbind()])
        parts = [(self.ids.transpose(0, 1), expected, [3, 2])]*4
        observed = [[(0, logits[:1]), (1, logits[1:])]]*4
        self.assertEqual(len(verify_pairs(parts, observed, probabilities)), 4)
        expected[-1, 1, 6] = 0
        with self.assertRaisesRegex(RuntimeError, 'complete q'):
            verify_pairs(parts, observed, probabilities)
        original = {'tied': torch.tensor([1., 2.]), 'other':torch.ones(10)}
        trial = dict(original, tied=torch.tensor([1., 2.01]))
        delta = distances(original, trial)
        self.assertEqual(list(delta['changed_tensors']), ['tied'])
        self.assertGreater(delta['rel_l2'], 0)


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
