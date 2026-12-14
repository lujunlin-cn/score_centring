"""CPU comparisons against the unmodified full-parameter diagnostic kernels."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import diagnostics
import fast_diagnostics as fast
from analysis_metrics import summarize
from objective import objective


class ExactReuse(unittest.TestCase):
    @staticmethod
    def point(weights, initial, current, repeated, dtype=torch.float32):
        # The tied input/output parameter receives gradients through the entire prefix.
        tied = torch.nn.Parameter(torch.tensor([[.5, -.75], [.75, .125], [.5, .25]], dtype=dtype))
        transform = torch.nn.Parameter(torch.tensor([[.5, -.125], [.375, .25]], dtype=dtype))
        hidden = tied[0]
        for t in (1, 0, 2):
            hidden = (hidden @ transform + tied[t]).tanh()
        logits = (hidden @ tied.T).float()
        scalar = objective(logits, torch.tensor([1]), weights, 'B')
        return logits, weights, initial, current, (tied, transform), 3, 9, scalar, repeated

    def compare(self, args, expected_calls):
        original = diagnostics.local_point(*args)
        with patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as calls:
            actual = fast.local_point(*args)
        self.assertEqual(actual, original)
        self.assertEqual(calls.call_count, expected_calls)
        return actual

    def test_stationary_and_shifted(self):
        weights = torch.tensor([.1, .2, .7])
        moved = torch.tensor([.3, .1, .6])
        for dtype in (torch.float32, torch.bfloat16):
            same = self.compare(self.point(weights, weights, weights, weights, dtype), 2)
            shift = self.compare(self.point(weights, weights, moved, moved, dtype), 3)
            self.assertGreater(same['centered_residual_norm'], 0.)
            self.assertFalse(diagnostics.signal_summary([same])['distinguishable'])
            self.assertTrue(diagnostics.signal_summary([shift])['distinguishable'])
        exact = torch.tensor([.25, .5, .25])
        self.compare(self.point(exact, exact, exact, exact), 1)

    def test_one_ulp_difference_is_measured(self):
        weights = torch.tensor([.1, .2, .7])
        initial = weights.clone()
        initial[0] = torch.nextafter(weights[0], torch.tensor(1.))
        current = torch.tensor([.3, .2, .5])
        repeat = current.clone()
        repeat[2] = torch.nextafter(current[2], torch.tensor(0.))
        actual = self.compare(self.point(weights, initial, current, repeat), 6)
        self.assertGreater(actual['numerical_parameter_norm'], 0.)
        self.assertGreater(actual['replay_parameter_norm'], 0.)
        self.assertNotEqual(actual['parameter_inner'], 0.)
        self.compare(self.point(weights, initial, initial, initial), 3)
        self.compare(self.point(weights, initial, weights, weights), 4)

    def test_nonfinite_gradients_still_fail(self):
        weights = torch.tensor([.25, .5, .25])
        args = self.point(weights, weights, weights, weights)
        args[4][0].register_hook(lambda value: value * float('nan'))
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            fast.local_point(*args)

    def test_buffer_reuse_and_fp64_metrics(self):
        # Simulate an NPU decoder writing every token into the same output buffer.
        class Incremental:
            def __init__(self, captured):
                self.captured = captured
                self.buffer = torch.zeros(2, 1, 3)

            def parameters(self):
                return iter((self.buffer,))

            def __call__(self, *, input_ids, past_key_values, **kwargs):
                t = past_key_values or 0
                logits = torch.tensor([[[.02*t, 1., .4*t]], [[.5, t*.3, .21]]])
                if self.captured:
                    logits = self.buffer.copy_(logits)
                return SimpleNamespace(logits=logits, past_key_values=t+1)

        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        initial, current, captured = Incremental(False), Incremental(False), Incremental(True)
        prompt = torch.tensor([[1, 0], [1, 0]])
        actions = torch.ones(13, 2, 1, dtype=torch.long)
        outputs = [diagnostics.incremental(current, actions[t], t)[0] for t in range(len(actions))]
        q = torch.stack([diagnostics.probabilities(z) for z in outputs])
        trace = [(None, z) for z in outputs]
        sites = [(0, 1), (5, 0), (8, 1), (12, 0)]
        args = initial, current, prompt, actions, q, trace, sites, True
        reference, ref_sites = diagnostics.distributions(*args)
        with patch.object(fast, '_bind', return_value=SimpleNamespace(activate=lambda: nullcontext(captured))):
            result, measured = fast.distributions(*args)
            self.assertTrue(torch.equal(result, reference))
            self.assertEqual(set(measured), set(ref_sites))
            for key in sites:
                for left, right in zip(measured[key], ref_sites[key], strict=True):
                    self.assertTrue(torch.equal(left, right))
            q[0, 0, 1] += .05
            with self.assertRaisesRegex(ValueError, 'invalid diagnostic probabilities'):
                fast.distributions(*args)

    def test_full_gram_and_bootstrap(self):
        rng = torch.Generator().manual_seed(431)
        for size in (2, 4):
            group_sums = [[torch.randn(shape, generator=rng) for shape in ((51, 35), (7,), (2, 9))]
                          for _ in range(size)]
            original = [[diagnostics.inner(a, b) for b in group_sums] for a in group_sums]
            with patch.object(fast, 'inner', wraps=diagnostics.inner) as calls:
                accelerated = fast.heldout_gram(group_sums)
            self.assertEqual(calls.call_count, size*(size+1)//2)
            self.assertEqual(accelerated, original)
            groups = [[dict(reward=i%2, local_energy_ht=1.+j, full_energy=40.+i,
                            cross_energy_ht=39.+i-j) for i in range(8)] for j in range(size)]
            self.assertEqual(summarize(groups, groups, accelerated, 9), summarize(groups, groups, original, 9))


if __name__ == '__main__':
    unittest.main()
