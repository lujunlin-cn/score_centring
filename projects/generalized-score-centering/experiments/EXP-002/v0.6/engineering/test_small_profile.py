"""Local end-to-end checks of the sparse 0.6B event instrumentation."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import accelerated_learner
from block_replay import teacher_logits
from probe_small_profile import distribution, FAMILIES, match, Meter, run_pass, TimedKernel, work_counts


class ProfileTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(52)
        config = Qwen3Config(num_hidden_layers=2, hidden_size=1024, intermediate_size=32,
                             num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                             vocab_size=64, attn_implementation='eager')
        self.model = Qwen3ForCausalLM(config).eval().bfloat16()
        self.prompt = torch.arange(4).repeat(2, 1)
        self.ids = torch.randint(0, 64, (32, 2, 1))
        self.q = distribution(teacher_logits(self.model, self.prompt, self.ids, 1))
        self.factors = torch.tensor([[1., -1.]]*len(self.ids))
        self.inputs = self.model, self.prompt, self.ids, self.q, self.factors

    def test_both_arms_identical_and_eight_interval_accounting(self):
        self.assertEqual(set(accelerated_learner.ORDERED), FAMILIES)
        backward = torch.Tensor.backward
        for arm in ('A', 'B'):
            reference = run_pass(*self.inputs, arm)
            result = run_pass(*self.inputs, arm, layers=[0])
            self.assertGreater(match(reference, result), 0)
            self.assertEqual(result['breakdown']['clock'], 'host')
            counts = result['breakdown']['calls']
            self.assertEqual(counts['vjp'], 8)
            self.assertEqual(counts['fp32_accumulate'], 8)
            self.assertEqual(counts['lm_head_decode'], 8)
            self.assertGreater(counts['kv_key'], 8)
            self.assertEqual(counts['kv_key'], counts['kv_value'])
            self.assertEqual(counts['projection_dw'], counts['projection_dx'])
            expected = work_counts(32, 2, dict.fromkeys(FAMILIES, 1), 1)
            self.assertEqual(counts['projection_dw'], expected['dw_calls'])
            self.assertEqual(counts['kv_key'] + counts['kv_value'], expected['kv_calls'])
            self.assertIs(torch.Tensor.backward, backward)
            self.assertFalse(self.model._forward_pre_hooks)

    def test_full_width_cost_model(self):
        costs = [work_counts(n, 28, dict.fromkeys(FAMILIES, 1), 596049920) for n in (32, 128, 384, 1024)]
        self.assertEqual([v['dw_calls'] for v in costs], [6916]*4)
        self.assertEqual([v['dx_matmuls'] for v in costs], [6916, 27664, 82992, 221312])
        self.assertTrue(all(v['kv_calls'] == 1960 for v in costs))
        self.assertEqual(costs[0]['tensor_bytes_first_microbatch'], 596049920*76)

    def test_profile_and_hash_drift(self):
        info = run_pass(*self.inputs, 'A', python_profile=True)
        self.assertGreater(info['python_self_cpu_ms'], 0.)
        self.assertTrue(info['python_top'])
        with self.assertRaisesRegex(RuntimeError, 'gradient_sha256'):
            match(info, dict(info, gradient_sha256='a'*64))
        original = torch.Tensor.backward
        self.q[0, 1, 0] += .001
        with self.assertRaisesRegex(RuntimeError, 'prefix q'):
            run_pass(*self.inputs, 'A', layers=[0])
        self.assertIs(torch.Tensor.backward, original)

    def test_grid_preserves_untimed_and_timed_launches(self):
        meter = Meter(torch.device('cpu'), [0])
        grid = TimedKernel({(16,): lambda x, *, KNOB: x + KNOB}, meter)
        self.assertEqual(grid[(16,)](4, KNOB=2), 6)
        self.assertFalse(meter.counts)
        meter.dw_key = 'k_proj', 3, 32
        self.assertEqual(grid[(16,)](4, KNOB=2), 6)
        self.assertEqual(meter.counts['dw_kernel', 'k_proj', 3, 32], 1)

    def test_event_reads_deferred_and_count_weighted(self):
        closed = False
        stream = object()
        stamps = []

        class Event:
            def __init__(self, enable_timing):
                assert enable_timing

            def record(self, current):
                assert current == stream
                self.index = len(stamps)
                stamps.append(self)

            def elapsed_time(self, other):
                assert closed
                return (other.index - self.index) * .125

        fake = SimpleNamespace(Event=Event, current_stream=lambda device: stream)
        with patch.object(torch, 'npu', fake, create=True):
            meter = Meter(SimpleNamespace(type='npu', index=0), [0])
            with meter.span('vjp'):
                pass
            meter.note(('vjp', '', 0, 0), None, None)
            closed = True
            row, = meter.results()
        self.assertEqual(row['stream_ms'], .25)
        self.assertEqual((row['sampled'], row['calls']), (1, 2))


if __name__ == '__main__':
    torch.set_num_threads(2)
    unittest.main()
