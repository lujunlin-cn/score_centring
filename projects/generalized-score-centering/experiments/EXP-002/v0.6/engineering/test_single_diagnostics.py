"""CPU regression checks for single-host scheduling and cross-checkpoint cache integrity."""
from contextlib import contextmanager
import copy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import accelerated_learner
from block_replay import block_replay
import diagnostics
from frozen_logits import FrozenLogits
import graph_sampling
import parallel_diagnostics as parallel
import policy
from parallel_sampling import Decoder, replay
import single_diagnostics as single


class SingleDiagnostics(unittest.TestCase):
    def test_pick_complete_pair_by_length_alone(self):
        pairs = [(None, None, lengths) for lengths in ([3, 4], [8, 8], [20, 9], [12, 10])]
        self.assertEqual(single.select_pair(pairs), 3)
        with self.assertRaises(ValueError):
            single.select_pair(pairs[:2]*2)

    def test_one_freeze_two_projected_arms(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        cfg = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                          num_attention_heads=4, head_dim=8, num_key_value_heads=2, attn_implementation='eager')
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = Qwen3ForCausalLM(cfg).bfloat16().eval()
        initial = copy.deepcopy(model).requires_grad_(False)
        self.enterContext(patch.object(graph_sampling, 'Decoder', new=lambda m: Decoder(
            m, capture=lambda f, args: f)))
        self.enterContext(patch.object(accelerated_learner, 'replay', new=lambda *args, **kwargs:
            block_replay(*args, block=1, vectorized=False, **kwargs)))
        trace = dict(prompt=[2, 4, 3], rewards=[1, 0])
        with torch.no_grad():
            ids, weights = replay(initial, torch.tensor([trace['prompt']]*2), 239, 10)
        part = ids.unsqueeze(-1), weights, [10, 8]
        sites = [diagnostics.positions(length, 98) for length in part[2]]
        cache = FrozenLogits(initial)
        outputs = []
        for scale in (1.1, 1.2):
            with torch.no_grad():
                model.lm_head.weight.mul_(scale)
            reference = single.measure(model, initial, trace, part, sites, None)
            result = single.measure(model, initial, trace, part, sites, cache)
            self.assertEqual(result, reference)
            self.assertEqual(len(result['probability_hashes']), 32)
            outputs.append(result)
        self.assertNotEqual(outputs[0], outputs[1])
        self.assertEqual((cache.hits, cache.misses), (1, 1))
        with torch.no_grad():
            next(initial.parameters()).zero_()
        with self.assertRaisesRegex(RuntimeError, 'Frozen replay'):
            cache.check(initial)


class EvaluationLane(unittest.TestCase):
    def setUp(self):
        self.model = torch.nn.Linear(2, 3).eval()
        self.replica = copy.deepcopy(self.model).requires_grad_(False)
        self.sampler = copy.deepcopy(self.replica)
        self.tok, self.valid = object(), set()
        self.cfg = dict(model=policy.MODELS[1], seed=123, width=2)
        self.rows = list(range(66))
        self.prompts = [[i] for i in self.rows]
        self.seen = []
        self.enterContext(patch.object(diagnostics, 'ordered_rows', return_value=([64, 65], 0)))

    def draw(self, model, tok, allowed, row, prompt, width, seed, purpose):
        self.assertIs(model, self.replica if purpose == 'evaluation' else self.sampler)
        self.assertEqual((tok, allowed, prompt, width, seed), (self.tok, self.valid, [row], 2, 123))
        self.seen.append(row)
        trace = dict(question=row, width=2, outcomes=[dict(tokens=[0]) for _ in range(8)])
        parts = [(torch.zeros(1, 2, 1, dtype=torch.long), torch.ones(1, 2, 1), [1, 1]) for _ in range(4)]
        return trace, parts

    @contextmanager
    def lane(self, draw):
        with patch.object(parallel, 'fused_group', draw), parallel.prefetch(
                self.sampler, self.tok, self.valid, self.cfg, self.rows, self.prompts):
            with single.evaluation_lane(self.model, self.replica, self.tok, self.valid, 123,
                                        self.rows[:64], self.prompts[:64]):
                yield

    def request(self, i):
        model, purpose = (self.model, 'evaluation') if i < 64 else (self.sampler, 'diagnostic')
        return diagnostics.rollout(model, self.tok, self.valid, i, [i], 2, 123, purpose)

    def test_request_order_and_interleaving(self):
        original = diagnostics.rollout
        with self.lane(self.draw):
            for i in (64, 65, *range(64)):
                trace, parts = self.request(i)
                self.assertEqual(trace['question'], i)
                self.assertEqual(len(parts), 4 if i >= 64 else 0)
        self.assertEqual(self.seen[0], 64)
        self.assertEqual([i for i in self.seen if i < 64], list(range(64)))
        self.assertEqual(self.seen.count(65), 1)
        self.assertIs(diagnostics.rollout, original)
        with self.assertRaisesRegex(ValueError, 'preceded completion'):
            with self.lane(self.draw):
                self.request(0)
        with self.assertRaisesRegex(RuntimeError, 'Mismatched'):
            with self.lane(self.draw):
                self.request(64)
                self.request(65)
                self.request(1)
        with self.assertRaisesRegex(RuntimeError, 'Incomplete'):
            with self.lane(self.draw):
                self.request(64)
                self.request(65)
                self.request(0)

    def test_failure_stops_replica_and_preserves_original_error(self):
        started, cancel = Event(), Event()

        def failing(*args):
            result = self.draw(*args)
            if args[-1] == 'evaluation':
                started.set()
                if not cancel.wait(5):
                    raise TimeoutError('No foreground cancellation')
                raise ValueError('Secondary evaluation failure')
            return result

        with patch.object(single, 'Event', side_effect=[cancel, Event()]):
            with self.assertRaisesRegex(RuntimeError, 'Primary learner failure'):
                with self.lane(failing):
                    self.request(64)
                    self.assertTrue(started.wait(5))
                    raise RuntimeError('Primary learner failure')
        self.assertTrue(cancel.is_set())
        self.assertEqual([i for i in self.seen if i < 64], [0])

    def test_failure_before_first_diagnostic_and_replica_failure(self):
        with self.assertRaisesRegex(ValueError, 'Before first'):
            with self.lane(self.draw):
                raise ValueError('Before first')
        self.assertEqual(self.seen, [])
        with patch.object(single.probe, 'evaluation', side_effect=ValueError('bad evaluation')):
            with self.assertRaisesRegex(ValueError, 'bad evaluation'):
                with self.lane(self.draw):
                    self.request(64)
                    self.request(65)
                    self.request(0)

    def test_resumed_condition_skips_replica_and_preserves_other_results(self):
        def run_case(folder, behavior, tok, allowed, cfg, checkpoints):
            return {label: diagnostics.condition(folder, label, self.model, self.sampler, behavior, tok,
                                                 allowed, cfg, self.rows, self.prompts)
                    for label in ('shared0', 'A64')}

        def run_condition(folder, label, *args):
            if label == 'shared0':
                return 'saved'
            return [self.request(i)[0]['question'] for i in (64, 65, *range(64))]

        with TemporaryDirectory() as root:
            path = Path(root)/'verification'/'shared0'
            path.mkdir(parents=True)
            (path/'summary.json').write_text('{}')
            self.enterContext(patch.object(diagnostics, 'condition', run_condition))
            self.enterContext(patch.object(diagnostics, 'evaluate', run_case))
            self.enterContext(patch.object(parallel, 'fused_group', self.draw))
            loader = self.enterContext(patch.object(policy, 'load', return_value=self.replica))
            result = single.evaluate(Path(root), self.sampler, self.tok, self.valid, self.cfg, {})
            self.assertEqual(result, {'shared0': 'saved', 'A64': [64, 65, *range(64)]})
            loader.assert_called_once_with(self.cfg['model'], 0, learner=False)

    def test_device_restored_on_load_and_load_failure(self):
        parameter = SimpleNamespace(device=SimpleNamespace(type='npu', index=1))
        learner = SimpleNamespace(parameters=lambda: iter([parameter]))
        with patch.object(torch, 'npu', create=True) as npu, patch.object(policy, 'load') as loader:
            single.load_replica('x', learner)
            npu.set_device.assert_called_once_with(1)
            npu.set_device.reset_mock()
            loader.side_effect = RuntimeError('replica OOM')
            with self.assertRaisesRegex(RuntimeError, 'replica OOM'):
                single.load_replica('x', learner)
            npu.set_device.assert_called_once_with(1)


if __name__ == '__main__':
    unittest.main()
