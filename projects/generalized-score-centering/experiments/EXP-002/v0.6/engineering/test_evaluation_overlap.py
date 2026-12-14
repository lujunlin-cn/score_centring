"""CPU checks for the two-device evaluation/diagnostic scheduler probe."""
import copy
from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import accelerated_learner
from block_replay import block_replay
from fused_behavior import FusedDecoder
import fused_rollout
import graph_sampling
from parallel_sampling import Decoder
from policy import incremental, probabilities
import probe_evaluation_overlap as probe


class Scheduling(unittest.TestCase):
    def test_overlap_only_with_parallel_mode(self):
        started = Event()
        release = Event()

        def learner():
            self.assertTrue(started.wait(5))
            release.set()
            return {'trained': False}

        def replica():
            started.set()
            self.assertTrue(release.wait(5))
            return [1]

        result = probe.overlap(learner, replica, concurrent=True)
        self.assertGreater(result['timing']['overlap_s'], 0)
        baseline = probe.overlap(lambda: {'trained': False}, lambda: [1], concurrent=False)
        self.assertEqual(baseline['timing']['overlap_s'], 0)
        self.assertTrue(probe.compare(baseline, result)['exact'])
        result['evaluations'][0] = 0
        with self.assertRaisesRegex(RuntimeError, 'evaluation token'):
            probe.compare(baseline, result)
        result['diagnostic']['trained'] = True
        with self.assertRaisesRegex(RuntimeError, 'diagnostic evidence'):
            probe.compare(baseline, result)

    def test_failed_evaluation_cannot_publish_partial_measurement(self):
        def broken():
            raise ValueError('deliberate mismatch')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            probe.overlap(lambda: {}, broken, concurrent=True)
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            probe.overlap(broken, lambda: [], concurrent=True)

    def test_aliases_or_trainable_copies_fail(self):
        model = torch.nn.Linear(2, 3).eval()
        with self.assertRaises(ValueError):
            probe.copy_weights(model, copy.deepcopy(model))
        aliased = copy.deepcopy(model).requires_grad_(False)
        aliased.weight = torch.nn.Parameter(model.weight.detach(), requires_grad=False)
        with self.assertRaisesRegex(ValueError, 'aliased'):
            probe.copy_weights(model, aliased)


class Tokenizer:
    eos_token_id = 3

    def decode(self, ids, **options):
        return '<answer>1+2+3+4</answer>'


class ActualQwenGraph(unittest.TestCase):
    def test_measurement_and_rollout_concurrent_on_real_cpu_learner(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        config = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                             num_attention_heads=4, head_dim=8, num_key_value_heads=2,
                             attn_implementation='eager')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        initial = copy.deepcopy(model).requires_grad_(False)
        replica = copy.deepcopy(initial)
        self.enterContext(patch.object(fused_rollout, 'FusedDecoder', new=lambda m: FusedDecoder(
            m, capture=lambda f, args: f)))
        self.enterContext(patch.object(graph_sampling, 'Decoder', new=lambda m: Decoder(
            m, capture=lambda f, args: f)))
        self.enterContext(patch.object(accelerated_learner, 'replay', new=lambda *args, **kwargs:
            block_replay(*args, block=1, vectorized=False, **kwargs)))
        question = dict(semantic_id='sample', numbers=[1, 2, 3, 4], target=10, interface='tags')
        ids = torch.arange(20).reshape(10, 2, 1)%19
        trace = dict(prompt=[2, 4, 3], rewards=[1, 0])
        prefix = torch.tensor([trace['prompt']]*2)
        weights, past = [], None
        with torch.no_grad():
            for t in range(10):
                z, past = incremental(initial, prefix if t == 0 else ids[t-1], past)
                weights.append(probabilities(z))
        part = ids, torch.stack(weights), [10, 8]
        sites = [[(0, 2), (2, 3), (5, 2), (9, 3)], [(0, 2), (2, 2), (4, 2), (6, 2)]]

        def evaluate(m):
            return probe.evaluation(m, Tokenizer(), set(range(19)), question, trace['prompt'], probe.SEEDS[:1])

        for shared in (True, False):
            if not shared:
                with torch.no_grad():
                    model.lm_head.weight.mul_(1.25)
            pin = probe.copy_weights(model, replica)
            self.assertEqual(len(pin), 64)
            selected = [[], []] if shared else sites
            def measure():
                return probe.diagnostic(model, initial, trace, part, selected, shared)
            before = probe.overlap(measure, lambda: evaluate(model), concurrent=False)
            after = probe.overlap(measure, lambda: evaluate(replica), concurrent=True)
            self.assertTrue(probe.compare(before, after)['exact'])
            self.assertEqual(len(after['diagnostic']['probability_hashes']), 0 if shared else 32)
            self.assertEqual(len(after['evaluations'][0]['hashes']['parts']), 4)
            self.assertTrue(all(p.grad is None for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
