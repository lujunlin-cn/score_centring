"""CPU byte-level checks for independent decoder replays and the FP64 metric pipeline."""
from contextlib import nullcontext
import copy
import gc
from pathlib import Path
import sys
from threading import current_thread, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics
import fast_diagnostics
import graph_sampling
import paired_distributions as paired
import probe_paired_distributions as probe
from parallel_sampling import Decoder
from policy import incremental, probabilities


class MutableDecoder(torch.nn.Module):
    """Each invocation overwrites the same logits buffer, as an NPU graph does."""
    def __init__(self, weight, mutable):
        super().__init__()
        self.weight = weight
        self.buffer = torch.zeros((2, 1, 5))
        self.steps = []
        self.mutable = mutable

    def forward(self, *, input_ids, past_key_values, **kwargs):
        t = past_key_values or 0
        self.steps.append((t, input_ids.clone()))
        vector = torch.tensor([[.5, -.1*t, .13, .02*t, .6], [.3*t, .8, .6*t, -.9, .7]])
        logits = vector[:, None, :] + self.weight
        if self.mutable:
            logits = self.buffer.copy_(logits)
        return SimpleNamespace(logits=logits, past_key_values=t+1)


class PairedDistributionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.original_threads)

    def setUp(self):
        self.initial = MutableDecoder(torch.nn.Parameter(torch.zeros(5), requires_grad=False), False)
        self.current = MutableDecoder(torch.nn.Parameter(torch.zeros(5)), False)
        self.prompt = torch.tensor([[1, 2], [1, 2]])
        self.ids = torch.arange(50).reshape(25, 2, 1)%5
        self.sites = [(0, 0), (4, 0), (14, 0), (17, 0), (0, 1), (8, 1), (16, 1), (24, 1)]
        self.captured = {model: MutableDecoder(model.weight, True) for model in (self.initial, self.current)}
        self.sessions = {model: SimpleNamespace(activate=lambda decoder=value: nullcontext(decoder))
                         for model, value in self.captured.items()}
        self.enterContext(patch.object(fast_diagnostics, '_bind', side_effect=self.bind))
        self.enterContext(patch.object(paired, '_bind', side_effect=self.bind))
        self.q = torch.stack([probabilities(z) for _, z in probe.snapshot(self.initial, self.prompt, self.ids)])
        self.initial.steps.clear()

    def bind(self, model, width):
        self.assertEqual(width, 2)
        return self.sessions[model]

    def inputs(self, shared=True, sites=None):
        outputs = probe.snapshot(self.current, self.prompt, self.ids)
        self.current.steps.clear()
        return (self.initial, self.current, self.prompt, self.ids, self.q,
                outputs, self.sites if sites is None else sites, shared)

    def test_frozen_hits_match_both_independent_decoders_after_sgd(self):
        from frozen_logits import FrozenLogits
        self.initial.eval()
        cache = FrozenLogits(self.initial)
        inputs = self.inputs()
        cold = paired.distributions(*inputs, cache=cache)
        self.assertTrue(probe.compare(paired.distributions(*inputs), cold)['exact'])
        with torch.no_grad():
            self.current.weight.copy_(torch.tensor([.05, -.2, .4, -.1, .3]))
        for sites in (self.sites, []):
            inputs = self.inputs(False, sites)
            expected = paired.distributions(*inputs)
            self.captured[self.initial].steps.clear()
            self.captured[self.current].steps.clear()
            result = paired.distributions(*inputs, cache=cache)
            self.assertTrue(probe.compare(expected, result)['exact'])
            self.assertEqual(self.captured[self.initial].steps, [])
            self.assertEqual(len(self.captured[self.current].steps), len(self.ids) if sites else 0)
        self.assertEqual((cache.hits, cache.misses), (2, 1))

    def test_cache_key_includes_both_lanes_and_prefix_and_rejects_corruption(self):
        from frozen_logits import FrozenLogits
        self.initial.eval()
        cache = FrozenLogits(self.initial)
        paired.distributions(*self.inputs(), cache=cache)
        self.ids[-1, 1, 0] = (self.ids[-1, 1, 0]+1)%5
        paired.distributions(*self.inputs(), cache=cache)
        self.prompt[0, 1] += 1
        paired.distributions(*self.inputs(), cache=cache)
        self.assertEqual((cache.hits, cache.misses), (0, 3))
        for entry in cache.entries.values():
            entry[0][0].zero_()
        with self.assertRaisesRegex(RuntimeError, 'Changed cached logits'):
            paired.distributions(*self.inputs(), cache=cache)
        self.initial.weight.add_(1.)
        with self.assertRaisesRegex(RuntimeError, 'Frozen replay model changed'):
            paired.distributions(*self.inputs(), cache=cache)

    def test_no_cache_entry_after_error_or_budget_exhaustion(self):
        from frozen_logits import FrozenLogits
        self.initial.eval()
        cache = FrozenLogits(self.initial, budget=1)
        paired.distributions(*self.inputs(), cache=cache)
        self.assertFalse(cache.entries)
        cache = FrozenLogits(self.initial)
        self.q.zero_()
        with self.assertRaises(ValueError):
            paired.distributions(*self.inputs(), cache=cache)
        self.assertFalse(cache.entries)

    def test_storage_is_exact_for_native_bf16_and_non_bf16_logits(self):
        from frozen_logits import FrozenLogits
        for dtype, value in ((torch.bfloat16, .5), (torch.float32, .12345)):
            values = torch.tensor([[[value, -0.], [0., -.5]]])
            block = FrozenLogits.pack(values)
            self.assertEqual(block[0].dtype, dtype)
            clone = torch.stack(FrozenLogits.unpack(block, 'cpu'))
            self.assertTrue(torch.equal(values.view(torch.int32), clone.view(torch.int32)))

    def test_both_decoders_follow_original_causal_prefix_and_all_nine_columns(self):
        args = self.inputs()
        baseline = fast_diagnostics.distributions(*args)
        self.captured[self.initial].steps.clear()
        original = self.q.clone()
        observed = paired.distributions(*args)
        comparison = probe.compare(baseline, observed)
        self.assertTrue(comparison['exact'])
        self.assertEqual(len(comparison['columns']), 9)
        self.assertEqual(len(comparison['sites']), 8)
        self.assertEqual(comparison['observed'], comparison['expected'])
        self.assertTrue(torch.equal(self.q, original))
        for decoder in self.captured.values():
            self.assertEqual(len(decoder.steps), len(self.ids))
            for i, (step, ids) in enumerate(decoder.steps):
                self.assertEqual(step, i)
                self.assertTrue(torch.equal(ids, self.prompt if i == 0 else self.ids[i-1]))
        self.captured[self.current].buffer.fill_(33.)
        self.captured[self.initial].buffer.fill_(-7.)
        self.assertTrue(probe.compare(baseline, observed)['exact'])

    def test_real_in_place_change_preserves_shift_and_parallel_host_order(self):
        initial = paired.distributions(*self.inputs())
        with torch.no_grad():
            self.current.weight.copy_(torch.tensor([.1, -.2, .3, -.4, .5]))
        args = self.inputs(shared=False)
        baseline = fast_diagnostics.distributions(*args)
        first = get_ident()
        threads = []
        original = paired._metrics
        def observe(block, actions):
            threads.append(get_ident())
            return original(block, actions)
        stats = {}
        with patch.object(paired, '_metrics', observe):
            candidate = paired.distributions(*args, workers=2, timings=stats)
        self.assertEqual(len(threads), 4)
        self.assertNotIn(first, threads)
        self.assertEqual(stats['blocks'], 4)
        self.assertTrue(probe.compare(baseline, candidate)['exact'])
        self.assertGreater(candidate[0][:, :, 1].max().item(), 0.)
        self.assertNotEqual(probe.q_hash(candidate[0]), probe.q_hash(initial[0]))
        with self.assertRaisesRegex(RuntimeError, 'gate'):
            paired.distributions(*self.inputs(shared=True))

    def test_default_single_worker_releases_blocks_and_exits_after_every_pair(self):
        workers = set()
        starts = []
        snapshots = []
        original = paired._metrics

        def observe(block, actions):
            workers.add(current_thread())
            starts.append(actions[0, 0, 0].item())
            snapshots.extend(weakref.ref(tensor) for tensor in block)
            return original(block, actions)

        stats = {}
        with patch.object(paired, '_metrics', new=observe):
            result = paired.distributions(*self.inputs(), timings=stats)
        self.assertEqual(stats['workers'], paired.plan()['workers'])
        self.assertEqual(len(workers), 1)
        self.assertFalse(next(iter(workers)).is_alive())
        self.assertEqual(starts, self.ids[::8, 0, 0].tolist())
        self.assertEqual(len(snapshots), 5*stats['blocks'])
        self.assertTrue(all(ref() is None for ref in snapshots))
        # Site vectors own exactly one row. A narrow view of a block would
        # retain all five full-vocabulary tensors across the backward passes.
        for triple in result[1].values():
            for row in triple:
                self.assertEqual(row.untyped_storage().nbytes(), row.numel()*row.element_size())

    def test_update_during_pair_fails_and_next_replay_starts_from_prompt(self):
        metrics = paired._metrics
        changed = False

        def mutate_once(block, actions):
            nonlocal changed
            if not changed:
                with torch.no_grad():
                    self.current.weight[0].add_(.25)
                changed = True
            return metrics(block, actions)

        with patch.object(paired, '_metrics', new=mutate_once):
            with self.assertRaisesRegex(RuntimeError, 'Weights changed'):
                paired.distributions(*self.inputs())
        self.assertTrue(changed)
        args = self.inputs(shared=False)
        self.assertTrue(probe.compare(fast_diagnostics.distributions(*args), paired.distributions(*args))['exact'])

    def test_no_sites_only_uses_frozen_initial_replay(self):
        args = self.inputs(sites=[])
        baseline = fast_diagnostics.distributions(*args)
        result = paired.distributions(*args)
        self.assertTrue(probe.compare(baseline, result)['exact'])
        self.assertEqual(result[1], {})
        self.assertEqual(self.captured[self.current].steps, [])

    def test_reject_shared_weight_storage_or_decoder(self):
        args = self.inputs()
        self.sessions[self.current] = self.sessions[self.initial]
        with self.assertRaisesRegex(ValueError, 'Independent policy'):
            paired.distributions(*args)
        self.current.weight = torch.nn.Parameter(self.initial.weight.detach())
        with self.assertRaisesRegex(ValueError, 'share weight'):
            paired.distributions(*args)

    def test_nonfinite_q_changed_replay_and_wrong_site_fail(self):
        args = self.inputs()
        self.q[7, 0, 1] = float('nan')
        with self.assertRaisesRegex(ValueError, 'invalid diagnostic'):
            paired.distributions(*args)
        self.q[7] = probabilities(args[5][7][1])
        self.captured[self.current].weight = torch.nn.Parameter(torch.arange(5).float())
        with self.assertRaisesRegex(ValueError, 'Changed learner'):
            paired.distributions(*args)
        with self.assertRaisesRegex(ValueError, 'width-two'):
            paired.distributions(*self.inputs(sites=[(0, 2)]))

    def test_comparison_detects_one_ulp_or_signed_zero(self):
        reference = paired.distributions(*self.inputs())
        candidate = paired.distributions(*self.inputs())
        candidate[0][2, 0, 0] = -0.
        self.assertFalse(probe.compare(reference, candidate)['exact'])
        candidate[0][2, 0, 0] = 0.
        repeat = candidate[1][self.sites[-1]][2]
        repeat[0] = torch.nextafter(repeat[0], torch.tensor(1.))
        self.assertFalse(probe.compare(reference, candidate)['exact'])


class PairedGraphLifecycle(unittest.TestCase):
    def test_variable_lengths_no_site_switch_checkpoint_and_release(self):
        from transformers import Qwen3Config, Qwen3ForCausalLM
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)
        config = Qwen3Config(vocab_size=19, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                             num_attention_heads=4, head_dim=8, num_key_value_heads=2,
                             attn_implementation='eager')
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(734)
            learner = Qwen3ForCausalLM(config).to(torch.bfloat16).eval()
        frozen = copy.deepcopy(learner).requires_grad_(False)
        self.enterContext(patch.object(graph_sampling, 'Decoder', new=lambda model: Decoder(
            model, capture=lambda fn, inputs: fn)))

        def compare(length, prompt, sites, shared=True):
            prefix = torch.tensor([prompt, prompt])
            ids = torch.arange(length*2).reshape(length, 2, 1)%19
            q = torch.stack([probabilities(z) for _, z in probe.snapshot(frozen, prefix, ids)])
            trace = probe.snapshot(learner, prefix, ids)
            args = frozen, learner, prefix, ids, q, trace, sites, shared
            reference = diagnostics.distributions(*args)
            result = paired.distributions(*args)
            self.assertTrue(probe.compare(reference, result)['exact'])
            return probe.q_hash(result[0])

        site = [(0, 0), (8, 1)]
        first = compare(9, [5, 2, 3], site)
        initial_graph = weakref.ref(graph_sampling._sessions[frozen])
        current_graph = weakref.ref(graph_sampling._sessions[learner])
        self.assertIsNot(initial_graph(), current_graph())
        compare(1, [2], [])
        compare(17, [2, 3], [(16, 0), (3, 1)])
        self.assertEqual(first, compare(9, [5, 2, 3], site))
        self.assertIs(graph_sampling._sessions[learner], current_graph())
        # Same addresses, as in TrialLearner.restore, followed by a new address.
        with torch.no_grad():
            learner.lm_head.weight.mul_(1.5)
        changed = compare(9, [5, 2, 3], site, False)
        self.assertNotEqual(first, changed)
        self.assertIs(graph_sampling._sessions[learner], current_graph())
        learner.lm_head.weight = torch.nn.Parameter(learner.lm_head.weight.detach().clone())
        self.assertEqual(changed, compare(9, [5, 2, 3], site, False))
        self.assertIs(graph_sampling._sessions[frozen], initial_graph())
        gc.collect()
        self.assertIsNone(current_graph())
        updated_graph = weakref.ref(graph_sampling._sessions[learner])
        del learner, frozen
        gc.collect()
        self.assertIsNone(updated_graph())
        self.assertIsNone(initial_graph())


if __name__ == '__main__':
    unittest.main()
