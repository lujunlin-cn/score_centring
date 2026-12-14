"""CPU checks for score masking, FP32 assembly and cross-prompt inner products."""
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

for directory in ('code', 'engineering'):
    sys.path.append(str(Path(__file__).resolve().parents[2] / 'v0.6' / directory))

import gram11 as gram
from objective import objective
from policy import probabilities
from stats11 import drift_metrics, terms


class SmallModel(torch.nn.Module):
    """A true causal toy model, with shared score parameters across all 8 responses."""
    config = SimpleNamespace(vocab_size=7)

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.arange(21).float().reshape(3, 7) / 20)
        self.bias = torch.nn.Parameter(torch.linspace(-1., 1., 7))

    def forward(self, input_ids, past_key_values=None, **kwargs):
        hidden = torch.nn.functional.one_hot(input_ids[:, -1] % 3, num_classes=3).float()
        if past_key_values is not None:
            hidden = hidden + 0.125 * past_key_values
        return SimpleNamespace(logits=(hidden @ self.weight + self.bias).unsqueeze(1), past_key_values=hidden)


def teacher(model, prefix, tokens):
    history = None
    for i in range(len(tokens)):
        value = model(prefix if i == 0 else tokens[i - 1], past_key_values=history)
        yield value.logits[:, 0]
        history = value.past_key_values


def replay(model, prefix, ids, q, factors, arm, *, trace):
    return [(objective(z, ids[t], q[t], arm), z) for t, z in enumerate(teacher(model, prefix, ids))]


class FullScores(unittest.TestCase):
    def setUp(self):
        self.previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, self.previous_threads)
        torch.set_num_threads(1)
        self.model = SmallModel().eval()
        self.initial = deepcopy(self.model).requires_grad_(False)
        with torch.no_grad():
            self.model.weight[1, 0] += 0.125
        self.enterContext(patch.object(gram.accelerated_learner, 'replay', replay))
        self.enterContext(patch.object(gram.accelerated_learner, 'EOS', 6))
        self.enterContext(patch('paired_distributions._bind', side_effect=lambda model, width:
                                SimpleNamespace(activate=lambda: nullcontext(model))))
        self.enterContext(patch.object(gram, 'BLOCK', 6))
        self.prefix = torch.tensor([[1, 2], [1, 2]])
        self.trace = dict(semantic_id='toy', prompt=[1, 2], outcomes=[], rewards=[], normalization=[], valid_tokens=0)
        self.parts = []
        for pair in range(4):
            lengths = [2 + pair, 9 - pair]
            ids = torch.arange(2 * max(lengths)).reshape(-1, 2, 1) % 6
            for lane, length in enumerate(lengths):
                ids[length-1, lane, 0] = 6
                reward = int(pair == 0 and lane == 0)
                self.trace['outcomes'].append(dict(tokens=ids[:length, lane, 0].tolist(), reward=reward))
                self.trace['rewards'].append(reward)
            q = torch.stack([probabilities(z) for z in teacher(self.initial, self.prefix, ids)])
            self.trace['normalization'].append(dict(lengths=lengths, effective_sha256=gram._hash(q)))
            self.trace['valid_tokens'] += sum(lengths)
            self.parts.append((ids, q, lengths))

    def direct(self, arm):
        rows = []
        for ids, q, lengths in self.parts:
            logits = torch.stack(list(teacher(self.model, self.prefix, ids)))
            scores = objective(logits, ids, q, arm)
            for lane, count in enumerate(lengths):
                grads = torch.autograd.grad(scores[:count, lane].sum(), tuple(self.model.parameters()), retain_graph=True)
                rows.append(torch.cat([g.flatten() for g in grads]))
        return torch.stack(rows).double().numpy()

    def measure(self, detailed=True, **kwargs):
        return gram.measure(self.model, self.initial, self.trace, self.parts, seed=2026121401,
                            detailed=detailed, repeat=detailed, verify=True, **kwargs)

    def test_full_gram(self):
        cache = gram.FrozenLogits(self.initial)
        data = self.measure(cache=cache)
        self.assertEqual(cache.misses, 4)
        light = self.measure(detailed=False, cache=cache)
        self.assertEqual(cache.hits, 4)
        self.assertEqual(data['gram'], light['gram'])
        self.assertIsNone(light['raw_gram'])
        json.dumps(data, allow_nan=False)
        centered, raw = self.direct('B'), self.direct('A')
        for key, value in [('gram', centered @ centered.T), ('raw_gram', raw @ raw.T),
                           ('cross_gram', centered @ raw.T)]:
            np.testing.assert_allclose(data[key], value, rtol=2e-6, atol=2e-6)
        self.assertGreater(terms([data], detailed=True)['M_U'][0], 0)
        self.assertGreater(drift_metrics([data], np.ones((1, 1)))['policy_parameter_rms'][0], 0)
        self.assertEqual(data['local'][0], data['local2'][0])

    def test_concurrent_repeat_critical_path(self):
        clocks = [dict(end_s=14., repeat_s=6.), dict(end_s=13., repeat_s=1.)]
        self.assertEqual(gram._critical_repeat(clocks), 2.)
        clocks[1].update(end_s=15., repeat_s=0.)
        self.assertEqual(gram._critical_repeat(clocks), 0.)

    def test_probe_proofs_pair_and_generator_device(self):
        import probe11
        import worker11
        from test_worker11 import draw, entries, Tokenizer
        seed = worker11.SEEDS[0]
        row, prompt = entries(seed, 1, 1)[0]
        tokenizer, valid = Tokenizer(), set(range(8))
        trace, _ = draw(self.initial, tokenizer, valid, row, prompt, seed, 'probe')
        with self.assertRaisesRegex(ValueError, 'random stream'):
            worker11._verify_trace(trace, row, prompt, seed, 'probe', tokenizer, valid, device='npu:0')
        stream = trace['rng']['streams'][1]
        stream['end'] = stream['start']
        with self.assertRaisesRegex(ValueError, 'random stream'):
            worker11._verify_trace(trace, row, prompt, seed, 'probe', tokenizer, valid, device='cpu')
        from test_stats11 import fake_row
        stream['end'] = 'bb'
        prior, baseline = fake_row(1, seed), fake_row(1, seed, initial=True)
        probe11._evidence(prior, trace, seed)
        probe11._evidence(baseline, trace, seed, paired=prior)
        self.assertEqual(prior['trace_sha256'], worker11.digest(trace))
        self.assertEqual(baseline['truncated'], [False]*8)
        trace['outcomes'][2]['truncated'] = True
        with self.assertRaises(ValueError):
            probe11._evidence(baseline, trace, seed, paired=prior)

    def test_two_branches_reproduce_full_scores_and_holdout(self):
        from threading import Barrier, get_ident
        reference = self.measure()
        cache = gram.FrozenLogits(self.initial)
        parallel = gram.DualReplay(self.model, self.initial, deepcopy(self.model), deepcopy(self.initial))
        threads = {}
        meet = Barrier(2, timeout=10)
        original = gram._pair

        def concurrent(model, initial, trace, part, first, **kwargs):
            threads[first] = get_ident()
            if first < 4:
                meet.wait()
            return original(model, initial, trace, part, first, **kwargs)

        timing = {}
        with patch.object(gram, '_pair', concurrent):
            actual = self.measure(cache=cache, parallel=parallel, timings=timing)
        self.assertEqual(len(timing['branches']), 2)
        self.assertEqual(actual['repeat_s'], gram._critical_repeat(timing['branches']))
        self.assertNotEqual(threads[0], threads[2])
        self.assertEqual(threads[0], threads[4])
        self.assertEqual(threads[2], threads[6])
        for key in ('gram_s', 'repeat_s'):
            actual.pop(key)
            reference.pop(key)
        self.assertEqual(actual, reference)
        self.assertEqual(gram.cache_totals(cache, parallel)[:2], (0, 4))
        self.assertEqual((cache.misses, parallel.cache.misses), (2, 2))
        first, second = gram.BatchAccumulator(), gram.BatchAccumulator()
        for _ in range(8):
            self.measure(False, batch=first)
            self.measure(False, batch=second, parallel=parallel)
        self.assertEqual(first.result(), second.result())
        self.assertEqual(gram.cache_totals(cache, parallel)[:2], (0, 4))
        original_model = deepcopy(self.initial).requires_grad_(True)
        repeated = gram.DualReplay(original_model, self.initial, deepcopy(original_model),
                                   parallel.frozen, parallel.cache)
        replayed = gram.measure(original_model, self.initial, self.trace, self.parts, seed=2026121401,
                                detailed=True, repeat=False, parallel=repeated, cache=cache)
        self.assertEqual(gram.cache_totals(cache, repeated)[:2], (4, 4))
        self.assertEqual([r['response'] for r in replayed['trajectories']], list(range(8)))
        self.assertTrue(all(r['policy_change'] == 0 for r in replayed['trajectories']))

    def test_replica_tampering_and_worker_failure(self):
        replica = deepcopy(self.model)
        frozen = deepcopy(self.initial)
        with self.assertRaisesRegex(ValueError, 'Aliased'):
            gram.DualReplay(self.model, self.initial, self.model, frozen)
        with self.assertRaisesRegex(ValueError, 'weight mismatch'):
            gram.DualReplay(self.model, self.initial, deepcopy(frozen).requires_grad_(True), frozen)
        parallel = gram.DualReplay(self.model, self.initial, replica, frozen)
        self.trace['normalization'][1]['effective_sha256'] = '0'*64
        batch = gram.BatchAccumulator()
        with self.assertRaisesRegex(ValueError, 'normalized receipt'):
            self.measure(False, parallel=parallel, batch=batch)
        self.assertEqual(batch.groups, 0)
        with torch.no_grad():
            replica.weight.add_(1)
        with self.assertRaisesRegex(ValueError, 'replica changed'):
            self.measure(False, parallel=parallel)

    def test_four_card_path_skips_replica(self):
        with patch('runtime11.dual', return_value=False):
            self.assertIsNone(gram.parallel_replay(self.model, self.initial, None, None, 0, 32))
        with patch('runtime11.dual', return_value=True), \
             patch('train11.restore_arm', return_value=deepcopy(self.model)) as restore, \
             patch('policy.load', return_value=deepcopy(self.initial)):
            parallel = gram.parallel_replay(self.model, self.initial, None, None, 1, 32)
            restore.assert_called_once_with(None, None, 1, 'A', 32, device=0)
            self.assertEqual(self.measure(False, parallel=parallel)['gram'], self.measure(False)['gram'])

    def test_h5_cross_prompt(self):
        accumulator = gram.BatchAccumulator()
        data = self.measure(False, batch=accumulator)
        with self.assertRaises(ValueError):
            accumulator.result()
        direct = self.direct('B')
        expected = gram._basis(data['rewards'], data['proxy']).numpy() @ direct
        for i in range(1, 8):
            rewards = np.roll(data['rewards'], i)
            rows = [[torch.from_numpy(row).float()] for row in direct]
            # Reformat the toy vectors into the learner's two-tensor layout.
            rows = [[row[0][:21].view(3, 7), row[0][21:]] for row in rows]
            accumulator.add(rows, rewards, data['proxy'], sum(data['lengths']))
            expected += gram._basis(rewards, data['proxy']).numpy() @ direct
        self.assertEqual(accumulator.result()['tokens'], 8 * self.trace['valid_tokens'])
        np.testing.assert_allclose(accumulator.result()['gram'], expected @ expected.T, atol=2e-6)

    def original_rows(self):
        # Represent the same behavior using non-unit FP32 multinomial weights.
        for pair, (_, center, lengths) in enumerate(self.parts):
            source = center.clone().mul_(1.000001)
            exact = source.double()
            sums = exact.sum(-1, keepdim=True)
            exact /= sums
            center.copy_(exact)
            center.raw_rows = source
            receipt = self.trace['normalization'][pair]
            receipt.update(effective_sha256=gram._hash(center),
                           normalization_error=(sums.squeeze(-1)-1).tolist(),
                           rounding_error=(exact-center).abs().amax(-1).tolist())
            for lane, length in enumerate(lengths):
                self.trace['outcomes'][2*pair+lane]['q_sha256'] = gram._hash(source[:length, lane])

    def test_original_weights_and_sgd_center(self):
        self.original_rows()
        data = self.measure()
        ids, center, lengths = self.parts[0]
        p = next(teacher(self.model, self.prefix, ids))[0]
        raw = center.raw_rows[0, 0].double()
        exact = raw / raw.sum()
        residual = exact - center[0, 0].double()
        point = data['points'][0]
        self.assertEqual(point['centered_logit_norm'], residual.norm().item())
        self.assertEqual(point['uncorrected_logit_norm'], (exact-raw).norm().item())
        self.assertLess(point['centered_logit_norm'], point['uncorrected_logit_norm'])
        reference = torch.autograd.grad((p * residual.float()).sum(), tuple(self.model.parameters()))
        self.assertEqual(point['centered_residual_norm'], gram.inner(reference, reference)**0.5)
        self.assertNotEqual(point['source_sha256'], point['q_sha256'])
        actual = center.raw_rows[:lengths[0], 0].double()
        actual /= actual.sum(-1, keepdim=True)
        predicted = torch.stack(list(teacher(self.model, self.prefix, ids)))[:lengths[0], 0]
        kl = (actual * (actual.log()-predicted.double().log_softmax(-1))).sum(-1).mean()
        self.assertAlmostEqual(data['trajectories'][0]['kl_qp'], kl.item(), places=14)

    def test_tampered_source_and_receipts(self):
        self.original_rows()
        self.parts[0][1].raw_rows[0, 0, 1] += 1e-7
        with self.assertRaisesRegex(ValueError, 'Original sampling row digest'):
            self.measure()
        self.original_rows()
        self.trace['normalization'][0]['rounding_error'][0][1] += 1e-12
        with self.assertRaisesRegex(ValueError, 'normalization receipt mismatch'):
            self.measure()
        del self.parts[0][1].raw_rows
        with self.assertRaisesRegex(ValueError, 'Missing original sampling rows'):
            self.measure()

    def test_changed_q(self):
        self.parts[0][1][0, 0, 1] += 1e-7
        with self.assertRaisesRegex(ValueError, 'normalized receipt'):
            self.measure()


if __name__ == '__main__':
    unittest.main()
