"""CPU checks for signed score sums, restart identity and paired statistics."""
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from aggregate import paired
from analysis_metrics import estimate, summarize
from diagnostics import accumulate, inner, local_point, ordered_rows, positions, sequence_gradient, signal_summary
from recovery_gate import TrialLearner, tensor_digest
from training import SEEDS, checkpoint, publish, restore, schedule
from verify_inputs import MODELS
from run_experiment import check_relative


class FormalTests(unittest.TestCase):
    def test_gradient_evidence(self):
        stats = dict(columns=['l2', 'reference_l2', 'delta_l2', 'max_abs'],
                     tensors=1, elements=1, data={'a': [1., 1., .01, .01]}, rel_l2=.01)
        reference = dict(elements=1, data={'a': [1.]})
        check_relative(stats, reference)
        with self.assertRaises(ValueError):
            check_relative(dict(stats, rel_l2=0.), reference)
        stats.pop('rel_l2')
        with self.assertRaises(KeyError):
            check_relative(stats, reference)

    def test_process_interrupt(self):
        script = '''
import os, sys, torch
from pathlib import Path
from recovery_gate import TrialLearner, tensor_digest
from training import checkpoint, restore, publish, read
folder = Path(sys.argv[1])
learners = {arm: TrialLearner(torch.nn.Linear(2, 2, dtype=torch.bfloat16)) for arm in 'AB'}
if sys.argv[2] == 'write':
    for i, learner in enumerate(learners.values(), 1):
        learner.step({k: torch.full_like(v, i*.01) for k, v in learner.master.items()}, [2]*8)
    publish(folder / 'expected.json', {a: tensor_digest(l.master) for a,l in learners.items()})
    checkpoint(folder, learners, 'identity', 8, ['hash'])
    (folder / 'step_16_interrupted').mkdir()
    os._exit(73)
restore(folder, learners, 'identity', 8, ['hash'])
if read(folder / 'expected.json') != {a: tensor_digest(l.master) for a,l in learners.items()}:
    raise ValueError('Changed paired FP32 master after interrupted save')
'''
        with TemporaryDirectory() as tmp:
            command = [sys.executable, '-B', '-c', script, tmp]
            cwd = Path(__file__).resolve().parent
            self.assertEqual(subprocess.run([*command, 'write'], cwd=cwd).returncode, 73)
            subprocess.run([*command, 'restore'], check=True, cwd=cwd)

    def test_sampling(self):
        rows = [dict(semantic_id=str(i)) for i in range(20000)]
        for seed in SEEDS:
            plan = schedule(seed, rows)
            self.assertEqual(len({x['index'] for x in plan}), 512)
            self.assertEqual(schedule(seed, rows), plan)
            for name, size, subset in zip(MODELS, [32, 16], [8, 4], strict=True):
                order, n = ordered_rows(rows, seed, name)
                self.assertEqual(sorted(order), list(range(64, 64+size)))
                self.assertEqual(n, subset)
        for length in (1, 2, 3, 4, 5, 77, 1024):
            sites = positions(length, 1)
            self.assertEqual(len(sites), min(4, length))
            self.assertEqual(sum(w for _, w in sites), length)
            self.assertEqual(len({t for t, _ in sites}), len(sites))

    def test_negative_sign_and_gram(self):
        totals = [torch.zeros(2)]
        accumulate(totals, [torch.tensor([2., 3.])], 1)
        accumulate(totals, [torch.tensor([1., 5.])], -1)
        self.assertEqual(inner(totals, totals), 5.)
        rows = [[dict(reward=1, full_energy=13., local_energy_ht=1., cross_energy_ht=12.),
                 dict(reward=-1, full_energy=26., local_energy_ht=1., cross_energy_ht=25.)]]
        data = (rows, rows, [[5.]])
        result = estimate(*data, [0], [0])
        self.assertAlmostEqual(result['baseline_full'], -1/3)
        self.assertEqual(result['baseline_local'], 0.)
        self.assertEqual(result['full_variance_local'], 19.5-5/4)
        self.assertAlmostEqual(result['reward_weighted_cross'], -13/39)
        item = (['test'], data, {}, {'accuracy': (0.25, torch.full((1000,), .25), False)})
        for report in paired(item, item, 42).values():
            self.assertEqual(report['ci95'], [0., 0.])
            self.assertEqual(report['valid_resamples'], 1000)

    def test_normalized_conditional_gradient(self):
        weights = torch.tensor([.1, .2, .7])
        logits = torch.tensor([0., 1., 2.], requires_grad=True)
        row = local_point(logits, weights, weights, weights, (logits,), 0, 1, logits[0], weights)
        self.assertEqual(row['raw_conditional_norm'], 0.)
        self.assertAlmostEqual(row['raw_conditional_norm'], row['raw_logit_norm'], delta=1e-14)
        self.assertGreater(row['centered_residual_norm'], 0.)
        self.assertEqual(row['decomposition_norm'], 0.)
        self.assertFalse(signal_summary([row])['distinguishable'])
        current = torch.tensor([.3, .1, .6])
        shifted = local_point(logits, weights, weights, current, (logits,), 0, 1, logits[0], current)
        self.assertTrue(signal_summary([shifted])['distinguishable'])
        replay = local_point(logits, weights, weights, current, (logits,), 0, 1, logits[0], weights)
        self.assertFalse(signal_summary([replay])['distinguishable'])

    def test_sequence_vjp(self):
        param = torch.arange(9., requires_grad=True)
        outputs = list(param.square().cumsum(0).unbind())
        got, = sequence_gradient(outputs, (param,))
        torch.testing.assert_close(got, 2*param*torch.arange(9., 0., -1))

    def test_undefined_relative_interval(self):
        groups = [[dict(reward=r, full_energy=1., local_energy_ht=2. if r<0 else 1.,
                        cross_energy_ht=-1. if r<0 else 0.)]*8 for r in (-1, 1, 1, 1)]
        data = (groups, groups, [[64.]*4]*4)
        report = summarize(*data, 1)['metrics']
        self.assertEqual(report['full_variance_full']['value'], -.25)
        item = (['test'], data, {}, {})
        for result in (report, paired(item, item, 42)):
            relative = result['variance_gap_relative']
            self.assertIsNone(relative['value'])
            self.assertIsNone(relative['sample_sd'])
            self.assertIsNone(relative['ci95'])
            self.assertGreater(relative['valid_resamples'], 0)
            self.assertEqual(relative['reason'], 'nonpositive_held_out_denominator')

    def test_paired_recovery(self):
        def fresh():
            return {arm: TrialLearner(torch.nn.Linear(2, 2, dtype=torch.bfloat16)) for arm in 'AB'}
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            learners = fresh()
            checkpoint(folder, learners, 'identity', 8, ['hash'])
            restored = fresh()
            restore(folder, restored, 'identity', 8, ['hash'])
            for arm in 'AB':
                self.assertEqual(tensor_digest(learners[arm].master), tensor_digest(restored[arm].master))
            with self.assertRaises(ValueError):
                restore(folder, restored, 'identity', 8, ['other'])
            publish(folder / 'group.json', dict(q_sha256='one'))
            publish(folder / 'group.json', dict(q_sha256='one'))
            with self.assertRaises(RuntimeError):
                publish(folder / 'group.json', dict(q_sha256='two'))
