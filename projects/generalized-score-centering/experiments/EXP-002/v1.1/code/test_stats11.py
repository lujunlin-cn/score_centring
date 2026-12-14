"""CPU regression tests for the v1.1 frozen paired statistics."""
import csv
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

import stats11 as stats


def fake_row(i, seed, *, initial=False):
    rng = np.random.default_rng(i + seed)
    gradients = rng.normal(size=(8, 10))
    gram = (gradients @ gradients.T).tolist()
    rewards = [int(j < i % 9) for j in range(8)]
    # Half the detailed prompts are calibration, half holdout.
    detailed = i % 100 < 8
    local = np.diag(gram).tolist() if detailed else None
    p = dict(raw_conditional_norm=.1, raw_logit_norm=.01, centered_residual_norm=0.,
             centered_logit_norm=0., parameter_inner=0., logit_inner=0.)
    for space in ('logit', 'parameter'):
        p['policy_' + space + '_norm'] = 0. if initial else .1
        p['numerical_' + space + '_norm'] = .02
        p['replay_' + space + '_norm'] = .001
    proxy = rng.uniform(size=8).tolist()
    trajectories = []
    sid = f'{seed}-{i}'
    repeated = i % 100 < 2 and not initial
    for index in range(8):
        points, second = [], []
        for pos in range(4 if detailed else 0):
            h = stats.digest([sid, index, pos])
            site = dict(position=pos, ht_weight=1, local_energy=local[index]/4)
            points.append(dict(p, **site, response=index, q_sha256=h, source_sha256=h,
                               p0_sha256=h, p_sha256=h if initial else stats.digest(h), replay_sha256=h))
            if repeated:
                second.append(site)
        trajectories.append(dict(kl_qp=.1, tv_qp=.05, kl_p0p=.09, log_ratios=[.3] * 4,
                                 max_numerical_error=0., policy_change=0. if initial else .1,
                                 proxy=proxy[index], response=index, positions=points, repeat_positions=second))
    return dict(semantic_id=sid, trace_sha256=stats.digest([sid, seed]), rewards=rewards, proxy=proxy,
                lengths=[4]*8, truncated=[False]*8, gram=gram, local=local,
                local2=local if repeated else None, raw_gram=gram if detailed else None,
                cross_gram=gram if detailed else None, points=[p for t in trajectories for p in t['positions']],
                trajectories=trajectories, gram_s=1., repeat_s=0.)


def synthetic(n=24):
    cases = []
    for seed in stats.SEEDS:
        cal = [fake_row(i, seed) for i in range(n)]
        hold = [fake_row(i+100, seed) for i in range(2*n)]
        initial = [fake_row(i, seed, initial=True) for i in [0,1,2,3,100,101,102,103]]
        traces = []
        for prompt in range(32):
            outcomes = [dict(tokens=[i], token_sha256=str(i), truncated=False, reward=int(i < prompt % 9),
                             reason='correct' if i < prompt % 9 else 'math') for i in range(8)]
            traces.append(dict(semantic_id=str(prompt), outcomes=outcomes, rewards=[o['reward'] for o in outcomes]))
        arm = dict(norm=.5, clipped=False, post_clip_norm=.5, delta_l2=.005, bf16_changes=100, valid_tokens=256)
        updates = [dict(seed=seed, step=i, valid_tokens=256, positive_rate=.5, collapse_rate=0.,
                        mixed_groups=2, arms={'A': dict(arm), 'B': dict(arm)}, compute_s=1.)
                   for i in range(1, 33)]
        cases.append(dict(seed=seed, cal=cal, hold=hold, initial=initial, calibration=stats.fit(cal), updates=updates,
                          batches=[dict(gram=[[900., 100.], [100., 80.]], tokens=256) for _ in range(n//4)],
                          eval={k: traces for k in stats.POINTS}))
    return cases


class Tests(unittest.TestCase):
    def test_identity(self):
        r = np.array([1., 1., 1., 0., 0., 0., 0., 0.])
        s = r - .05
        k4 = stats.k4(r[None], np.outer(s, s)[None])
        self.assertAlmostEqual(k4['V4_gap'][0], 446771895 / 23810189788)
        self.assertAlmostEqual(k4['M4_gap'][0], -1099268169 / 23810189788)
        c, denom = stats.coefficients(r, np.zeros(8))
        self.assertTrue(np.all(denom == 0))
        np.testing.assert_allclose(c, (r-r.mean()) / 7)

    def test_fit(self):
        row = fake_row(1, 10)
        row['proxy'] = [1.] * 8
        fit = stats.fit([row])
        self.assertEqual(fit['degenerate'], ['P_H', 'P_D'])
        row['proxy'] = [0.] * 8
        table = stats.terms([row])
        self.assertEqual(table['fallback_P'][0], 8)
        self.assertEqual(table['fallback_rate_P'][0], 1)
        row['proxy'][0] = -1
        with self.assertRaises(ValueError):
            stats.fit([row])

    def test_invalid_joint_matrix_and_ht(self):
        seed = stats.SEEDS[0]
        row = fake_row(1, seed)
        row['cross_gram'] = (np.eye(8) * 1e6).tolist()
        with self.assertRaisesRegex(ValueError, 'semidefinite'):
            stats.drift_metrics([row], np.ones((1, 1)))
        row = fake_row(1, seed)
        row['points'][0]['position'] = 5000
        with self.assertRaisesRegex(ValueError, 'HT position'):
            stats.verify_diagnostic(row, seed)
        row = fake_row(1, seed)
        row['trajectories'][2]['repeat_positions'][0]['ht_weight'] = 2
        with self.assertRaisesRegex(ValueError, 'HT position'):
            stats.verify_diagnostic(row, seed)
        row = fake_row(1, seed)
        row['local'][3] += 1.
        with self.assertRaisesRegex(ValueError, 'HT local energy'):
            stats.verify_diagnostic(row, seed)
        # A position in the correct stratum but different from the frozen RNG draw.
        points = [dict(position=2*i, ht_weight=2, local_energy=1.) for i in range(4)]
        with self.assertRaisesRegex(ValueError, 'frozen RNG'):
            stats.verify_ht(points, 8, 8., ['v1.0', seed, 'ht1', 'example', 0])

    def test_zero_drift_and_trajectory_pairing(self):
        seed = stats.SEEDS[0]
        row = fake_row(1, seed)
        initial = fake_row(1, seed, initial=True)
        stats.verify_pair(row, initial, seed)
        initial['trajectories'][7]['policy_change'] = .1
        with self.assertRaisesRegex(ValueError, 'Initial policy drift'):
            stats.verify_pair(row, initial, seed)
        initial = fake_row(1, seed, initial=True)
        initial['trace_sha256'] = '9'*64
        with self.assertRaisesRegex(ValueError, 'pairing mismatch'):
            stats.verify_pair(row, initial, seed)
        initial = fake_row(1, seed, initial=True)
        initial['points'][31]['q_sha256'] = '1'*64
        with self.assertRaisesRegex(ValueError, 'paired probability mismatch'):
            stats.verify_pair(row, initial, seed)
        initial = fake_row(1, seed, initial=True)
        initial['trajectories'][5]['log_ratios'].pop()
        with self.assertRaisesRegex(ValueError, 'Trajectory shape'):
            stats.verify_pair(row, initial, seed)

    def test_1024_eos_and_truncation(self):
        seed = stats.SEEDS[0]
        row = fake_row(9, seed)
        row['lengths'][3] = 1024
        row['trajectories'][3]['log_ratios'] = [.25] * 1024
        for stopped in (False, True):
            row['truncated'][3] = not stopped
            stats.verify_diagnostic(row, seed)
            self.assertEqual(stats.has_truncation(row), not stopped)
        row['truncated'][2] = True
        with self.assertRaisesRegex(ValueError, 'truncation'):
            stats.verify_diagnostic(row, seed)
        row.pop('truncated')
        with self.assertRaisesRegex(ValueError, 'truncation'):
            stats.verify_diagnostic(row, seed)

    def test_unique_training_keys_and_epsilon(self):
        data = synthetic()
        entry = data[0]['updates'][0]
        value = entry['arms']['A']
        value.update(norm=1., post_clip_norm=1./(1.+1e-6), clipped=False)
        with self.assertRaisesRegex(ValueError, 'clipping'):
            stats.training_rows(data)
        value['clipped'] = True
        self.assertEqual(len(stats.training_rows(data)), 192)
        entry['step'] = 2
        with self.assertRaisesRegex(ValueError, 'identity'):
            stats.training_rows(data)
        entry['step'] = 1
        entry['seed'] = stats.SEEDS[1]
        with self.assertRaisesRegex(ValueError, 'identity'):
            stats.training_rows(data)
        entry['seed'] = stats.SEEDS[0]
        del entry['arms']['B']
        with self.assertRaisesRegex(ValueError, 'identity'):
            stats.training_rows(data)
        with self.assertRaises(ValueError):
            stats.training_rows([dict(seed=entry['seed'], updates=[entry]*192)])

    def test_frozen_split(self):
        data = synthetic()
        data[0]['calibration']['count'] -= 1
        with self.assertRaisesRegex(ValueError, 'Calibration'):
            stats.validate_data(data)
        data[0]['calibration'] = stats.fit(data[0]['cal'])
        data[0]['hold'][-1]['semantic_id'] = data[0]['cal'][0]['semantic_id']
        with self.assertRaisesRegex(ValueError, 'collision'):
            stats.validate_data(data)

    def test_batch(self):
        batch = [dict(gram=[[25., 3.], [3., 1.]], tokens=100)]
        value, _ = stats.batch_metrics(batch, dict(P_D=np.array([1.]), P_H=np.array([.25])), np.ones((1,1)))
        expected = .14*np.linalg.norm([3.25,4])
        self.assertAlmostEqual(value['batch_token_P_H_norm'][0], expected)
        self.assertAlmostEqual(value['batch_token_P_H_delta_step'][0], .01*.14*.25)
        self.assertAlmostEqual(value['batch_count_U_norm'][0], 1.75*value['batch_raw_U_norm'][0])
        self.assertAlmostEqual(value['batch_count_U_clipped_norm'][0], 1.09375 / (1.09375 + 1e-6))

    def test_large_tier_degenerate_fit(self):
        data = synthetic(32)
        for case in data:
            for r in case['cal']:
                r.update(proxy=[.11] * 8)
                for t in r['trajectories']:
                    t['proxy'] = .11
            for row in case['initial'][:4]:
                row['proxy'] = [.11] * 8
                for t in row['trajectories']:
                    t['proxy'] = .11
            case['calibration'] = stats.fit(case['cal'])
        out = stats.analyze(data)
        self.assertEqual(out['verdict']['H4'], 'unresolved')
        self.assertEqual(out['metrics']['gain_U']['valid'], 0)
        self.assertEqual(out['metrics']['d']['valid'], 5000)
        self.assertEqual(out['metrics']['batch_token_P_H_delta_step']['value'], 0.)
        self.assertEqual(len(out['deleted']), 291)

    def test_zero_groups(self):
        data = synthetic()
        for case in data:
            for r in case['hold'] + case['cal'] + case['initial']:
                r.update(rewards=[0] * 8)
            case['calibration'] = stats.fit(case['cal'])
            for batch in case['batches']:
                batch.update(gram=[[0., 0.], [0., 0.]])
        out = stats.analyze(data)
        for key in ('H2', 'H3', 'H4'):
            self.assertEqual(out['verdict'][key], 'unresolved')
        self.assertIsNone(out['metrics']['g']['value'])
        self.assertEqual(out['metrics']['g']['valid'], 0)
        self.assertIsNone(out['metrics']['batch_token_P_H_cosine']['value'])
        self.assertIsNone(out['metrics']['cost_F_gap']['value'])

    def test_joint_draws_are_separate_by_family(self):
        raw = {key: np.ones(4) for key in stats.RATIOS.values()}
        raw['M_U'] = np.array([1., 1., 1., 0.])
        raw['delta_D'][0] = np.nan
        raw['gain_T_raw'][1] = np.inf
        raw['F_gain_F_D_raw'][2] = np.nan
        stats.normalize(raw, raw['M_U'] > 0)
        for name in ('d', 'g', 'r'):
            np.testing.assert_array_equal(np.isfinite(raw[name]), [False, True, True, False])
        for name in stats.GAIN:
            np.testing.assert_array_equal(np.isfinite(raw[name]), [True, False, True, False])
        for name in stats.F_GAIN:
            np.testing.assert_array_equal(np.isfinite(raw[name]), [True, True, False, False])

    def test_drift_requires_both_spaces_above_both_errors(self):
        values = {f'{kind}_{space}_rms': [rms]
                  for space in ('parameter', 'logit')
                  for kind, rms in [('policy', .01), ('numerical', .002), ('replay', .003)]}
        self.assertTrue(stats.identifiable(values))
        for space in ('parameter', 'logit'):
            for source in ('numerical', 'replay'):
                weak = dict(values)
                weak[f'{source}_{space}_rms'] = [.01]
                self.assertFalse(stats.identifiable(weak))

    def test_holdout_constant_baseline_costs(self):
        case = synthetic()[0]
        cal, held = case['cal'][:8], case['hold'][:8]
        for row in cal + held:
            # An asymmetric local energy distinguishes the two fitted baselines.
            row['local'] = list(row['local'])
            for i, traj in enumerate(row['trajectories']):
                for point in traj['positions']:
                    point['local_energy'] = (i + 1) / 4
                row['local'][i] = i + 1
        weights = np.full((1, 8), .125)
        measured, _ = stats.detailed_metrics(cal, held, case['initial'], weights, weights)
        rewards = np.array([r['rewards'] for r in cal + held])
        full = np.array([np.diag(r['gram']) for r in cal + held])
        local = np.array([r['local'] for r in cal + held])
        for name, energy in [('full', full), ('local', local)]:
            b = np.average(rewards[:8], weights=energy[:8])
            self.assertAlmostEqual(measured['b_'+name][0], b)
            for label, test in [('F', full), ('L', local)]:
                expected = np.mean(test[8:] * (rewards[8:] - b)**2)
                self.assertAlmostEqual(measured[f'cost_{label}_{name}'][0], expected)
        self.assertAlmostEqual(measured['reward_weighted_cross'][0],
                               np.sum(rewards * (full-local))/full.sum())

    def test_small_upper_bounds_independent_of_direction(self):
        seeds = {str(s): dict(value=0.) for s in stats.SEEDS}
        details = [dict(mixed_hold=8, mixed_cal=4, distinguishable=False,
                        nonzero_updates={'A': 1, 'B': 1}) for s in stats.SEEDS]
        metrics = {k: dict(value=0., ci95=[-.001, .001], seeds=seeds, valid=4750)
                   for k in ('d', 'g', *stats.GAIN, 'cost_F_gap')}
        for k in ('d', 'g'):
            metrics[k]['ci975'] = [-.001, .001]
        errors = {k: .0002 for k in ('d', 'g', *stats.GAIN)}
        verdict = stats.decision(metrics, details, [], errors)
        self.assertTrue(verdict['both_upper_bounds_below_threshold'])
        self.assertEqual((verdict['H3'], verdict['H4']), ('unresolved', 'unresolved'))
        self.assertFalse(verdict['strong_intervals'])
        for field, key, value in [('g', 'ci975', [-.001, .05]), ('gain_U', 'ci95', [-.001, .05]),
                                  ('d', 'valid', 4749), ('gain_T', 'valid', 4749)]:
            changed = dict(metrics)
            changed[field] = dict(metrics[field], **{key: value})
            self.assertFalse(stats.decision(changed, details, [], errors)['both_upper_bounds_below_threshold'])
        for key, value in [('mixed_hold', 7), ('mixed_cal', 3), ('nonzero_updates', {'A': 0, 'B': 1})]:
            weak = [dict(details[0], **{key: value}), *details[1:]]
            self.assertFalse(stats.decision(metrics, weak, [], errors)['both_upper_bounds_below_threshold'])

    def test_run(self):
        data = synthetic()
        out = stats.analyze(data)
        g = out['metrics']['g']
        seed_metrics = out['metrics']['M_U']['seeds']
        direct = [np.mean([a['value'] for a in out['metrics'][k]['seeds'].values()]) for k in ('delta_M','M_U')]
        self.assertAlmostEqual(g['value'], direct[0]/direct[1])
        self.assertEqual(g['valid'], 5000)
        self.assertEqual(len(out['deleted']), 219)
        self.assertEqual(out['metrics']['eval_A32_minus_initial_pass1']['ci95'], [0.,0.])
        self.assertEqual(out['metrics']['cost_F_gap']['value'], 0.)
        self.assertEqual(len(seed_metrics), 3)
        self.assertEqual(out['verdict']['H1'], 'distinguishable')
        altered = dict(out['metrics'], d=dict(out['metrics']['d'], value=-.004))
        unresolved = stats.decision(altered, out['seeds'], out['deleted'])
        self.assertIn('d', unresolved['noise_limited'])
        self.assertEqual(unresolved['H3'], 'unresolved')
        with self.assertRaisesRegex(ValueError, 'numerical gate'):
            stats.decision(altered, out['seeds'], out['deleted'], {'g': .0051})
        failed = [dict(s, nonzero_updates={'A': 1, 'B': 0}) for s in out['seeds']]
        closed = stats.decision(out['metrics'], failed, out['deleted'])
        self.assertEqual((closed['H3'], closed['H4']), ('unresolved', 'unresolved'))
        with tempfile.TemporaryDirectory() as folder:
            stats.write_report(data, out, Path(folder))
            with open(Path(folder, 'metrics.csv'), encoding='utf-8') as fp:
                self.assertGreater(len(list(csv.DictReader(fp))), 100)
            with open(Path(folder, 'logs', 'updates.csv'), encoding='utf-8') as fp:
                self.assertEqual(len(list(csv.DictReader(fp))), 192)
            with open(Path(folder, 'logs', 'statistics.json'), encoding='utf-8') as fp:
                self.assertEqual(json.load(fp)['verdict'], out['verdict'])
            self.assertEqual(len(list(Path(folder, 'figures').glob('*.svg'))), 4)
            for f in Path(folder, 'figures').glob('*.svg'):
                ET.parse(f)
            self.assertTrue(Path(folder, 'report.md').exists())


if __name__ == '__main__':
    unittest.main()
