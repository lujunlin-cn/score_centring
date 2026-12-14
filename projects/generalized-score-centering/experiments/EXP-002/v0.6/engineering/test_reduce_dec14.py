"""Check original engineering evidence and the clocks used in the 14 Dec comparison."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import reduce_dec14 as reduce


class EngineeringMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.logs = reduce.archives(reduce.LOGS)
        cls.rows = list(reduce.collect(cls.data, cls.logs))

    def select(self, component, **filters):
        return [r for r in self.rows if r['component'] == component
                and all(r.get(k) == value for k, value in filters.items())]

    def test_sampling_pass_zero_excluded_from_every_median(self):
        for node, model in enumerate(reduce.MODELS):
            files = self.data['c'][f'probes/link06-{node}-02']
            for mode in files['input.json']['modes']:
                cold, warm = self.select('sampling_'+mode, model=model)
                self.assertEqual((cold['phase'], warm['phase']), ('first', 'warm_median'))
                self.assertEqual(cold['candidate_s'], files[f'pass_0_{mode}.json']['seconds'])
                self.assertEqual(warm['candidate_s'], (files[f'pass_1_{mode}.json']['seconds']
                                                       + files[f'pass_2_{mode}.json']['seconds'])/2)
                self.assertEqual(warm['repeats'], 2)
                self.assertEqual(warm['speedup'], files['summary.json']['summary'][mode]['speedup_vs_current'])

    def test_each_fold_uses_its_own_baseline(self):
        long = self.select('folded_projection', length=1024, phase='warm')
        self.assertEqual({r['limit'] for r in long}, {4, 8})
        self.assertEqual(len({r['baseline_s'] for r in long}), 2)
        for row in long:
            self.assertLess(row['speedup'], 1.)
            expected = next(x for x in self.logs[row['run']] if x.startswith('FOLD_RESULT 1024 1 0 '))
            self.assertEqual(row['baseline_s'], float(expected.split()[4]))
        corrupted = dict(self.logs)
        source = long[0]['run']
        corrupted[source] = [line for line in corrupted[source] if not line.startswith('FOLD_RESULT 1024 1 0 ')]
        with self.assertRaisesRegex(ValueError, 'Incomplete folded'):
            list(reduce.folded(self.data, corrupted))

    def test_single_worker_has_both_states_and_log_provenance(self):
        records = self.select('paired_distributions', workers=1)
        self.assertEqual(len(records), 16)
        for model in reduce.MODELS:
            for length in (128, 512):
                subset = [r for r in records if r['model'] == model and r['length'] == length]
                self.assertEqual({(r['state'], r['phase']) for r in subset},
                                 {(s, p) for s in ('initial', 'restored') for p in ('first', 'reuse')})
                self.assertEqual(len({r['bf16_sha256'] for r in subset}), 2)
                self.assertEqual(len({r['q_sha256'] for r in subset}), 1)
                self.assertEqual(all(r['run'].endswith('.log') for r in subset),
                                 model == reduce.SMALL and length == 512)

    def test_negative_zero_changes_metric_digest(self):
        rows = [[[0.]*9, [1.]*9]]
        reference = reduce.matrix_digest(rows, 1)
        rows[0][0][0] = -0.
        self.assertNotEqual(reduce.matrix_digest(rows, 1), reference)

    def test_shared_behavior_and_separate_step_norms(self):
        a, b = self.select('paired_step', phase='arm')
        self.assertEqual((a['arm'], b['arm']), ('A', 'B'))
        self.assertEqual(a['q_sha256'], b['q_sha256'])
        self.assertEqual(a['valid_tokens'], b['valid_tokens'])
        self.assertNotEqual(a['norm'], b['norm'])
        self.assertNotEqual(a['bf16_sha256'], b['bf16_sha256'])
        step, = self.select('paired_step', phase='training_s')
        self.assertLess(step['candidate_s'], min(a['supervisor_s'], b['supervisor_s']))
        self.assertEqual(len(self.select('eight_group_sgd')), 6)
        self.assertEqual(len(self.select('eight_groups', phase='learner_s')), 3)

    def test_repeatability_observations_cover_native_and_isolated_gradients(self):
        repeat, = self.select('full_gradient_repeat')
        self.assertEqual(repeat['exact'], 'false')
        self.assertEqual(repeat['bit_changes'], 21)
        self.assertEqual(repeat['changed_tensors'], 'model.embed_tokens.weight')
        self.assertGreater(repeat['rel_l2'], 0.)
        self.assertLess(repeat['rel_l2'], 0.015625)
        self.assertEqual(len(self.select('embedding_repeat', exact='true')), 2)

    def test_new_output_only_and_deterministic_csv(self):
        with TemporaryDirectory() as temp:
            first, second = Path(temp)/'a.csv', Path(temp)/'b.csv'
            reduce.write_csv(self.rows, first)
            reduce.write_csv(iter(self.rows), second)
            with self.assertRaises(FileExistsError):
                reduce.write_csv(self.rows, first)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with second.open(encoding='utf-8', newline='') as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), len(self.rows))


if __name__ == '__main__':
    unittest.main()
