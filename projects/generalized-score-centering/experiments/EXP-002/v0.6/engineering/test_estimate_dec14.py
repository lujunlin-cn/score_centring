"""Independent arithmetic and source checks for estimate_dec14.py."""
import unittest

import estimate_dec14 as budget


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = budget.report()

    def test_workload_including_duplicate_sampler_and_recovery(self):
        total = self.report['all_cases']
        self.assertEqual(total['steps'], 384)
        self.assertEqual(total['arm_updates'], 576)
        self.assertEqual(total['training_responses'], 24576)
        self.assertEqual(total['generated_training_responses'], 36864)
        self.assertEqual(total['diagnostic_responses'], 4608)
        self.assertEqual(total['evaluation_responses'], 10752)
        self.assertEqual(total['physical_generated'], 52224)
        self.assertEqual(total['initial_replay_pairs'], 2304)
        self.assertEqual(total['current_replay_pairs'], 576)
        self.assertEqual(total['sequence_vjp_max'], 73728)
        self.assertEqual(total['checkpoint_indices'], 48)
        self.assertEqual(total['checkpoint_arm_files'], 72)
        for row in self.report['workload_per_seed'].values():
            self.assertEqual(row['normal_recovery_replay_groups'], 0)

    def test_pair_padding_and_group_stop(self):
        sample = dict(outcomes=[dict(tokens=[1]*n, reward=int(n == 17))
                                for n in (1, 17, 8, 5, 1, 12, 7, 8)])
        self.assertEqual(budget.group(sample), dict(tokens=59, mixed=True, extent=45, decode_steps=32))
        sample['outcomes'].pop()
        with self.assertRaises(ValueError):
            budget.group(sample)

    def test_start_drain_and_model_barrier(self):
        self.assertEqual(budget.overlap_seconds([2]*8, [3]*8), 26)
        self.assertEqual(budget.overlap_seconds([2]*8, [0]*8), 16)
        self.assertEqual(budget.stage_hours(0, 10, 2, 3), 18)
        self.assertEqual(budget.stage_hours(1, 10, 2, 3), 13)
        self.assertEqual(budget.stage_hours(1, 10, 14, 3), 14)

    def test_calibration_and_no_double_sgd(self):
        small, large = self.report['calibration']
        self.assertEqual([sum(r['mixed'] for r in x['groups']) for x in (small, large)], [19, 22])
        self.assertEqual(small['trained']['lengths'], [1024, 156])
        self.assertEqual(large['trained']['lengths'], [222, 181])
        self.assertEqual(small['clocks'][0]['step_s'], 654.088)
        self.assertEqual([c['seed'] for c in large['clocks']], list(budget.SEEDS))
        self.assertAlmostEqual(large['clocks'][0]['step_s'], 591.5228004157543+9.884116053581238)
        self.assertAlmostEqual(self.report['all_cases']['pressure_train_only_h'], 22.32, places=2)

    def test_scenario_totals_and_slow_seed(self):
        self.assertEqual(len(self.report['scenarios']), 24)
        for result, expected in zip(self.report['totals'], [32.71, 30.33, 28.04], strict=True):
            self.assertAlmostEqual(result['pooled_h'], expected, places=2)
            self.assertGreater(result['with_save_proxy_h'], result['pooled_h'])
            rows = [r for r in self.report['scenarios'] if r['length_fraction'] == result['length_fraction']]
            slowest = 0.
            for model in budget.MODELS:
                seeds = [r for r in rows if r['model'] == model and r['seed'] != 'pooled']
                self.assertEqual([r['seed'] for r in seeds], list(budget.SEEDS))
                slowest += max(r['stage_h'] for r in seeds)
            self.assertEqual(slowest, result['max_seed_by_stage_h'])

    def test_diagnostic_sensitivity_only_counts_local_quarter(self):
        model = self.report['calibration'][0]
        base = budget.diagnostic_hours(model, 'trained', 0., 32, 0.)
        local_only = budget.diagnostic_hours(model, 'trained', 0., 32, 1.)
        self.assertAlmostEqual(base-local_only, 96*model['trained']['distributions']/3600)
        with self.assertRaises(ValueError):
            budget.report(repeat_share=1.1)


class ConcurrentBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = budget.concurrent_report()
        cls.small, cls.large = cls.data['calibration']

    def test_pressure_steps_and_distinct_mixed_counts(self):
        self.assertEqual([sum(g['mixed'] for g in clock['rows']) for clock in self.small['clocks']], [8, 8, 7])
        self.assertEqual([sum(g['mixed'] for g in clock['rows']) for clock in self.large['clocks']], [8, 8, 8])
        for i, seconds in enumerate([701.6912565268576, 753.2988011352718, 610.5880584418774]):
            clock = self.small['clocks'][i]
            self.assertEqual(clock['step_s'], seconds)
            self.assertAlmostEqual(clock['step_s'], budget.overlap_seconds(clock['sample_s'], clock['learner_s'])
                                   + clock['sgd_s'] + clock['residual_s'])
            self.assertGreaterEqual(sum(clock['learner_s']), max(map(sum, clock['arm_learner_s'].values())))
        self.assertEqual(self.small['clocks'][2]['learner_s'][1], 0.)
        self.assertGreater(self.small['clocks'][2]['sample_s'][1], 0.)
        self.assertAlmostEqual(self.large['clocks'][0]['step_s'], 591.5228004157543+9.884116053581238)
        self.assertAlmostEqual(self.data['all_cases']['pressure_train_only_h'], 24.083657201859687)

    def test_group_max_switches_arms_and_skip_keeps_draw(self):
        rows = [dict(mixed=True, extent=10, decode_steps=16) for _ in range(8)]
        rows[1]['mixed'] = False
        samples = {'A': [2.]*8, 'B': [1.]*8}
        arms = {'A': [4., 0., 6., 1., 4., 1., 4., 1.], 'B': [1., 0., 1., 4., 1., 4., 1., 4.]}
        clock = budget.group_clock(1, rows, samples, arms, 39., 4., 1., 'test')
        self.assertEqual(clock['learner_s'], [4., 0., 6., 4., 4., 4., 4., 4.])
        self.assertEqual(clock['residual_s'], 1.)
        step, scale = budget.concurrent_step(clock, rows, .5)
        self.assertAlmostEqual(step, 39.)
        self.assertAlmostEqual(scale, 1.)
        arms['B'][1] = 1.
        with self.assertRaises(ValueError):
            budget.group_clock(1, rows, samples, arms, 39., 4., 1., 'test')

    def test_cache_only_applies_to_repeated_small_labels(self):
        blocks = sum(r['extent'] for r in self.small['groups'])/512
        hot = blocks*(2*(36.437-23.663) - (36.989-36.395))/3600
        cold = -blocks*3*(36.989-36.395)/3600
        for row in self.data['scenarios']:
            small = row['model'] == budget.MODELS[0]
            self.assertAlmostEqual(row['hot_saving_h'], hot if small else 0.)
            self.assertAlmostEqual(row['all_misses_saving_h'], cold if small else 0.)
            self.assertLessEqual(max(row['A_learner_h'], row['B_learner_h']), row['training_h'])
            self.assertEqual(row['B_learner_h'] > 0., small)
            if row['mix'] == 'confirmation':
                self.assertEqual(row['target_mixed_fraction'], (19 if small else 22)/32)
            if row['mix'] == 'pressure':
                self.assertEqual(row['estimated_step_s'], row['pressure_step_s'])

    def test_model_barrier_and_full_scope(self):
        self.assertEqual(self.data['all_cases']['training_responses'], 24576)
        self.assertEqual(self.data['all_cases']['physical_generated'], 52224)
        self.assertEqual(self.data['all_cases']['checkpoint_arm_files'], 72)
        self.assertEqual(len(self.data['scenarios']), 6*len(self.data['totals']))
        for total in self.data['totals']:
            matching = [r for r in self.data['scenarios'] if all(r[k] == v for k, v in total.items())]
            self.assertEqual(len(matching), 6)
            for stage in ('stage_h', 'stage_hot_h', 'stage_all_misses_h'):
                critical = sum(max(r[stage] for r in matching if r['model'] == model) for model in budget.MODELS)
                self.assertAlmostEqual(total[stage.replace('stage_', 'total_')], critical)
        center, = [r for r in self.data['totals'] if r['mix'] == 'confirmation'
                   and r['train_fraction'] == r['diagnostic_fraction'] == .5]
        self.assertAlmostEqual(center['total_hot_h'], 31.396, places=3)
        self.assertAlmostEqual(center['total_all_misses_h'], 32.108, places=3)


if __name__ == '__main__':
    unittest.main()
