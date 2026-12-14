"""Regression checks for the independent D archive table and cross-run controls."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import reduce_dec14_extra as extra


class Supplement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = extra.load(extra.LOGS)
        cls.rows = list(extra.collect(cls.data))

    def choose(self, component, **keys):
        return [row for row in self.rows if row['component'] == component
                and all(row.get(key) == value for key, value in keys.items())]

    def test_three_seeds_separate_replay_and_sgd(self):
        rows = self.choose('pressure_sgd')
        self.assertEqual([r['seed'] for r in rows], list(extra.SEEDS))
        self.assertEqual(sum(r['prior_groups'] for r in rows), 8)
        self.assertEqual(sum(r['checked_pairs'] for r in rows), 96)
        self.assertEqual(sum(r['replayed'] for r in rows), 24)
        for row in rows:
            self.assertEqual(row['max_q_error'], 0)
            total = sum(row[key] for key in ('training_s', 'sgd_s', 'save_s', 'restore_check_s', 'replay_draw_s'))
            self.assertLessEqual(total, row['total_s'])
        run = self.data['d'][rows[0]['run']]
        with patch.dict(run['summary.json'], {'verified_q': 31}):
            with self.assertRaisesRegex(ValueError, 'pressure update'):
                extra.pressure(self.data, rows[0]['seed'])

    def test_complete_diagnostic_pairing(self):
        for model in extra.MODELS:
            cold, measured = self.choose('full_diagnostic', model=model, phase='measurement')
            self.assertEqual(cold['state'], 'initial')
            self.assertIsNone(cold['speedup'])
            self.assertIsNone(cold['exact'])
            self.assertEqual(measured['state'], 'restored')
            self.assertEqual(measured['exact'], 'true')
            self.assertEqual(measured['intervals'], 32)
            self.assertEqual(measured['sites'], 8)
            self.assertEqual(cold['q_digest'], measured['q_digest'])
        summary = self.data['d']['probes/gsc14-htnew-0-01']['summary.json']
        with patch.dict(summary['files'], {'positions.npz': '0'*64}):
            with self.assertRaisesRegex(ValueError, 'Position or TIM'):
                list(extra.diagnostics(self.data, 0))

    def test_changed_ht_position_or_interval_is_rejected(self):
        record = self.data['d']['probes/gsc14-htnew-0-01']['gradients.json']
        with patch.dict(record['trajectories'][0]['positions'][0], {'ht_weight': 1}):
            with self.assertRaisesRegex(ValueError, 'HT positions'):
                list(extra.diagnostics(self.data, 0))
        with patch.dict(record['sequence'][0], {'intervals': [[0, 1]]}):
            with self.assertRaisesRegex(ValueError, 'VJP coverage'):
                list(extra.diagnostics(self.data, 0))

    def test_label_is_not_arm_and_repeat_compares_correct_anchor(self):
        controls = self.choose('embedding_control', model=extra.SMALL)
        self.assertEqual([r['arm'] for r in controls], ['A', 'A'])
        self.assertEqual([r['label_mismatch'] for r in controls], ['false', 'true'])
        first, second = self.choose('embedding_repeat', model=extra.LARGE)
        self.assertEqual(first['bit_changes'], 23)
        self.assertEqual(second['bit_changes'], 0)
        cross, = self.choose('embedding_control', model=extra.LARGE)
        self.assertEqual(cross['bit_changes'], 38)
        self.assertGreater(cross['relative_time_change'], 0.)
        native, deterministic = self.choose('tied_intervals')
        self.assertEqual(native['failed_intervals'], '0/3,0/5,2/2,2/5,3/6')
        self.assertEqual(deterministic['mismatches'], 0)

    def test_serialized_state_and_restore_scopes(self):
        for measured in self.choose('checkpoint_stream'):
            self.assertIsNone(measured['speedup'])
            self.assertLess(measured['reread_s'], measured['restore_s'])
            self.assertEqual(measured['exact'], 'true')
        verified = self.data['d']['cpu/checkpoint/'+extra.LARGE]['verified.json']
        with patch.dict(verified, {'projected': '0'*64}):
            with self.assertRaisesRegex(ValueError, 'Checkpoint payload'):
                extra.checkpoint(self.data, 1)

    def test_synthetic_cpu_order_and_collision_history(self):
        first, warm = self.choose('cpu_validation', mode='strict')
        self.assertEqual(first['repeats'], 1)
        self.assertEqual(warm['repeats'], 3)
        self.assertAlmostEqual(warm['speedup'], 1.759745312948462)
        conflict, retry = self.choose('dx_trace')
        self.assertEqual(conflict['status'], 'OUTPUT_EXISTS')
        self.assertIn('gsc14-trace-1-01', conflict['detail'])
        self.assertEqual(retry['checked'], 6952)
        self.assertEqual(retry['status'], 'PASS')

    def test_repeatable_fresh_csv(self):
        with TemporaryDirectory() as tmp:
            first, second = Path(tmp)/'a.csv', Path(tmp)/'b.csv'
            extra.write_csv(self.rows, first)
            extra.write_csv(list(extra.collect(self.data)), second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with self.assertRaises(FileExistsError):
                extra.write_csv(self.rows, second)


if __name__ == '__main__':
    unittest.main()
