"""Offline integrity tests using the original paired engineering job."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import verify_paired_step as check


class PairedEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = check.load(check.LOGS/'acceleration_c.tar.gz', check.PINS['c'])
        cls.baseline = check.verify_run(cls.bundle, check.BASE)
        cls.original = cls.baseline['cases'][str(check.SEEDS[0])]
        cls.root = f'paired/{check.BASE}'
        cls.case = f'{cls.root}/cases/{check.SMALL}/{check.SEEDS[0]}'
        cls.receipts = f'{cls.root}/receipts/{check.SEEDS[0]}'

    def test_indexed_baseline_and_clock_boundaries(self):
        self.assertEqual(self.original['batch']['valid_tokens'], 12181)
        self.assertEqual(self.original['grades']['correct'], 15)
        self.assertEqual(self.original['batch']['mixed_groups'], 8)
        self.assertEqual(self.original['batch']['q_sha256'],
                         '5f21fab6d16d2d8813510a37dc146038f271c005531ac91b97e6c2b91ef8d463')
        for key, arm in self.original['arms'].items():
            self.assertLess(self.original['training_s'], arm['loader_and_train_s'])
            self.assertLess(arm['loader_and_train_s'], arm['worker_s'])
            self.assertLess(arm['worker_s'], self.baseline['nodes'][key]['supervisor_s'])
            self.assertEqual(arm['recovery']['verified_groups'], 8)
        self.assertEqual(self.baseline['nodes']['A']['job']['duration_s'], 1591.515)
        self.assertAlmostEqual(self.baseline['reconstructed_training_span_s'], self.original['training_s'], places=5)
        self.assertAlmostEqual(self.original['estimated_overlap_with_sgd_s'], 653.1011455915868)
        self.assertGreater(self.original['arms']['A']['warnings']['destroy_107004_after_verified'], 0)

    def test_indexed_notification_and_six_workers(self):
        result = check.verify(check.LOGS/'acceleration_e.tar.gz')
        self.assertEqual([a['verified_members'] for a in result['archives']], [596, 647, 641])
        triple = result['runs'][check.TRIPLE]
        self.assertEqual(triple['groups'], 24)
        self.assertEqual(triple['responses'], 192)
        self.assertEqual(triple['mixed_groups'], 23)
        self.assertEqual(triple['correct'], 48)
        self.assertEqual(triple['verified_arm_replays'], 48)
        self.assertEqual(triple['valid_tokens'], 37850)
        self.assertGreater(triple['reconstructed_all_training_overlap_s'], 600)
        for case in triple['cases'].values():
            self.assertEqual([case['arms'][arm]['notifications'] for arm in check.ARMS], [46, 30])
        for comparison in result['comparisons'].values():
            self.assertTrue(comparison['behavior_exact'])
            for arm in comparison['arms'].values():
                self.assertTrue(arm['master_exact'] and arm['bf16_exact'] and arm['sgd_scalars_exact'])

    def test_invalid_receipts(self):
        cases = [
            (self.case+'/logs', 'group_000.json', ('outcomes', 0, 'tokens', 0), 42),
            (self.case+'/logs', 'group_000.json', ('advantages', 0), 0),
            (self.receipts+'/A', 'group_001.json', ('parts', 0, 'q'), '0'*64),
            (self.receipts+'/B', 'replayed_02.json', ('parts', 1, 'ids'), '0'*64),
            (self.receipts+'/B', 'restored_step_01.json', ('history', 0), '0'*64),
            (self.receipts+'/A', 'inputs.json', ('pid',), 1),
            (self.receipts+'/B', 'inputs.json', ('prompt', 0), 1),
            (self.receipts+'/A', 'done.json', ('summary_sha256',), '0'*64),
            (self.receipts+'/B', 'ready_01.json', ('counts', 1), 42),
            (self.receipts+'/A', 'backward_00.json', ('tensors',), 309),
            (self.receipts+'/B', 'update_01.json', ('result', 'norm'), 1.0),
            (self.root+'/node_1', 'summary.json', ('summaries', 0, 'correct'), 1),
            ('jobs/gsc14-pairtest-0-01', 'status.json', ('exit_code',), 1),
        ]
        for folder, filename, keys, value in cases:
            with self.subTest(folder=folder, record=filename, keys=keys):
                original, *others = self.bundle
                data = dict(original)
                data[folder] = deepcopy(original[folder])
                item = data[folder][filename]
                for key in keys[:-1]:
                    item = item[key]
                item[keys[-1]] = value
                with self.assertRaises(ValueError):
                    check.verify_run((data, *others), check.BASE)

    def test_independent_answer_grade_with_consistent_hashes(self):
        files = self.bundle[0]
        logs = deepcopy(files[self.case+'/logs'])
        receipts = {arm: deepcopy(files[self.receipts+'/'+arm]) for arm in check.ARMS}
        group = logs['group_000.json']
        group['outcomes'][0]['text'] = '<answer>65+19+60+77</answer><answer>77</answer>'
        pin = check.digest(check.encode(group)+b'\n')
        logs['_hashes']['group_000.json'] = pin
        logs['update_01.json']['groups_sha256'][0] = pin
        for arm in receipts.values():
            arm['group_000.json']['trace'] = pin
            arm['replayed_00.json']['trace'] = pin
        with self.assertRaisesRegex(ValueError, 'text grade'):
            check.verify_trajectories(logs, receipts, check.SEEDS[0], group['prompt'])

    def test_changed_worker_log(self):
        data, text, sha, info = self.bundle
        key = self.root+'/node_1/2026121102.log'
        logs = dict(text)
        logs[key] = text[key].replace('STEP_VERIFIED', 'STEP_MISSING')
        with self.assertRaisesRegex(ValueError, 'stdout'):
            check.verify_run((data, logs, sha, info), check.BASE)

    def test_tiny_nonbitwise_changes_and_strict_q(self):
        candidate = deepcopy(self.original)
        arm = candidate['arms']['A']
        arm['recovery']['master_sha256'] = 'a'*64
        arm['update']['delta_l2'] += 1e-15
        comparison = check.compare(self.original, candidate)
        result = comparison['arms']['A']
        self.assertFalse(result['master_exact'])
        self.assertFalse(result['sgd_scalars_exact'])
        self.assertTrue(result['bf16_exact'])
        self.assertGreater(result['scalars']['delta_l2']['difference'], 0)
        self.assertTrue(comparison['arms']['B']['master_exact'])
        candidate['batch']['q_sha256'] = '0'*64
        with self.assertRaisesRegex(ValueError, 'common seed'):
            check.compare(self.original, candidate)

    def test_receiver_notices_require_all_complete_lines_in_order(self):
        seed = check.SEEDS[0]
        root = f'{check.REMOTE}/{check.NOTICE}/receipts/{seed}/B'
        files = self.bundle[0][self.receipts+'/B']
        sequence = ['deployment', 'engineering', 'fresh_case', 'identity', 'restore']
        sequence.extend(sorted(k[:-5] for k in files if k.startswith('group_')))
        sequence.extend(['ready_01', 'update_01', 'journal_01', 'complete', 'step_01',
                         'step_01_verified', 'restored_step_01'])
        sequence.extend(sorted(k[:-5] for k in files if k.startswith('replayed_')))
        sequence.extend(['measurements', 'engineering_complete'])
        lines = [check.digest(f'{root}/{name}.json'.encode())+'\n' for name in sequence]
        channel = ''.join(lines)
        self.assertEqual(check.verify_notices(channel, check.NOTICE, seed, 'B'), 30)
        for changed in (channel[:-1], channel+lines[-1], ''.join(reversed(lines))):
            with self.assertRaisesRegex(ValueError, 'publication sequence'):
                check.verify_notices(changed, check.NOTICE, seed, 'B')

    def test_output_is_exclusive(self):
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            path = Path(directory)/'result.json'
            report = dict(runs={check.BASE: self.baseline})
            check.write_result(report, path)
            with self.assertRaises(FileExistsError):
                check.write_result({}, path)
            self.assertEqual(json.loads(path.read_bytes()), report)


if __name__ == '__main__':
    unittest.main()
