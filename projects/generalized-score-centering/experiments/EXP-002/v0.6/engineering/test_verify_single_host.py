"""Coverage and exactness regressions for the offline engineering verifier."""
from pathlib import Path
import unittest
from unittest.mock import patch

if __package__:
    from . import verify_single_host as verify
else:
    import verify_single_host as verify


class HostVerification(unittest.TestCase):
    def setUp(self):
        self.data = {'failed-tr01/1102/failure.json': {'error': 'prior run'}}
        for case in verify.EXPECTED:
            self.data[case+'/input.json'] = {'engineering_only': True}
            self.data[case+'/summary.json'] = {'engineering_only': True}
        self.evidence = {}
        for seed in verify.SEEDS:
            for stage, (groups, depth) in verify.TRAINING.items():
                self.evidence[f'{stage}/{seed}'] = dict(
                    seed=seed, model=verify.SMALL, mode='verl', groups=groups, steps=int(groups == 8),
                    first_three_q_sha256='q', first_three_trace_sha256='t', first_three_pairs_sha256='p',
                    first_three_wait_s=4/depth, sampling_backward_s=11-depth, training_s=100,
                    gradients={arm: dict(norm=2.0, gradient_sha256='0'*64) for arm in ('A', 'B')})
        self.enterContext(patch.object(verify, 'read_archive', side_effect=self.archive))
        self.enterContext(patch.object(verify, 'sampling', return_value={'trace_sha256': 't'}))
        self.enterContext(patch.object(verify, 'diagnostics', return_value={}))
        self.enterContext(patch.object(verify, 'training', side_effect=lambda case, *_: self.evidence[case].copy()))
        self.control = self.enterContext(patch.object(verify, 'paired_reference', return_value=110))

    def archive(self, path, pin):
        if path.name == 'paired':
            self.assertEqual(pin, verify.CONTROL_PIN)
            return pin, {}, {}
        return 'main', {k: {'sha256': 'h'} for k in self.data}, self.data

    def check(self, paired=True):
        return verify.verify(Path('archive'), paired_archive=Path('paired') if paired else None)

    def test_complete_requires_control_and_all_cases(self):
        self.assertEqual(self.check(paired=False)['status'], 'PARTIAL')
        result = self.check()
        self.assertEqual((result['status'], result['verified_count'], self.control.call_count), ('PASS', 23, 9))
        self.assertEqual(result['failed_attempts'], ['failed-tr01'])
        self.assertEqual(len(result['prefetch_pairs']), 3)
        rows = [r for r in result['comparisons'] if r['case'] == 'pre02/2026121102']
        self.assertEqual([(r['baseline_s'], r['candidate_s']) for r in rows], [(4, 2), (10, 9)])
        del self.data['pre02/2026121102/summary.json']
        partial = self.check()
        self.assertEqual(partial['status'], 'PARTIAL')
        self.assertEqual(partial['missing_cases'], ['pre02/2026121102'])
        self.assertNotIn('2026121102', partial['prefetch_pairs'])

    def test_paired_difference_keeps_both_receipts_and_timers(self):
        left, right = 'pre01/2026121103', 'pre02/2026121103'
        self.evidence[right]['gradients']['B']['norm'] += 1e-15
        self.evidence[right]['gradients']['A']['gradient_sha256'] = 'f'*64
        self.evidence[right]['first_three_q_sha256'] = 'different'
        result = self.check()
        self.assertEqual(result['status'], 'FAILED')
        checks = result['prefetch_pairs']['2026121103']['checks']
        self.assertEqual({k for k, v in checks.items() if not v}, {'A_gradient_sha256', 'B_norm', 'first_three_q_sha256'})
        self.assertEqual([r['status'] for r in result['comparisons'] if r['case'] == right], ['FAILED', 'FAILED'])
        for case in (left, right):
            self.assertEqual(result['verified_cases'][case]['gradients'], self.evidence[case]['gradients'])

    def test_active_failure_and_control_conflict_preserved(self):
        self.data['tr01/2026121102/failure.json'] = {'error': 'replay'}
        self.control.side_effect = ValueError('master_sha256')
        result = self.check()
        self.assertEqual(result['status'], 'FAILED')
        self.assertEqual(result['failures']['tr01/2026121102'], 'replay')
        self.assertEqual(result['failures']['tr01/2026121104/paired'], 'master_sha256')
        self.assertFalse(result['verified_cases']['tr01/2026121104']['dual_host_receipts_verified'])


if __name__ == '__main__':
    unittest.main()
