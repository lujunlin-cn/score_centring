"""Regression checks for the one-NPU shared sampler engineering gate."""
import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

import probe_shared_sampler as probe


class SharedSamplerTests(unittest.TestCase):
    def setUp(self):
        self.trace = dict(seeds=[10, 11, 12, 13], max_error=1e-7,
                          outcomes=[dict(tokens=[4, 3], reward=0, q_sha256='e'*64) for _ in range(8)],
                          pairs=[dict(lengths=[2, 2], steps=16) for _ in range(4)])
        self.records = [dict(mode='concurrent', seed=seed, rank=i, pid=i+10, start=1, begin=i+1, end=i+8,
                             peak_allocated_bytes=100, peak_reserved_bytes=150, trace=self.trace)
                        for i, seed in enumerate(probe.SEEDS)]

    def test_full_trace_check(self):
        self.assertEqual(probe.check_samples(self.trace, self.trace, self.trace['seeds']), 16)
        for field in ('reward', 'q_sha256', 'tokens'):
            bad = copy.deepcopy(self.trace)
            bad['outcomes'][7][field] = [5, 3] if field == 'tokens' else 'wrong'
            with self.assertRaisesRegex(RuntimeError, 'Sampler mismatch'):
                probe.check_samples(bad, self.trace, self.trace['seeds'])
        wrong = copy.deepcopy(self.trace)
        wrong['pairs'][1]['steps'] = 32
        with self.assertRaisesRegex(ValueError, 'EOS'):
            probe.check_samples(wrong, self.trace, self.trace['seeds'])
        with self.assertRaisesRegex(ValueError, 'seeds'):
            probe.check_samples(self.trace, self.trace, [13, 11, 12, 10])

    def test_pid_match_and_throughput(self):
        # Physical indices are often sparse in the 4-device container.
        cards = probe.parse_cards('''
| 2 910B2 | OK | 123.4 49 0 / 0 |
| 0 | 0000:C1:00.0 | 64 0 / 0 55555 / 65536 |
| 6 910B2 | OK | 76.1 41 0 / 0 |
| 0 | 0000:21:00.0 | 7 0 / 0 23456 / 65536 |
| 2 0 | 100 | python | 50000 |
| 6 0 | 11 | python | 7000 |
| 6 0 | 12 | python | 6800 |
| 6 0 | 10 | python | 6500 |
''')
        report = probe.summarize(self.records, [dict(t=4., devices=cards)])
        self.assertEqual(report['sampled_peak_hbm_mb'], 23456)
        self.assertEqual(report['sampled_ai_core_percent'], 7)
        self.assertEqual(report['pid_matched_card'], 6)
        self.assertEqual(report['tokens_per_second'], 48/9)
        self.assertEqual(report['shared_window_s'], 5)
        self.assertIsNone(probe.summarize(self.records, [])['sampled_peak_hbm_mb'])
        cards[2]['pids'].append(10)
        with self.assertRaisesRegex(ValueError, 'different physical'):
            probe.summarize(self.records, [dict(t=4., devices=cards)])

    def test_reject_missing_seeds_or_nonoverlap(self):
        with self.assertRaisesRegex(ValueError, 'seed'):
            probe.summarize(self.records[:-1], [])
        self.records[0]['end'] = 3.
        with self.assertRaisesRegex(ValueError, 'simultaneous'):
            probe.summarize(self.records, [])
        for row in self.records:
            row['mode'] = 'locked'
        with self.assertRaisesRegex(ValueError, 'concurrent'):
            probe.summarize(self.records, [])
        for i, row in enumerate(self.records):
            row.update(start=1., begin=i*3+1, end=i*3+3)
        report = probe.summarize(self.records, [])
        self.assertEqual(report['seconds'], 8)
        self.assertEqual(report['worker_seconds'], 6)
        self.assertEqual(report['tokens_per_second'], 48/8)
        self.assertEqual(report['decode_tokens_per_second'], 48/6)

    def test_triplet_barrier_has_timeout(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(TimeoutError):
                probe.meet(root, 'early', 0, 3, timeout=.03)
            with ThreadPoolExecutor(max_workers=3) as pool:
                tasks = [pool.submit(probe.meet, root, 'ready', rank, 3, 1.) for rank in range(3)]
                for task in tasks:
                    task.result()

    def test_process_failure_terminates_siblings(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            worker = root / 'child.py'
            worker.write_text('''import sys, time
rank = int(sys.argv[sys.argv.index('--rank')+1])
if rank == 1:
    raise RuntimeError('Out of memory')
time.sleep(30)
''')
            started = time.monotonic()
            with patch.object(probe, 'SCRIPT', worker):
                with self.assertRaisesRegex(RuntimeError, 'failed with exit codes'):
                    probe.launch(root, 2, 'shared')
            self.assertIn('Out of memory', (root / 'shared_1.log').read_text())
            self.assertLess(time.monotonic() - started, 10.)


if __name__ == '__main__':
    unittest.main()
