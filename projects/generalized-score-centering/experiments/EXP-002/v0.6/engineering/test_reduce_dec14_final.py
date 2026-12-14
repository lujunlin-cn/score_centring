"""Rebuild the E/F/G table and challenge the controls with changed in-memory receipts."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import reduce_dec14_final as reduction


class FinalEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = reduction.load()
        cls.records = list(reduction.collect(cls.data))

    def test_paired_ratios_and_coverage(self):
        counts = Counter(item['component'] for item in self.records)
        self.assertEqual(counts, {'full_vocabulary_cache': 12, 'dw_tile': 4, 'embedding_control': 3,
                                  'synthetic_cpu_sgd': 8, 'evaluation_overlap': 4, 'linked_sampling': 30})
        for r in self.records:
            self.assertEqual(r['exact'], 'true')
            self.assertTrue(r['equality_scope'])
            self.assertEqual(r['speedup'], r['baseline_s']/r['candidate_s'])
        self.assertTrue(any(r['speedup'] < 1 for r in self.records))

    def test_cold_cache_and_restored_hit(self):
        rows = [r for r in self.records if r['component'] == 'full_vocabulary_cache']
        for length in (128, 512, 1024):
            trial = [r for r in rows if r['length'] == length]
            self.assertEqual([r['cache_hit'] for r in trial], [False, True, True, True])
            self.assertEqual([r['hits'] for r in trial], [0, 1, 2, 3])
            self.assertEqual({r['cache_bytes'] for r in trial}, {length*2*151936*2})

    def test_changed_measurements_rejected(self):
        cases = [
            ('f', 'logits-0-03', 'restored_reuse.json', ('rows', 0, 0, 0), 1.25),
            ('g', 'logits-0-02', 'initial_first.json', ('detail', 'hits'), 1),
            ('f', 'logits-0-01', 'initial_first.json', ('comparison', 'expected'), '0'*64),
            ('e', 'dw64-01', '64x64_1.json', ('gradient_sha256',), '0'*64),
            ('e', 'dw128-01', '32x128_0.json', ('carry_calls',), 0),
            ('f', 'embed-0-b-02', 'controls.json', ('arm',), 'A'),
            ('e', 'cpusgd-01', '1.7B.json', ('verified', 'optimizer', 'param_groups', 0, 'lr'), .1),
            ('g', 'packdiag-1-01', '1_concurrent.json', ('evaluations', 0, 'trace', 'rewards', 0), 0),
            ('g', 'packdiag-1-02', '0_serial.json', ('diagnostic', 'trajectories', 1, 'local_energy_ht'), 0),
            ('e', 'link-1-train-01', 'pass_2_copy.json', ('trace', 'outcomes', 0, 'q_sha256'), '0'*64),
            ('e', 'link-1-eval-01', 'pass_1_stream.json', ('detail', 'd2h_bytes'), 0),
        ]
        for key, label, name, path, changed in cases:
            with self.subTest(run=label, file=name):
                run = 'probes/gsc14-'+label
                copied = dict(self.data)
                copied[key] = dict(self.data[key])
                copied[key][run] = deepcopy(self.data[key][run])
                item = copied[key][run][name]
                for element in path[:-1]:
                    item = item[element]
                self.assertNotEqual(item[path[-1]], changed)
                item[path[-1]] = changed
                with self.assertRaises(ValueError):
                    list(reduction.collect(copied))

    def test_csv_rebuild_and_exclusive_write(self):
        with TemporaryDirectory() as temp:
            first, second = Path(temp)/'first.csv', Path(temp)/'second.csv'
            reduction.write_csv(self.records, first)
            reduction.write_csv(reduction.collect(self.data), second)
            self.assertEqual(first.read_bytes(), second.read_bytes())
            with self.assertRaises(FileExistsError):
                reduction.write_csv([], first)
            self.assertEqual(first.read_bytes(), second.read_bytes())


if __name__ == '__main__':
    unittest.main()
