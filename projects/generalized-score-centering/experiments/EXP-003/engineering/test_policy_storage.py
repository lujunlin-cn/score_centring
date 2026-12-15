"""Storage budget regressions, with an independent simulation of checkpoint retention."""
from itertools import combinations
import unittest

from policy_storage import GB, Policy, disk_plan


class StorageTests(unittest.TestCase):
    def test_decimal_units_and_boundary(self):
        self.assertEqual(GB, 1_000_000_000)
        plan = disk_plan('14B', 1000)
        pair = 2 * 4 * 14_768_307_200
        required = 6 * (pair + pair // 100) + 2 * 14_768_307_200 + 180 * GB
        self.assertEqual(plan['min_free_bytes'], required)
        self.assertTrue(disk_plan('14B', plan['min_free_gb'])['fits'])
        self.assertFalse(disk_plan('14B', (required - 1) / GB)['fits'])

    def test_14b_offload_is_required_at_one_terabyte(self):
        with_offload = disk_plan('14B', 1000)
        without_offload = disk_plan('14B', 1000, archive_between_seeds=False)
        self.assertEqual(with_offload['schedule'], 'sequential')
        self.assertEqual(with_offload['ranks_per_arm'], 6)
        self.assertEqual(with_offload['peak_pairs'], 6)
        self.assertTrue(with_offload['fits'])
        self.assertEqual(without_offload['peak_pairs'], 10)
        self.assertFalse(without_offload['fits'])
        self.assertEqual(with_offload['windows_weights_gb'], 708.879)
        self.assertEqual(disk_plan('14B', 1000, ranks=8), {**with_offload, 'ranks_per_arm': 8})

    def test_custom_schedule_uses_the_execution_policy(self):
        steps = list(range(8, 65, 8))
        plan = disk_plan('14B', 1000, milestones=steps, ranks=8)
        self.assertEqual(plan['milestones'], steps)
        self.assertEqual(plan['ranks_per_arm'], 8)
        self.assertEqual(plan['peak_pairs'], 12)
        self.assertFalse(plan['fits'])
        self.assertEqual(plan['windows_weights_gb'], round(3 * 8 * 8 * 14_768_307_200 / GB, 3))

    def test_three_parallel_seeds(self):
        plan = disk_plan('1.7B', 1000)
        self.assertEqual(plan['schedule'], 'concurrent')
        self.assertEqual(plan['peak_pairs'], 15)
        self.assertEqual(plan['ranks_per_arm'], 1)
        self.assertEqual(plan, disk_plan('1.7B', 1000, archive_between_seeds=False))

    def test_intermediate_and_adjacent_milestones(self):
        for size in range(1, 8):
            for pins in combinations(range(1, 8), size):
                held = set()
                peak = 0
                for step in range(1, pins[-1] + 1):
                    held.add(step)
                    peak = max(peak, len(held))
                    held.intersection_update({*pins, step, step - 1})
                for model, offload, expected in [('1.7B', False, 3 * peak), ('14B', True, peak + 2),
                                                  ('14B', False, peak + 2 * len(held))]:
                    plan = disk_plan(model, 1000, milestones=pins, archive_between_seeds=offload)
                    self.assertEqual(plan['peak_pairs'], expected, (model, offload, pins))

    def test_reject_unarchivable_ids_and_invalid_plans(self):
        for name in ('CON', 'aux', 'prN', 'NUL', 'lpt1', 'COM9', 'com0', '..', 'd:'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Policy.for_model('14B', name, 0, '0' * 64)
        Policy.for_model('14B', 'connection', 0, '0' * 64)
        for kwargs in ({'ranks': 0}, {'ranks': True}, {'milestones': []}, {'milestones': [2, 1]},
                       {'milestones': [1, 1]}, {'milestones': [1, 1000000]}, {'archive_between_seeds': 'no'}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                disk_plan('14B', 1000, **kwargs)
        for value in (-1, True, float('inf'), float('nan')):
            with self.assertRaises(ValueError):
                disk_plan('1.7B', value)


if __name__ == '__main__':
    unittest.main()
