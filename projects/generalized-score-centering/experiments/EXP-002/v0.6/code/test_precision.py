import math
import unittest

from precision import precision, sensitivity


class Planning(unittest.TestCase):
    def test_influence_and_positions(self):
        groups = [[dict(full_energy=2, reward=1, cross_energy_ht=v,
                        positions=[dict(local_energy=2-v, ht_weight=1)])] for v in (0., 1., 2.)]
        result = sensitivity(groups)
        self.assertEqual(result['primary']['delta'], .5)
        self.assertEqual(result['primary']['cluster_sd'], .5)
        self.assertEqual(result['primary']['groups_for_precision'], math.ceil(19.6**2))
        self.assertEqual(result['ht_stratum_terms'], [-.5, 0, 0, 0])
        self.assertEqual([x['delta'] for x in result['leave_one_group_out']], [.75, .5, .25])
        self.assertFalse(precision(groups[:1])['estimable'])
        self.assertFalse(precision(groups[:1]*4)['estimable'])
