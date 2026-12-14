"""Small CPU checks for the engineering width/trajectory comparison."""
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'code'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_width_variation as probe
from policy import probabilities


def pair(a, b):
    return {arm: {'first': torch.tensor(v[:2], dtype=torch.float32),
                  'last': torch.tensor(v[2:], dtype=torch.float32)} for arm, v in [('A', a), ('B', b)]}


class WidthVariation(unittest.TestCase):
    def test_fixed_pair_with_inclusive_eos_mask_and_no_rng(self):
        ids = torch.tensor([[[7], [1]], [[1], [2]], [[1], [7]]])
        weights = torch.full((3, 2, 8), .125)
        parts = [(ids, weights, [1, 3])] * 4
        tokens, q, factors = probe.select(parts, 2)
        self.assertTrue(torch.equal(q, weights[:2]))
        self.assertTrue(torch.equal(tokens, ids[:2]))
        self.assertEqual(factors.tolist(), [[1., -1.], [0., -1.]])
        self.assertEqual(len(probe.select(parts, 1024)[0]), 3)
        with self.assertRaises(ValueError):
            probe.select(parts[:3], 2)
        weights.requires_grad_(True)
        with self.assertRaises(ValueError):
            probe.select(parts, 2)

    def test_longest_uses_valid_lengths_and_frozen_ties(self):
        rows = [dict(index=i, pair=j, lengths=[1024 if i else 257, 500 if j == 2 else 10])
                for i in range(3) for j in range(4)]
        self.assertEqual(probe.longest(rows), rows[6])
        self.assertEqual(probe.longest(rows, index=0), rows[2])
        self.assertEqual(probe.longest(rows, index=2), rows[10])
        tokens = torch.zeros(1024, 2, 1, dtype=torch.long)
        q = torch.full((1024, 2, 2), .5)
        parts = [(tokens+j, q, [1024, 10+j]) for j in range(4)]
        ids, _, mask = probe.select(parts, 1024, pair=3)
        self.assertTrue((ids == 3).all())
        self.assertEqual(mask.abs().sum(0).tolist(), [1024, 13])
        with self.assertRaises(ValueError):
            probe.select(parts, 1024, pair=4)

    def test_seven_all_uses_all_dx_families_and_restores_controls(self):
        import wide_replay
        from probe_triton_projection import SEVEN
        from input_shapes import PROJECTIONS
        original = wide_replay.ORDERED, wide_replay.INPUT_TILES
        with patch.object(wide_replay, 'wide_replay', return_value=nullcontext()) as enter:
            with probe.layout('learner', 'seven_all') as block:
                self.assertEqual(block, 128)
                self.assertEqual(wide_replay.ORDERED, SEVEN)
                self.assertEqual(wide_replay.INPUT_TILES, {key: 4 for key in PROJECTIONS})
                self.assertEqual(wide_replay.INPUT_TILES['lm_head'], 4)
            enter.assert_called_once_with('learner', large=False, cap='all', cap_width=32)
            with probe.layout('learner', '32') as block:
                self.assertEqual(block, 32)
                self.assertEqual((wide_replay.ORDERED, wide_replay.INPUT_TILES), original)
        self.assertEqual((wide_replay.ORDERED, wide_replay.INPUT_TILES), original)

    def test_short_schedules_are_repeats_and_full_schedules_differ(self):
        for length in (128, 256, 257, 512, 1024):
            wide, small = (probe.schedule(length, k) for k in probe.BLOCKS)
            self.assertEqual(wide['spans'] == small['spans'], length <= 256)
            self.assertEqual(wide['intervals'], small['intervals'])
            self.assertEqual(len(wide['intervals']), 8)
            self.assertEqual(wide['actual_max'], math.ceil(length/8))
            self.assertLessEqual(small['actual_max'], 32)

    def test_full_coordinate_metrics_and_differential_cancellation(self):
        base = pair([3., 4., 0.], [0., 4., 3.])
        trial = pair([3., 4., 1.], [0., 4., 4.])
        with patch.object(probe, 'CHUNK', 1):
            result, tensors = probe.comparison(base, trial)
        self.assertEqual(result['elements'], 3)
        self.assertEqual(result['tensors'], 2)
        self.assertEqual(result['A']['reference_l2'], 5.)
        self.assertAlmostEqual(result['A']['rel_l2'], .2)
        self.assertAlmostEqual(result['A']['scale'], math.sqrt(26.)/5.)
        self.assertAlmostEqual(result['A']['cosine'], 5./math.sqrt(26.))
        self.assertAlmostEqual(result['A']['orthogonal_fraction'], .2)
        self.assertEqual(result['A']['error_reference_cosine'], 0.)
        self.assertEqual(result['error_cosine_A_B'], 1.)
        self.assertEqual(result['A_minus_B']['delta_l2'], 0.)
        self.assertEqual(tensors['last']['A']['delta_l2'], 1.)
        self.assertFalse(result['A']['within_original_limit'])
        json.dumps((result, tensors), allow_nan=False)

    def test_identical_arms_and_opposite_errors_have_undefined_relative_contrast(self):
        base = pair([1., 0., 0.], [1., 0., 0.])
        first = pair([1., .015625, 0.], [1., -.015625, 0.])
        second = pair([1., -.015625, 0.], [1., .015625, 0.])
        result, _ = probe.comparison(base, first)
        self.assertTrue(result['A']['within_original_limit'])
        self.assertIsNone(result['A_minus_B']['rel_l2'])
        self.assertEqual(result['differential_error_over_A'], .03125)
        self.assertEqual(result['error_cosine_A_B'], -1.)
        self.assertEqual(probe.compare_errors(first, second, base)['A']['error_cosine'], -1.)
        same, _ = probe.comparison(base, base)
        self.assertIsNone(same['error_cosine_A_B'])
        json.dumps(same, allow_nan=False)

    def test_reject_missing_tensor_dtype_and_nonfinite_gradients(self):
        base = pair([3., 2., 1.], [0., 4., 1.])
        for changed in (None, torch.tensor([1.], dtype=torch.float64), torch.tensor([float('nan')])):
            candidate = pair([3., 2., 1.], [0., 4., 1.])
            if changed is None:
                del candidate['B']['last']
            else:
                candidate['B']['last'] = changed
            with self.assertRaises(ValueError):
                probe.comparison(base, candidate)

    def test_one_ulp_q_change_and_missing_positions_abort(self):
        logits = torch.tensor([[[1., -2.], [3., 4.]], [[5., -6.], [-3., 4.]]])
        q = torch.stack([probabilities(row) for row in logits])
        probe.check_q([(0, logits)], q)
        with self.assertRaises(ValueError):
            probe.check_q([(0, logits[:1])], q)
        q[1, 1, 0] = torch.nextafter(q[1, 1, 0], torch.tensor(1.))
        with self.assertRaises(RuntimeError):
            probe.check_q([(0, logits)], q)


if __name__ == '__main__':
    unittest.main()
