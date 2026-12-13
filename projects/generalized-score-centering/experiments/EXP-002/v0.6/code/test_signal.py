import unittest
from unittest.mock import patch
from training import check_update, rollout
from interfaces import advantages
from analysis_metrics import estimate


class Signals(unittest.TestCase):
    def test_streak_across_checkpoint(self):
        streak = 0
        for correct in (0, 8, 64):
            streak = check_update(correct, 0, streak)
        self.assertEqual(streak, 3)
        with self.assertRaises(RuntimeError):
            check_update(0, 0, streak)
        self.assertEqual(check_update(1, 1, streak), 0)
        self.assertEqual(check_update(31, 8, 0), 0)
        with self.assertRaises(ValueError):
            check_update(1, 0, 0)

    def test_binary(self):
        rewards = [0, 0, 0, 0, 0, 0, 0, 1]
        outcomes = [dict(reward=r, q_sha256='a'*64, tokens=[25, 151645]) for r in rewards]
        parts = object()
        with patch('training.generate', return_value=(outcomes, parts, [17], 0.)):
            trace, replay = rollout(None, None, None, dict(semantic_id='test'), [8], 8, 3, 'training')
        self.assertIs(replay, parts)
        self.assertEqual(trace['advantages'], [-.25]*7+[1.75])
        self.assertEqual(trace['rewards'], rewards)
        self.assertEqual(trace['valid_tokens'], 16)
        with self.assertRaises(ValueError):
            advantages([-1]+[1]*7)

    def test_confirmed_width_and_evaluation(self):
        outcomes = [dict(reward=0, q_sha256='a'*64, tokens=[151645]) for _ in range(8)]
        sample = (outcomes, [], [1, 2, 3, 4], 0.)
        with patch('training.generate', return_value=sample) as eager, \
                patch('training.generate_behavior', return_value=sample) as graph:
            for purpose in ('training', 'diagnostic', 'evaluation'):
                rollout(None, None, None, dict(semantic_id='test'), [8], 2, 3, purpose)
            self.assertEqual([call.kwargs['purpose'] for call in graph.call_args_list], ['training', 'diagnostic'])
            self.assertEqual([call.kwargs['purpose'] for call in eager.call_args_list], ['evaluation'])

    def test_energy(self):
        rows = [[dict(reward=0, local_energy_ht=3., full_energy=1., cross_energy_ht=-2.),
                 dict(reward=1, local_energy_ht=1., full_energy=3., cross_energy_ht=2.)]]
        result = estimate(rows, rows, [[0.]], [0], [0])
        self.assertEqual(result['baseline_local'], .25)
        self.assertEqual(result['baseline_full'], .75)
        self.assertEqual(result['reward_weighted_cross'], .5)
