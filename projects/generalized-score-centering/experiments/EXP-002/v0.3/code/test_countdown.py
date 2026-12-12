import unittest

from countdown import score, witness


class TestCountdown(unittest.TestCase):
    def test_fraction_and_unary(self):
        self.assertEqual(score('8/(3-8/3)', [8, 8, 3, 3], 24), (1, 'correct'))
        self.assertEqual(score(' -(2-5) * (+4+6) ', [2, 4, 5, 6], 30), (1, 'correct'))
        self.assertEqual(score('1/3*3', [1, 3, 3], 1), (1, 'correct'))

    def test_reject(self):
        for expression in ('<answer>2+2</answer>', '2+2=4', '2**2', '2//2', 'x',
                           'pow(2,2)', '2.0+2', '2+2 # answer', '2+2\n4', '```2+2```', '4'):
            self.assertEqual(score(expression, [2, 2], 4)[0], -1, expression)
        self.assertEqual(score('1/(2-2)', [1, 2, 2], 1), (-1, 'division_by_zero'))
        self.assertEqual(score('1/3', [1, 3], 0), (-1, 'value'))
        self.assertEqual(score('2+2', [2, 2], 4, invalid_token=True), (-1, 'invalid_token'))

    def test_solver(self):
        for numbers, target in [([8, 8, 3, 3], 24), ([10, 30, 10, 56, 55], 119),
                                ([100, 1, 1, 2, 2, 1], 100), ([1, 1, 1, 1], 0)]:
            self.assertEqual(score(witness(numbers, target), numbers, target), (1, 'correct'))
        self.assertIsNone(witness([1, 1, 1, 1], 999))


if __name__ == '__main__':
    unittest.main()
