import unittest

import diag17


class AdapterTests(unittest.TestCase):
    def test_rejects_unknown_score_method(self):
        with self.assertRaises(ValueError):
            diag17.accumulate_method(None, [], [], {"rewards": [0] * 8}, [], "tail-substitute", {})

    def test_method_labels(self):
        self.assertEqual(diag17.METHODS[0], "L0")
        self.assertEqual(len(diag17.RANDOM_METHODS), 4)
        self.assertEqual(diag17.PARAMETERS, 1720574976)


if __name__ == "__main__":
    unittest.main()
