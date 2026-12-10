"""Independent entry point per experiment, in official sequence with unittest -f."""
import unittest

from implementation.baselines import p0, p5a, p5b
from implementation.checks import Evidence, Mismatch
from implementation.linear_cases import p1, p2
from implementation.variance_cases import p3, p4a, p4b, p4c


class ExperimentTests(unittest.TestCase):
    def run_case(self, name, experiment):
        evidence = Evidence(name)
        experiment(evidence)
        self.assertTrue(evidence.metrics)
        self.assertTrue(all(row["status"] == "CONFIRMED" for row in evidence.metrics))

    def test_p0(self):
        self.run_case("P0", p0)

    def test_p1(self):
        self.run_case("P1", p1)

    def test_p2(self):
        self.run_case("P2", p2)

    def test_p3(self):
        self.run_case("P3", p3)

    def test_p4a(self):
        self.run_case("P4a", p4a)

    def test_p4b(self):
        self.run_case("P4b", p4b)

    def test_p4c(self):
        self.run_case("P4c", p4c)

    def test_p5a(self):
        self.run_case("P5a", p5a)

    def test_p5b(self):
        self.run_case("P5b", p5b)


class SmokeTests(unittest.TestCase):
    def test_exact_enumeration(self):
        from implementation.exact import Q, moments, trajectories

        side = {0: Q(1, 3), 1: Q(2, 3)}
        states = tuple(trajectories(side, side))
        self.assertEqual(len(states), 4)
        weights = tuple(p for _, p in states)
        self.assertEqual(sum(weights), Q(1))
        self.assertEqual(moments(weights, tuple(sum(state) for state, _ in states)),
                         (Q(4, 3), Q(20, 9), Q(4, 9)))

    def test_rational_solver(self):
        from implementation.exact import Q, matvec, solve, vector

        a = (vector(1, 1, 0), vector(2, 1, 1))
        solution, kernel = solve(a, vector(3, 4))
        self.assertEqual(matvec(a, solution), (Q(3), Q(4)))
        self.assertEqual(kernel, (vector(-1, 1, 1),))
        self.assertEqual(matvec(a, kernel[0]), vector(0, 0))

    def test_mismatch_preserved(self):
        evidence = Evidence("synthetic")
        with self.assertRaises(Mismatch):
            evidence.equal("probability", 1, 0)
        self.assertEqual(evidence.metrics[0]["status"], "REFUTED")
        self.assertEqual(evidence.metrics[0]["absolute_error"], 1)
