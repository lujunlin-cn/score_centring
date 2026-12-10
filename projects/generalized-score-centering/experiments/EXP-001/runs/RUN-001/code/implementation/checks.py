"""Record analytic comparisons before stopping at the first mismatch."""
from fractions import Fraction as Q
from math import isfinite

TOLERANCE = 1e-12


class Mismatch(AssertionError):
    pass


class Evidence:
    def __init__(self, experiment):
        self.experiment = experiment
        self.metrics = []
        self.details = {}

    def equal(self, name, actual, expected):
        if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
            self.equal(name + ".length", len(actual), len(expected))
            for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
                self.equal(f"{name}[{i}]", a, e)
            return
        numeric = isinstance(actual, (int, Q)) and isinstance(expected, (int, Q))
        error = abs(Q(actual) - Q(expected)) if numeric else None
        self.record(name, actual, expected, error, actual == expected, "exact")

    def floating(self, name, actual, exact):
        error = abs(actual - float(exact))
        self.record(name, actual, exact, error, isfinite(error) and error <= TOLERANCE, "float")

    def record(self, name, actual, expected, error, passed, kind):
        self.metrics.append({
            "experiment": self.experiment, "metric": name, "analytic": expected,
            "enumerated": actual, "absolute_error": error, "check": kind,
            "status": "CONFIRMED" if passed else "REFUTED",
        })
        if not passed:
            raise Mismatch(f"{self.experiment} {name}: expected {expected}, got {actual}")

    def gradient_moments(self, name, rows, probabilities, values, expected):
        from .exact import vector_moments

        exact = vector_moments(probabilities, values)
        self.equal(name + ".moments", exact, expected)
        dimensions = range(len(values[0]))
        means = tuple(sum(p * row[j] for p, row in rows) for j in dimensions)
        second = sum(p * sum(v * v for v in row) for p, row in rows)
        variance = sum(p * sum((v - m) ** 2 for v, m in zip(row, means, strict=True)) for p, row in rows)
        for j, value in enumerate(means):
            self.floating(f"{name}.float.mean[{j}]", value, exact[0][j])
        self.floating(name + ".float.second", second, exact[1])
        self.floating(name + ".float.variance", variance, exact[2])
        return exact
