"""The exact-q binary interface has zero residual risk.

This is a protocol counterexample, not a model experiment. It rejects any
unconditional Bernoulli sample-mean lower bound for an interface that reveals
the exact probability of the observed label.
"""
from fractions import Fraction as F


def estimate(observed_label, observed_probability):
    # Target is mu = q_1 * 0 + q_2 * 1.
    if observed_label == 0:
        return 1 - observed_probability
    return observed_probability


def main():
    for theta in [F(1, 10), F(1, 3), F(1, 2), F(7, 10), F(9, 10)]:
        for label, probability in ((0, theta), (1, 1 - theta)):
            estimate_value = estimate(label, probability)
            target = 1 - theta
            assert estimate_value == target
    print({"cases": 10, "mse": "0", "status": "PASS"})


if __name__ == "__main__":
    main()
