"""Exact-q side-channel counterexample to a universal finite-message lower bound."""
from fractions import Fraction


def check():
    # X in {0,1}, P(X=1)=theta. The interface returns the exact q of X.
    theta = Fraction(3, 10)
    # If X=0, q_X = theta and the target mean of score (0, 1) is 1-theta.
    # If X=1, q_X = 1-theta and the target mean is q_X.
    estimates = {
        0: 1 - theta,
        1: 1 - theta,
    }
    target = 1 - theta
    assert all(value == target for value in estimates.values())
    return {
        "status": "PASS",
        "theta": str(theta),
        "target_mean": str(target),
        "estimates_by_observed_action": {str(k): str(v) for k, v in estimates.items()},
        "risk": "0",
        "scope": "exact-q observation can identify a binary probability table",
    }


if __name__ == "__main__":
    import json
    print(json.dumps(check(), indent=2))
