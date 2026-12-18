"""An exact winner probability identifies a binary table in one draw."""
from fractions import Fraction
import json


def estimate(action, disclosed_mass):
    # Scores of the two actions are 0 and 1.
    return disclosed_mass if action == 1 else 1 - disclosed_mass


def check():
    cases = []
    for i in range(1, 11):
        masses = (Fraction(i, 11), Fraction(11-i, 11))
        target = sum(action * prob for action, prob in enumerate(masses))
        predictions = [estimate(action, prob) for action, prob in enumerate(masses)]
        risk = sum(prob * (pred - target)**2 for prob, pred in zip(masses, predictions))
        raw_risk = sum(prob * (a - target)**2 for a, prob in enumerate(masses))
        if risk != 0 or raw_risk <= 0:
            raise AssertionError((masses, predictions))
        cases.append(dict(q0=str(masses[0]), exact_risk=str(risk), mc_risk=str(raw_risk)))
    return dict(cases=cases, scope="Exact real disclosure, outside the countable-mode premise.")


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
