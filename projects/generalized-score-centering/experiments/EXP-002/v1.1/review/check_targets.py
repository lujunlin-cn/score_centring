"""Exact counterexamples for target-dependent covariance risk. Python 3.11 stdlib."""

import itertools
import json
import math
from fractions import Fraction as Q


def expectation(mass, x):
    return sum(p * a for p, a in zip(mass, x, strict=True))


def moments(mass, reward, score):
    """First and second order variance coefficients for the covariance U-statistic."""
    rbar = expectation(mass, reward)
    sbar = expectation(mass, score)
    r = [x - rbar for x in reward]
    s = [x - sbar for x in score]
    rs = [a * b for a, b in zip(r, s, strict=True)]
    mean = expectation(mass, rs)

    def second(x):
        return expectation(mass, [y * y for y in x])

    return {"mean": mean, "first": second(rs) - mean**2, "remainder": second(r) * second(s) + mean**2}


def ordered_risk_via_counts(k, q, r, score, target):
    """Enumerate every ordered sample via count vectors and multinomial weights."""
    risk, total, cases = Q(0), Q(0), 0
    for seq in itertools.combinations_with_replacement(range(len(q)), k):
        counts = [seq.count(i) for i in range(len(q))]
        factor = math.factorial(k) // math.prod(math.factorial(c) for c in counts)
        prob = factor * math.prod(q[t] for t in seq)
        c = sum(r[t] for t in seq) / k
        estimate = sum((r[t] - c) * score[t] for t in seq) / (k - 1)
        risk += prob * (estimate - target) ** 2
        total += prob
        cases += factor
    assert total == 1 and cases == len(q) ** k
    return risk


def trajectory(first, given_zero, given_one):
    masses, scores = [], []
    for a, b in itertools.product(range(2), repeat=2):
        later = given_one if a else given_zero
        masses.append((first if a else 1 - first) * (later if b else 1 - later))
        scores.append((a - first) + (b - later))
    assert sum(masses) == 1 and expectation(masses, scores) == 0
    return masses, scores


def mse(m, target, k):
    return (m["mean"] - target) ** 2 + m["first"] / k + m["remainder"] / (k * (k - 1))


def check_switch():
    # The learner adds the same scalar parameter to every binary logit.
    q, sc = trajectory(Q(1, 2), Q(1, 4), Q(3, 4))
    p, raw = trajectory(Q(1, 2), Q(3, 4), Q(1, 4))
    r = list(map(Q, (0, 0, 1, 0)))
    target = expectation(p, [x * y for x, y in zip(r, raw, strict=True)])
    a, s = [moments(q, r, v) for v in (raw, sc)]
    targets = {"T1": target, "T2": s["mean"], "raw_mean": a["mean"]}
    comparisons = {}
    for k in (2, 3, 4, 6, 7, 8):
        item = {}
        for name, t in targets.items():
            exact = [ordered_risk_via_counts(k, q, r, v, t) for v in (raw, sc)]
            assert exact == [mse(a, t, k), mse(s, t, k)]
            item[name] = exact[0] - exact[1]
        comparisons[k] = item
    assert comparisons[8] == {"T1": -Q(9, 1024), "T2": Q(7, 1024), "raw_mean": -Q(1, 1024)}
    assert comparisons[3]["T1"] > 0 > comparisons[4]["T1"]
    assert comparisons[6]["raw_mean"] > 0 > comparisons[7]["raw_mean"]
    # Binary oracle, two-step conditional means, and the loss identity.
    pi = expectation(q, r)
    mu = targets["T2"]
    optimum = [mu * (v - pi) / (pi * (1 - pi)) for v in r]
    v = [expectation(q[i : i + 2], r[i : i + 2]) / sum(q[i : i + 2]) for i in (0, 2)]
    first = [mu * (v[i // 2] - pi) / (pi * (1 - pi)) for i in range(4)]
    second = [mu * (r[i] - v[i // 2]) / (pi * (1 - pi)) for i in range(4)]
    assert expectation(q, first) == 0
    assert all(expectation(q[i : i + 2], second[i : i + 2]) == 0 for i in (0, 2))
    assert [x + y for x, y in zip(first, second, strict=True)] == optimum
    optimum_square = expectation(q, [x * x * y for x, y in zip(optimum, r, strict=True)])
    assert optimum_square == mu**2 / pi
    return {
        "q": q,
        "p": p,
        "reward": r,
        "score_raw": raw,
        "score_sc": sc,
        "targets": targets,
        "raw": a,
        "sc": s,
        "mse_raw_minus_sc": comparisons,
        "oracle": optimum,
        "oracle_var": optimum_square - mu**2,
    }


def check_shift():
    """Symmetric signs give E[S|R,F]=0. Shift the vector only, hold its mark fixed."""
    z = list(itertools.product((0, 1), (-1, 1)))
    y = [Q(r) for r, sign in z]
    s = [Q((1 + r) * sign) for r, sign in z]
    f = [v * v for v in s]
    law = [Q(1, 4)] * 4
    assert expectation(law, s) == expectation(law, [u * v for u, v in zip(y, s, strict=True)]) == 0
    values = {}
    for shift in (Q(0), Q(1, 100), Q(-1, 100)):

        def bias(weights, shift=shift):
            total = Q(0)
            for group in itertools.product(range(4), repeat=3):
                for i, index in enumerate(group):
                    peers = [group[j] for j in range(3) if i != j]
                    b = sum(weights[t] * y[t] for t in peers) / sum(weights[t] for t in peers)
                    total += (y[index] - b) * (s[index] + shift) / (3 * 4**3)
            return total

        u = bias([Q(1)] * 4)
        weighted = bias(f)
        updated = bias([(v + shift) ** 2 for v in s])
        assert u == 0 and weighted == -Q(3, 20) * shift
        values[str(shift)] = {"uniform": u, "fixed": weighted, "recomputed": updated}
    return values


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Enable assertions for the exact checks")
    print(json.dumps({"example": check_switch(), "shift": check_shift()}, default=str, indent=2))
