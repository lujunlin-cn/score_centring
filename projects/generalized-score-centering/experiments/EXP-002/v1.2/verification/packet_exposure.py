"""Bound the probability that six IID calls leave variable counts given their support."""
import json
from math import comb, factorial

import numpy as np

from scale_budget import tail_rows


def probability_bounds(head):
    """Elementary symmetric polynomials, avoiding cancellation near point masses."""
    head = head.astype(np.longdouble)
    n = len(head)
    symmetric = np.zeros((n, 7), dtype=np.longdouble)
    symmetric[:, 0] = 1
    for column in head.T:
        symmetric[:, 1:] += column[:, None]*symmetric[:, :-1]
    cap = head[:, -1]
    tail = 1-symmetric[:, 1]
    if (tail < -1e-12).any() or (cap < 0).any():
        raise ValueError("invalid head")
    tail = np.maximum(tail, 0)
    one = np.sum(head**6, axis=1)
    one_upper = one+tail*cap**5
    # Distinct draws in tail have total mass at most tail**k. Subtract the
    # union bound on equal pairs, using sum(q_i**2 in tail) <= cap*tail.
    six_lower = np.zeros(n, dtype=np.longdouble)
    six_upper = six_lower.copy()
    for k in range(7):
        ways = comb(6, k)*factorial(6-k)*symmetric[:, 6-k]
        correction = comb(k, 2)*cap*tail**(k-1) if k >= 2 else 0
        six_lower += ways*np.maximum(0, tail**k-correction)
        six_upper += ways*tail**k
    return np.array([one, one_upper, six_lower, six_upper,
                     np.maximum(0, 1-one_upper-six_upper),
                     np.minimum(1, 1-one-six_lower)], dtype=np.longdouble)


def summarize():
    pairs = tail_rows()
    totals = np.zeros((2, 6), dtype=np.longdouble)
    masses = np.zeros(2, dtype=np.longdouble)
    for head, factors in pairs:
        prob = probability_bounds(head)
        weights = np.stack([np.ones(len(head)), factors**2]).astype(np.longdouble)
        totals += weights@prob.T
        masses += weights.sum(axis=1)
    bounds = totals/masses[:, None]
    if not np.all(bounds[:, ::2] <= bounds[:, 1::2]+1e-14):
        raise ValueError("reversed bounds")
    def report(row):
        return {name:[float(row[i]), float(row[i+1])]
                for name, i in (("one_distinct", 0), ("six_distinct", 2), ("two_to_five", 4))}
    return dict(scope="Hypothetical support probabilities, six IID draws, 45 mixed groups. "
                      "Numerical evaluation of bounds from archived TOP32. No gradient claim.",
                positions=int(masses[0]), uniform=report(bounds[0]),
                coefficient_squared=report(bounds[1]))


if __name__ == "__main__":
    print(json.dumps(summarize(), indent=2, allow_nan=False))
