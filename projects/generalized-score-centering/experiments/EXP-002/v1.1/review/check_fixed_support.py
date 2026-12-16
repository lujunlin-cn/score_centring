"""Four realizations with identical fixed atoms, mean, learner gradient and energies."""

import json
from fractions import Fraction as Q
from itertools import combinations_with_replacement, product
from math import factorial, prod


def dot(u, v):
    return sum(x * y for x, y in zip(u, v, strict=True))


def combine(weight, vs):
    return tuple(dot(weight, x) for x in zip(*vs, strict=True))


def counts(k):
    for row in combinations_with_replacement(range(5), k):
        frequencies = [row.count(i) for i in range(5)]
        multiplicity = factorial(k) // prod(factorial(t) for t in frequencies)
        yield row, Q(multiplicity, 5**k)


def verify(k):
    p = [Q(n, 20) for n in (3, 3, 4, 4, 6)]
    q = [Q(1, 5)] * 5
    r = [0, 0, 0, 0, 1]
    f = [5, 2, 5, 2, 18]
    signed = {}
    common = None
    for first, second in product((1, -1), repeat=2):
        x = [(2, 0, first), (1, 0, -first), (0, 2, second), (0, 1, -second), (-3, -3, 0)]
        assert [dot(v, v) for v in x] == f and combine(q, x) == (0, 0, 0)
        p_mean = combine(p, x)
        t1 = combine([mass * (reward - dot(p, r)) for mass, reward in zip(p, r, strict=True)], x)
        mu = combine([mass * reward for mass, reward in zip(q, r, strict=True)], x)
        du, df, mu2, mf, total = [Q(0)] * 5
        for row, prob in counts(k):
            total += prob
            sy = sum(r[t] for t in row)
            sf = sum(f[t] for t in row)
            assert sum(f[t] * r[t] for t in row) == 18 * sy
            u = [(r[t] - Q(sy, k)) / (k - 1) for t in row]
            w = [(r[t] - Q(18 * (sy - r[t]), sf - f[t])) / k for t in row]
            vec = [x[t] for t in row]
            gu = combine(u, vec)
            gf = combine(w, vec)
            du += prob * sum(c * c * f[t] for c, t in zip(u, row, strict=True))
            df += prob * sum(c * c * f[t] for c, t in zip(w, row, strict=True))
            mu2 += prob * dot(gu, gu)
            mf += prob * dot(gf, gf)
        assert total == 1
        invariant = (p_mean, mu, t1, du, df, mu2)
        if common is None:
            common = invariant
        assert common == invariant
        signed[first, second] = (mf - mu2) / mu2
    mixed = sum(i * j * value for (i, j), value in signed.items())
    cross = Q(0)
    for row, prob in counts(k - 2):
        z = sum(f[t] for t in row)
        bc = Q(sum(f[t] * r[t] for t in row), z)
        gap = Q(5, 5 + z) - Q(2, 2 + z)
        cross += prob * bc**2 * gap**2
    predicted = Q(8 * (k - 1), 25 * k) * cross / mu2
    assert mixed == predicted and mixed > 0
    return {
        "K": k,
        "ordered_groups_per_point": 5**k,
        "mu": mu,
        "T1": t1,
        "raw_mean": [-a for a in p_mean],
        "D_U": du,
        "D_F": df,
        "M_U": mu2,
        "g": {str(key): value for key, value in signed.items()},
        "mixed_exact": mixed,
        "mixed_decimal": float(mixed),
    }


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    print(json.dumps([verify(3), verify(8)], indent=2, default=str))
