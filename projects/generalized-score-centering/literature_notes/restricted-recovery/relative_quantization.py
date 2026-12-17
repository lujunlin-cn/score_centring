"""Exact arithmetic checks for the relative covariance result, no model data."""
from bisect import bisect_left
from fractions import Fraction as F
from math import comb, factorial, pi, prod, sin
import json


VOCAB = 151_936
N = 6
RANGES = {2: 92, 3: 49, 4: 25, 5: 11}
# Numerator over a million for the relative variance of a scalar grid.
BOUNDS = {2: 292, 3: 1028, 4: 3943, 5: 20254}


def parts(total, size):
    """Strictly positive compositions."""
    if size == 1:
        yield (total,)
        return
    for first in range(1, total - size + 2):
        for rest in parts(total - first, size - 1):
            yield (first,) + rest


def levels(intervals):
    # Only grid selection uses float. The certificate works on the rounded values.
    scale = 1 << 24
    return tuple(F(round(scale * sin(pi * j / (2 * intervals)) ** 2), scale)
                 for j in range(intervals + 1))


def certify(level, delta):
    assert level[0] == 0 and level[-1] == 1
    for a, b in zip(level, level[1:]):
        assert a < b
        # Convex quadratic delta*x*(1-x) - (x-a)*(b-x) on [a, b].
        vertex = (a + b - delta) / (2 * (1 - delta))
        x = min(b, max(a, vertex))
        assert (x - a) * (b - x) <= delta * x * (1 - x)


def states(m, d):
    return sum(m ** j for j in range(d))


def rank(code, m, d):
    if d == 1:
        assert not code
        return 0
    if code == (m,):
        return states(m, d) - 1
    digit = code[0]
    assert 0 <= digit < m
    return digit * states(m, d - 1) + rank(code[1:], m, d - 1)


def unrank(code, m, d):
    if not 0 <= code < states(m, d):
        raise ValueError("index outside block")
    if d == 1:
        return ()
    if code == states(m, d) - 1:
        return (m,)
    digit, remainder = divmod(code, states(m, d - 1))
    return (digit,) + unrank(remainder, m, d - 1)


def decode(code, level, d):
    residual = F(1)
    result = []
    for digit in code:
        value = residual * level[digit]
        result.append(value)
        residual -= value
    if len(result) < d:
        result.append(residual)
    return tuple(result) + (F(0),) * (d - len(result))


def encode_law(p, level):
    """Enumerate the full probability tree, with each ratio from the input."""
    if len(p) == 1:
        yield (), F(1)
        return
    x = p[0] / sum(p)
    j = bisect_left(level, x)
    if level[j] == x:
        options = [(j, F(1))]
    else:
        weight = (x - level[j - 1]) / (level[j] - level[j - 1])
        options = [(j - 1, 1 - weight), (j, weight)]
    for digit, weight in options:
        if digit == len(level) - 1:
            yield (digit,), weight
        else:
            for rest, prob in encode_law(p[1:], level):
                yield (digit,) + rest, weight * prob


def conditional_law(b):
    result = {}
    d = len(b)
    for k in parts(N, d):
        u = tuple(count - 1 for count in k)
        raw = prod(q ** count / factorial(count) for q, count in zip(b, k))
        # Independently integrate the proposed latent multinomial.
        mixture = factorial(N - d) * prod(
            q ** j / (factorial(j) * (j + 1)) for q, j in zip(b, u)
        )
        assert raw * factorial(N - d) == mixture * prod(b)
        result[u] = raw
    total = sum(result.values())
    return [(u, mass / total) for u, mass in result.items()]


def moments(law, d):
    assert sum(w for _, w in law) == 1
    mean = [sum(u[i] * w for u, w in law) for i in range(d)]
    cov = [[sum(w * (u[i] - mean[i]) * (u[j] - mean[j]) for u, w in law)
            for j in range(d)] for i in range(d)]
    return mean, cov


def dominate(large, small, factor):
    """Check factor * large - small by exact Schur reduction with zero pivots."""
    d = len(large)
    diff = [[factor * large[i][j] - small[i][j] for j in range(d)] for i in range(d)]
    for k in range(d):
        pivot = diff[k][k]
        assert pivot >= 0
        if not pivot:
            assert not any(diff[k][k:])
            continue
        for i in range(k + 1, d):
            for j in range(k + 1, d):
                diff[i][j] -= diff[i][k] * diff[k][j] / pivot


def check_case(b, level, delta):
    d = len(b)
    r = N - d
    mu, c = moments(conditional_law(b), d)
    p = [x / r for x in mu]
    v = [[p[i] * ((i == j) - p[j]) for j in range(d)] for i in range(d)]
    dominate(c, v, F(1, r))
    law = []
    for digits, weight in encode_law(p, level):
        symbol = rank(digits, len(level) - 1, d)
        recovered = unrank(symbol, len(level) - 1, d)
        assert recovered == digits
        q = decode(recovered, level, d)
        assert sum(q) == 1 and min(q) >= 0
        law.append((q, weight))
    mean, compressed = moments(law, d)
    assert mean == p
    dominate(v, compressed, delta)
    dominate(c, compressed, delta / r)
    return len(law)


def main():
    fixed = VOCAB + comb(VOCAB, N)
    old = new = fixed
    rows = []
    for d, m in RANGES.items():
        r = N - d
        level = levels(m)
        delta = F(BOUNDS[d], 10**6)
        certify(level, delta)
        assert r * delta < F(1, 24)
        count = states(m, d)
        count_old = comb(23 * r + d - 1, d - 1)
        assert count <= count_old
        for code in range(count):
            assert rank(unrank(code, m, d), m, d) == code
        for bad in (-1, count):
            try:
                unrank(bad, m, d)
            except ValueError:
                continue
            raise AssertionError("invalid symbol accepted")
        multiplier = comb(VOCAB, d) * comb(N - 1, d - 1)
        new += multiplier * count
        old += multiplier * count_old
        examples = {tuple(F(x, 12) for x in raw) for raw in parts(12, d)}
        for i in range(d):
            # One large and d-1 strictly positive tiny probabilities.
            tail = F(1, 10**30)
            examples.add(tuple(1 - (d - 1) * tail if i == j else tail
                               for j in range(d)))
        leaves = sum(check_case(b, level, delta) for b in sorted(examples))
        rows.append({
            "support_size": d, "intervals": m, "states_per_histogram": count,
            "iid23_states_per_histogram": count_old, "distributions": len(examples),
            "probability_tree_leaves": leaves, "relative_bound": str(r * delta),
            "grid_numerators_over_2_to_24": [int(x * 2**24) for x in level],
        })
    assert new < old <= 2**96
    assert old == 76_290_653_325_580_525_805_728_430_208
    print(json.dumps({
        "n": N, "vocab": VOCAB, "code_states": new,
        "iid23_code_states": old, "capacity": 2**96, "rows": rows
    }, indent=2))


if __name__ == "__main__":
    main()
