"""Exact finite checks for identification.md. Run with python -B identification.py."""

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, factorial, pi, prod, sin
from pathlib import Path


N = 6
V = 151_936


def compositions(total, size):
    for cuts in combinations(range(1, total), size - 1):
        edges = (0, *cuts, total)
        yield tuple(b - a for a, b in zip(edges, edges[1:]))


def observed_law(q):
    """Conditional positive counts, in residual units X = (K - 1) / r."""
    r = N - len(q)
    raw = {}
    for counts in compositions(N, len(q)):
        x = tuple(F(k - 1, r) for k in counts)
        raw[x] = prod(F(p) ** k / factorial(k) for p, k in zip(q, counts))
    total = sum(raw.values())
    return {x: mass / total for x, mass in raw.items()}


def moments(law):
    d = len(next(iter(law)))
    assert sum(law.values()) == 1 and min(law.values()) >= 0
    mean = [sum(mass * x[i] for x, mass in law.items()) for i in range(d)]
    covariance = [[sum(mass * (x[i] - mean[i]) * (x[j] - mean[j])
                       for x, mass in law.items()) for j in range(d)] for i in range(d)]
    return mean, covariance


def check_psd(upper, lower, factor=F(1), strict=False):
    """Remove the constant direction, then check rational Schur pivots."""
    d = len(upper)
    indices = range(d)
    diff = [[factor * upper[i][j] - lower[i][j] for j in indices] for i in indices]
    assert all(sum(row) == 0 for row in diff)
    for k in range(d - 1):
        pivot = diff[k][k]
        assert pivot >= 0 and (not strict or pivot > 0)
        if not pivot:
            assert not any(diff[k][k:])
            continue
        for i in range(k + 1, d):
            for j in range(k + 1, d):
                diff[i][j] -= diff[i][k] * diff[k][j] / pivot


def edge(d, i, j, t):
    x = [F(0)] * d
    x[i], x[j] = 1 - t, t
    return tuple(x)


def verify_transfers(q, uniform):
    d, r = len(q), N - len(q)
    law = observed_law(q)
    mean, cov = moments(law)
    categorical = [[p * ((i == j) - z) for j, z in enumerate(mean)]
                   for i, p in enumerate(mean)]
    check_psd(categorical, cov)
    check_psd(cov, categorical, F(r))
    vertices = [tuple(F(i == j) for j in range(d)) for i in range(d)]
    packets = defaultdict(F, {(x, x): w for x, w in law.items()})

    def move(x, y, mass):
        assert mass >= 0
        packets[x, x] -= mass
        packets[x, y] += mass

    if not uniform:
        flow = min(law[x] for x in vertices)
        for i in range(d):
            move(vertices[i], edge(d, i, (i + 1) % d, F(1, 2)), flow)
        gain = F(0)
    elif r == 1:
        for i, j in product(range(d), repeat=2):
            if i != j:
                move(vertices[i], edge(d, i, j, F(1, 2)), mean[i] * mean[j])
        gain = F(1, 2)
    else:
        a, c = F(1, r), F(r + 1, 2)
        threshold = a / 8
        epsilon = a * threshold / (2 * c * (d - 1))
        gain = a * epsilon / (4 * d ** (r - 1))
        for left, right in combinations(range(d), 2):
            i, j = sorted((left, right), key=lambda k: -q[k])
            ij, ji = edge(d, i, j, a), edge(d, j, i, a)
            b = law[ij]
            assert b == c * law[vertices[i]] * q[j] / q[i]
            move(ij, edge(d, i, j, a - epsilon), b)
            first = b
            if r >= 3:
                move(ji, edge(d, j, i, a - epsilon), law[ji])
                if F(q[j], q[i]) < threshold:
                    first -= law[ji]
                else:
                    move(vertices[j], ji, epsilon * law[ji] / a)
            move(vertices[i], ij, epsilon * first / a)

    decoded = defaultdict(F)
    recovered = defaultdict(F)
    for (x, y), weight in packets.items():
        assert weight >= 0 and sum(y) == 1 and min(y) >= 0
        decoded[y] += weight
        recovered[x] += weight
    assert recovered == law
    new_mean, new_cov = moments(decoded)
    assert mean == new_mean
    check_psd(cov, new_cov, 1 - gain, strict=not uniform)
    return {packet for packet, weight in packets.items() if weight}, gain


def certify_grid(levels, delta):
    assert levels[0] == 0 and levels[-1] == 1
    for a, b in zip(levels, levels[1:]):
        assert a < b
        vertex = (a + b - delta) / (2 * (1 - delta))
        t = min(b, max(a, vertex))
        assert (t - a) * (b - t) <= delta * t * (1 - t)


def blended_codes(archived):
    # Floating point only selects integer grid candidates. Every bound is rational.
    choices = [(94, 10, [10, 9, 7, 5]), (95, 26, [16, 14, 12, 8]),
               (96, 49, [row["intervals"] for row in archived["rows"]])]
    results = []
    for bits, weight, intervals in choices:
        states = V + comb(V, N)
        for d, m in enumerate(intervals, 2):
            r = N - d
            if bits == 96:
                grid = archived["rows"][d - 2]["grid_numerators_over_2_to_24"]
            else:
                grid = [round(2**24 * sin(pi * j / (2 * m))**2) for j in range(m + 1)]
            assert len(grid) == m + 1
            delta = F(9_999_999, 10_000_000 * weight * r)
            certify_grid([F(x, 2**24) for x in grid], delta)
            assert (1 + weight**2 * r * delta) / (1 + weight)**2 < F(1, 1 + weight)
            states += comb(V, d) * comb(N - 1, d - 1) * sum(m**j for j in range(d))
        assert (states - 1).bit_length() == bits
        results.append(dict(bits=bits, weight=weight, intervals=intervals,
                            states=states, residual_below=str(F(1, 1 + weight))))
    assert results[-1]["states"] == archived["code_states"]
    return results


def capacity():
    notes = Path(__file__).resolve().parents[4] / "literature_notes/restricted-recovery"
    old = json.loads((notes / "relative_quantization.json").read_text(encoding="utf-8"))
    base = comb(V + N - 1, N)
    totals = {
        "histograms": base,
        "full_positive_global": base + V - 1 + (V + N - 4) // (N - 2),
        "all_faces_global": base + 2 * comb(V, 2),
        "pointwise_conditional": base,
        "uniform_conditional": base,
        "iid23": V + comb(V, N),
        "dyadic": V + comb(V, N),
    }
    rows = []
    for row in old["rows"]:
        d, intervals = row["support_size"], row["intervals"]
        h, r = comb(N - 1, d - 1), N - d
        delta = F(row["relative_bound"]) / r
        levels = [F(x, 2**24) for x in row["grid_numerators_over_2_to_24"]]
        assert len(levels) == intervals + 1
        certify_grid(levels, delta)
        blended = (1 + 49**2 * r * delta) / 50**2
        assert blended < F(1, 50)
        uniform_extra = d * (d - 1) + (comb(d, 2) if r == 2 else 0)
        tables = list(compositions(10, d))
        for i in range(d):
            for large in (8 * r, 10**12):
                tables.append(tuple(large if j == i else 1 for j in range(d)))
        for uniform, expected in [(False, h + d), (True, h + uniform_extra)]:
            alphabet = set()
            for q in tables:
                used, gain = verify_transfers(q, uniform)
                alphabet.update(used)
            assert len(alphabet) == expected
        totals["pointwise_conditional"] += comb(V, d) * d
        totals["uniform_conditional"] += comb(V, d) * uniform_extra
        totals["iid23"] += comb(V, d) * h * comb(23 * r + d - 1, d - 1)
        totals["dyadic"] += comb(V, d) * h * sum(intervals**i for i in range(d))
        rows.append(dict(d=d, r=r, tables=len(tables), pointwise=h + d,
                         uniform=h + uniform_extra, uniform_gain=str(gain),
                         blended_bound=str(blended)))
    assert totals["iid23"] == old["iid23_code_states"]
    assert totals["dyadic"] == old["code_states"]
    assert max(totals.values()) <= 2**96
    return dict(rows=rows, totals=totals, blended=blended_codes(old),
                bits={key: (value - 1).bit_length() for key, value in totals.items()})


def binary_share(p):
    t = p * (1 - p)
    return (15 * t - 10 * t**2 + 6 * t**4) / (6 - 9 * t + 2 * t**2)


def gain_for_scores(q, scores):
    by_support = defaultdict(lambda: [F(0), F(0), F(0)])
    for counts in compositions(N + len(q), len(q)):
        k = tuple(x - 1 for x in counts)
        prob = factorial(N) * prod(p**x / factorial(x) for p, x in zip(q, k))
        score = sum(F(x, N) * s for x, s in zip(k, scores))
        support = tuple(i for i, x in enumerate(k) if x)
        sums = by_support[support]
        for j in range(3):
            sums[j] += prob * score**j
    assert sum(row[0] for row in by_support.values()) == 1
    residual = sum(c - b**2 / a for a, b, c in by_support.values())
    total = sum(p * z * (s - t)**2 for (p, s), (z, t) in combinations(zip(q, scores), 2)) / N
    pair = sum(p * z * (s - t)**2 * (p + z)**(N - 2) * binary_share(p / (p + z))
               for (p, s), (z, t) in combinations(zip(q, scores), 2)) / N
    assert 0 <= pair <= residual <= total
    if not total:
        return None
    if len(q) == 2:
        assert pair == residual
    if set(scores) == {0, 1}:
        p = sum(mass * score for mass, score in zip(q, scores))
        assert residual / total <= binary_share(p)
    return F(23, 24) * residual / total


def check_directions():
    lo, hi = 0, 500_000_000_000
    scale = 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if binary_share(F(mid, scale)) < F(6, 115):
            lo = mid
        else:
            hi = mid
    assert binary_share(F(lo, scale)) < F(6, 115) < binary_share(F(hi, scale))
    results = []
    for ticks, scores in [((1, 1), (1, -1)), ((1, 99), (1, -1)), ((1, 999), (1, -1)),
                          ((90, 8, 2), (0, 0, 1)), ((90, 8, 2), (0, 1, 0)),
                          ((90, 8, 2), (1, -1, 0)), ((90, 8, 2), (1, 1, 1))]:
        q = tuple(F(x, sum(ticks)) for x in ticks)
        value = gain_for_scores(q, scores)
        results.append(dict(weights=ticks, scores=scores,
                            gain=str(value) if value is not None else None))
    assert F(results[0]["gain"]) == F(299, 384)
    assert F(results[3]["gain"]) < F(1, 20) < F(results[4]["gain"])
    return dict(root_bracket_numerators=[lo, hi], denominator=scale, examples=results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    print(json.dumps({"capacity": capacity(), "directions": check_directions()}, indent=2))
