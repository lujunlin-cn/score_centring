"""Exact binary checks for the two independent-support packet theorem."""
import json
import sys
from fractions import Fraction as F
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "v1.4" / "theory"))
from multipacket_review import add, matrix_columns, multiply, pad, power, rank, scale


def packet_numerators(n, m):
    """P(K,L) in odds coordinates, over (1+z)^n R. The support follows from K."""
    mixed = [F(comb(n, k)) for k in range(1, n)]
    rest = power(mixed, m - 1)
    normalizer = scale(rest, F(1, rest[0]))
    states = {(0, 0): normalizer, (n, m * n): [F(0)] * n + normalizer}
    for k, first_weight in enumerate(mixed, 1):
        for extra, rest_weight in enumerate(rest):
            total = k + m - 1 + extra
            weight = first_weight * rest_weight / rest[0]
            states[k, total] = [F(0)] * (k + extra) + [weight]
    summed = [F(0)]
    for poly in states.values():
        summed = add(summed, poly)
    denominator = multiply(power([F(1), F(1)], n), normalizer)
    assert summed == denominator
    return states, denominator


def verify_middle(states, n, m):
    """Check that actual nonzero likelihood coefficients force one middle value."""
    low = states[0, 0]
    high = states[n, n * m]
    mixed = {}
    for (k, total), poly in states.items():
        if 0 < k < n:
            assert poly[-1] > 0 and not any(poly[:-1])
            mixed[total] = poly
    powers = {len(x) + len(y) - 2 for x in mixed.values() for y in mixed.values()}
    spans = [multiply(low, high)]
    for total, poly in mixed.items():
        if total != m:
            spans.append(multiply(low, poly))
        if total != m * (n - 1):
            spans.append(multiply(high, poly))
    blocks = [{i for i, value in enumerate(poly) if value} for poly in spans]
    connected = set()
    for block in sorted(blocks, key=min):
        assert block <= powers
        assert not connected or connected.intersection(block)
        connected.update(block)
    assert connected == powers
    return len(powers)


def pooled_witness(states, n, m):
    """Two records share both pooled K and pooled L, but their odds ratio changes."""
    numerator = multiply(states[2, 2 * m], states[0, 0])
    denominator = power(states[1, m], 2)

    def ratio(z):
        def evaluate(poly):
            return sum(c * z**i for i, c in enumerate(poly))
        return evaluate(numerator) / evaluate(denominator)

    change = ratio(F(1, 2)) / ratio(F(1))
    expected = (((1 + F(1, 2))**n - 1 - F(1, 2)**n) / (2**n - 2))**(m - 1)
    assert change == expected and change != 1
    return str(change)


def certificate(n, m):
    states, denom = packet_numerators(n, m)
    middle_powers = verify_middle(states, n, m)
    low, high = states[0, 0], states[n, n * m]
    edge = [
        power(low, 2),
        scale(multiply(low, states[1, m]), 2),
        scale(multiply(high, states[n - 1, m * (n - 1)]), 2),
        power(high, 2),
    ]
    middle = power(denom, 2)
    for poly in edge:
        middle = add(middle, scale(poly, -1))
    assert all(c >= 0 for c in middle)
    target = [F(0)] + multiply(power([F(1), F(1)], 2 * n - 1), power(low, 2))
    restricted_rank = rank(matrix_columns(edge + [middle]))
    augmented_rank = rank(matrix_columns(edge + [middle, target]))
    assert augmented_rank == restricted_rank + 1
    predicted = scale(middle, F(1, 2))
    for poly, value in zip(edge, (0, F(1, 2*n), 1 - F(1, 2*n), 1), strict=True):
        predicted = add(predicted, scale(poly, value))
    residual = pad(add(predicted, scale(target, -1)), len(target) - 1)
    assert residual[:2] == [0, 0] and residual == [-c for c in reversed(residual)]
    assert residual[2] == F((n-2)*(2*n-1) + (m-1)*(n-1)**2, 2) > 0
    result = dict(draws=n, layers=m, full_packet_states=len(states),
                  ordered_pair_states=len(states)**2, middle_monomials=middle_powers,
                  restricted_rank=restricted_rank, augmented_rank=augmented_rank,
                  bias_quadratic_coefficient=str(residual[2]))
    if (n, m) == (6, 24):
        result["pooled_likelihood_ratio_change"] = pooled_witness(states, n, m)
    return result


if __name__ == "__main__":
    print(json.dumps([certificate(3, 2), certificate(6, 24)], indent=2))
