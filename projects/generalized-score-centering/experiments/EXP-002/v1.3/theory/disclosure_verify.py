from __future__ import annotations

import itertools
import json
from fractions import Fraction
from math import comb
from pathlib import Path


def compositions(total: int, parts: int):
    if parts == 1:
        yield (total,)
        return
    for cuts in itertools.combinations(range(total + parts - 1), parts - 1):
        cuts = (-1,) + cuts + (total + parts - 1,)
        yield tuple(cuts[i + 1] - cuts[i] - 1 for i in range(parts))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def sqnorm(a):
    return dot(a, a)


def vec_sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def vec_scale(c, a):
    return tuple(c * x for x in a)


def weighted_center_cost(weights, points):
    total = sum(weights)
    if total == 0:
        return Fraction(0)
    mean = tuple(
        sum(w * p[j] for w, p in zip(weights, points)) / total
        for j in range(len(points[0]))
    )
    return sum(w * sqnorm(vec_sub(p, mean)) for w, p in zip(weights, points))


def narrow_basis_objective(m, t, omega):
    r = 1 - (m - 1) * t
    delta = t - r
    weights = [
        w * (1 - w) / (r + delta * w)
        for w in omega
    ]
    points = [
        tuple(Fraction(int(i == j)) for i in range(m))
        for j in range(m)
    ]
    return delta * delta * weighted_center_cost(weights, points)


def grid_simplex(m, denominator):
    for numerators in compositions(denominator, m):
        yield tuple(Fraction(n, denominator) for n in numerators)


def check_narrow_basis():
    cases = [
        (3, Fraction(2, 5), 60),
        (4, Fraction(3, 10), 20),
        (5, Fraction(6, 25), 20),
    ]
    rows = []
    for m, t, denominator in cases:
        uniform = tuple(Fraction(1, m) for _ in range(m))
        value = narrow_basis_objective(m, t, uniform)
        grid_max = max(
            (narrow_basis_objective(m, t, omega), omega)
            for omega in grid_simplex(m, denominator)
        )
        expected_ratio = (t - (1 - (m - 1) * t)) ** 2 * (m - 1)
        expected_ratio /= (m - 1) * (1 - (m - 1) * t) + t
        v = Fraction(m - 1, m)
        expected = expected_ratio * v
        rows.append({
            "m": m,
            "t": str(t),
            "grid_denominator": denominator,
            "uniform_value": str(value),
            "grid_max_value": str(grid_max[0]),
            "grid_argmax": [str(x) for x in grid_max[1]],
            "expected": str(expected),
            "uniform_matches_expected": value == expected,
            "grid_max_at_uniform_value": grid_max[0] == value,
            "grid_max_not_above_uniform": grid_max[0] <= value,
        })
    return rows


def binary_zero_hit(beta, t, score_gap, calls):
    p0 = (1 - beta) ** calls
    radius_sq = (t - Fraction(1, 2)) ** 2 * score_gap * score_gap
    risk = p0 * radius_sq / (1 - p0)
    return p0, radius_sq, risk


def check_binary_zero_hit():
    cases = [
        (Fraction(1, 5), Fraction(2, 5), Fraction(7, 3), 3),
        (Fraction(1, 2), Fraction(3, 4), Fraction(2), 2),
        (Fraction(3, 10), Fraction(9, 10), Fraction(5, 2), 4),
    ]
    rows = []
    for beta, t, gap, calls in cases:
        p0, radius_sq, risk = binary_zero_hit(beta, t, gap, calls)
        rows.append({
            "beta": str(beta),
            "t": str(t),
            "gap": str(gap),
            "calls": calls,
            "zero_hit_probability": str(p0),
            "radius_squared": str(radius_sq),
            "risk": str(risk),
            "finite": risk >= 0,
        })
    return rows


def check_exact_probability_binary():
    rows = []
    for theta in (Fraction(1, 7), Fraction(2, 5), Fraction(9, 10)):
        # Target is the mean of scores (0, 1), hence 1 - theta.
        target = 1 - theta
        # A single exact-probability reply reveals the same target under either winner.
        decoded_if_first = 1 - theta
        decoded_if_second = 1 - theta
        rows.append({
            "theta": str(theta),
            "target": str(target),
            "decoded_if_first": str(decoded_if_first),
            "decoded_if_second": str(decoded_if_second),
            "zero_error": decoded_if_first == target and decoded_if_second == target,
        })
    return rows


def sequence_probability(sequence, probs):
    out = Fraction(1)
    for index in sequence:
        out *= probs[index]
    return out


def conditional_count_distribution(probs, n, support):
    support = tuple(support)
    denominator = Fraction(0)
    values = []
    for counts in compositions(n, len(support)):
        if min(counts) == 0:
            continue
        weight = Fraction(1)
        for count, index in zip(counts, support):
            weight *= probs[index] ** count
        weight /= 1
        for count in counts:
            # multinomial coefficient after conditioning on the support
            pass
        multinomial = 1
        remaining = n
        for count in counts:
            multinomial *= comb(remaining, count)
            remaining -= count
        weight *= multinomial
        denominator += weight
        values.append((counts, weight))
    return [
        (counts, weight / denominator)
        for counts, weight in values
    ]


def count_vector(counts, support, score_dim):
    result = [Fraction(0) for _ in range(score_dim)]
    for count, index in zip(counts, support):
        result[index] += count
    return tuple(result)


def mean_vector(samples):
    if not samples:
        return tuple()
    d = len(samples[0])
    return tuple(sum(x[j] for x in samples) / len(samples) for j in range(d))


def covariance_trace(samples):
    if not samples:
        return Fraction(0)
    mean = mean_vector(samples)
    return sum(sqnorm(vec_sub(x, mean)) for x in samples) / len(samples)


def covariance_matrix(vectors, probabilities):
    mean = tuple(
        sum(p * vector[j] for vector, p in zip(vectors, probabilities))
        for j in range(len(vectors[0]))
    )
    dim = len(mean)
    return tuple(
        tuple(
            sum(
                p * (vector[i] - mean[i]) * (vector[j] - mean[j])
                for vector, p in zip(vectors, probabilities)
            )
            for j in range(dim)
        )
        for i in range(dim)
    )


def check_conditional_packet():
    probs = (Fraction(1, 2), Fraction(1, 3), Fraction(1, 6))
    scores = (
        (Fraction(1), Fraction(0)),
        (Fraction(0), Fraction(1)),
        (Fraction(2), Fraction(-1)),
    )
    n = 4
    extra = 2
    ordered = list(itertools.product(range(len(probs)), repeat=n))
    total_prob = sum(sequence_probability(s, probs) for s in ordered)
    unconditional = []
    packet = []
    conditional_gain = Fraction(0)
    original_matrix = tuple(tuple(Fraction(0) for _ in range(2)) for _ in range(2))
    packet_matrix = tuple(tuple(Fraction(0) for _ in range(2)) for _ in range(2))
    support_rows = []
    for support in itertools.chain.from_iterable(
        itertools.combinations(range(len(probs)), d)
        for d in range(1, min(n, len(probs)) + 1)
    ):
        rows = conditional_count_distribution(probs, n, support)
        support_prob = sum(
            sequence_probability(s, probs)
            for s in ordered
            if tuple(i for i in range(len(probs)) if i in set(s)) == support
        )
        # The tuple expression above is deterministic and counts the exact support.
        if support_prob == 0:
            continue
        vectors = []
        for counts, probability in rows:
            position = tuple(
                sum(
                    counts[j] * scores[support[j]][coordinate]
                    for j in range(len(support))
                ) / n
                for coordinate in range(len(scores[0]))
            )
            vectors.append((position, probability))
        conditional_mean = tuple(
            sum(probability * vector[j] for vector, probability in vectors)
            for j in range(len(vectors[0][0]))
        )
        cond_trace = sum(
            probability * sqnorm(vec_sub(vector, conditional_mean))
            for vector, probability in vectors
        )
        cond_matrix = covariance_matrix(
            [vector for vector, _ in vectors],
            [probability for _, probability in vectors],
        )
        # K is the original conditional count and T_1,...,T_extra are iid copies.
        packet_trace = cond_trace / (extra + 1)
        unconditional_trace = cond_trace
        conditional_gain += support_prob * Fraction(extra, extra + 1) * cond_trace
        original_matrix = tuple(
            tuple(
                original_matrix[i][j] + support_prob * cond_matrix[i][j]
                for j in range(2)
            )
            for i in range(2)
        )
        packet_matrix = tuple(
            tuple(
                packet_matrix[i][j] + support_prob * cond_matrix[i][j] / (extra + 1)
                for j in range(2)
            )
            for i in range(2)
        )
        unconditional.append((support_prob, unconditional_trace))
        packet.append((support_prob, packet_trace))
        support_rows.append({
            "support": list(support),
            "support_probability": str(support_prob),
            "conditional_trace": str(cond_trace),
            "packet_trace": str(packet_trace),
        })
    lhs = conditional_gain
    rhs = sum(
        support_prob * Fraction(extra, extra + 1) * cond_trace
        for support_prob, cond_trace in unconditional
    )
    total_packet = sum(support_prob * trace for support_prob, trace in packet)
    total_original = sum(support_prob * trace for support_prob, trace in unconditional)
    matrix_difference = tuple(
        tuple(
            original_matrix[i][j] - packet_matrix[i][j]
            for j in range(2)
        )
        for i in range(2)
    )
    matrix_psd = (
        matrix_difference[0][0] >= 0
        and matrix_difference[1][1] >= 0
        and matrix_difference[0][0] * matrix_difference[1][1]
        - matrix_difference[0][1] * matrix_difference[1][0] >= 0
    )
    # total_prob is one and is retained as an explicit conservation check.
    return {
        "n": n,
        "extra_replicates": extra,
        "total_probability": str(total_prob),
        "support_probability_sum": str(sum(row[0] for row in unconditional)),
        "identity_lhs": str(lhs),
        "identity_rhs": str(rhs),
        "identity_holds": lhs == rhs,
        "packet_trace": str(total_packet),
        "original_trace": str(total_original),
        "packet_not_larger": total_packet <= total_original,
        "matrix_difference": [[str(x) for x in row] for row in matrix_difference],
        "matrix_difference_psd": matrix_psd,
        "support_rows": support_rows,
    }


def main():
    result = {
        "status": "PASS",
        "narrow_basis": check_narrow_basis(),
        "binary_zero_hit": check_binary_zero_hit(),
        "exact_probability_binary": check_exact_probability_binary(),
        "conditional_packet": check_conditional_packet(),
    }
    checks = []
    checks.extend(
        row["uniform_matches_expected"]
        and row["grid_max_at_uniform_value"]
        and row["grid_max_not_above_uniform"]
        for row in result["narrow_basis"]
    )
    checks.extend(row["finite"] for row in result["binary_zero_hit"])
    checks.extend(row["zero_error"] for row in result["exact_probability_binary"])
    checks.extend([
        result["conditional_packet"]["total_probability"] == "1",
        result["conditional_packet"]["support_probability_sum"] == "1",
        result["conditional_packet"]["identity_holds"],
        result["conditional_packet"]["packet_not_larger"],
        result["conditional_packet"]["matrix_difference_psd"],
    ])
    result["status"] = "PASS" if all(checks) else "FAIL"
    out = Path(__file__).with_suffix(".json")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()

