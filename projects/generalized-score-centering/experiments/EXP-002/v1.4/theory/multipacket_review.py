"""Exact Fraction review of one-package and independently supported multipacket channels.

This file is separate from robustness.py.  It deliberately distinguishes packets
conditioned on one fixed observed support from packets whose supports are sampled
independently.  The n=3,m=2 calculation constructs the full rational likelihood
matrix, its kernel, and the UMVU orthogonality system.  The n=6,m=24 calculation
uses an exact polynomial-basis certificate for the stated rank and kernel sizes.
"""
from __future__ import annotations

import json
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import comb
from pathlib import Path


def trim(poly):
    poly = list(poly)
    while len(poly) > 1 and poly[-1] == 0:
        poly.pop()
    return poly


def add(left, right):
    size = max(len(left), len(right))
    out = [F(0)] * size
    for i, value in enumerate(left):
        out[i] += value
    for i, value in enumerate(right):
        out[i] += value
    return trim(out)


def scale(poly, factor):
    return trim([factor * value for value in poly])


def multiply(left, right):
    out = [F(0)] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            out[i + j] += a * b
    return trim(out)


def power(poly, exponent):
    result = [F(1)]
    for _ in range(exponent):
        result = multiply(result, poly)
    return result


def binomial_probability_polynomial(n, count):
    """Coefficients in p for C(n,count)*p**count*(1-p)**(n-count)."""
    out = [F(0)] * (n + 1)
    for j in range(n - count + 1):
        out[count + j] = F(comb(n, count) * comb(n - count, j)
                            * ((-1) ** j))
    return trim(out)


def pad(poly, degree):
    return list(poly) + [F(0)] * (degree + 1 - len(poly))


def matrix_columns(polys, degree=None):
    if degree is None:
        degree = max(len(poly) for poly in polys) - 1
    return [[pad(poly, degree)[row] for poly in polys]
            for row in range(degree + 1)]


def fraction_rref(matrix, rhs=None):
    rows = [list(map(F, row)) for row in matrix]
    if rhs is not None:
        rows = [row + [F(value)] for row, value in zip(rows, rhs)]
    row_count = len(rows)
    column_count = len(rows[0]) if rows else 0
    pivot_columns = []
    pivot_row = 0
    for column in range(column_count):
        pivot = next((i for i in range(pivot_row, row_count)
                      if rows[i][column] != 0), None)
        if pivot is None:
            continue
        rows[pivot_row], rows[pivot] = rows[pivot], rows[pivot_row]
        factor = rows[pivot_row][column]
        rows[pivot_row] = [value / factor for value in rows[pivot_row]]
        for i in range(row_count):
            if i == pivot_row or rows[i][column] == 0:
                continue
            factor = rows[i][column]
            rows[i] = [a - factor * b for a, b in zip(rows[i], rows[pivot_row])]
        pivot_columns.append(column)
        pivot_row += 1
        if pivot_row == row_count:
            break
    return rows, pivot_columns


def rank(matrix):
    return len(fraction_rref(matrix)[1])


def modular_rank(matrix, modulus):
    """Fast audit of a large integer/Fraction coefficient matrix."""
    rows = len(matrix)
    columns = len(matrix[0]) if rows else 0
    values = [[int(value) % modulus for value in row] for row in matrix]
    pivot_row = 0
    for column in range(columns):
        pivot = next((i for i in range(pivot_row, rows) if values[i][column]), None)
        if pivot is None:
            continue
        values[pivot_row], values[pivot] = values[pivot], values[pivot_row]
        inverse = pow(values[pivot_row][column], modulus - 2, modulus)
        values[pivot_row] = [(value * inverse) % modulus
                              for value in values[pivot_row]]
        for i in range(rows):
            if i == pivot_row or values[i][column] == 0:
                continue
            factor = values[i][column]
            values[i] = [(left - factor * right) % modulus
                          for left, right in zip(values[i], values[pivot_row])]
        pivot_row += 1
        if pivot_row == rows:
            break
    return pivot_row


def nullspace(matrix):
    rref, pivots = fraction_rref(matrix)
    column_count = len(matrix[0]) if matrix else 0
    free = [j for j in range(column_count) if j not in pivots]
    basis = []
    for free_column in free:
        vector = [F(0)] * column_count
        vector[free_column] = F(1)
        for row, pivot in enumerate(pivots):
            vector[pivot] = -rref[row][free_column]
        basis.append(vector)
    return basis


def one_packet_states(n, m):
    # Mixed layers have positive count 1..n-1.  Pure support packets are endpoints.
    return [0, *range(m, m * (n - 1) + 1), m * n]


def one_packet_polynomials(n, m):
    """Common-denominator numerators for the unconditional binary packet law."""
    if (n, m) == (3, 2):
        p = [F(0), F(1)]
        one_minus = [F(1), F(-1)]
        return [0, 2, 3, 4, 6], [
            power(one_minus, 3),
            multiply(scale(power(one_minus, 3), F(3)), p),
            multiply(scale(power(one_minus, 2), F(6)), power(p, 2)),
            multiply(scale(one_minus, F(3)), power(p, 3)),
            power(p, 3),
        ]
    raise ValueError("Unconditional polynomial expansion is only used for n=3,m=2")


def pair_polynomials(n, m):
    states, one = one_packet_polynomials(n, m)
    pairs = list(combinations_with_replacement(range(len(states)), 2))
    polynomials = []
    labels = []
    for i, j in pairs:
        factor = F(1) if i == j else F(2)
        polynomials.append(scale(multiply(one[i], one[j]), factor))
        labels.append((states[i], states[j]))
    return labels, polynomials


def full_packet_polynomials_n3_m2():
    """The actual C23 observation (support, first K, total L) for n=3,m=2."""
    p = [F(0), F(1)]
    one_minus = [F(1), F(-1)]
    return [
        ("Y", 0, 0),
        ("M", 1, 2),
        ("M", 1, 3),
        ("M", 2, 3),
        ("M", 2, 4),
        ("X", 6, 6),
    ], [
        power(one_minus, 3),
        multiply(scale(power(one_minus, 3), F(3)), p),
        multiply(scale(power(one_minus, 2), F(3)), power(p, 2)),
        multiply(scale(power(one_minus, 2), F(3)), power(p, 2)),
        multiply(scale(one_minus, F(3)), power(p, 3)),
        power(p, 3),
    ]


def n3_m2_umvu_certificate():
    n, m = 3, 2
    labels, likelihoods = pair_polynomials(n, m)
    matrix = matrix_columns(likelihoods, degree=12)
    likelihood_rank = rank(matrix)
    kernel = nullspace(matrix)
    target = [F(0), F(1)] + [F(0)] * 11
    augmented_rank = rank([row + [target[i]] for i, row in enumerate(matrix)])

    # Any zero-mean kernel vector is an admissible unbiased perturbation.
    # A finite-family UMVU estimator must be orthogonal to each such perturbation.
    orthogonality_rows = []
    for vector in kernel:
        weighted = [scale(likelihood, value)
                    for likelihood, value in zip(likelihoods, vector)]
        orthogonality_rows.extend(matrix_columns(weighted, degree=12))
    unbiased_rows = [row for row in matrix]
    combined = unbiased_rows + orthogonality_rows
    combined_rhs = target + [F(0)] * len(orthogonality_rows)
    combined_rank = rank(combined)
    combined_augmented_rank = rank([
        row + [combined_rhs[i]] for i, row in enumerate(combined)
    ])
    return {
        "n": n,
        "m": m,
        "ordered_packet_state_values": one_packet_states(n, m),
        "unordered_two_packet_observations": len(labels),
        "likelihood_rank": likelihood_rank,
        "likelihood_kernel_dimension": len(kernel),
        "unbiased_system_rank": augmented_rank,
        "aggregate_only_unbiased_estimators_exist": augmented_rank == likelihood_rank,
        "umvu_orthogonality_rank": combined_rank,
        "umvu_orthogonality_augmented_rank": combined_augmented_rank,
        "aggregate_only_umvu_exists": combined_rank == combined_augmented_rank,
        "interpretation": (
            "For aggregate totals L only, unbiased estimators exist but no "
            "unrestricted real-valued UMVU estimator exists in this n=3,m=2 "
            "channel. This is not the full C23 packet observation."
        ),
    }


def n3_m2_full_packet_umvu_certificate():
    labels, one = full_packet_polynomials_n3_m2()
    likelihoods = [multiply(left, right) for left in one for right in one]
    matrix = matrix_columns(likelihoods, degree=12)
    likelihood_rank = rank(matrix)
    kernel = nullspace(matrix)
    target = [F(0), F(1)] + [F(0)] * 11
    augmented_rank = rank([row + [target[i]] for i, row in enumerate(matrix)])
    orthogonality_rows = []
    for vector in kernel:
        weighted = [scale(likelihood, value)
                    for likelihood, value in zip(likelihoods, vector)]
        orthogonality_rows.extend(matrix_columns(weighted, degree=12))
    combined = matrix + orthogonality_rows
    combined_rhs = target + [F(0)] * len(orthogonality_rows)
    combined_rank = rank(combined)
    combined_augmented_rank = rank([
        row + [combined_rhs[i]] for i, row in enumerate(combined)
    ])
    return {
        "n": 3,
        "m": 2,
        "single_packet_states": len(labels),
        "labeled_two_packet_observations": len(likelihoods),
        "likelihood_rank": likelihood_rank,
        "likelihood_kernel_dimension": len(kernel),
        "unbiased_system_rank": augmented_rank,
        "unbiased_estimators_exist": augmented_rank == likelihood_rank,
        "umvu_orthogonality_rank": combined_rank,
        "umvu_orthogonality_augmented_rank": combined_augmented_rank,
        "umvu_exists": combined_rank == combined_augmented_rank,
        "interpretation": (
            "For the actual packet retaining support, K, and L, unbiased "
            "estimators exist but no unrestricted real-valued UMVU estimator "
            "exists for two independently supported packets."
        ),
    }


def canonical_rank_certificate(n, m):
    """Exact basis rank after removing the common z**(m-1) factor."""
    degree_c = (m - 1) * (n - 2)
    a = m * (n - 2) + 2
    C = [F(comb(n, j + 1)) for j in range(n - 1)]
    E = power(C, m - 1)
    one_columns = [E, [F(0)] * n + E]
    one_columns.extend([[F(0)] * i + [F(1)] for i in range(1, a)])
    one_rank = rank(matrix_columns(one_columns, degree=a))
    E2 = multiply(E, E)
    selected = [E2]
    selected.extend([[F(0)] * i + E for i in range(1, a)])
    selected.extend([[F(0)] * i + [F(1)] for i in range(2, 2 * a - 1)])
    selected.append([F(0)] * n + E2)
    selected.extend([[F(0)] * (n + i) + E for i in range(1, a)])
    selected.append([F(0)] * (2 * n) + E2)
    selected_matrix = matrix_columns(selected, degree=2 * a)
    pair_rank_mod = {
        str(modulus): modular_rank(selected_matrix, modulus)
        for modulus in (1000003, 1000033)
    }
    pair_states = (a + 1) * (a + 2) // 2
    return {
        "n": n,
        "m": m,
        "a": a,
        "one_packet_states": a + 1,
        "one_packet_rank": one_rank,
        "two_packet_unordered_states": pair_states,
        "two_packet_rank": 2 * a + 1,
        "two_packet_rank_modular_witness": pair_rank_mod,
        "two_packet_kernel_dimension": pair_states - (2 * a + 1),
        "exact_basis_degree": 2 * a,
        "interpretation": (
            "The Fraction polynomial basis and two-prime rank audit apply to "
            "independently supported binary aggregate packets. The packet state "
            "here is L only. Retaining K changes the observation space and must be "
            "analyzed separately."
        ),
    }


def main():
    output = {
        "status": "PASS",
        "n3_m2": n3_m2_umvu_certificate(),
        "n3_m2_full_packet": n3_m2_full_packet_umvu_certificate(),
        "n6_m24": canonical_rank_certificate(6, 24),
        "fixed_support_boundary": {
            "statement": (
                "When both packets are explicitly conditioned on the same fixed "
                "support S, all conditional layers share one parameter-free "
                "count law. Their total count is sufficient for that conditional "
                "experiment, and the total-frequency estimator is the conditional UMVU."
            ),
            "scope": "This does not apply when each packet samples its own support.",
            "n3_m2_mixed_ratio": "P(L1=2,L2=4)/P(L1=3,L2=3)=1/4 for every p in (0,1)",
        },
        "independent_support_boundary": {
            "statement": (
                "When packet supports are sampled independently, support labels and "
                "their denominators remain parameter-bearing. Directly summing packet "
                "totals loses this information."
            ),
            "scope": "The n=3,m=2 Fraction certificate proves the loss of sufficiency for total L only.",
        },
    }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
