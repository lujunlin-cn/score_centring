"""Exact, standard-library checks for EXP-002 v1.4 theory boundaries.

Every numerical certificate in this file is computed from Fraction values.  It
does not inspect model logits or a run directory.  The checks are deliberately
small enough to be independently audited and cover the fixed conditional
channel, finite-message capacity, two-copy risk decomposition, and a finite
probability-grid counterexample.
"""
from __future__ import annotations

import json
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb, factorial
from pathlib import Path

V = 151_936
N = 6
LAYERS = 24


def compositions(total: int, size: int):
    for cuts in combinations(range(1, total), size - 1):
        edges = (0, *cuts, total)
        yield tuple(b - a for a, b in zip(edges, edges[1:]))


def positive_composition_states(draws: int, size: int):
    return tuple(compositions(draws, size))


def layer_weights(q: tuple[F, ...], draws: int = N):
    states = positive_composition_states(draws, len(q))
    raw = {k: F(factorial(draws), 1) * _prod(qi ** ki / factorial(ki)
                                                 for qi, ki in zip(q, k))
           for k in states}
    total = sum(raw.values(), F(0))
    return {k: value / total for k, value in raw.items()}


def _prod(values):
    result = F(1)
    for value in values:
        result *= value
    return result


def convolution(law: dict[tuple[int, ...], F], times: int):
    result = {(0,) * len(next(iter(law))): F(1)}
    for _ in range(times):
        updated: dict[tuple[int, ...], F] = defaultdict(F)
        for left, left_mass in result.items():
            for right, right_mass in law.items():
                updated[tuple(a + b for a, b in zip(left, right))] += left_mass * right_mass
        result = dict(updated)
    return result


def conditional_joint(q: tuple[F, ...], layers: int = LAYERS):
    """Return P(L=l), P(K=k | L=l), with all q dependence removed in the latter."""
    one = layer_weights(q)
    total = convolution(one, layers)
    # First layer K and the remaining layers T are independent conditional on q.
    rest = convolution(one, layers - 1)
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], F] = {}
    for k, pk in one.items():
        for t, pt in rest.items():
            joint[(k, tuple(a + b for a, b in zip(k, t)))] = pk * pt
    by_l: dict[tuple[int, ...], F] = defaultdict(F)
    for (_, l), mass in joint.items():
        by_l[l] += mass
    conditional = {
        (k, l): mass / by_l[l]
        for (k, l), mass in joint.items()
    }
    return by_l, conditional


def check_conditional_channel():
    q1 = tuple(F(x, 6) for x in (1, 2, 3))
    q2 = tuple(F(x, 10) for x in (2, 3, 5))
    by1, cond1 = conditional_joint(q1)
    by2, cond2 = conditional_joint(q2)
    assert set(cond1) == set(cond2)
    assert all(cond1[key] == cond2[key] for key in cond1)
    score = (F(0), F(1), F(2))
    for by_l, conditional in ((by1, cond1), (by2, cond2)):
        for l, probability in by_l.items():
            mean = sum(mass * sum(F(k_i, N) * score[i]
                                   for i, k_i in enumerate(k))
                       for (k, same_l), mass in conditional.items() if same_l == l)
            target = sum(F(l_i, N * LAYERS) * score[i] for i, l_i in enumerate(l))
            assert mean == target
            assert probability > 0
    return {
        "q_independence": True,
        "support_states": len(cond1),
        "layers": LAYERS,
        "conditional_mean": "L/(24*6)",
    }


def covariance(values, probabilities):
    mean = sum(p * x for x, p in zip(values, probabilities, strict=True))
    return sum(p * (x - mean) ** 2 for x, p in zip(values, probabilities, strict=True))


def check_two_copy_risk_identity():
    q = tuple(F(x, 6) for x in (1, 2, 3))
    by_l, conditional = conditional_joint(q)
    score = (F(0), F(1), F(2))
    target = sum(q[i] * score[i] for i in range(3))
    mse_mc = F(0)
    mse_c = F(0)
    cross = F(0)
    for l, p_l in by_l.items():
        c = sum(F(l_i, N * LAYERS) * score[i] for i, l_i in enumerate(l))
        conditional_mc = [(sum(F(k_i, N) * score[i] for i, k_i in enumerate(k)), mass)
                          for (k, same_l), mass in conditional.items() if same_l == l]
        for m, p in conditional_mc:
            mse_mc += p_l * p * (m - target) ** 2
            mse_c += p_l * p * (c - target) ** 2
            cross += p_l * p * (m - c) * (c - target)
    assert cross == 0
    assert mse_mc - mse_c >= 0
    return {
        "target": str(target),
        "mc_mse": str(mse_mc),
        "conditional_mse": str(mse_c),
        "nonnegative_difference": str(mse_mc - mse_c),
        "cross_term": str(cross),
    }


def capacity():
    def states(layers: int, keep_k: bool):
        total = 0
        for d in range(1, N + 1):
            support = comb(V, d)
            k_states = comb(N - 1, d - 1)
            l_states = comb((layers - 1 if keep_k else layers) * (N - d) + d - 1, d - 1)
            total += support * (k_states * l_states if keep_k else l_states)
        return total

    values = {"L_K" if keep_k else "L": states(LAYERS, keep_k)
              for keep_k in (False, True)}
    max_layers = {}
    for name, keep_k in (("max_layers_96_bits_L", False),
                         ("max_layers_96_bits_L_K", True)):
        layers = 1
        while states(layers + 1, keep_k) < 1 << 96:
            layers += 1
        max_layers[name] = layers
    return {
        **values,
        "bits_L": (values["L"] - 1).bit_length(),
        "bits_L_K": (values["L_K"] - 1).bit_length(),
        **max_layers,
    }


def finite_grid_counterexample():
    """A grid-rounded probability can increase MSE despite fewer reported bits."""
    p = F(1, 3)
    quantized = F(3, 8)  # nearest 1/8 grid point
    baseline = p * (1 - p)
    quantized_mse = quantized * (1 - quantized) + (quantized - p) ** 2
    assert quantized_mse > baseline
    # A continuous private threshold has a binary alphabet but an uncountable kernel.
    return {
        "p": str(p),
        "grid": 8,
        "quantized_p": str(quantized),
        "decoder": "Bernoulli(quantized_p)",
        "baseline_one_draw_mse": str(baseline),
        "grid_estimator_mse": str(quantized_mse),
        "mse_increase": str(quantized_mse - baseline),
        "interpretation": "finite alphabet alone does not imply a countable parameter-kernel",
    }


def finite_mode_derivative_certificate():
    """Exact 3-point degree-2 certificate for approximate unbiasedness."""
    points = (F(1, 4), F(1, 2), F(3, 4))
    # Binomial probabilities for K=0,1,2. Matrix rows are parameter points.
    matrix = [[(1 - p) ** 2, 2 * p * (1 - p), p ** 2] for p in points]
    # determinant, checked exactly and nonzero
    determinant = (
        matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
        - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
        + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
    )
    assert determinant != 0
    return {
        "degree": 2,
        "test_points": [str(p) for p in points],
        "determinant": str(determinant),
        "invertible": True,
        "conclusion": "same frozen mode plus exact agreement on three points identifies all three conditional means",
    }


def two_packet_support_counterexample():
    """Cross-support total layers are not sufficient for two independent packets.

    This is deliberately weaker than a claim about existence of a global UMVU
    estimator.  Once supports are random, the support labels themselves carry
    parameter information and cannot be discarded.
    """
    p = F(1, 3)
    # n=3, m=2, binary support. For one packet, condition on a mixed support.
    # The exact unconditional one-packet probabilities are obtained directly
    # by enumerating the two positive-label histograms and endpoint cases.
    def one_packet(x):
        y = 1 - x
        return {
            0: y ** 3,
            2: 3 * x * y ** 3,
            4: 3 * x ** 3 * y,
            6: x ** 3,
        }

    law_p = one_packet(p)
    law_q = one_packet(F(1, 2))
    # For the same total T=4, records (4,0) and (2,2) have different
    # likelihood ratios under different p, so T alone is not sufficient.
    ratio_p = law_p[4] * law_p[0] / law_p[2] ** 2
    ratio_q = law_q[4] * law_q[0] / law_q[2] ** 2
    assert ratio_p == p / (3 * (1 - p) ** 2)
    assert ratio_p != ratio_q
    return {
        "draws": 3,
        "layers_per_packet": 2,
        "probability_p": str(p),
        "probability_q": str(F(1, 2)),
        "records_same_total": [[4, 0], [2, 2]],
        "ratio_at_p": str(ratio_p),
        "ratio_at_q": str(ratio_q),
        "conclusion": "cross-support total layers are not sufficient; this does not by itself prove global nonexistence of a UMVU estimator",
    }


def main():
    output = {
        "status": "PASS",
        "fixed_channel": check_conditional_channel(),
        "two_copy_risk": check_two_copy_risk_identity(),
        "capacity": capacity(),
        "finite_grid_counterexample": finite_grid_counterexample(),
        "finite_mode_derivative": finite_mode_derivative_certificate(),
        "two_packet_support": two_packet_support_counterexample(),
        "scope": {
            "hardware": "not tested",
            "floating_point": "not tested",
            "full_gradient": "linear fixed-map prediction only",
            "1_7B_prediction": "C23 mean MSE <= MC6 mean MSE in expectation when auxiliary streams are independent and the learner map is fixed per row; magnitude is governed by conditional count covariance and Gram geometry, not parameter count",
        },
    }
    path = Path(__file__).with_suffix(".json")
    path.write_text(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
