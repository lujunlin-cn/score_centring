"""Exact proof checks for the finite-support example in identification.md.

The eight actions and two tangent vectors specify an algebraic counterexample.
The calculation has no data, training, sampling or numerical solver dependency.
"""
import json
from fractions import Fraction as Q
from itertools import combinations_with_replacement
from math import comb, factorial, prod

K = 8
PROB = tuple(Q(n, 800) for n in (20, 19, 1, 100, 76, 24, 204, 356))
REWARD = (1, 1, 1, 1, 1, 1, 0, 0)
SCORES = {
    "point_0": (4, 4, -4, 1, -1, -1, 1, -1),
    "point_1": (4, -4, -4, 1, 1, -1, 1, -1),
}


def expectation(values):
    return sum(p * v for p, v in zip(PROB, values, strict=True))


def histograms(size, probabilities):
    """Each unordered tuple represents its full multinomial orbit."""
    total = Q()
    for row in combinations_with_replacement(range(len(probabilities)), size):
        counts = tuple(row.count(i) for i in range(len(probabilities)))
        multiplicity = factorial(size) // prod(factorial(n) for n in counts)
        mass = multiplicity * prod(p**n for p, n in zip(probabilities, counts, strict=True))
        total += mass
        yield counts, mass
    assert total == 1


def direct(scores, size):
    """Compute the two leave-one-out gradients directly for every group."""
    energy = tuple(score**2 for score in scores)
    assert expectation(scores) == 0
    mu = expectation([r * s for r, s in zip(REWARD, scores, strict=True)])
    means = [Q(), Q()]
    diagonals = [Q(), Q()]
    moments = [Q(), Q()]
    difference_sq = Q()
    count = 0
    for counts, mass in histograms(size, PROB):
        count += 1
        gradients = []
        for index, weights in enumerate(((1,) * len(scores), energy)):
            total_weight = sum(n * w for n, w in zip(counts, weights, strict=True))
            total_reward = sum(n * w * r for n, w, r in zip(counts, weights, REWARD, strict=True))
            gradient = diag = Q()
            for i, n in enumerate(counts):
                if n == 0:
                    continue
                baseline = Q(total_reward - weights[i] * REWARD[i], total_weight - weights[i])
                contribution = (REWARD[i] - baseline) * scores[i] / size
                gradient += n * contribution
                diag += n * contribution**2
            gradients.append(gradient)
            means[index] += mass * gradient
            diagonals[index] += mass * diag
            moments[index] += mass * gradient**2
        difference_sq += mass * (gradients[1] - gradients[0])**2
    assert count == comb(size + len(scores) - 1, size)
    assert means == [mu, mu]
    if size == 2:
        assert difference_sq == 0 and moments[0] == moments[1] and diagonals[0] == diagonals[1]
    linear = moments[1] - moments[0] - difference_sq
    return {
        "histograms": count, "ordered_groups": len(PROB)**size,
        "mu": mu, "M_U": moments[0], "M_F": moments[1],
        "D_U": diagonals[0], "D_F": diagonals[1],
        "d": (diagonals[1] - diagonals[0]) / moments[0],
        "g": (moments[1] - moments[0]) / moments[0],
        "mixture_linear": linear / moments[0],
        "mixture_quadratic": difference_sq / moments[0],
    }


def conditional(mu):
    """A separate calculation with three classes and only K-1 or K-2 peers."""
    masses = (sum(PROB[:3]), sum(PROB[3:6]), sum(PROB[6:]))
    assert masses == (Q(1, 20), Q(1, 4), Q(7, 10))
    m = 16 * masses[0] + masses[1] + masses[2]
    oracle = (16 * masses[0] + masses[1]) / m
    delta_d = linear = quadratic = Q()
    for (high, low, fail), prob in histograms(K - 1, masses):
        uniform = Q(high + low, K - 1)
        weighted = Q(16 * high + low, 16 * high + low + fail)
        delta_d += m * prob * ((weighted - oracle)**2 - (uniform - oracle)**2) / K
        linear += 2 * m * prob * (uniform - oracle) * (weighted - uniform) / K
        quadratic += m * prob * (weighted - uniform)**2 / K
    assert delta_d == linear + quadratic
    # a_F(C) = alpha(C) * mu + beta(C) * t.
    aa = ab = bb = mean_a = mean_b = Q()
    for (high, low, fail), prob in histograms(K - 2, masses):
        weight = 16 * high + low + fail
        alpha = Q(1, weight + 1)
        beta = Q(15 * fail, (weight + 1) * (weight + 16))
        aa += prob * alpha**2
        ab += prob * alpha * beta
        bb += prob * beta**2
        mean_a += prob * alpha
        mean_b += prob * beta
    assert bb > 0 and ab >= 0
    mean_reward = masses[0] + masses[1]
    error = m * mean_reward * (1 - mean_reward) + mu**2
    energy_at_mean = (1 - mean_reward)**2 * (16 * masses[0] + masses[1]) + mean_reward**2 * masses[2]
    reference = (energy_at_mean - mu**2) / K + error / (K * (K - 1)) + mu**2
    lower = max(-4 * masses[0], mu - masses[1])
    upper = min(4 * masses[0], mu + masses[1])
    assert lower <= upper and abs(mu) <= masses[2]
    vertex = min(upper, max(lower, -ab * mu / bb))

    def polynomial(t):
        # Coefficients of the normalized excess risk for convex U/F mixing.
        initial = mu / (K - 1)
        mean = mean_a * mu + mean_b * t
        second = aa * mu**2 + 2 * ab * mu * t + bb * t**2
        scale = Q(K - 1, K)
        first = linear + 2 * scale * initial * (mean - initial)
        square = quadratic + scale * (second - 2 * initial * mean + initial**2)
        return first / reference, square / reference

    def effect(t):
        return sum(polynomial(t))

    assert effect(lower) <= effect(upper)
    first, square = polynomial(upper)
    assert first < 0 and square > 0
    mix = min(Q(1), max(Q(), -first / (2 * square)))
    worst = first * mix + square * mix**2
    assert 0 < mix < 1 and worst < 0
    return {
        "mu": mu, "M_U": reference, "d": delta_d / reference,
        "aa": aa, "ab": ab, "bb": bb, "t_min": lower, "t_max": upper,
        "minimizer": vertex, "g_min": effect(vertex), "g_max": effect(upper),
        "worst_linear": first, "worst_quadratic": square,
        "minimax_mixture": mix, "minimax_g": worst,
    }, polynomial


def verify():
    assert sum(PROB) == 1 and min(PROB) > 0
    assert len({tuple(s**2 for s in scores) for scores in SCORES.values()}) == 1
    bounds, polynomial = conditional(Q(19, 100))
    report = {"size": K, "bounds": bounds}
    for label, scores in SCORES.items():
        # Keep q, learner p, T1, T2 and the nonzero q-mean raw score fixed.
        offset = (0, 0, 0, 3, 0, -3, 7, -7)
        learner = [q + Q(change, 800) for q, change in zip(PROB, offset, strict=True)]
        assert min(learner) > 0 and sum(learner) == 1 and tuple(learner) != PROB
        shift = sum(p * s for p, s in zip(learner, scores, strict=True))
        raw = [s - shift for s in scores]
        assert expectation(raw) == Q(-1, 40)
        policy_gradient = sum(p * r * s for p, r, s in zip(learner, REWARD, raw, strict=True))
        assert policy_gradient == bounds["mu"]
        assert tuple(s - expectation(raw) for s in raw) == scores
        direct(scores, 2)
        result = direct(scores, K)
        t = sum(PROB[i] * scores[i] for i in range(3))
        assert bounds["t_min"] <= t <= bounds["t_max"]
        for key in ("mu", "M_U", "d"):
            assert result[key] == bounds[key]
        assert polynomial(t) == (result["mixture_linear"], result["mixture_quadratic"])
        assert result["g"] == sum(polynomial(t))
        assert bounds["g_min"] <= result["g"] <= bounds["g_max"]
        report[label] = dict(result, t=t, mismatched_raw_mean=expectation(raw),
                             mismatched_policy_gradient=policy_gradient)
    first, second = report["point_0"], report["point_1"]
    assert first["D_U"] == second["D_U"] and first["D_F"] == second["D_F"]
    assert first["d"] < 0 and first["g"] > Q(1, 20) and second["g"] < 0
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so exact assertions are active.")
    # Keep exact fractions in the audit record. Decimal renderings are for reading.
    def render(value):
        return {"exact": str(value), "decimal": float(value)}

    print(json.dumps(verify(), indent=2, default=render, allow_nan=False))
