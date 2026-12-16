"""Exact finite-group checks and certificates for energy_only.md."""

import json
from fractions import Fraction as Q
from itertools import product

from check_identification import conditional, histograms


def full_group(size, masses, rewards, energies, means):
    """Condition on every class label, then group equal count vectors."""
    assert sum(masses) == 1 and min(masses) > 0
    assert sum(p * s for p, s in zip(masses, means, strict=True)) == 0
    variances = [f - s**2 for f, s in zip(energies, means, strict=True)]
    assert min(variances) >= 0
    mu = sum(p * r * s for p, r, s in zip(masses, rewards, means, strict=True))
    reference = linear = quadratic = Q()
    uniform_mean = change_mean = Q()
    for counts, probability in histograms(size, masses):
        correct = sum(n * r for n, r in zip(counts, rewards, strict=True))
        weight = sum(n * f for n, f in zip(counts, energies, strict=True))
        weighted = sum(n * f * r for n, f, r in zip(counts, energies, rewards, strict=True))
        base = change = base_var = cross = change_var = Q()
        for j, count in enumerate(counts):
            if not count:
                continue
            reward, energy = rewards[j], energies[j]
            uniform = Q(correct - reward, size - 1)
            fitted = Q(weighted - energy * reward, weight - energy)
            left = (reward - uniform) / size
            diff = (uniform - fitted) / size
            base += count * left * means[j]
            change += count * diff * means[j]
            base_var += count * left**2 * variances[j]
            cross += count * left * diff * variances[j]
            change_var += count * diff**2 * variances[j]
        uniform_mean += probability * base
        change_mean += probability * change
        reference += probability * (base**2 + base_var)
        linear += 2 * probability * (base * change + cross)
        quadratic += probability * (change**2 + change_var)
    assert uniform_mean == mu and change_mean == 0
    return reference, linear, quadratic


def binary_law(size, success, high):
    """Two atoms (1, high), (0, 1). Return D, Delta, psi, kappa."""
    n = size - 1
    failure = 1 - success
    mean_energy = success * high + failure
    target = success * high / mean_energy
    diagonal = success * failure * (high * failure + success + mean_energy / n) / size
    delta = Q()
    for (yes, no), prob in histograms(n, (success, failure)):
        uniform = Q(yes, n)
        fitted = Q(high * yes, high * yes + no)
        delta += mean_energy * prob * ((fitted - target) ** 2 - (uniform - target) ** 2) / size
    psi = -Q(1, size * n)
    for (yes, no), prob in histograms(n - 1, (success, failure)):
        weight = high * yes + no
        fitted = Q(high * yes, weight)
        alpha = (1 - fitted) * high / (weight + high) + fitted / (weight + 1)
        psi += Q(n, size) * prob * alpha**2
    return diagonal, delta, psi, Q(n * n + 1, size * n)


def solve_unique(rows):
    """Solve the augmented square system exactly, or defer a singular face."""
    for k in range(len(rows)):
        pivot = next((i for i in range(k, len(rows)) if rows[i][k]), None)
        if pivot is None:
            return None
        rows[pivot], rows[k] = rows[k], rows[pivot]
        rows[k] = [entry / rows[k][k] for entry in rows[k]]
        for i, row in enumerate(rows):
            if i != k and row[k]:
                rows[i] = [x - row[k] * y for x, y in zip(row, rows[k], strict=True)]
    return [row[-1] for row in rows]


def quadratic_range(matrix, caps):
    """Extrema of x'Mx under sum(x)=0 and |x_j|<=caps_j, by face enumeration."""
    indices = range(len(caps))
    candidates = []
    for signs in product((-1, 0, 1), repeat=len(caps)):
        x = [caps[i] * signs[i] for i in indices]
        free = [i for i in indices if not signs[i]]
        if free:
            # On the face, (Mx)_j has the same value for all free j.
            rows = []
            for i in free:
                fixed_part = sum(matrix[i][j] * x[j] for j in indices)
                rows.append([matrix[i][j] for j in free] + [Q(-1), -fixed_part])
            rows.append([Q(1)] * len(free) + [Q(0), -sum(x)])
            solution = solve_unique(rows)
            if solution is None:
                continue
            for i, value in zip(free, solution[:-1], strict=True):
                x[i] = value
        if sum(x) or any(abs(x[j]) > caps[j] for j in indices):
            continue
        candidates.append(sum(x[i] * matrix[i][j] * x[j] for i in indices for j in indices))
    return min(candidates), max(candidates)


def sign_examples():
    results = {}
    for success, expected in (
        (Q(1, 4), (Q(1, 25), Q(483, 4475))),
        (Q(1, 2), (Q(-3, 25), Q(-27, 625))),
    ):
        diagonal, delta, psi, kappa = binary_law(3, success, 4)
        caps = (2 * success, 1 - success)
        for endpoint, value in enumerate(expected):
            matrix = [[psi - value * kappa, Q()], [Q(), Q()]]
            assert delta - value * diagonal + quadratic_range(matrix, caps)[endpoint] == 0
        results[str(success)] = expected
    # The all-zero tangent quadratic is singular on the relative interior.
    assert quadratic_range([[Q(0)] * 3 for _ in range(3)], (Q(1),) * 3) == (0, 0)
    return results


def fixed_actions(size, q, p, score_rows):
    """Verify the common probabilities, raw score moments and both baselines."""
    assert min(q + p) > 0 and sum(q) == sum(p) == 1
    energies = tuple(s**2 for s in score_rows[0])
    rewards = tuple(int(f == 4) for f in energies)
    assert set(energies) == {1, 4}
    success = sum(v * r for v, r in zip(q, rewards, strict=True))
    diagonal, delta, psi, kappa = binary_law(size, success, 4)
    assert psi * diagonal > kappa * delta
    max_mu = min(2 * success, 1 - success)

    def effect(mu):
        return (delta + psi * mu**2) / (diagonal + kappa * mu**2)

    results = []
    for scores in score_rows:
        assert tuple(s**2 for s in scores) == energies
        shift = sum(v * s for v, s in zip(p, scores, strict=True))
        raw = [s - shift for s in scores]
        raw_mean = sum(v * x for v, x in zip(q, raw, strict=True))
        assert raw_mean == -shift
        t1 = sum(v * r * x for v, r, x in zip(p, rewards, raw, strict=True))
        t2 = sum(v * r * (x - raw_mean) for v, r, x in zip(q, rewards, raw, strict=True))
        base, linear, quadratic = full_group(size, q, rewards, energies, scores)
        assert base == diagonal + kappa * t2**2
        assert (linear + quadratic) / base == effect(t2)
        results.append({"raw_mean": raw_mean, "T1": t1, "T2": t2, "g": effect(t2)})
    assert results[0]["g"] < 0 < results[1]["g"]
    return {
        "D": diagonal,
        "Delta": delta,
        "psi": psi,
        "kappa": kappa,
        "eta_max": max_mu,
        "g_min": effect(0),
        "g_max": effect(max_mu),
        "points": results,
    }


def decreasing_root(function, low, high):
    """Return a rational enclosure. The analytic derivatives are in the note."""
    assert function(low) > 0 > function(high)
    while high - low > Q(1, 10**15):
        mid = (low + high) / 2
        if function(mid) > 0:
            low = mid
        else:
            high = mid
    assert function(low) > 0 >= function(high)
    return low, high


def three_atoms():
    high, low, fail = Q(1, 20), Q(1, 4), Q(7, 10)
    cap_high, cap_low = 4 * high, low
    limit = min(cap_high + cap_low, fail)
    kappa = Q(25, 28)
    bounds, _ = conditional(Q(0))
    diagonal = bounds["M_U"]
    delta = bounds["d"] * diagonal
    a = Q(7, 8) * bounds["aa"] - Q(1, 56)
    b = Q(7, 8) * bounds["ab"]
    c = Q(7, 8) * bounds["bb"]
    total = a + 2 * b + c
    assert diagonal == Q(63, 800) and a < 0 < b and c > 0

    def upper_gap(value):
        return delta - value * diagonal + cap_high**2 * (c + b**2 / (kappa * value - a))

    def lower_gap(value):
        return delta - value * diagonal + cap_low**2 * (c - (b + c) ** 2 / (total - kappa * value))

    upper = decreasing_root(upper_gap, Q(6, 100), Q(7, 100))
    lower = decreasing_root(lower_gap, -Q(2, 100), -Q(1, 100))
    assert kappa * upper[0] > a and total > kappa * lower[1]
    assert c - (b + c) ** 2 / (total - kappa * lower[0]) < 0
    high_eta = tuple(cap_high * b / (kappa * v - a) for v in reversed(upper))
    low_eta = tuple(cap_low * (b + c) / (total - kappa * v) for v in lower)
    for eta in high_eta:
        assert 0 < eta < limit and abs(eta - cap_high) < cap_low
    for eta in low_eta:
        assert 0 < eta < limit and abs(eta - cap_low) < cap_high

    # A second certificate uses the three original coordinates (t, eta-t, -eta).
    # On the zero-sum plane the quadratic is c*x0^2-2*b*x0*x2+(a-kappa*v)*x2^2.
    for endpoint, enclosure in enumerate((lower, upper)):
        signs = []
        for value in enclosure:
            matrix = [[c, Q(), -b], [Q(), Q(), Q()], [-b, Q(), a - kappa * value]]
            bounds_at_value = quadratic_range(matrix, (cap_high, cap_low, fail))
            signs.append(delta - value * diagonal + bounds_at_value[endpoint])
        assert signs[0] > 0 >= signs[1]

    def mixture(eta, t):
        means = (t / high, (eta - t) / low, -eta / fail)
        base, linear, square = full_group(8, (high, low, fail), (1, 1, 0), (16, 1, 1), means)
        assert base == diagonal + kappa * eta**2
        assert linear + square == delta + a * eta**2 + 2 * b * eta * t + c * t**2
        _, polynomial = conditional(eta)
        assert polynomial(t) == (linear / base, square / base)
        return base, linear, square

    # A feasible witness inside each certified enclosure brackets its optimum.
    eta = sum(low_eta) / 2
    base, linear, square = mixture(eta, eta - cap_low)
    assert lower[0] <= (linear + square) / base <= lower[1]
    eta = sum(high_eta) / 2
    base, linear, square = mixture(eta, cap_high)
    assert upper[0] <= (linear + square) / base <= upper[1]

    # At fixed eta the upper threshold has t=cap_high for every lambda.
    assert cap_high <= cap_low and limit == cap_high + cap_low
    samples = [mixture(eta, cap_high) for eta in (Q(0), limit / 2, limit)]
    base, linear, square = samples[-1]
    assert linear < 0 < square
    best = -linear / (2 * square)
    assert 0 < best < 2 * best < 1
    worst = -(linear**2) / (4 * square * base)
    certificates = []
    for weight, target in ((best, worst), (2 * best, Q(0))):
        # target*B - N_weight = (limit-eta)*an affine function.
        gaps = [target * ref - weight * first - weight**2 * second for ref, first, second in samples]
        assert gaps[2] == 0
        left = gaps[0] / limit
        right = 4 * gaps[1] / limit - left
        assert min(left, right) > 0
        certificates.append({"lambda": weight, "target": target, "left": left, "right": right})
    return {
        "D": diagonal,
        "Delta": delta,
        "a": a,
        "b": b,
        "c": c,
        "kappa": kappa,
        "g_min_interval": lower,
        "g_max_interval": upper,
        "eta_at_min_interval": low_eta,
        "eta_at_max_interval": high_eta,
        "minimax_lambda": best,
        "minimax_g": worst,
        "strict_upper_exclusive": 2 * best,
        "mixture_certificates": certificates,
    }


def verify():
    four_q = tuple(Q(v, 6) for v in (1, 1, 2, 2))
    four = fixed_actions(3, four_q, four_q, ((2, -2, 1, -1), (2, 2, -1, -1)))
    assert four["g_min"] == -Q(1, 100) and four["g_max"] == Q(2, 25)
    # Clearing the denominators leaves polynomials of degree at most three.
    for t in (1, 2, 3, 4):
        diagonal, delta, psi, kappa = binary_law(3, Q(1, 4), t)
        assert diagonal == Q(7 * t + 5, 128)
        assert psi == Q(t * (t - 1), 3 * (t + 1) ** 2)
        assert delta == Q((t - 1) * (-(t**2) + 6 * t + 3), 128 * (t + 1) ** 2)
        assert (psi * diagonal - kappa * delta) * 768 * (t + 1) ** 2 == (t - 1) * (19 * t**2 - 20 * t - 15)

    q = tuple(Q(v, 56) for v in (5, 1, 2, 20, 18, 10))
    p = tuple(Q(v, 56) for v in (6, 1, 1, 19, 19, 10))
    six = fixed_actions(8, q, p, ((2, 2, -2, 1, -1, -1), (2, -2, 2, -1, 1, -1)))
    for point, t2 in zip(six["points"], (Q(1, 7), Q(3, 14)), strict=True):
        assert point["raw_mean"] == -Q(1, 28) and point["T1"] == Q(41, 196)
        assert point["T2"] == t2
    return {
        "four_actions": four,
        "six_actions": six,
        "sign_examples": sign_examples(),
        "three_atoms": three_atoms(),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so exact assertions are active.")

    def render(value):
        return {"exact": str(value), "decimal": float(value)}

    print(json.dumps(verify(), indent=2, default=render, allow_nan=False))
