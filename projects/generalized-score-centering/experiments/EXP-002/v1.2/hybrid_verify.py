"""Exact finite checks for hybrid_theory.md. Python 3.11+, standard library only."""

import argparse
import hashlib
import itertools
import json
import math
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def dot(left, right):
    return sum(x * y for x, y in zip(left, right, strict=True))


def moments(law, values):
    mean = dot(law, values)
    return mean, dot(law, [(x - mean) ** 2 for x in values])


def replies(p, q, n, k):
    for indices in itertools.product(range(len(p)), repeat=n + k):
        probability = math.prod((q if j < n else p)[i] for j, i in enumerate(indices))
        yield indices, probability


def hybrid_case(p, q, scores, n, k, gamma):
    size = n + k
    share = F(n, size)
    p_mean = dot(p, scores)
    target, baseline = moments(q, scores)
    centered = [s - p_mean for s in scores]
    mixture = [share * y + (1 - share) * x for x, y in zip(p, q)]
    weight = [(y - gamma * x) / m for x, y, m in zip(p, q, mixture)]
    value = [d * f for d, f in zip(centered, weight)]
    first, second = [F(0), F(0)], [F(0), F(0)]
    count = 0
    for indices, probability in replies(p, q, n, k):
        original = gamma * p_mean + sum(weight[i] * scores[i] for i in indices) / size
        translated = p_mean + sum(value[i] for i in indices) / size
        for rule, estimate in enumerate([original, translated]):
            first[rule] += probability * estimate
            second[rule] += probability * (estimate - target) ** 2
        count += 1
    require(first == [target, target], "unbiasedness (5) or (16)")
    difference = dot(q, value) - dot(p, value)
    moment = dot(mixture, [x * x for x in value])
    prediction = moment - (target - p_mean) ** 2 - share * (1 - share) * difference**2
    require(size * second[1] == prediction, "conditional covariance (17)")
    eta = max(m * f**2 / y for m, f, y in zip(mixture, weight, q))
    if eta <= 1:
        require(prediction <= eta * baseline, "variance certificate (18)")
    return second, count


def check_estimators():
    grid = [
        ([2, 3, 5], [3, 2, 5]),
        ([2, 2, 6], [1, 3, 6]),
        ([2, 3, 5], [2, 3, 5]),
        ([10, 10, 80], [1, 1, 98]),
        ([100, 100, 800], [1, 1, 998]),
    ]
    count = cases = 0
    for left, right in grid:
        p = [F(x, sum(left)) for x in left]
        q = [F(x, sum(right)) for x in right]
        tv = sum(abs(y - x) for x, y in zip(p, q)) / 2
        for n, k in [(1, 0), (0, 1), (1, 1), (1, 2), (2, 1), (3, 0), (2, 2)]:
            share = F(n, n + k)
            controls = {F(0), F(1), F(3, 4)}
            if tv > 0 and n:
                bound = tv / (share * (1 - share + share * tv))
                controls.add(1 - share * bound)
            for gamma in sorted(controls):
                for values in ((1, -1, 0), (0, 1, -1), (1, 1, 1), (1, 0, 0)):
                    risk, draws = hybrid_case(p, q, values, n, k, gamma)
                    if tv > 0 and n and gamma == 1 - share * bound:
                        require((n + k) * risk[0] <= bound, "TV bound (6)")
                    if right == [1, 1, 998] and n == k == 1 and gamma == 1:
                        if values == (1, -1, 0):
                            ratio = risk[1] * (n + k) / moments(q, values)[1]
                            require(ratio == F(19602, 101), "rare score example")
                    cases += 1
                    count += draws
    return {"estimators": cases, "ordered_reply_sequences": count,
            "rare_score_variance_ratio": str(ratio)}


def check_projection():
    count = 0
    for a, b in itertools.product([F(1, 10), F(1, 2), F(7, 8)], [F(1, 4), F(1), F(7)]):
        for fraction in [F(1, 20), F(1, 2), F(1)]:
            e = fraction * a * b / (a + b)
            z = [1 - a, F(1), 1 + b]
            pi = [e / a, 1 - e / a - e / b, e / b]
            require(dot(pi, z) == sum(pi) == 1, "three-point normalization")
            for i in range(21):
                share = F(i, 20)
                w = [1 - share + share * x for x in z]
                control = dot(pi, [x / u for x, u in zip(z, w)]) / dot(pi, [1/u for u in w])
                direction = [mass * (x - control) / u for mass, x, u in zip(pi, z, w)]
                require(sum(direction) == 0, "zero-sum tangent")
                # At saturation the middle class has zero mass and zero tangent.
                info = sum(u * slope**2 / mass for u, slope, mass in zip(w, direction, pi) if mass)
                value = e * (a + b) / ((1-share*a)*(1+share*b) + share**2 * e * (a+b))
                require(info == dot(direction, z) == value, "projection equality (9)")
                require(control == 1 - share * value, "closed-form gamma (5)")
                count += 1
    return {"projection_directions": count}


def check_adaptation():
    cases = 0
    for r in (1, 2, 3, 5):
        for remaining in (2, 4, 12, 64):
            for t in [F(0), F(1, 100), F(1, 4), F(1, 2), F(3, 4), F(99, 100)]:
                # Every finite pilot outcome satisfies the deterministic inequality.
                # Averaging over a Bernoulli pilot also checks the largest pilot variance.
                oracle = 4 * t * (1 - t) if t <= F(1, 2) else F(1)
                average = F(0)
                for j in range(r + 1):
                    pilot = F(j, r)
                    y = min(pilot, F(1, 2))
                    n = math.floor(remaining / (2 * (1-y)))
                    share = F(n, remaining)
                    x = 1 - 1 / (2 * share)
                    upper = 4 * x*x + 4 * (1-2*x) * t
                    require(upper <= oracle + 8*(pilot-t)**2 + 16*pilot/remaining,
                            "integer allocation (10)")
                    average += math.comb(r, j) * t**j * (1-t)**(r-j) * upper
                    cases += 1
                require(average <= oracle + 8*t/r + 16*t/remaining, "pilot expectation")
    return {"pilot_outcomes": cases}


def check_head():
    cases = 0
    feasible_limits = 0
    for alpha in [F(1, 4), F(2, 3), F(3, 4)]:
        for e in [F(1, 8), F(1, 5), F(2, 3)]:
            for q_tail in [F(i, 60) for i in range(61)]:
                if abs(q_tail-alpha) > e:
                    continue
                u_cap = min(e, q_tail, e+q_tail-alpha)
                m_cap = alpha-q_tail+u_cap
                require(0 <= u_cap <= e and 0 <= m_cap <= min(alpha, e), "joint tail TV cap")
                if (alpha, e, q_tail) == (F(3, 4), F(1, 5), F(13, 20)):
                    require((m_cap, u_cap) == (F(1, 5), F(1, 10)), "heavy head regression")
                feasible_limits += 1
    for alpha in [F(1, 8), F(1, 4), F(2, 3), F(7, 8)]:
        for i in range(9):
            m = alpha * i / 8
            for j in range(9):
                u = (1 - alpha + m) * j / 8
                for k in range(1, 10):
                    share = F(k, 10)
                    gamma = (alpha-m) * (1-share) / (1-share + share*m)
                    left = m * gamma**2 / (alpha * (1-share))
                    right = (alpha-m) * (alpha-gamma)**2 / (alpha * (1-share + share*alpha))
                    formula = u / share + m * (alpha-m) / (1-share + share*m)
                    require(left + right + u / share == formula, "head-tail formula (12)")
                    cases += 1
    return {"head_tail_cases": cases, "feasible_tail_limits": feasible_limits}


def assignments(t):
    # Two pools, each with five packets. z=(1/2,1,3/2), d=(-1,0,1).
    # Counts are fixed and only the packet assignments are random.
    def pool(sign):
        labels = [0] * (2-sign*t) + [1] + [2] * (2+sign*t)
        return sorted(set(itertools.permutations(labels)))

    for positive, negative in itertools.product(pool(1), pool(-1)):
        yield positive + negative


def next_action(i, j):
    if j == 0:
        return (i + 1) % 5 + (5 if i < 5 else 0)
    if j == 1:
        return i
    return None


def transcript_by_permutations(t):
    z = [F(1, 2), F(1), F(3, 2)]
    law = defaultdict(F)
    count = 0
    for assigned in assignments(t):
        q = [z[j] / 10 for j in assigned]
        require(sum(q) == 1 and sum(q[:5]) - sum(q[5:]) == F(t, 5), "packet target")
        for i, j in enumerate(assigned):
            action = next_action(i, j)
            if action is not None:
                law[(i, j, action, assigned[action])] += q[i]
            else:
                for other, level in enumerate(assigned):
                    law[(i, j, other, level)] += q[i] * q[other]
        count += 1
    return {key: value / count for key, value in law.items()}, count


def transcript_by_conditionals(t):
    z = [F(1, 2), F(1), F(3, 2)]
    counts = [[2-t, 1, 2+t], [2+t, 1, 2-t]]
    law = {}
    for i, j in itertools.product(range(10), range(3)):
        pool = i // 5
        first = F(counts[pool][j], 5) * z[j] / 10
        action = next_action(i, j)
        for other in range(10) if action is None else [action]:
            other_pool = other // 5
            for level, weight in enumerate(z):
                if other == i:
                    conditional = F(int(level == j))
                else:
                    same = int(pool == other_pool)
                    remaining = counts[other_pool][level] - same * int(j == level)
                    conditional = F(remaining, 5 - same)
                if action is None:
                    conditional *= weight / 10
                if conditional:
                    law[(i, j, other, level)] = first * conditional
    return law


def check_transcripts():
    laws = []
    count = 0
    for t in [0, 1]:
        direct, permutations = transcript_by_permutations(t)
        recursive = transcript_by_conditionals(t)
        require(direct == recursive, "adaptive transcript law")
        require(sum(direct.values()) == 1, "adaptive transcript normalization")
        laws.append(direct)
        count += permutations
    p, q = laws
    require(set(q) <= set(p), "adjacent-world absolute continuity")
    joint = sum((q.get(key, 0)-mass)**2/mass for key, mass in p.items())
    first_factor = F(0)
    largest_second_factor = F(0)
    for prefix in {key[:2] for key in p}:
        keys = [key for key in p if key[:2] == prefix]
        left = sum(p[key] for key in keys)
        right = sum(q.get(key, 0) for key in keys)
        first_factor += right**2 / left
        factor = sum((q.get(key, 0)/right)**2 / (p[key]/left) for key in keys)
        largest_second_factor = max(factor, largest_second_factor)
    bound = first_factor * largest_second_factor - 1
    require(joint <= bound, "two-step likelihood factor bound")
    return {"exact_joint_chi2": str(joint), "likelihood_factor_bound": str(bound),
            "packet_assignments": count, "transcripts_per_world": [len(x) for x in laws]}


def check_projected_pairs():
    masses = [F(1, 4), F(1, 3), F(1, 6)]
    shifts = [F(1, 40), F(1, 30), F(1, 50)]
    norms = [2 * x*x for x in shifts]
    n, k = 2, 1
    posterior = F(0)
    for seq in itertools.product(range(4), repeat=n):
        combined = masses + [1-sum(masses)]
        prob = math.prod(combined[j] for j in seq)
        unknown = sorted((norms[j] for j in range(3) if j not in seq), reverse=True)
        posterior += prob * sum(unknown[k:])
    risks = []
    for signs in itertools.product([-1, 1], repeat=3):
        q = []
        for mass, shift, sign in zip(masses, shifts, signs):
            q.extend([mass / 2 + sign * shift, mass / 2 - sign * shift])
        q.append(1 - sum(masses))
        risk = F(0)
        for observations, probability in replies(q, q, n, 0):
            touched = {i // 2 for i in observations}
            rest = sorted(set(range(3)) - touched, key=lambda j: shifts[j], reverse=True)
            estimate = list(q)
            for j in rest[k:]:
                estimate[2*j] = estimate[2*j+1] = masses[j] / 2
            risk += probability * sum((x-y)**2 for x, y in zip(q, estimate))
        require(risk == posterior, "projected minimax risk (19)")
        risks.append(risk)
    return {"projected_pair_worlds": len(risks), "projected_pair_risk": str(posterior)}


def check_density_and_rounding():
    cases = 0
    for p, q in [
        ([F(1, 2), F(1, 3), F(1, 6)], [F(1, 3), F(1, 6), F(1, 2)]),
        ([F(1, 10), F(1, 10), F(4, 5)], [F(1, 1000), F(1, 1000), F(499, 500)]),
    ]:
        z = [y/x for x, y in zip(p, q)]
        tv = sum(abs(x-y) for x, y in zip(p, q)) / 2
        divergence = sum((x-y)**2 / (x+y) for x, y in zip(p, q))
        require(2*tv**2 <= divergence <= 2*tv, "triangular divergence")
        for cost_r, cost_e in [(1, 1), (1, 5), (8, 3)]:
            values = []
            for j in range(17):
                theta = F(j, 16)
                denom = [theta*x/cost_r + (1-theta)/cost_e for x in z]
                gamma = dot(p, [x/y for x, y in zip(z, denom)]) / dot(p, [1/y for y in denom])
                objective = dot(p, [(x-gamma)**2 / y for x, y in zip(z, denom)])
                pilot_law = [(x+y)/2 for x, y in zip(p, q)]
                pilot_values = [2*(x-gamma)**2/((1+x)*y) for x, y in zip(z, denom)]
                require(dot(pilot_law, pilot_values) == objective, "pilot expectation (21)")
                if cost_r == cost_e == 1 and j == 8:
                    require(objective == 4*divergence/(2+divergence), "balanced certificate")
                values.append(objective)
                share = (theta/cost_r)/(theta/cost_r + (1-theta)/cost_e)
                error = F(1, 100)
                for signs in itertools.product([-1, 1], repeat=3):
                    def weight(x):
                        return (x-gamma)/(1-share+share*x)
                    changes = [abs(weight(x*(1+sign*error))-weight(x))
                               for x, sign in zip(z, signs)]
                    mixture = [(1-share)*x + share*y for x, y in zip(p, q)]
                    limit = error * (1-share+share*gamma) / (1-error)
                    require(dot(mixture, changes) <= limit, "rounding bound (24)")
                    cases += 1
            require(all(x+z >= 2*y for x, y, z in zip(values, values[1:], values[2:])),
                    "convex cost objective")
            inv = dot(p, [1/x for x in z])
            if (1-1/inv)/cost_r >= (dot(p, [1/x**2 for x in z])/inv**2-1)/cost_e:
                require(values[-1] == min(values), "PR endpoint")
            if dot(p, [(x-1)**2 for x in z])/cost_e >= dot(q, [(x-1)**2 for x in z])/cost_r:
                require(values[0] == min(values), "EVAL endpoint")
    return {"density_and_rounding_cases": cases}


def check_posterior_shifts():
    # The exponential kernel is written as a rational number raised to
    # integer powers. Each factor is the likelihood of a newly seen class.
    support = range(-10, 11)
    cases = 0
    for hits in itertools.product(range(4), repeat=2):
        likelihood = []
        for x in support:
            factors = [16 + sign*x - j for sign, total in zip([-1, 1], hits)
                       for j in range(total)]
            likelihood.append(math.prod(factors))
        for kernel in [F(9, 10), F(31, 32)]:
            means = []
            for location in range(-9, 10):
                weights = [b * kernel**((x-location)**2) for x, b in zip(support, likelihood)]
                means.append(dot(weights, support)/sum(weights))
            for before, after in zip(means, means[1:]):
                require(0 <= after-before <= 1, "posterior shift lemma")
                cases += 1
    return {"posterior_unit_shifts": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="Match an existing receipt without modifying it.")
    args = parser.parse_args()
    report = {
        "script_sha256_lf": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "arithmetic": "fractions.Fraction",
        "mixture": check_estimators(),
        "projection": check_projection(),
        "pilot": check_adaptation(),
        "head": check_head(),
        "adaptive": check_transcripts(),
        "fixed_table": check_projected_pairs(),
        "posterior": check_posterior_shifts(),
        "density": check_density_and_rounding(),
    }
    if args.check is not None:
        require(json.loads(args.check.read_text(encoding="utf-8")) == report, "receipt mismatch")
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
