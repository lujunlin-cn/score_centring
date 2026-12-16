"""Finite rational witnesses for prefix_theory.md. Run with Python 3.11+."""

from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys


SIGNS = (-1, 1)


def moments_and_logs(tail, head_bit, correlation):
    """Full PR records, marginalizing independent uniform suffix bits."""
    tail_bit = head_bit * correlation
    actions = [
        ((1 - tail) / 2, (1, 0)),
        ((1 - tail) / 2, (-1, 0)),
        (tail * (2 + tail_bit) / 4, (0, 1)),
        (tail * (2 - tail_bit) / 4, (0, -1)),
    ]
    center = [sum(prob * s[j] for prob, s in actions) for j in range(2)]
    logs = {}
    moment = [F(0), F(0)]
    full_draw = {}
    tail_draw = {}
    for i, (prob, score) in enumerate(actions):
        full_draw[i, prob] = prob
        if i >= 2:
            tail_draw[i, prob] = prob / tail
        chance = F(1, 2) + (F(head_bit, 4) if i < 2 else 0)
        for reward, last_prob in enumerate((1 - chance, chance)):
            logs[i, prob, reward, last_prob] = prob * last_prob
            for j in range(2):
                moment[j] += prob * last_prob * reward * (score[j] - center[j])
    assert sum(logs.values()) == sum(full_draw.values()) == sum(tail_draw.values()) == 1
    assert moment == [0, -tail * (1 - tail) * correlation / 8]
    return logs, full_draw, tail_draw


def tv_distance(left, right):
    return sum(abs(left.get(k, 0) - right.get(k, 0)) for k in left.keys() | right.keys()) / 2


def sequential_witness(tail):
    """Two main logs under each label, with up to one auxiliary draw."""
    laws = {name: {} for name in ("single", "pair", "full", "tail")}
    for z in SIGNS:
        for law in laws.values():
            law[z] = defaultdict(F)
        for head in SIGNS:
            records, full, conditional = moments_and_logs(tail, head, z)
            for first, prob_first in records.items():
                laws["single"][z][first] += prob_first / 2
                for second, prob_second in records.items():
                    mass = prob_first * prob_second / 2
                    laws["pair"][z][first, second] += mass
                    for mode, draw in (("full", full), ("tail", conditional)):
                        for obs, prob in draw.items():
                            laws[mode][z][first, second, obs] += mass * prob
    distances = {}
    for mode, law in laws.items():
        assert all(sum(side.values()) == 1 for side in law.values())
        distances[mode] = tv_distance(law[-1], law[1])
    assert distances["single"] == 0
    assert distances["pair"] == 2 * tail * (1 - tail)
    assert distances["full"] == distances["pair"] + (1 - tail) ** 2 * tail
    assert distances["tail"] == distances["pair"] + (1 - tail) ** 2
    return {"tail_mass": tail, "transcript_tv": distances}


def suffix_witness():
    """N=2, M=4, an oracle shows every visited final bit's hidden sign."""
    tail = F(1, 4)
    suffixes = 4
    weighted_variance = F(0)
    minimum = F(1)
    for design in product(range(suffixes), repeat=2):
        groups = defaultdict(list)
        for signs in product(SIGNS, repeat=suffixes):
            target = F(0)
            for sign in signs:
                for action in SIGNS:
                    prob_one = F(1, 2) + F(action * sign, 4)
                    target += (1 - tail) / (2 * suffixes) * action * prob_one
            groups[tuple(signs[j] for j in design)].append(target)
        for values in groups.values():
            average = sum(values) / len(values)
            variance = sum((v - average) ** 2 for v in values) / len(values)
            weighted_variance += variance * len(values) / (2**suffixes * suffixes**2)
            minimum = min(minimum, variance)
    assert minimum == ((1 - tail) / (4 * suffixes)) ** 2 * (suffixes - 2)
    return {"minimum_posterior_variance": minimum, "bayes_risk": weighted_variance}


def squared_distance(x, y):
    return sum((a - b) ** 2 for a, b in zip(x, y, strict=True))


def conditional_risk(nodes, aligned):
    """Compare the worst-case upper risk with the best reply to a prior."""
    dimension = 1 if aligned else nodes
    posterior = [defaultdict(list) for _ in range(nodes)]
    risks = []
    for signs in product(SIGNS, repeat=nodes):
        rows = [(F(2 + z, 8), F(2 - z, 8), F(4, 8)) for z in signs]
        differences = [(p[0] - p[1]) / nodes for p in rows]
        target = [sum(differences)] if aligned else differences
        risk = F(0)
        for j, row in enumerate(rows):
            for index, prob in enumerate(row):
                # A repeated ID alone cannot distinguish the two assignments.
                estimate = [F(0)] * dimension
                if index != 2:
                    sign = (8 * prob - 2) * (1 if index == 0 else -1)
                    if aligned:
                        estimate[0] = sign / 4
                    else:
                        estimate[j] = sign / (4 * nodes)
                risk += prob * squared_distance(target, estimate) / nodes
                if not aligned or len(set(signs)) == 1:
                    posterior[j][index, prob].append((prob, target))
        risks.append(risk)

    # Minimize Bayes risk over every deterministic first choice and every
    # posterior-mean response to the exact returned probability and ID.
    best_risk = None
    for law in posterior:
        mass_total = F(0)
        bayes_loss = F(0)
        for entries in law.values():
            mass = sum(p for p, _ in entries)
            mass_total += mass
            posterior_mean = [
                sum(p * target[i] for p, target in entries) / mass
                for i in range(dimension)
            ]
            bayes_loss += sum(
                p * squared_distance(target, posterior_mean) for p, target in entries
            )
        bayes_loss /= mass_total
        best_risk = bayes_loss if best_risk is None else min(bayes_loss, best_risk)

    expected = F(1, 32) if aligned else F(2 * nodes - 1, 32 * nodes**2)
    assert min(risks) == max(risks) == best_risk == expected
    return {"worst_risk": max(risks), "bayes_lower_bound": best_risk}


def direction_witness(nodes):
    common = conditional_risk(nodes, True)
    orthogonal = conditional_risk(nodes, False)
    ratio = common["worst_risk"] / orthogonal["worst_risk"]
    assert ratio == F(nodes**2, 2 * nodes - 1)
    return {
        "nodes": nodes,
        "sign_tables": 2**nodes,
        "common": common,
        "orthogonal": orthogonal,
        "ratio": ratio,
    }


def block_program():
    """Check matching feasible primal and dual values of (7)."""
    count = 0
    for n, nodes, blocks, budget, tail in product(
        (2, 7, 37), (1, 2, 6), (1, 2, 3, 6), (0, 1, 97), (F(1, 3), F(1, 100))
    ):
        if nodes % blocks:
            continue
        for hit in (tail, F(1)):
            d = n * (n - 1) * tail / nodes**2
            weight = tail / nodes
            scale = blocks + nodes * d + hit * budget
            x = weight * nodes * d / scale
            y = weight * hit * budget / scale
            residual = weight - x - y
            size = nodes // blocks
            primal = nodes * x**2 / d + blocks * (size * residual) ** 2
            if budget:
                primal += (nodes * y) ** 2 / (hit * budget)
            dual = blocks * (size * weight) ** 2 / (
                1 + size * (d + hit * F(budget, nodes))
            )
            assert primal == dual == tail**2 / scale
            count += 1
    return count


def paired_witness(scores, edges, rank, cap):
    """Reveal all incident signs to reconstruct the sampled probability."""
    count = len(scores)
    eta = cap / (8 * (rank + 1))
    uniform = (1 - 2 * len(edges) * eta) / count
    assert uniform > 0
    incidence = [[] for _ in range(count)]
    for index, (i, j) in enumerate(edges):
        incidence[i].append((index, 1))
        incidence[j].append((index, -1))
    assert max(map(len, incidence)) <= rank + 1
    center = sum(scores) * uniform + eta * sum(scores[i] + scores[j] for i, j in edges)
    for labels in product(SIGNS, repeat=len(edges)):
        probs = [uniform] * count
        expected = center
        for z, (i, j) in zip(labels, edges, strict=True):
            probs[i if z > 0 else j] += 2 * eta
            expected += z * eta * (scores[i] - scores[j])
        assert sum(probs) == 1 and 0 < min(probs) <= max(probs) <= cap
        assert sum(p * s for p, s in zip(probs, scores, strict=True)) == expected
        for i, neighbors in enumerate(incidence):
            returned = uniform + 2 * eta * sum(labels[e] == end for e, end in neighbors)
            assert returned == probs[i]
        assert all(probs[i] + probs[j] <= 2 * cap for i, j in edges)
    return 2 ** len(edges)


def budget_inequalities():
    """Check (13) on finite parameter grids and arbitrary monotone step bases."""
    count = 0
    for size, a, effective in product(
        (3, 4, 11, 65),
        (1, F(5, 3), 4, 12),
        (0, F(2, 3), 1, F(17, 5), 100),
    ):
        if a > size // 2:
            continue
        t = max(F(a), F(effective))
        cost = derivative = F(0)
        # A nonincreasing sequence is a nonnegative sum of these unit steps.
        for width in range(1, size + 1):
            den = F(width + a + effective)
            cost += 1 / den**2
            derivative += 2 / den**3
            benchmark = min(t, width) / t**2
            assert benchmark / 18 <= cost <= 2 * benchmark
            assert derivative >= benchmark / (27 * t)
            assert effective * derivative <= 2 * cost
            count += 1
    return count


def product_imaginary(coefficients):
    """Imaginary part of product(1+i*a) with rational arithmetic."""
    real, imag = F(1), F(0)
    for scale in coefficients:
        real, imag = real - scale * imag, imag + scale * real
    return imag


def nested_witness():
    """Integrate node signs and all four actions at three nested positions."""
    scales = (F(1, 3), F(2, 3), F(1, 2))
    means = (F(1, 2), F(-1, 3), F(3, 5))
    tail = F(1, 4)
    times = range(len(scales))
    all_signs = list(product(SIGNS, repeat=len(scales)))
    assert sum(a**2 for a in scales) <= 1
    # Condition on hidden V and integrate out all A at visited nodes.
    legal = 0
    expected = [F(0) for _ in scales]
    data = {}
    for flags in product((False, True), repeat=len(scales)):
        for observed in all_signs:
            expected_u = F(0)
            for hidden in all_signs:
                prob = F(1)
                for i in times:
                    prob *= (1 + means[i] * observed[i] * hidden[i]) / 2
                u_mean = product_imaginary(
                    scales[i] * hidden[i] for i in times if flags[i]
                ) / 4
                assert abs(u_mean) <= F(1, 2)
                expected_u += prob * u_mean
            data[flags, observed] = expected_u
            reward_mean = F(1, 2) + expected_u / 4
            for signs in all_signs:
                prob = F(1, len(all_signs))
                for i in times:
                    if flags[i]:
                        prob *= (1 - tail) / 2
                    else:
                        prob *= tail * F(2 + observed[i] * signs[i], 4)
                for i in times:
                    expected[i] += prob * reward_mean * (signs[i] - tail * observed[i] / 2)
    assert expected == [-tail * (1 - tail) * scales[i] * means[i] / 32 for i in times]

    for flags in product((False, True), repeat=len(scales)):
        for visible in product((0, -1, 1), repeat=len(scales)):
            if any(visible[i] and not flags[i] for i in times):
                continue
            # Integrate unknown V. Tail V lies outside the terminal product.
            matches = [
                data[flags, row]
                for row in all_signs
                if all(not visible[i] or row[i] == visible[i] for i in times)
            ]
            direct = sum(matches) / len(matches)
            likelihood = product_imaginary(
                scales[i] * means[i] * visible[i] for i in times if visible[i]
            ) / 4
            assert direct == likelihood
            legal += 1
    return {"positions": len(scales), "target": expected, "likelihood_checks": legal}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that all exact assertions are enabled")
    report = {
        "arithmetic": "fractions.Fraction",
        "scope": "Finite synthetic tables only. Statements (5) and (11) require the proofs.",
        "sequential": [sequential_witness(t) for t in (F(1, 4), F(1, 3), F(1, 17))],
        "suffix": suffix_witness(),
        "nested": nested_witness(),
        "conditional": [direction_witness(n) for n in (2, 4, 8)],
        "block_program_checks": block_program(),
        "edge_tables": [
            paired_witness([2, -1, 0, 1], [(0, 1), (2, 1)], 2, F(1, 2)),
            paired_witness(
                list(range(32)),
                [(31, 0), (30, 1), (0, 2), (31, 3), (1, 4), (30, 5)],
                1,
                F(1, 16),
            ),
        ],
        "marginal_cost_checks": budget_inequalities(),
        "script_sha256_lf": sha256(Path(__file__).read_text(encoding="utf8").encode()).hexdigest(),
    }
    if sys.argv[1:] == ["--check"]:
        stored = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf8"))
        assert stored == json.loads(json.dumps(report, default=str))
        print("All finite rational checks match prefix_verify.json")
    elif not sys.argv[1:]:
        print(json.dumps(report, indent=2, default=str))
    else:
        raise SystemExit("Usage: python prefix_verify.py [--check]")


if __name__ == "__main__":
    main()
