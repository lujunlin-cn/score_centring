"""Exact, synthetic design checks for EXP-002 v1.1. Run python -B check_group_identity.py."""
from fractions import Fraction
from functools import cache
from itertools import combinations, product


P = Fraction(1, 20)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def leave_one_out(rewards, weights):
    # All weights in these two constructed examples are strictly positive.
    total = sum(weights)
    weighted = sum(w * r for w, r in zip(weights, rewards))
    return [Fraction(weighted - w * r, total - w) for w, r in zip(weights, rewards)]


@cache
def four_scores(rewards):
    scores = [r - P for r in rewards]
    result = []
    for weights in ([1] * 4, [s * s for s in scores]):
        baseline = leave_one_out(rewards, weights)
        result.append(sum((r - b) * s for r, b, s in zip(rewards, baseline, scores)) / 4)
    return result


def check_partitions():
    # Fixing position 0 in the first half picks one representative per unordered split.
    halves = []
    for rest in combinations(range(1, 8), 3):
        first = (0,) + rest
        halves.append((first, tuple(i for i in range(8) if i not in first)))
    require(len(halves) == 35, 'Incomplete partition set')
    mass = expected_variance = expected_moment = Fraction(0)
    examples = set()
    for rewards in product((0, 1), repeat=8):
        successes = sum(rewards)
        probability = P**successes * (1 - P)**(8 - successes)
        mass += probability
        variance_gap = moment_gap = Fraction(0)
        for first, second in halves:
            ua, fa = four_scores(tuple(rewards[i] for i in first))
            ub, fb = four_scores(tuple(rewards[i] for i in second))
            variance_gap += ((fa - fb)**2 - (ua - ub)**2) / 2
            moment_gap += (fa**2 + fb**2 - ua**2 - ub**2) / 2
        variance_gap /= len(halves)
        moment_gap /= len(halves)
        expected_variance += probability * variance_gap
        expected_moment += probability * moment_gap
        if successes == 3:
            examples.add((variance_gap, moment_gap))
    require(mass == 1 and expected_variance == expected_moment > 0, 'Population identity failed')
    require(len(examples) == 1, 'Split average changed under permutation')
    variance_gap, moment_gap = examples.pop()
    require(variance_gap > 0 > moment_gap, 'Expected opposite signs at three successes')
    print('K4 PASS 256 outcomes x 35 splits, E[delta_V] = E[delta_M] =', expected_variance)
    print('Three successes, delta_V =', variance_gap, 'delta_M =', moment_gap)


def dot(left, right):
    return sum(x * y for x, y in zip(left, right))


def check_batch():
    # Eight synthetic prompts with distinct lengths and 0 through 7 successes.
    # A binary logit with observed-token probability p contributes 2(1-p)^2 per token.
    vectors = [(1, 2), (-3, 1), (2, -2), (1, -1), (0, 1), (-1, -3), (4, 0), (-2, 3)]
    mixtures = (Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(1))
    direct = {mix: [0, 0] for mix in mixtures}
    uniform_sum, difference_sum = [0, 0], [0, 0]
    tokens = 0
    for prompt in range(8):
        rewards = [int(i < prompt) for i in range(8)]
        mean = Fraction(sum(rewards), 8)
        lengths = [2 + i + prompt for i in range(8)]
        tokens += sum(lengths)
        proxy = [2 * length * (1 - Fraction(i + 1, 10))**2 for i, length in enumerate(lengths)]
        uniform = leave_one_out(rewards, [1] * 8)
        weighted = leave_one_out(rewards, proxy)
        for i, reward in enumerate(rewards):
            for axis, value in enumerate(vectors[i]):
                score = Fraction(value * (prompt + 1), 3)
                uniform_sum[axis] += (reward - uniform[i]) * score / 8
                difference_sum[axis] += (uniform[i] - weighted[i]) * score / 8
                for mix in mixtures:
                    advantage = (1 - mix) * 2 * (reward - mean)
                    advantage += mix * Fraction(7, 4) * (reward - weighted[i])
                    direct[mix][axis] += advantage * score

    uu = dot(uniform_sum, uniform_sum)
    uv = dot(uniform_sum, difference_sum)
    vv = dot(difference_sum, difference_sum)
    require(uu * vv > uv**2 and uv != 0, 'Degenerate two-vector example')
    for mix, vector in direct.items():
        combined = [u + mix * v for u, v in zip(uniform_sum, difference_sum)]
        require(vector == [14 * x for x in combined], 'Direct advantage mismatch')
        for other, reference in direct.items():
            gram_product = uu + (mix + other) * uv + mix * other * vv
            require(dot(vector, reference) / tokens**2 == (Fraction(14, tokens)**2 * gram_product),
                    'Token-scaled inner product mismatch')
        fixed = [x / 64 for x in vector]
        raw = [x / 8 for x in combined]
        require(fixed != raw and fixed == [Fraction(7, 4) * x for x in raw], 'Incorrect denominator')
    print('H5 PASS 8 prompts x 8 responses, tokens =', tokens, 'mixtures =', len(mixtures))
    print('Verified pre-clip scales 14/N, 14/64 and 1/8. Fixed-to-raw ratio = 7/4')


if __name__ == '__main__':
    check_partitions()
    check_batch()
