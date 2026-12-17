"""Exact finite checks for a streaming one-bit winner channel. No model runs."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import ceil, comb, floor
import json


@lru_cache(maxsize=128)
def binomial(n, q):
    return tuple(comb(n, j) * q**j * (1-q)**(n-j) for j in range(n+1))


def survival(n, q, rank):
    return sum(binomial(n, q)[rank:], F(0))


def encoder(n, q):
    """Return (mode, probability) pairs. Mode 1 flags plain counts.

    A mode t>=2 emits one marker at the t-th occurrence of this identifier.
    The channel's private choice can be performed at the first occurrence.
    """
    z = n*q
    if z < 8:
        return ((1, F(1)),)
    low = floor(z/4)
    high = ceil((z+2)/4)
    lower = 4*low*survival(n, q, low)
    upper = 4*high*survival(n, q, high)
    if not (2 <= low < high <= n and lower <= z < upper):
        raise AssertionError((n, q, low, high, lower, upper))
    mix = (z-lower)/(upper-lower)
    variance = (1-mix)*4*low*lower + mix*4*high*upper - z*z
    if variance >= z*(1-q):
        return ((1, F(1)),)
    return ((low, 1-mix), (high, mix))


def decode(count, marker):
    if marker == 1:
        return count
    if marker <= count:
        return 4*marker
    return 0


def marginal(n, q):
    modes = encoder(n, q)
    mean = second = F(0)
    for count, mass in enumerate(binomial(n, q)):
        for marker, coin in modes:
            y = decode(count, marker)
            mean += mass*coin*y
            second += mass*coin*y*y
    z = n*q
    var = second-mean*mean
    if mean != z or not 0 <= var <= min(z*(1-q), 26):
        raise AssertionError((n, q, mean, var))
    return var, len(modes) == 2


def joint_moments(n, probs):
    """Enumerate all trinomial counts and all private coins, with integer weights."""
    a, b, c = probs
    if a+b+c != 1:
        raise ValueError("The three probabilities must sum to one")
    modes = [encoder(n, p) for p in probs]
    coins = [(tuple(m for m, _ in trial), trial[0][1]*trial[1][1]*trial[2][1])
             for trial in product(*modes)]
    d = a.denominator*b.denominator*c.denominator
    u, v, w = (int(d*p) for p in probs)
    gram = [[0]*3 for _ in range(3)]
    first = [0]*3
    count_cases = 0
    for marker, coin in coins:
        sums = [0]*3
        second = [[0]*3 for _ in range(3)]
        for i in range(n+1):
            prefix = comb(n, i)*u**i
            for j in range(n-i+1):
                k = n-i-j
                weight = prefix*comb(n-i, j)*v**j*w**k
                y = [decode(i, marker[0]), decode(j, marker[1]), decode(k, marker[2])]
                count_cases += 1
                for r in range(3):
                    sums[r] += weight*y[r]
                    for s in range(3):
                        second[r][s] += weight*y[r]*y[s]
        for r in range(3):
            first[r] += coin*F(sums[r], d**n)
            for s in range(3):
                gram[r][s] += coin*F(second[r][s], d**n)
    if first != [n*p for p in probs]:
        raise AssertionError("joint mean")
    cov = [[gram[r][s]-first[r]*first[s] for s in range(3)] for r in range(3)]
    for i in range(3):
        if cov[i][i] != marginal(n, probs[i])[0]:
            raise AssertionError("joint and marginal variance disagree")
        if any(cov[i][j] > 0 for j in range(3) if j != i):
            raise AssertionError("unexpected positive covariance")
    return cov, count_cases


def risk(matrix, scores):
    return sum(matrix[i][j]*scores[i]*scores[j] for i in range(3) for j in range(3))


def check_joint():
    comparisons = states = 0
    examples = []
    for n in [5, 12, 32, 64, 107, 108, 161, 162]:
        for probs in [(F(1, 3),)*3, (F(3, 4), F(1, 6), F(1, 12)),
                      (F(9, 10), F(2, 25), F(1, 50))]:
            cov, count = joint_moments(n, probs)
            states += count
            mc = [[n*probs[i]*(int(i == j)-probs[j]) for j in range(3)] for i in range(3)]
            larger = smaller = 0
            for scores in product(range(-2, 3), repeat=3):
                value = risk(cov, scores)
                if not 0 <= value <= 2*sum(cov[i][i]*scores[i]**2 for i in range(3)):
                    raise AssertionError("vector upper bound")
                if len(set(scores)) > 1:
                    smaller += value < risk(mc, scores)
                    larger += value > risk(mc, scores)
                comparisons += 1
            examples.append(dict(calls=n, probabilities=list(map(str, probs)),
                                 lower_than_plain=smaller, higher_than_plain=larger))
    return dict(count_and_coin_cases=states, signed_forms=comparisons, cases=examples)


def check_stream():
    # Independent check of the actual stream. Bit 1 marks the first occurrence
    # in plain mode and exactly one later occurrence in the other modes.
    cases = 0
    for m in range(1, 9):
        for winners in product(range(2), repeat=m):
            for a, b in product(range(1, m+2), repeat=2):
                seen = [0, 0]
                bits = []
                for item in winners:
                    seen[item] += 1
                    bits.append(int(seen[item] == (a, b)[item]))
                result = [0, 0]
                ranks = [0, 0]
                plain = [False, False]
                for item, bit in zip(winners, bits):
                    ranks[item] += 1
                    if ranks[item] == 1 and bit:
                        plain[item] = True
                    if plain[item]:
                        result[item] += 1
                    elif bit:
                        result[item] = 4*ranks[item]
                if result != [decode(seen[0], a), decode(seen[1], b)]:
                    raise AssertionError("stream decoding disagrees")
                cases += 1
    return cases


def check_lattice():
    # Differentiate the Lagrange interpolant exactly at the central lattice point.
    checked = 0
    for d in range(1, 25):
        weights = [F((-1)**(j+1)*comb(2*d, d-j), j*comb(2*d, d)) for j in range(1, d+1)]
        for power in range(2*d+1):
            derivative = sum(w*(j**power-(-j)**power) for j, w in enumerate(weights, 1))
            if derivative != (power == 1):
                raise AssertionError((d, power))
            checked += 1
    return checked


def check():
    calls = list(range(1, 25)) + [32, 64, 107, 108, 113, 114, 161, 162, 170, 171, 256]
    cases = changed = 0
    max_variance = F(0)
    for n in calls:
        grid = {F(j, 40) for j in range(41)}
        for k in range(8, n+1, 2):
            grid.update(F(100*k+off, 100*n) for off in (-1, 0, 1) if 100*k+off <= 100*n)
        for q in sorted(grid):
            var, flag = marginal(n, q)
            max_variance = max(max_variance, var)
            cases += 1
            changed += flag
    return dict(scope="finite rational calculations, synthetic categorical laws only",
                marginal_cases=cases, marker_mode=changed, max_variance=float(max_variance),
                stream_cases=check_stream(), lattice_monomials=check_lattice(), joint=check_joint())


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
