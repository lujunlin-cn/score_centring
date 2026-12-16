"""Exact paired MC identities. Optionally read only the sealed calibration Grams."""
import argparse
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations, product
import math
from pathlib import Path

from calibration_geometry import calibration, require


def retention(bits, size):
    return 1 - F(bits * size // 18 - size, 2 * size)


def dot(left, right):
    return sum(x*y for x, y in zip(left, right, strict=True))


def enumerate_pairs(biased):
    """Three Bernoulli rows with unequal energies and nonorthogonal directions."""
    probabilities = [F(1, 3), F(1, 2), F(3, 4)]
    targets = [F(1, 4), F(1, 2), F(2, 3)] if biased else probabilities
    directions = [(2, -1), (-3, 1), (1, 4)]
    size = len(probabilities)
    first = tuple(range(size))
    bias = tuple(sum((p-t)*x for p, t, x in zip(probabilities, targets, column))
                 for column in zip(*directions))

    def outcomes(positions):
        for values in product((0, 1), repeat=len(positions)):
            draw = dict(zip(positions, values))
            prob = math.prod(probabilities[i] if y else 1-probabilities[i]
                             for i, y in draw.items())
            yield prob, draw

    def total(draw):
        return tuple(sum((draw[i]-targets[i])*x for i, x in enumerate(column))
                     for column in zip(*directions))

    def packs(bits, primary):
        extra = bits*size//18 - size
        for subset in combinations(first, extra):
            for prob, new in outcomes(subset):
                weights = dict(primary)
                for i, value in new.items():
                    weights[i] = F(primary[i]+value, 2)
                yield prob/math.comb(size, extra), subset, total(weights)

    cross = energy = mass = count = 0
    pathwise_difference = set()
    moments = {b: [F(0), F(0)] for b in (24, 32)}
    exchange = defaultdict(F)
    for prob, draw in outcomes(first):
        mc = total(draw)
        energy += prob*dot(mc, mc)
        options = {}
        for bits in moments:
            options[bits] = list(packs(bits, draw))
            mean = [F(0), F(0)]
            for weight, subset, packed in options[bits]:
                moments[bits][0] += prob*weight*dot(mc, packed)
                moments[bits][1] += prob*weight*dot(packed, packed)
                if dot(mc, packed) != dot(packed, packed):
                    pathwise_difference.add(bits)
                for i, value in enumerate(packed):
                    mean[i] += weight*value
                    exchange[bits, subset, packed, i] += prob*weight*(mc[i]-value)
            rho = retention(bits, size)
            require(mean == [rho*x+(1-rho)*y for x, y in zip(mc, bias)], "conditional mean")
        for (p, _, left), (q, _, right) in product(options[24], options[32]):
            count += 1
            mass += prob*p*q
            cross += prob*p*q*dot(left, right)
    require(mass == 1 and not any(exchange.values()), "conditional exchangeability")
    require(pathwise_difference == {24, 32}, "pointwise counterexample")
    squared_bias = dot(bias, bias)
    for bits, (joint, packed) in moments.items():
        expected = squared_bias + retention(bits, size)*(energy-squared_bias)
        require(joint == packed == expected, "paired cross moment")
    product_rho = retention(24, size)*retention(32, size)
    require(cross == squared_bias+product_rho*(energy-squared_bias), "cross-budget moment")
    print(f"biased={biased} states={count} mass={mass} MSE={energy} bias2={squared_bias}"
          f" MC24={moments[24][1]} MC32={moments[32][1]} cross={cross}")


def describe(root):
    """Equal-weight pooled quantities, normalized after summing over questions."""
    rows = calibration(root)
    sums = defaultdict(F)
    for row in rows:
        size = row["valid_tokens"]
        gram = row["gram"]
        for replica in (0, 1):
            index = {b: row["labels"].index(f"MC{b}.{replica}") for b in ("", 24, 32)}
            m = index[""]
            energy = F(gram[m][m])
            sums["MC"] += energy
            for bits in (24, 32):
                i = index[bits]
                sums[bits, "packed"] += F(gram[i][i])
                sums[bits, "joint"] += F(gram[m][i])
                sums[bits, "weighted"] += retention(bits, size)*energy
            sums["cross"] += F(gram[index[24]][index[32]])
            sums["weighted_cross"] += retention(24, size)*retention(32, size)*energy
    require(sums["MC"] > 0, "positive pooled denominator")
    for bits in (24, 32):
        for name in ("weighted", "packed", "joint"):
            print(f"{bits} {name} {float(sums[bits, name]/sums['MC']):.8f}")
    for name in ("weighted_cross", "cross"):
        print(f"{name} {float(sums[name]/sums['MC']):.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="RUN-001 containing sealed calibration")
    args = parser.parse_args()
    enumerate_pairs(False)
    enumerate_pairs(True)
    if args.run:
        describe(args.run.resolve())
