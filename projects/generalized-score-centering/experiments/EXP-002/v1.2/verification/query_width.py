"""Exact finite checks of deterministic coordinate-query widths. Standard library only."""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from fractions import Fraction as F
from math import comb
import json


def interval(scores, caps, total):
    """Fractional knapsack extrema with an exact sum."""
    if not 0 <= total <= sum(caps):
        raise ValueError("infeasible residual mass")
    def extreme(reverse):
        left = total
        result = 0
        for score, cap in sorted(zip(scores, caps), reverse=reverse):
            mass = min(left, cap)
            result += mass*score
            left -= mass
        return result
    return extreme(False), extreme(True)


def width(scores, caps, total):
    low, high = interval(scores, caps, total)
    return high - low


def offline(scores, caps, total, budget):
    out = []
    for keep in combinations(range(len(scores)), len(scores)-budget):
        remaining = tuple(caps[i] for i in keep)
        vals = tuple(scores[i] for i in keep)
        residual = min(total, sum(caps)-total, F(sum(remaining), 2))
        out.append(width(vals, remaining, residual))
    return min(out)


def window(scores, cap, total, budget):
    ordered = sorted(scores)
    size = len(scores)-budget
    mass = min(total, cap*len(scores)-total, F(size*cap, 2))
    return min(width(ordered[i:i+size], [cap]*size, mass) for i in range(budget+1))


@lru_cache(None)
def adaptive(scores, caps, total, budget):
    """Independent adversarial DP on the full integer grid, including endpoints."""
    if budget == 0:
        vals = [sum(x*s for x,s in zip(xs, scores))
                for xs in product(*(range(c+1) for c in caps)) if sum(xs) == total]
        return max(vals)-min(vals)
    opt = []
    for i, cap in enumerate(caps):
        sub = caps[:i]+caps[i+1:]
        rest = scores[:i]+scores[i+1:]
        opt.append(max(adaptive(rest, sub, total-y, budget-1)
                       for y in range(max(0,total-sum(sub)), min(cap,total)+1)))
    return min(opt)


def certificates():
    unequal = equal = 0
    for size in range(2, 6):
        for caps in product((1,2), repeat=size):
            for scores in combinations_with_replacement((-2,0,3), size):
                for total in range(1, sum(caps)):
                    for k in range(size):
                        target = offline(scores, caps, total, k)
                        if target != adaptive(scores, caps, total, k):
                            raise AssertionError((scores, caps, total, k))
                        unequal += 1
                        if len(set(caps)) == 1:
                            if window(scores, caps[0], total, k) != target:
                                raise AssertionError("window rule")
                            equal += 1
    # Greedy failure across two independent prefixes with two available probes.
    left = [int(offline((0, 1, 100, 101), (1,)*4, 1, k)) for k in range(3)]
    right = [int(offline((0, 4, 7), (1,)*3, 1, k)) for k in range(3)]
    widths = [left[k]+right[2-k] for k in range(3)]
    if left != [101, 100, 1] or right != [7, 3, 0] or widths != [101, 103, 8]:
        raise AssertionError((left, right, widths))
    # Continuous simplex with an interior zero of the loss difference.
    # For every undersized query set, construct two indiscernible strict signs.
    examples = 0
    for n in range(2, 10):
        for s in combinations_with_replacement((-2,0,3), n):
            k = n-max(s.count(x) for x in set(s))
            center = sum(s, F(0))/n
            for m in range(k):
                for exposed in combinations(range(n), m):
                    keep = [i for i in range(n) if i not in exposed]
                    i, j = keep[0], keep[-1]
                    plus = [F(1,n)]*n
                    plus[i] += F(1, 2*n)
                    plus[j] -= F(1, 2*n)
                    minus = plus.copy()
                    minus[i], minus[j] = plus[j], plus[i]
                    def gap(weights):
                        return sum(x*y for x,y in zip(weights,s))-center
                    if not (gap(plus) < 0 < gap(minus) and
                            all(plus[t] == minus[t] for t in exposed)):
                        raise AssertionError((s, exposed))
                    examples += 1
    if examples < comb(8,4):
        raise AssertionError("insufficient coverage")
    return dict(grid_exact_minimax=unequal, uniform_cap_contiguous_checks=equal,
                strict_opposite_sign_witnesses=examples, greedy_example={
                    "widths_first_row":left,"widths_second_row":right,
                    "widths_at_0_1_2_probes_on_first":widths,"greedy":widths[0],"optimal":min(widths)})


if __name__ == "__main__":
    print(json.dumps(certificates(), indent=2))
