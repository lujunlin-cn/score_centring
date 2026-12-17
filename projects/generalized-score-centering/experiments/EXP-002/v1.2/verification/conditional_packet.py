"""Finite checks for a 96-bit histogram plus conditional resampling protocol."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial
import json


@lru_cache(maxsize=None)
def ranges(vocab, n, copies):
    total = 0
    entries = []
    for size in range(1, min(n, vocab)+1):
        histograms = comb(n-1, size-1)
        totals = comb(copies*(n-size)+size-1, size-1)
        span = comb(vocab, size)*histograms*totals
        entries.append((total, total+span, histograms, totals))
        total += span
    return entries


def rank_subset(indices):
    return sum(comb(x, i+1) for i, x in enumerate(indices))


def subset_at(code, size, vocab):
    subset = []
    for i in range(size, 0, -1):
        left, right = i-1, vocab
        while right-left > 1:
            mid = (right+left)//2
            if comb(mid, i) <= code:
                left = mid
            else:
                right = mid
        subset.append(left)
        code -= comb(left, i)
        vocab = left
    if code:
        raise ValueError("invalid subset rank")
    return tuple(reversed(subset))


def rank_counts(counts):
    cumulative = 0
    cuts = []
    for x in counts[:-1]:
        cumulative += x
        cuts.append(cumulative-1)
    return rank_subset(cuts)


def counts_at(code, size, total):
    cuts = (-1, *subset_at(code, size-1, total-1), total-1)
    return tuple(b-a for a, b in zip(cuts, cuts[1:]))


def encode(vocab, n, copies, support, counts, summed):
    size = len(support)
    if not (0 < size <= min(n, vocab) and len(counts) == len(summed) == size):
        raise ValueError("bad dimensions")
    if tuple(sorted(set(support))) != support or min(support) < 0 or max(support) >= vocab:
        raise ValueError("bad support")
    if min(counts) < 1 or sum(counts) != n or min(summed) < copies or sum(summed) != copies*n:
        raise ValueError("bad counts")
    start, _, h, t = ranges(vocab, n, copies)[size-1]
    adjusted = tuple(k-copies+1 for k in summed)
    return start + (rank_subset(support)*h + rank_counts(counts))*t + rank_counts(adjusted)


def decode(vocab, n, copies, code):
    for size, (start, end, h, t) in enumerate(ranges(vocab, n, copies), 1):
        if start <= code < end:
            x, y = divmod(code-start, t)
            support_rank, count_rank = divmod(x, h)
            support = subset_at(support_rank, size, vocab)
            counts = counts_at(count_rank, size, n)
            adjusted = counts_at(y, size, copies*(n-size)+size)
            return support, counts, tuple(k+copies-1 for k in adjusted)
    raise ValueError("unused word")


def compositions(total, size):
    for cuts in combinations(range(1, total), size-1):
        edges = (0, *cuts, total)
        yield tuple(b-a for a, b in zip(edges, edges[1:]))


def packet_checks():
    exhaustive = 0
    for vocab, n, copies in [(4, 3, 3), (5, 4, 4), (6, 5, 2), (7, 6, 3)]:
        seen = set()
        for d in range(1, min(vocab, n)+1):
            sums = [tuple(a+copies-1 for a in y) for y in compositions(copies*(n-d)+d, d)]
            for args in product(combinations(range(vocab), d), compositions(n, d), sums):
                x = encode(vocab, n, copies, *args)
                if x in seen or decode(vocab, n, copies, x) != args:
                    raise AssertionError("non-bijective packet")
                seen.add(x)
        if seen != set(range(ranges(vocab, n, copies)[-1][1])):
            raise AssertionError("code gaps")
        exhaustive += len(seen)
    args = (151936, 6, 23)
    checks = 0
    for start, end, h, t in ranges(*args):
        for x in [start, start+1, start+(end-start)//2, end-2, end-1]:
            packet = x.to_bytes(12, "little")
            if encode(*args, *decode(*args, int.from_bytes(packet, "little"))) != x:
                raise AssertionError("real alphabet round trip")
            checks += 1
    for x in [-1, ranges(*args)[-1][1], 2**96-1]:
        try:
            decode(*args, x)
        except ValueError:
            continue
        raise AssertionError("unused word accepted")
    states = {k:ranges(151936, 6, k)[-1][1] for k in (1, 23, 24)}
    if not states[23] < 2**96 < states[24]:
        raise AssertionError("wrong capacity")
    return dict(exhaustive_small=exhaustive, boundary_round_trips=checks, rejected=3,
                capacity_96=2**96, states=states, six_histograms=comb(151941, 6),
                six_ordered=151936**6, seven_histograms=comb(151942, 7))


def conditional_law(n, local):
    masses = {}
    for counts in compositions(n, len(local)):
        weight = F(factorial(n))
        for k, p in zip(counts, local):
            weight *= p**k/factorial(k)
        masses[counts] = weight
    norm = sum(masses.values())
    return {k:v/norm for k, v in masses.items()}


def check_law(probs, n, copies):
    # Unordered histogram probabilities from independent enumeration of ordered draws.
    by_support = {}
    for ids in product(range(len(probs)), repeat=n):
        support = tuple(sorted(set(ids)))
        counts = tuple(ids.count(i) for i in support)
        weight = F(1)
        for i in ids:
            weight *= probs[i]
        cell = by_support.setdefault(support, {})
        cell[counts] = cell.get(counts, F(0))+weight
    cases = directions = 0
    improvements = []
    for scores in product((-1, 0, 1), repeat=len(probs)):
        if len(set(scores)) == 1:
            continue
        true = sum(a*b for a, b in zip(probs, scores))
        base = (sum(p*s*s for p, s in zip(probs, scores))-true**2)/n
        between = within = mean = F(0)
        for support, weights in by_support.items():
            prob = sum(weights.values())
            law = conditional_law(n, [probs[i] for i in support])
            if law != {x:y/prob for x, y in weights.items()}:
                raise AssertionError("conditional weights")
            values = {k:F(sum(c*scores[i] for c, i in zip(k, support)), n) for k in weights}
            conditional = sum(law[k]*values[k] for k in law)
            mean += prob*conditional
            between += prob*(conditional-true)**2
            within += prob*sum(law[k]*(values[k]-conditional)**2 for k in law)
            cases += len(law)
        if mean != true or base != between+within:
            raise AssertionError("total variance")
        actual = between+within/(copies+1)
        if not actual <= base or base-actual != F(copies, copies+1)*within:
            raise AssertionError("conditional improvement")
        improvements.append(1-actual/base)
        directions += 1
    return dict(probabilities=list(map(str, probs)), ordered_draws=len(probs)**n,
                directions=directions, conditional_count_checks=cases,
                min_drop=float(min(improvements)), max_drop=float(max(improvements)))


def check():
    distributions = [(F(1, 2),)*2, (F(1, 3),)*3, (F(9, 10), F(2, 25), F(1, 50)),
                     (F(7, 10), F(1, 5), F(1, 10)), (F(1, 4),)*4]
    return dict(scope="Mathematical enumeration only. Six IID calls. 23 conditional replicas.",
                packet=packet_checks(), laws=[check_law(p, 6, 23) for p in distributions])


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
