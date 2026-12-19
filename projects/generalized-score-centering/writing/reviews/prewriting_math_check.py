"""Independent exact checks for the prewriting review. No model or run data."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb, prod


def histograms(weights, draws):
    """Enumerate ordered draws first, then group them by support and histogram."""
    labels = range(len(weights))
    groups = defaultdict(Counter)
    for sample in product(labels, repeat=draws):
        counts = tuple(sample.count(i) for i in labels)
        groups[frozenset(sample)][counts] += prod(weights[i] for i in sample)
    assert sum(sum(row.values()) for row in groups.values()) == sum(weights) ** draws
    return groups


def convolve(left, right):
    result = Counter()
    for x, weight_x in left.items():
        for y, weight_y in right.items():
            total = tuple(a + b for a, b in zip(x, y, strict=True))
            result[total] += weight_x * weight_y
    return result


def check_single_packet(weights, n, m):
    """For every reachable L check E[K|L], then average conditional variances."""
    groups = histograms(weights, n)
    mean = [Fraction(0) for _ in weights]
    packet_count = total_count = 0
    for law in groups.values():
        mass = sum(law.values())
        extra = Counter({(0,) * len(weights): 1})
        for _ in range(m - 1):
            extra = convolve(extra, law)
        totals = convolve(extra, law)
        assert sum(totals.values()) == mass**m
        packet_count += len(extra) * len(law)
        total_count += len(totals)
        squared_residual = 0
        for total, weight in totals.items():
            first_moment = [0] * len(weights)
            for counts, count_mass in law.items():
                rest = tuple(t - k for t, k in zip(total, counts, strict=True))
                joint = count_mass * extra[rest]
                for i, count in enumerate(counts):
                    first_moment[i] += joint * count
                contrast = m * (counts[0] - counts[1]) - (total[0] - total[1])
                squared_residual += joint * contrast**2
            assert [m * value for value in first_moment] == [weight * t for t in total]
        first = sum(value * (k[0] - k[1]) for k, value in law.items())
        second = sum(value * (k[0] - k[1]) ** 2 for k, value in law.items())
        variance = Fraction(second * mass - first**2, mass**2 * n**2)
        residual = Fraction(squared_residual, mass**m * (m * n) ** 2)
        assert residual == Fraction(m - 1, m) * variance
        for i in range(len(weights)):
            numerator = sum(value * total[i] for total, value in totals.items())
            mean[i] += Fraction(numerator, m * n * mass ** (m - 1) * sum(weights) ** n)
    assert mean == [Fraction(p, sum(weights)) for p in weights]
    print(f"n={n} m={m} V={len(weights)} L={total_count} (K,L)={packet_count} "
          f"E[C]={tuple(map(str, mean))} removed={Fraction(m - 1, m)}")


def capacity(n=6, vocab=151936):
    def counts(m):
        total_only = joint = 0
        for d in range(1, n + 1):
            supports = comb(vocab, d)
            total_only += supports * comb(m * (n - d) + d - 1, d - 1)
            extra = comb((m - 1) * (n - d) + d - 1, d - 1)
            joint += supports * comb(n - 1, d - 1) * extra
        return total_only, joint

    assert counts(24) == (30898369404354875870406015008, 76290653325580525805728430208)
    assert counts(1) == (comb(vocab + n - 1, n),) * 2
    for bits, limits in [(94, (15, 10)), (95, (27, 18)), (96, (36, 24))]:
        for index, m in enumerate(limits):
            assert counts(m)[index] <= 2**bits < counts(m + 1)[index]
    print(f"V={vocab} n={n} m=24 (N_L,N_KL)={counts(24)} m=25 N_KL={counts(25)[1]}")


def two_layer_row(weights):
    """n=3,m=2. Clear denominators using the product of all pair masses."""
    pairs = prod(x + y for x, y in combinations(weights, 2))
    row = []
    for support, law in histograms(weights, 3).items():
        for first, second in product(law.values(), repeat=2):
            scaled, remainder = divmod(pairs * first * second, sum(law.values()))
            assert remainder == 0
            row.append(scaled)
    assert sum(row) == pairs * sum(weights) ** 3
    return row


def likelihood_rows(vocab, packets):
    """Interpolate the homogeneous polynomials after clearing all denominators."""
    degree = packets * (3 + comb(vocab, 2))
    for indices in product(range(degree + 1), repeat=vocab - 1):
        if sum(indices) > degree:
            continue
        weights = tuple(i + 1 for i in indices) + (degree + 1 - sum(indices),)
        single = two_layer_row(weights)
        target, remainder = divmod(sum(single) ** packets * weights[0], sum(weights))
        assert remainder == 0
        yield [prod(values) for values in product(single, repeat=packets)], target


def reduce_rows(rows):
    """Exact row reduction. Each nonpivot column gives one zero-mean contrast."""
    matrix = [list(map(Fraction, row)) for row in rows]
    pivots = []
    for col in range(len(matrix[0])):
        rank = len(pivots)
        pivot = next((i for i in range(rank, len(matrix)) if matrix[i][col]), None)
        if pivot is None:
            continue
        matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
        scale = matrix[rank][col]
        row = [value / scale for value in matrix[rank]]
        matrix[rank] = row
        for i, other in enumerate(matrix):
            if i != rank and other[col]:
                factor = other[col]
                matrix[i] = [x - factor * y for x, y in zip(other, row, strict=True)]
        pivots.append(col)
    return pivots, matrix[:len(pivots)]


def check_packets(vocab, packets):
    """Impose UMVU orthogonality on every null contrast in a full likelihood basis."""
    rows, target = zip(*likelihood_rows(vocab, packets), strict=True)
    pivots, reduced = reduce_rows(rows)
    components = list(range(len(rows[0])))
    for pivot, row in zip(pivots, reduced, strict=True):
        for j, coefficient in enumerate(row):
            if coefficient and components[j] != components[pivot]:
                source = components[j]
                components = [components[pivot] if c == source else c for c in components]

    if vocab == 2:
        expected_sizes = [1, 1, packets, packets, 6**packets - 2 - 2 * packets]
        assert sorted(Counter(components).values()) == expected_sizes
    grouped = []
    for row in rows:
        sums = Counter()
        for index, value in zip(components, row, strict=True):
            sums[index] += value
        grouped.append(list(sums.values()))
    rank = len(reduce_rows(grouped)[0])
    augmented = [row + [y] for row, y in zip(grouped, target, strict=True)]
    augmented_rank = len(reduce_rows(augmented)[0])
    assert augmented_rank == rank + 1 and rank == len(set(components))
    print(f"n=3 m=2 V={vocab} B={packets} states={len(components)} grid={len(rows)} "
          f"rank={len(pivots)} classes={len(set(components))} "
          f"restricted={rank} augmented={augmented_rank}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("The checks require Python assertions")
    capacity()
    check_single_packet((1, 2), 6, 24)
    check_single_packet((1, 2, 3), 6, 24)
    for count in (2, 3, 4):
        check_packets(2, count)
    check_packets(3, 2)
