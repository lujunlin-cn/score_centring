"""Finite-state moments and rational row reduction."""
from fractions import Fraction as Q
from itertools import product
from math import prod


def vector(*values):
    return tuple(map(Q, values))


def eye(n):
    return tuple(vector(*(i == j for j in range(n))) for i in range(n))


def scale(a, v):
    return tuple(a * x for x in v)


def add(v, w):
    return tuple(x + y for x, y in zip(v, w, strict=True))


def sub(v, w):
    return add(v, scale(-1, w))


def dot(v, w):
    return sum((x * y for x, y in zip(v, w, strict=True)), Q(0))


def norm2(v):
    return dot(v, v)


def matvec(matrix, v):
    return tuple(dot(row, v) for row in matrix)


def transpose(matrix):
    return tuple(zip(*matrix, strict=True))


def mean(weights, values):
    return dot(weights, values)


def vector_mean(weights, values):
    return tuple(mean(weights, column) for column in transpose(values))


def moments(weights, values):
    first = mean(weights, values)
    second = mean(weights, (v * v for v in values))
    return first, second, second - first * first


def vector_moments(weights, values):
    first = vector_mean(weights, values)
    second = mean(weights, map(norm2, values))
    return first, second, second - norm2(first)


def trajectories(*distributions):
    for state in product(*(tuple(d) for d in distributions)):
        weight = prod(d[action] for d, action in zip(distributions, state, strict=True))
        yield state, weight


def covariance(weights, left, right):
    return mean(weights, (a * b for a, b in zip(left, right, strict=True))) - (
        mean(weights, left) * mean(weights, right)
    )


def rref(matrix, columns):
    rows = [list(map(Q, row)) for row in matrix]
    pivots = []
    for col in range(columns):
        pivot_row = len(pivots)
        source = next((i for i in range(pivot_row, len(rows)) if rows[i][col]), None)
        if source is None:
            continue
        rows[pivot_row], rows[source] = rows[source], rows[pivot_row]
        rows[pivot_row] = list(scale(1 / rows[pivot_row][col], rows[pivot_row]))
        for i, row in enumerate(rows):
            if i != pivot_row and row[col]:
                rows[i] = list(sub(row, scale(row[col], rows[pivot_row])))
        pivots.append(col)
    return tuple(map(tuple, rows)), tuple(pivots)


def rank(matrix):
    return len(rref(matrix, len(matrix[0]))[1])


def solve(matrix, rhs):
    """Return a particular solution and a basis of the homogeneous kernel."""
    columns = len(matrix[0])
    rows, pivots = rref(tuple((*row, y) for row, y in zip(matrix, rhs, strict=True)), columns)
    if any(not any(row[:-1]) and row[-1] for row in rows):
        raise ValueError("Inconsistent linear system")
    solution = [Q(0)] * columns
    for i, col in enumerate(pivots):
        solution[col] = rows[i][-1]
    kernel = []
    for free in range(columns):
        if free in pivots:
            continue
        v = list(eye(columns)[free])
        for i, col in enumerate(pivots):
            v[col] = -rows[i][free]
        kernel.append(tuple(v))
    return tuple(solution), tuple(kernel)


def quadratic(coefficients, x):
    constant, linear, square = coefficients
    return constant + x * (linear + x * square)


def minimum(coefficients):
    _, linear, square = coefficients
    if square <= 0:
        raise ValueError("Expected a strictly convex quadratic")
    return -linear / (2 * square)
