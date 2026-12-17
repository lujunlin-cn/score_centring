"""Conditional-count simulator used by the v1.3 packet experiment."""
from __future__ import annotations

from itertools import combinations
from math import factorial
import hashlib

import numpy as np

from packet_codec import encode_packet


def _compositions(total, size):
    for cuts in combinations(range(1, total), size - 1):
        edges = (0, *cuts, total)
        yield tuple(right - left for left, right in zip(edges, edges[1:]))


def _law(probabilities, draws):
    values = []
    weights = []
    for counts in _compositions(draws, len(probabilities)):
        weight = 1.0
        for count, probability in zip(counts, probabilities):
            weight *= probability**count / factorial(count)
        values.append(counts)
        weights.append(weight)
    weights = np.asarray(weights, dtype=np.float64)
    weights /= weights.sum()
    return values, weights


def _rng(key, replica, position):
    seed = int.from_bytes(
        hashlib.sha256(f"EXP-002/v1.3/c23/{key}/{replica}/{position}".encode()).digest(),
        "little",
    )
    return np.random.Generator(np.random.PCG64(seed))


def make_row(q, *, key, replica, position, draws=6, copies=23):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("q must be a finite nonnegative vector")
    q = q / q.sum()
    rng = _rng(key, replica, position)
    original = rng.choice(len(q), size=draws, p=q)
    support, counts = np.unique(original, return_counts=True)
    support = tuple(int(value) for value in support)
    counts = tuple(int(value) for value in counts)
    local = q[list(support)]
    outcomes, weights = _law(local, draws)
    simulated = np.zeros(len(support), dtype=np.int64)
    for _ in range(copies):
        simulated += outcomes[int(rng.choice(len(outcomes), p=weights))]
    packet = encode_packet(support, counts, tuple(int(value) for value in simulated),
                           vocab=len(q), draws=draws, copies=copies)
    return dict(packet=packet, support=support, counts=counts, summed=tuple(simulated.tolist()),
                mc=np.asarray(counts, dtype=np.float64) / draws,
                c23=(np.asarray(counts, dtype=np.float64) + simulated) / (draws * (copies + 1)))


def make_rows(q_rows, *, key, replica, draws=6, copies=23):
    return [make_row(row, key=key, replica=replica, position=position,
                     draws=draws, copies=copies) for position, row in enumerate(q_rows)]
