"""Exact 96-bit C23 packet codec for EXP-002 v1.3.

The packet stores the support S, one six-draw histogram K, and the
componentwise total of 23 conditional histograms. It is deliberately
independent of model code and uses integer combinatorial ranks only.
"""
from __future__ import annotations

from itertools import combinations
from math import comb


def _rank_subset(indices):
    return sum(comb(value, pos + 1) for pos, value in enumerate(indices))


def _unrank_subset(rank, size, universe):
    result = []
    for remaining in range(size, 0, -1):
        low, high = remaining - 1, universe
        while high - low > 1:
            middle = (low + high) // 2
            if comb(middle, remaining) <= rank:
                low = middle
            else:
                high = middle
        result.append(low)
        rank -= comb(low, remaining)
        universe = low
    if rank:
        raise ValueError("invalid subset rank")
    return tuple(reversed(result))


def _rank_composition(values):
    total = 0
    cuts = []
    for value in values[:-1]:
        total += value
        cuts.append(total - 1)
    return _rank_subset(cuts)


def _unrank_composition(rank, size, total):
    cuts = (-1, *_unrank_subset(rank, size - 1, total - 1), total - 1)
    return tuple(right - left for left, right in zip(cuts, cuts[1:]))


def _segments(vocab, draws, copies):
    total = 0
    for size in range(1, min(vocab, draws) + 1):
        histogram_states = comb(draws - 1, size - 1)
        conditional_states = comb(copies * (draws - size) + size - 1, size - 1)
        span = comb(vocab, size) * histogram_states * conditional_states
        yield size, total, total + span, histogram_states, conditional_states
        total += span


def capacity(vocab=151936, draws=6, copies=23):
    return sum(end - start for _, start, end, _, _ in _segments(vocab, draws, copies))


def encode(support, counts, summed, *, vocab=151936, draws=6, copies=23):
    support = tuple(support)
    counts = tuple(counts)
    summed = tuple(summed)
    size = len(support)
    if not 0 < size <= min(vocab, draws):
        raise ValueError("invalid support size")
    if support != tuple(sorted(set(support))) or support[0] < 0 or support[-1] >= vocab:
        raise ValueError("invalid support")
    if len(counts) != size or len(summed) != size or min(counts) < 1:
        raise ValueError("invalid count dimensions")
    if sum(counts) != draws or min(summed) < copies or sum(summed) != copies * draws:
        raise ValueError("invalid conditional aggregate")
    for current_size, start, _, histogram_states, conditional_states in _segments(
        vocab, draws, copies
    ):
        if current_size == size:
            adjusted = tuple(value - copies + 1 for value in summed)
            support_rank = _rank_subset(support)
            histogram_rank = _rank_composition(counts)
            conditional_rank = _rank_composition(adjusted)
            return start + (support_rank * histogram_states + histogram_rank) * conditional_states + conditional_rank
    raise AssertionError("unreachable")


def decode(code, *, vocab=151936, draws=6, copies=23):
    if code < 0:
        raise ValueError("negative code")
    for size, start, end, histogram_states, conditional_states in _segments(
        vocab, draws, copies
    ):
        if not start <= code < end:
            continue
        quotient, conditional_rank = divmod(code - start, conditional_states)
        support_rank, histogram_rank = divmod(quotient, histogram_states)
        support = _unrank_subset(support_rank, size, vocab)
        counts = _unrank_composition(histogram_rank, size, draws)
        adjusted = _unrank_composition(
            conditional_rank, size, copies * (draws - size) + size
        )
        summed = tuple(value + copies - 1 for value in adjusted)
        return support, counts, summed
    raise ValueError("code outside C23 state space")


def encode_packet(support, counts, summed, *, vocab=151936, draws=6, copies=23):
    code = encode(support, counts, summed, vocab=vocab, draws=draws, copies=copies)
    if code >= 1 << 96:
        raise ValueError("C23 packet exceeds 96 bits")
    return code.to_bytes(12, "little")


def decode_packet(packet, *, vocab=151936, draws=6, copies=23):
    if len(packet) != 12:
        raise ValueError("C23 packet must be 12 bytes")
    return decode(int.from_bytes(packet, "little"), vocab=vocab, draws=draws, copies=copies)


def compositions(total, size):
    for cuts in combinations(range(1, total), size - 1):
        edges = (0, *cuts, total)
        yield tuple(right - left for left, right in zip(edges, edges[1:]))
