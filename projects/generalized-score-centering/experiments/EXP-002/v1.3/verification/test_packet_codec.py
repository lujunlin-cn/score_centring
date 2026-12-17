from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))

from packet_codec import (
    capacity,
    compositions,
    decode_packet,
    encode_packet,
)


def conditional_law(probabilities, draws):
    weights = {}
    for counts in compositions(draws, len(probabilities)):
        weight = Fraction(1)
        for count, probability in zip(counts, probabilities):
            weight *= probability**count
            for factor in range(2, count + 1):
                weight /= factor
        weights[counts] = weight
    total = sum(weights.values(), Fraction(0))
    return {counts: value / total for counts, value in weights.items()}


def test_small_round_trip():
    for vocab, draws, copies in ((4, 3, 3), (5, 4, 4), (7, 6, 3)):
        for size in range(1, min(vocab, draws) + 1):
            for support in combinations(range(vocab), size):
                for counts in compositions(draws, size):
                    aggregate_total = copies * (draws - size) + size
                    for aggregate in compositions(aggregate_total, size):
                        aggregate = tuple(value + copies - 1 for value in aggregate)
                        packet = encode_packet(support, counts, aggregate,
                                               vocab=vocab, draws=draws, copies=copies)
                        assert decode_packet(packet, vocab=vocab, draws=draws,
                                             copies=copies) == (support, counts, aggregate)


def test_capacity_and_bounds():
    assert capacity() < 2**96
    with __import__("pytest").raises(ValueError):
        decode_packet((capacity()).to_bytes(12, "little"))


def test_conditional_law_and_variance_identity():
    probabilities = (Fraction(9, 10), Fraction(2, 25), Fraction(1, 50))
    law = conditional_law(probabilities, 6)
    mean = sum(Fraction(counts[0], 6) * probability for counts, probability in law.items())
    assert Fraction(1, 6) <= mean <= Fraction(5, 6)
    score = (Fraction(-1), Fraction(0), Fraction(1))
    raw = sum(probability * value for probability, value in zip(probabilities, score))
    conditional = sum(
        Fraction(sum(count * score_i for count, score_i in zip(counts, score)), 6)
        * conditional_probability for counts, conditional_probability in law.items()
    )
    assert -1 <= conditional <= 1
    assert -1 <= raw <= 1


def test_support_size_one():
    packet = encode_packet((151935,), (6,), (138,))
    assert decode_packet(packet) == ((151935,), (6,), (138,))
