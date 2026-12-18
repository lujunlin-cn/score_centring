"""The decoder accepts wire bytes and public dimensions only."""
import numpy as np

from c23 import normalized
from packet_codec import decode_packet


def decode_estimate(packet, vocab, *, conditional=True):
    copies = 23 if conditional else 0
    support, counts, summed = decode_packet(packet, vocab=vocab, copies=copies)
    estimate = np.zeros(vocab, dtype=np.float64)
    estimate[list(support)] = (np.asarray(counts) + summed) / (6 * (copies + 1))
    if abs(estimate.sum() - 1.) > 1e-12:
        raise ArithmeticError("Decoded probability mass changed")
    return estimate


def score_error(packet, q):
    truth = normalized(q)
    return truth - decode_estimate(packet, len(truth))


def batch_score_errors(packets, q_rows):
    q_rows = np.asarray(q_rows)
    if q_rows.ndim != 2 or len(packets) != len(q_rows):
        raise ValueError("Packet count and q rows differ")
    result = np.stack([score_error(packet, row) for packet, row in zip(packets, q_rows, strict=True)])
    if np.max(np.abs(result.sum(axis=1))) > 1e-12:
        raise ArithmeticError("Score-error rows do not conserve mass")
    return result
