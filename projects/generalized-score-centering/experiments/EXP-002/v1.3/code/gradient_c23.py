"""Dense C23 score-error construction for integration into the v1.3 learner.

This module only builds the evaluator-side cotangent. It never transmits q.
The evaluator may use its local full q and p arrays, while the packet itself
contains only support, original counts, and the conditional aggregate.
"""
from __future__ import annotations

import numpy as np

from packet_codec import decode_packet


def decode_estimate(packet: bytes, q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("q must be a finite nonnegative vector")
    q = q / q.sum()
    support, counts, summed = decode_packet(packet, vocab=len(q))
    estimate = np.zeros_like(q)
    values = (np.asarray(counts, dtype=np.float64) + np.asarray(summed, dtype=np.float64)) / 144.0
    estimate[np.asarray(support, dtype=np.int64)] = values
    if abs(float(estimate.sum()) - 1.0) > 1e-12:
        raise ArithmeticError("decoded estimate is not normalized")
    return estimate


def score_error(packet: bytes, q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("q must be a finite nonnegative vector")
    q = q / q.sum()
    return q - decode_estimate(packet, q)


def batch_score_errors(packets, q_rows: np.ndarray) -> np.ndarray:
    q_rows = np.asarray(q_rows, dtype=np.float64)
    if q_rows.ndim != 2 or len(packets) != len(q_rows):
        raise ValueError("packet count and q rows differ")
    result = np.stack([score_error(packet, row) for packet, row in zip(packets, q_rows, strict=True)])
    if np.max(np.abs(result.sum(axis=1))) > 1e-12:
        raise ArithmeticError("score-error rows do not conserve mass")
    return result
