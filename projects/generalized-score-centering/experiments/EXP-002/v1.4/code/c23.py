"""Behaviour-side sampling and reversible histogram messages for EXP-002 v1.3."""
from __future__ import annotations

import hashlib
from math import lgamma, log
import re

import numpy as np

from packet_codec import compositions, encode_packet


def _law(probabilities, draws):
    """Cancel the common product of observed masses to avoid underflow."""
    masses = np.asarray(probabilities, dtype=np.float64)
    if masses.ndim != 1 or not 1 <= len(masses) <= draws or not np.all(
        np.isfinite(masses) & (masses > 0)
    ):
        raise ValueError("Invalid observed probabilities")
    local = masses / masses.max()
    log_local = np.log(local)
    outcomes = list(compositions(draws, len(local)))
    log_weights = []
    for counts in outcomes:
        log_weight = 0.0
        for count, log_prob in zip(counts, log_local, strict=True):
            log_weight += (count - 1) * float(log_prob) - lgamma(count + 1)
        log_weights.append(log_weight)
    log_weights = np.asarray(log_weights, dtype=np.float64)
    log_weights -= np.max(log_weights)
    weights = np.exp(log_weights)
    return outcomes, weights / weights.sum()


def _rng(key, replica, position, domain):
    if not re.fullmatch("[0-9a-f]{64}", key) or replica not in (0, 1) or position < 0:
        raise ValueError("Invalid auxiliary stream identity")
    material = f"EXP-002/v1.3/{key}/{replica}/{position}/{domain}".encode("ascii")
    seed = int.from_bytes(hashlib.sha256(material).digest(), "little")
    return np.random.Generator(np.random.PCG64(seed))


def derive_key(*, semantic_id, seed, phase, group):
    """Derive a unique 256-bit auxiliary key from a frozen group identity."""
    if not isinstance(semantic_id, str) or not semantic_id:
        raise ValueError("Missing semantic group identity")
    if type(seed) is not int or type(group) is not int or group < 0:
        raise ValueError("Invalid group identity")
    if phase not in ("development", "smoke"):
        raise ValueError("Invalid phase")
    material = f"EXP-002/v1.3/key/{phase}/{seed}/{group}/{semantic_id}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def normalized(q):
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1 or not np.isfinite(q).all() or np.any(q < 0):
        raise ValueError("Invalid probability row")
    total = q.sum()
    if abs(total - 1.) > 2e-6:
        raise ValueError("Raw probability row outside tolerance")
    return q / total


def simulate(observed, draws, copies, rng):
    outcomes, weights = _law(observed, draws)
    samples = rng.choice(len(outcomes), size=copies, p=weights)
    return tuple(np.asarray(outcomes)[samples].sum(axis=0).tolist())


def make_row(q, *, key, replica, position, draws=6, copies=23):
    q = normalized(q)
    rng = _rng(key, replica, position, "winners")
    original = rng.choice(len(q), size=draws, replace=True, p=q)
    ids, frequency = np.unique(original, return_counts=True)
    support, counts = tuple(ids.tolist()), tuple(frequency.tolist())
    summed = simulate(q[ids], draws, copies, _rng(key, replica, position, "conditional"))
    packet = encode_packet(support, counts, summed, vocab=len(q), draws=draws, copies=copies)
    # With zero side copies the aggregate has exactly one state per histogram.
    plain = encode_packet(support, counts, (0,) * len(ids), vocab=len(q), draws=draws, copies=0)
    first = int(original[0])
    return dict(packet=packet, plain=plain, first=first, first_mass=float(q[first]),
                support=support, counts=counts, summed=summed,
                mc=frequency / draws, c23=(frequency + summed) / (draws * (copies + 1)))


def make_rows(q_rows, *, key, replica, draws=6, copies=23):
    return [make_row(row, key=key, replica=replica, position=position,
                     draws=draws, copies=copies) for position, row in enumerate(q_rows)]
