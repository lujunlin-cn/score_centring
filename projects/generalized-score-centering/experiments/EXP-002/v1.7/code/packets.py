"""Couple the unconditioned and conditional packets using one common sample."""
from hashlib import sha256
from time import perf_counter

import numpy as np

from c23 import _rng, normalized, simulate
from packet_codec import encode_packet, decode_packet


def encode(rows, positions, key, costs):
    plain, joint = bytearray(), bytearray()
    n = rows.shape[1]
    for raw, pos in zip(rows, positions, strict=True):
        start = perf_counter()
        prob = normalized(raw)
        hits = _rng(key, 0, int(pos), "winners").choice(n, size=6, replace=True, p=prob)
        ids, freq = np.unique(hits, return_counts=True)
        support, counts = tuple(ids.tolist()), tuple(freq.tolist())
        costs["draw6_s"] += perf_counter() - start

        start = perf_counter()
        message = encode_packet(support, counts, (0,) * len(support), vocab=n, copies=0)
        plain.extend(message)
        costs["MC6_encode_s"] += perf_counter() - start
        start = perf_counter()
        summed = simulate(prob[ids], 6, 23, _rng(key, 0, int(pos), "conditional"))
        costs["conditional_s"] += perf_counter() - start
        start = perf_counter()
        extended = encode_packet(support, counts, summed, vocab=n, copies=23)
        joint.extend(extended)
        costs["C23_encode_s"] += perf_counter() - start
        if (decode_packet(message, vocab=n, copies=0) != (support, counts, (0,) * len(support))
                or decode_packet(extended, vocab=n, copies=23) != (support, counts, summed)):
            raise ValueError("Packet round trip or common sample failed")
    return {"MC6": bytes(plain), "C23": bytes(joint)}


def decode(payload, active, shape, copies):
    if copies not in (0, 23) or len(payload) != 12 * len(active):
        raise ValueError("Unexpected message size or format")
    n = shape[-1]
    dense = np.zeros(shape, np.float32)
    flat = dense.reshape(-1, n)
    for i, row in enumerate(active):
        ids, counts, summed = decode_packet(payload[12*i:12*i+12], vocab=n, copies=copies)
        flat[row, list(ids)] = (np.asarray(counts) + summed) / (6 * (1 + copies))
    return dense


def packet_digest(pairs):
    return {name: sha256(b"".join(p[name] for p in pairs)).hexdigest()
            for name in ("MC6", "C23")}
