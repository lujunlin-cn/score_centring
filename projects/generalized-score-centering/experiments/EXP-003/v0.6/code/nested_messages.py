"""Replay exact D14-A messages and derive cumulative conditional-count prefixes."""
from hashlib import sha256

import numpy as np

PREFIXES = (0, 1, 2, 5, 11, 23)
METHODS = ("L0", "MC6.0", "MC6.1", "U.0", "U.1",
           "C1.0", "C1.1", "C2.0", "C2.1", "C5.0", "C5.1",
           "C11.0", "C11.1", "C23.0", "C23.1")


def nested_histograms(raw_rows, global_positions, key, expected_wire):
    """Return prefix sums after replaying every original auxiliary uniform."""
    from c23 import _law, _rng, normalized
    from packet_codec import decode_packet, encode_packet
    from wires14 import _cdf
    from messages import encode

    q = np.asarray(raw_rows)
    positions = np.asarray(global_positions)
    if q.ndim != 2 or positions.shape != (len(q),) or positions.dtype.kind not in "iu":
        raise ValueError("Invalid behavior rows or global token positions")
    wire, audit = encode(q, positions, key)
    if set(wire) != set(expected_wire):
        raise ValueError("Different v0.5 message set")
    for name, payload in wire.items():
        if name not in expected_wire or expected_wire[name] != payload:
            raise ValueError(f"Frozen D14-A packet mismatch: {name}")

    prefixes = np.zeros((len(q), 2, len(PREFIXES), 6), dtype=np.uint8)
    support_ids = np.full((len(q), 2, 6), -1, dtype=np.int32)
    support_counts = np.zeros((len(q), 2, 6), dtype=np.uint8)
    stream = sha256()
    packed = {f"C{m}.{replica}": bytearray()
              for m in PREFIXES[1:] for replica in (0, 1)}

    for row, (raw, global_position) in enumerate(zip(q, positions.tolist(), strict=True)):
        probability = normalized(raw)
        for replica in (0, 1):
            mc = expected_wire[f"MC6.{replica}"][row*12:(row+1)*12]
            support, counts, _ = decode_packet(mc, vocab=len(probability), copies=0)
            masses = probability[list(support)]
            if np.any(masses <= 0):
                raise ArithmeticError("Observed support has a zero sampler mass")

            winner_uniforms = _rng(key, replica, global_position, "winners").random(6)
            sampled = np.searchsorted(_cdf(probability), winner_uniforms, side="right")
            observed, frequency = np.unique(sampled, return_counts=True)
            if (tuple(observed.tolist()), tuple(frequency.tolist())) != (support, counts):
                raise ValueError("Original six-draw support failed exact replay")

            outcomes, weights = _law(masses, 6)
            redraw_uniforms = _rng(key, replica, global_position, "conditional").random(23)
            selected = np.asarray(outcomes, dtype=np.uint8)[
                np.searchsorted(_cdf(weights), redraw_uniforms, side="right")
            ]
            cumulative = np.cumsum(selected, axis=0, dtype=np.uint16)
            for prefix_index, m in enumerate(PREFIXES[1:], start=1):
                prefixes[row, replica, prefix_index, :len(support)] = cumulative[m - 1]
                sums = tuple(int(x) for x in cumulative[m - 1, :len(support)])
                payload = encode_packet(support, counts, sums,
                                        vocab=len(probability), copies=m)
                decoded_support, decoded_counts, decoded_sums = decode_packet(
                    payload, vocab=len(probability), copies=m)
                if (decoded_support != support or decoded_counts != counts
                        or tuple(decoded_sums) != sums):
                    raise ValueError(f"C{m} message failed exact decode round-trip")
                packed[f"C{m}.{replica}"].extend(payload)
                if m == 23:
                    frozen_c23 = expected_wire[f"C23.{replica}"][row*12:(row+1)*12]
                    if payload != frozen_c23:
                        raise ValueError("m=23 nested packet failed byte equality")

            support_ids[row, replica, :len(support)] = support
            support_counts[row, replica, :len(support)] = counts
            stream.update(winner_uniforms.astype("<f8", copy=False))
            stream.update(redraw_uniforms.astype("<f8", copy=False))

    if stream.hexdigest() != audit["aux_sha256"]:
        raise ValueError("Auxiliary RNG stream differs from the original")
    return prefixes, support_ids, support_counts, stream.hexdigest(), audit, {
        name: bytes(payload) for name, payload in packed.items()
    }


def conditional_score(label, actions, packet, vocab):
    """Public decoder for intermediate prefixes, using only the 96-bit records."""
    from packet_codec import decode_packet
    from wires14 import _actions, _check_payload

    actions = _actions(actions, vocab)
    _check_payload(packet, 12 * len(actions))
    m = int(label.split(".")[0][1:])
    if m not in PREFIXES[1:]:
        raise ValueError("Unknown redraw count")
    result = np.zeros((len(actions), vocab), dtype=np.float32)
    for row, token in enumerate(actions):
        span = slice(12 * row, 12 * (row + 1))
        support, counts, sums = decode_packet(packet[span], vocab=vocab, copies=m)
        # v0.5 subtracts the action in FP64 and then casts the score to FP32.
        center = (np.asarray(counts, dtype=np.float64) + sums) / (6 * (m + 1))
        if abs(center.sum() - 1) > 1e-12:
            raise ArithmeticError("Invalid decoded probability mass")
        result[row, token] = 1.
        result[row, list(support)] = (np.asarray(support) == token) - center
    return result
