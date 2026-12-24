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
    from wires14 import _cdf, encode_block

    q = np.asarray(raw_rows)
    positions = np.asarray(global_positions)
    if q.ndim != 2 or positions.shape != (len(q),) or positions.dtype.kind not in "iu":
        raise ValueError("Invalid behavior rows or global token positions")
    wire, audit = encode_block(q, positions, key)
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

    return prefixes, support_ids, support_counts, stream.hexdigest(), audit, {
        name: bytes(payload) for name, payload in packed.items()
    }


def score_rows(method, actions, packets, prefix_row, support_row, count_row, vocab,
               raw_rows=None):
    """Decode one estimator's per-position score vector in original row order."""
    from packet_codec import decode_packet

    actions = np.asarray(actions, dtype=np.int64)
    if actions.ndim != 1 or np.any(actions < 0) or np.any(actions >= vocab):
        raise ValueError("Invalid sampled token IDs")
    if method == "L0":
        if raw_rows is None:
            raise ValueError("L0 requires the frozen full-vocabulary behavior rows")
        probability = np.asarray(raw_rows, dtype=np.float64)
        if probability.shape != (len(actions), vocab) or not np.isfinite(probability).all():
            raise ValueError("Invalid L0 probability rows")
        if np.any(probability < 0):
            raise ArithmeticError("Negative L0 probability")
        row_sum = probability.sum(axis=1)
        if np.any(row_sum <= 0) or np.max(np.abs(row_sum - 1)) > 2e-6:
            raise ArithmeticError("L0 row normalization exceeds the frozen tolerance")
        probability = probability / row_sum[:, None]
        score = -probability.astype(np.float32)
        score[np.arange(len(actions)), actions] += 1
        return score
    if method.startswith("MC6."):
        replica = int(method[-1])
        records = []
        payload = packets[f"MC6.{replica}"]
        for row in range(len(actions)):
            support, counts, _ = decode_packet(payload[row*12:(row+1)*12],
                                                vocab=vocab, copies=0)
            records.append((support, np.asarray(counts, dtype=np.float64) / 6))
    elif method.startswith("U."):
        replica = int(method[-1])
        from messages import ORACLE
        evidence = np.frombuffer(packets[f"U.{replica}"], dtype=ORACLE)
        records = []
        for ids, weights in zip(evidence["ids"], evidence["weights"], strict=True):
            active = ids >= 0
            support = tuple(int(x) for x in ids[active])
            estimate = weights[active].astype(np.float64)
            if (not support or len(set(support)) != len(support)
                    or np.any(weights[~active] != 0)
                    or np.any(estimate <= 0) or not np.isfinite(estimate).all()
                    or abs(float(estimate.sum()) - 1) > 1e-12):
                raise ArithmeticError("Invalid frozen conditional-mean message")
            records.append((support, estimate))
    elif method.startswith("C"):
        estimator, replica_text = method.split(".")
        m, replica = int(estimator[1:]), int(replica_text)
        if m not in PREFIXES[1:]:
            raise ValueError(f"Unsupported conditional prefix C{m}")
        records = []
        payload = packets[f"C{m}.{replica}"]
        for row in range(len(actions)):
            support, counts, sums = decode_packet(
                payload[row*12:(row+1)*12], vocab=vocab, copies=m)
            estimate = (np.asarray(counts, dtype=np.float64)
                        + np.asarray(sums, dtype=np.float64)) / (6 * (m + 1))
            records.append((support, estimate))
    else:
        raise ValueError(f"Unknown estimator {method}")

    if len(records) != len(actions):
        raise ValueError("Score records do not align with response tokens")
    score = np.zeros((len(actions), vocab), dtype=np.float32)
    for row, (support, estimate) in enumerate(records):
        if (not support or len(support) != len(estimate)
                or len(set(support)) != len(support)
                or min(support) < 0 or max(support) >= vocab
                or np.any(estimate < 0) or not np.isfinite(estimate).all()
                or abs(float(np.sum(estimate)) - 1) > 1e-12):
            raise ArithmeticError("Invalid reconstructed center")
        score[row, list(support)] = -estimate
        score[row, actions[row]] += 1
    return score


def dense(method, actions, packets, prefix_row, support_row, count_row,
          active, factors, steps, vocab, raw_rows=None):
    """Construct padded, group-weighted logits cotangents for one VJP."""
    score = score_rows(method, actions, packets, prefix_row, support_row,
                       count_row, vocab, raw_rows=raw_rows)
    if len(active) != len(score):
        raise ValueError("Active token indices and score rows disagree")
    factors = np.asarray(factors, dtype=np.float64)
    if factors.shape != (2,) or not np.isfinite(factors).all():
        raise ValueError("Expected two finite per-response group coefficients")
    result = np.zeros((steps * 2, vocab), dtype=np.float32)
    result[active] = score * factors[np.asarray(active) % 2, None]
    return result.reshape(steps, 2, vocab)
