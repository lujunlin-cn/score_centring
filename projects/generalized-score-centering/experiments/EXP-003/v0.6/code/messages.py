"""Behavior-side evidence and six per-position reconstructions for D14-A."""
from hashlib import sha256
import json

import numpy as np
from c23 import _law, normalized
from packet_codec import decode_packet
import wires14

SEEDS = (2026121401, 2026121402, 2026121403)
VOCAB = 151936
LABELS = ("L0", "TOP32", "TOP128", "MC6.0", "MC6.1", "C23.0", "C23.1",
          "U.0", "U.1", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1")
# The oracle stores the six hit IDs (unused slots -1) and six FP64 weights.
ORACLE = np.dtype([("ids", "<i4", (6,)), ("weights", "<f8", (6,))])
WIDTHS = {"TOP32": 256, "TOP128": 1024, "MC6": 12, "C23": 12, "U": ORACLE.itemsize}


def digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(raw.encode()).hexdigest()


def question_key(phase, seed, question, trace):
    material = f"EXP-002/v1.3/key/{phase}/{seed}/{question['split_index']}/{question['semantic_id']}"
    return digest([sha256(material.encode()).hexdigest(), digest(trace)])


def positions(lengths, pair):
    start = 2 * pair
    n, m = lengths[start:start + 2]
    t, lane = np.nonzero(np.arange(max(n, m))[:, None] < np.array([n, m]))
    return t * 2 + lane, sum(lengths[:start]) + t + lane * n


def conditional_mean(masses):
    counts, probabilities = _law(masses, 6)
    mean = probabilities @ np.asarray(counts, dtype=np.float64) / 6
    if not np.isfinite(mean).all() or abs(float(mean.sum()) - 1) > 1e-12:
        raise ArithmeticError("Invalid conditional mean")
    return mean


def top128(prob):
    cutoff = np.partition(prob, -128)[-128]
    higher = np.flatnonzero(prob > cutoff)
    tied = np.flatnonzero(prob == cutoff)
    chosen = np.concatenate((higher, tied[:128 - len(higher)]))
    if cutoff <= 0 or len(chosen) != 128:
        raise ValueError("Expected 128 nonzero head masses")
    ids = chosen[np.lexsort((chosen, -prob[chosen]))]
    head = np.empty(128, dtype=wires14.TOP)
    head["id"] = ids
    head["logprob"] = np.log(prob[ids])
    return head.tobytes(), int(len(higher) + len(tied) > 128)


def encode(raw, offsets, key):
    # Use the previously verified original draws, conditional stream and codec.
    # Its incidental single-label check is internal. Only the two histogram
    # methods and the deterministic heads are published as candidate messages.
    wires, audit = wires14.encode_block(raw, offsets, key)
    packets = {name: wires[name] for name in LABELS[3:7]}
    packets["TOP32"] = wires["TOP32.0"]
    head = bytearray()
    means = np.zeros((2, len(raw)), dtype=ORACLE)
    means["ids"].fill(-1)
    extra_ties = 0
    for row, values in enumerate(raw):
        prob = normalized(values)
        packet, ties = top128(prob)
        if packet[:256] != packets["TOP32"][row * 256:(row + 1) * 256]:
            raise ValueError("Top-32 is not the prefix of Top-128")
        head.extend(packet)
        extra_ties += ties
        for replica in (0, 1):
            span = slice(row * 12, (row + 1) * 12)
            support, counts, _ = decode_packet(packets[f"MC6.{replica}"][span], vocab=len(prob), copies=0)
            if decode_packet(packets[f"C23.{replica}"][span], vocab=len(prob))[:2] != (support, counts):
                raise ValueError("Six draws changed")
            target = means[replica, row]
            target["ids"][:len(support)] = support
            target["weights"][:len(support)] = conditional_mean(prob[list(support)])
    packets["TOP128"] = bytes(head)
    for replica in (0, 1):
        packets[f"U.{replica}"] = means[replica].tobytes()
    audit["top128_cutoff_ties"] = extra_ties
    audit["wire_bytes"] = {name: len(data) for name, data in packets.items()}
    audit["wire_sha256"] = {name: sha256(data).hexdigest() for name, data in packets.items()}
    if set(packets) != set(LABELS[1:9]):
        raise ValueError("Missing messages")
    for label, data in packets.items():
        wires14._check_payload(data, WIDTHS[label.split(".")[0]] * len(raw))
    return packets, audit


def score(label, actions, packets, vocab=VOCAB):
    if label.startswith(("MC6.", "C23.")):
        return wires14.histogram_scores(actions, packets[label], vocab=vocab,
                                        conditional=label.startswith("C23."))
    if not label.startswith("U."):
        raise ValueError(label)
    evidence = np.frombuffer(packets[label], dtype=ORACLE)
    ids, weights = evidence["ids"], evidence["weights"]
    if (len(ids) != len(actions) or np.any(ids >= vocab) or np.any(ids < -1)
            or np.any(weights[ids < 0]) or np.any(weights[ids >= 0] <= 0)
            or not np.isfinite(weights).all() or np.any(np.abs(weights.sum(1) - 1) > 1e-12)):
        raise ValueError("Invalid conditional-mean evidence")
    values = np.zeros((len(actions), vocab), dtype=np.float32)
    rows, cols = np.nonzero(ids >= 0)
    values[rows, ids[rows, cols]] = -weights[rows, cols]
    values[np.arange(len(actions)), actions] += 1
    return values


def dense(label, direct, actions, packets, active, factors, steps):
    """Subtract at the logit level for the two difference methods before weighting."""
    name = label.removeprefix("D")
    if name in direct:
        value = direct[name]
    else:
        value = score(name, actions, packets)
    output = np.zeros((steps * 2, VOCAB), dtype=np.float32)
    for begin in range(0, len(active), 32):
        part = slice(begin, begin + 32)
        rows = active[part]
        chunk = value[part]
        if name != label:
            chunk = chunk - direct["L0"][part]
        if not np.isfinite(chunk).all():
            raise ArithmeticError("Nonfinite score")
        output[rows] = chunk * factors[rows % 2, None]
    return output.reshape(steps, 2, VOCAB)
