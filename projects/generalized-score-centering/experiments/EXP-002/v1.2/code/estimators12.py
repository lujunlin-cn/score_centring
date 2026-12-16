"""EXP-002 v1.2 CPU construction of sparse auxiliary score-error coefficients.

Each global position is a zero-based offset in the group after concatenating
the eight unpadded answers in response order. Block row order is preserved.
Only group_payload reorders rows, so a partition or scheduling change cannot
affect the random draws or the recorded wire bytes.
"""
from dataclasses import dataclass
import hashlib
import math
import struct
from time import perf_counter

import numpy as np


METHODS = ("MC", "P", "Ptail", "G", "J", "C24", "C32", "MC24", "MC32", "TOP32")
GAMMA = 0.7378079135542791
RATIO = 4096
LOWER = math.log(RATIO) / (RATIO - 1)
UPPER = RATIO * LOWER
PAIR = struct.Struct("<Id")
ID_BITS = 18
ATOL = 2e-6


def _digest(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def _rng(key, replica, domain, index):
    material = f"EXP-002/v1.2/aux/{key}/{replica}/{domain}/{index}".encode("ascii")
    seed = int.from_bytes(hashlib.sha256(material).digest(), "little")
    return np.random.Generator(np.random.PCG64(seed))


def _uniform(key, replica, domain, index, size):
    bits = _rng(key, replica, domain, index).bit_generator.random_raw(size)
    bits >>= np.uint64(12)
    u = bits.astype(np.float64)
    u += 0.5
    u *= 2.0 ** -52
    return u


def _clocks(key, replica, domain, index, vocab):
    times = _uniform(key, replica, domain, index, vocab)
    np.negative(times, out=times)
    np.log1p(times, out=times)
    return np.negative(times, out=times)


def _race(times, probability):
    with np.errstate(divide="ignore"):
        arrival = times / probability
    winner = int(np.argmin(arrival))
    first = arrival[winner]
    if not np.isfinite(first) or first <= 0 or probability[winner] <= 0:
        raise ArithmeticError("Invalid exponential race")
    return winner, int(np.count_nonzero(arrival == first) - 1)


def _validate_rows(values, name):
    if not isinstance(values, np.ndarray) or values.ndim != 2 or values.dtype != np.float32:
        raise ValueError(f"{name} must be a two-dimensional FP32 array")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError(f"Invalid {name} probability")
    sums = values.sum(axis=1, dtype=np.float64)
    if np.any(np.abs(sums - 1) > ATOL):
        raise ValueError(f"{name} row normalization exceeds {ATOL}")
    return sums


def _head(q):
    k = min(len(q), 32)
    threshold = np.partition(q, len(q) - k)[len(q) - k]
    upper = np.flatnonzero(q > threshold)
    ties = np.flatnonzero(q == threshold)
    ids = np.concatenate((upper, ties[:k-len(upper)]))
    return ids[np.lexsort((ids, -q[ids]))]


def _probability_message(ids, q):
    raw = b"".join(PAIR.pack(int(i), float(q[i])) for i in ids)
    decoded = list(PAIR.iter_unpack(raw))
    if len(decoded) != len(ids) or any(i != expected or prob != q[i]
                                      for (i, prob), expected in zip(decoded, ids)):
        raise ArithmeticError("ID/probability payload replay mismatch")
    return raw, decoded


def _proportional_tail(p, decoded):
    """Exact transmitted masses, with the unobserved mass proportional to p."""
    ids = np.array([i for i, _ in decoded], dtype=np.int64)
    head = np.array([v for _, v in decoded], dtype=np.float64)
    mass = 1.0 - math.fsum(head)
    if mass < -1e-14:
        raise ArithmeticError("Head probability mass exceeds one")
    # Avoid catastrophic cancellation when the learner head has mass near one.
    tail = p.copy()
    tail[ids] = 0.
    denom = tail.sum(dtype=np.float64)
    if denom == 0:
        if mass > 1.e-14:
            raise ArithmeticError("Positive residual mass and no learner tail")
        return 0., ids, -head
    factor = max(mass, 0.) / denom
    return -factor, ids, factor*p[ids] - head


def _clock_coefficients(p, clocks, winner, time, stats):
    """Construct a=f_X e_X-gamma L from the information available to a decoder."""
    deficit = time*p - clocks
    deficit[winner] = 0.
    losers = np.flatnonzero(deficit > 0)
    weights = -GAMMA * (1. + deficit[losers])
    selected = 1.0 - GAMMA * min(1., time*p[winner]/clocks[winner])
    selected -= GAMMA * max(time*p[winner] - clocks[winner], 0.)
    indices = np.append(losers, winner)
    values = np.append(weights, selected)
    stats["losers"] += len(losers)
    return float(values.sum()) - 1., indices, -values


def _packet(winner, q_winner, clocks, dither, bits):
    vocab = len(clocks)
    bins = (1 << bits)//vocab - 2
    h = math.log(RATIO)/bins
    time = clocks[winner]/q_winner
    index = bins + 1
    if LOWER <= time <= UPPER:
        index = math.floor(math.log(time/LOWER)/h + dither)
        if not 0 <= index <= bins:
            raise ArithmeticError("Clock packet at ambiguous boundary")
    return (winner + vocab*index).to_bytes(bits//8, "little")


def _decode_packet(payload, p, clocks, dither, stats):
    bits = 8*len(payload)
    if bits not in (24, 32):
        raise ValueError("Clock payload requires exactly three or four bytes")
    vocab = len(p)
    bins = (1 << bits)//vocab - 2
    index, winner = divmod(int.from_bytes(payload, "little"), vocab)
    if index > bins + 1:
        raise ArithmeticError("Invalid clock code point")
    if index == bins + 1:
        stats["fallback"] += 1
        return 0., [winner], [-1.]
    time = LOWER * math.exp(math.log(RATIO)/bins * (index-dither))
    return _clock_coefficients(p, clocks, winner, time, stats)


def _extra_mask(key, replica, total, bits):
    extra = (bits * total)//ID_BITS - total
    order = _rng(key, replica, f"perm{bits}", total).permutation(total)
    selected = np.zeros(total, dtype=np.bool_)
    selected[order[:extra]] = True
    return selected


def _pack_ids(ids):
    """Pack 18-bit fields least-significant bit first, with zero end padding."""
    data = bytearray()
    buffer = 0
    used = 0
    for value in ids:
        i = int(value)
        if not 0 <= i < (1 << ID_BITS):
            raise ValueError("Invalid packed ID")
        buffer |= i << used
        used += ID_BITS
        while used >= 8:
            data.append(buffer & 255)
            buffer >>= 8
            used -= 8
    if used:
        data.append(buffer)
    return bytes(data)


def _unpack_ids(raw, count):
    if len(raw) != (count*ID_BITS + 7)//8:
        raise ArithmeticError("Incorrect packed ID length")
    ids = []
    buffer = used = 0
    for octet in raw:
        buffer |= octet << used
        used += 8
        if used >= ID_BITS:
            ids.append(buffer & ((1 << ID_BITS) - 1))
            buffer >>= ID_BITS
            used -= ID_BITS
    if buffer or len(ids) != count:
        raise ArithmeticError("Invalid padding or packed ID count")
    return ids


@dataclass
class EstimatorBlock:
    positions: np.ndarray
    key: str
    replica: int
    total_tokens: int
    vocab: int
    metadata: dict
    _coefficients: dict
    _wire: dict
    _q_sums: np.ndarray
    _p_sums: np.ndarray

    def sparse(self, method):
        """Return alpha, row, col, delta for q+alpha[:,None]*p+scatter(delta).

        Scatter-add even for repeated coordinates. For Ptail and TOP32, the
        transmitted head entries cancel exactly, so set them to zero directly.
        """
        return self._coefficients[method]

    def payload(self, method):
        if method not in METHODS:
            raise ValueError(f"Unknown estimator {method}")
        if method in ("MC24", "MC32"):
            return group_payload([self], method)
        return b"".join(self._wire[method])

    def cotangent(self, method, q_raw, p):
        if method not in METHODS:
            raise ValueError(f"Unknown estimator {method}")
        for values, label in ((q_raw, "q"), (p, "p")):
            if values.shape != (len(self.positions), self.vocab) or values.dtype != np.float32:
                raise ValueError("Input probabilities changed")
            if _digest(values) != self.metadata[label + "_sha256"]:
                raise ValueError("Input probabilities changed")
        alpha, row, col, delta = self.sparse(method)
        output = np.empty_like(q_raw, dtype=np.float32, order="C")
        for start in range(0, len(output), 8):
            stop = min(start + 8, len(output))
            segment = slice(start, stop)
            dense = q_raw[segment].astype(np.float64)
            dense /= self._q_sums[segment, None]
            correction = p[segment].astype(np.float64)
            correction /= self._p_sums[segment, None]
            correction *= alpha[segment, None]
            dense += correction
            select = (row >= start) & (row < stop)
            indices = (row[select] - start, col[select])
            if method in ("Ptail", "TOP32"):
                dense[indices] = 0.
            else:
                np.add.at(dense, indices, delta[select])
            output[segment] = dense
        if not np.isfinite(output).all():
            raise ArithmeticError("Non-finite error cotangent")
        return output


def _coalesce(entries):
    alpha, row, col, delta = [], [], [], []
    for index, (factor, ids, weights) in enumerate(entries):
        alpha.append(factor)
        row.extend([index] * len(ids))
        col.extend(ids)
        delta.extend(weights)
    return (np.asarray(alpha, dtype=np.float64), np.asarray(row, dtype=np.int64),
            np.asarray(col, dtype=np.int64), np.asarray(delta, dtype=np.float64))


def build_block(q_raw, p, *, key, positions, total_tokens, replica):
    """Build a replayable artifact using only O(vocab) dense temporary memory."""
    started = perf_counter()
    if (not isinstance(key, str) or len(key) != 64
            or any(ch not in "0123456789abcdefABCDEF" for ch in key)):
        raise ValueError("Expected a SHA-256 hex key")
    key = key.lower()
    if type(replica) is not int or replica not in (0, 1):
        raise ValueError("Expected replica 0 or 1")
    if type(total_tokens) is not int or not 1 <= total_tokens <= 8*1024:
        raise ValueError("Invalid group token count")
    q_sums = _validate_rows(q_raw, "q_raw")
    p_sums = _validate_rows(p, "p")
    n, vocab = q_raw.shape
    if p.shape != q_raw.shape or not 2 <= vocab <= 1 << ID_BITS or not 1 <= n <= total_tokens:
        raise ValueError("Invalid block shape")
    positions = np.asarray(positions)
    if (positions.shape != (n,) or positions.dtype.kind not in "iu"
            or np.any(positions < 0) or np.any(positions >= total_tokens)
            or len(np.unique(positions)) != n):
        raise ValueError("Invalid or duplicate group positions")
    positions = positions.astype(np.int64)
    methods = {method: [] for method in METHODS}
    messages = {method: [] for method in METHODS}
    masks = {bits: _extra_mask(key, replica, total_tokens, bits) for bits in (24, 32)}
    diagnostic = {method: {"losers": 0, "fallback": 0} for method in ("J", "C24", "C32")}
    ties = {"q": 0, "p": 0, "extra24": 0, "extra32": 0}
    matches = 0
    elapsed = {"normalize": 0., "aux": 0., "P": 0., "Ptail": 0., "G": 0., "J": 0.,
               "C24": 0., "C32": 0., "MC24": 0., "MC32": 0., "TOP32": 0.}
    clock_hash = hashlib.sha256()
    for row, pos in enumerate(positions.tolist()):
        before = perf_counter()
        q = q_raw[row].astype(np.float64) / q_sums[row]
        learner = p[row].astype(np.float64) / p_sums[row]
        elapsed["normalize"] += perf_counter() - before
        before = perf_counter()
        clocks = _clocks(key, replica, "primary", pos, vocab)
        # Bind the actual clock stream and both endpoint values used at replay.
        clock_hash.update(memoryview(clocks).cast("B"))
        winner, tie_count = _race(clocks, q)
        ties["q"] += tie_count
        mc_id = struct.pack("<I", winner)
        messages["MC"].append(mc_id)
        methods["MC"].append((0., [winner], [-1.]))
        elapsed["aux"] += perf_counter() - before

        before = perf_counter()
        payload, decoded = _probability_message([winner], q)
        received, prob = decoded[0]
        for method in ("P", "Ptail", "J"):
            messages[method].append(payload)
        methods["P"].append((0., [received], [-1.]))
        elapsed["P"] += perf_counter() - before
        before = perf_counter()
        methods["Ptail"].append(_proportional_tail(learner, decoded))
        elapsed["Ptail"] += perf_counter() - before

        before = perf_counter()
        second, tie_count = _race(clocks, learner)
        ties["p"] += tie_count
        matches += int(winner == second)
        if winner != second and np.array_equal(q, learner):
            raise ArithmeticError("Identical distributions gave different winners")
        messages["G"].append(mc_id)
        if winner == second:
            methods["G"].append((-1., [], []))
        else:
            methods["G"].append((-1., [winner, second], [-1., 1.]))
        elapsed["G"] += perf_counter() - before

        before = perf_counter()
        time = clocks[received] / prob
        methods["J"].append(_clock_coefficients(learner, clocks, received, time, diagnostic["J"]))
        elapsed["J"] += perf_counter() - before

        for bits in (24, 32):
            method = f"C{bits}"
            before = perf_counter()
            dither = float(_uniform(key, replica, method + "/dither", pos, 1)[0])
            packet = _packet(winner, q[winner], clocks, dither, bits)
            if int.from_bytes(packet, "little") % vocab != winner:
                raise ArithmeticError("Clock packet changed winner")
            messages[method].append(packet)
            methods[method].append(_decode_packet(packet, learner, clocks, dither, diagnostic[method]))
            elapsed[method] += perf_counter() - before

            method = f"MC{bits}"
            before = perf_counter()
            ids = [winner]
            if masks[bits][pos]:
                extra = _clocks(key, replica, method + "/extra", pos, vocab)
                other, tied = _race(extra, q)
                ties[f"extra{bits}"] += tied
                ids.append(other)
            messages[method].append(tuple(ids))
            methods[method].append((0., ids, [-1. / len(ids)] * len(ids)))
            elapsed[method] += perf_counter() - before

        before = perf_counter()
        data, head = _probability_message(_head(q), q)
        messages["TOP32"].append(data)
        methods["TOP32"].append(_proportional_tail(learner, head))
        elapsed["TOP32"] += perf_counter() - before

    coefficients = {name: _coalesce(entries) for name, entries in methods.items()}
    for factor, _, _, values in coefficients.values():
        if not np.isfinite(factor).all() or not np.isfinite(values).all():
            raise ArithmeticError("Non-finite sparse coefficients")
    metadata = dict(key=key, replica=replica, positions=positions.tolist(),
                    total_tokens=total_tokens,
                    rows=n, vocab=vocab, q_sha256=_digest(q_raw), p_sha256=_digest(p),
                    q_row_error=float(np.abs(q_sums-1.).max()), p_row_error=float(np.abs(p_sums-1.).max()),
                    q_zeros=int(n*vocab-np.count_nonzero(q_raw)), p_zeros=int(n*vocab-np.count_nonzero(p)),
                    gamma=GAMMA, ratio=RATIO, matches=matches, ties=ties, diagnostics=diagnostic,
                    clock_sha256=clock_hash.hexdigest(), prng="PCG64_SHA256_midpoint52_log1p",
                    extras={f"MC{bits}": int(mask[positions].sum()) for bits, mask in masks.items()},
                    payload_bytes={method: sum(map(len, messages[method])) for method in METHODS
                                   if method not in ("MC24", "MC32")},
                    payload_sha256={method: _digest_bytes(b"".join(messages[method]))
                                    for method in METHODS if method not in ("MC24", "MC32")},
                    seconds=elapsed, build_s=perf_counter()-started)
    return EstimatorBlock(positions, key, replica, total_tokens, vocab, metadata, coefficients,
                          messages, q_sums, p_sums)


def group_payload(blocks, method):
    """Encode and verify a complete replica in global response-position order."""
    blocks = list(blocks)
    if not blocks or method not in METHODS:
        raise ValueError("Expected complete blocks and a known estimator")
    first = blocks[0]
    signature = (first.key, first.replica, first.total_tokens, first.vocab)
    output = [None] * first.total_tokens
    for block in blocks:
        if (block.key, block.replica, block.total_tokens, block.vocab) != signature:
            raise ValueError("Blocks from different replicas or groups")
        for pos, msg in zip(block.positions, block._wire[method], strict=True):
            if output[pos] is not None:
                raise ValueError("Repeated group position")
            output[pos] = msg
    if any(item is None for item in output):
        raise ValueError("Missing group position")
    if method in ("MC24", "MC32"):
        bits = int(method[-2:])
        ids = [value for row in output for value in row]
        packet = _pack_ids(ids)
        if (_unpack_ids(packet, bits * first.total_tokens // ID_BITS) != ids
                or len(packet) * 8 > bits * first.total_tokens):
            raise ArithmeticError("Packed MC payload exceeds cap or replay failed")
        return packet
    return b"".join(output)
