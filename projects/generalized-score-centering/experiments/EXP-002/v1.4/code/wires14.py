"""EXP-002 v1.4 behavior packets and per-token, unweighted score derivatives."""
from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter


JAX_ROOT = Path(os.environ.get("EXP002_JAX_ROOT", "/tmp/gsc-tail-1217-jax-923bc"))
LOSSES = Path(os.environ.get(
    "EXP002_LOSSES", "/root/work/hajimi2026/exp002-v12-1216/tail-check-1217-a/losses.py"
))
LOSSES_SHA256 = "c9094e9663d1770badcfc0327c41aa201e408dd0b868d6656444c4f497b04820"

if __name__ == "__main__":
    # The CPU subprocess has its own JAX and NumPy dependency directory.
    sys.path.insert(0, str(JAX_ROOT))

import numpy as np


TOP = np.dtype([("id", "<i4"), ("logprob", "<f4")])
SINGLE = np.dtype([("id", "<i4"), ("prob", "<f8")])
WIRE_BYTES = {
    "TOP32.0": 256, "Ptail.0": 12, "Ptail.1": 12,
    "MC6.0": 12, "MC6.1": 12, "C23.0": 12, "C23.1": 12,
}
AUTHOR_LABELS = ("L0", "TOP32.0", "Ptail.0", "Ptail.1")
BATCH = 16


def _elapsed(timing, key, start):
    end = perf_counter()
    timing[key] = timing.get(key, 0.) + (end - start)
    return end


def _shape(q):
    if (not isinstance(q, np.ndarray) or q.dtype != np.float32 or q.ndim != 2
            or not len(q) or not 32 <= q.shape[1] <= 151936):
        raise ValueError("Expected nonempty FP32 behavior rows with at least 32 entries")
    return q.shape


def _actions(actions, vocab):
    values = np.asarray(actions)
    if (values.ndim != 1 or not len(values) or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values >= vocab)):
        raise ValueError("Invalid action IDs")
    return np.ascontiguousarray(values, dtype="<i4")


def _check_payload(payload, size):
    if not isinstance(payload, bytes) or len(payload) != size:
        raise ValueError(f"Expected exactly {size} wire bytes")


def _top32(prob):
    cutoff = np.partition(prob, -32)[-32]
    higher = np.flatnonzero(prob > cutoff)
    tied = np.flatnonzero(prob == cutoff)
    chosen = np.concatenate((higher, tied[:32-len(higher)]))
    ids = chosen[np.lexsort((chosen, -prob[chosen]))]
    if cutoff <= 0:
        raise ValueError("TOP32 needs 32 positive masses for finite log probabilities")
    head = np.empty(32, dtype=TOP)
    head["id"] = ids
    head["logprob"] = np.log(prob[ids])
    return head.tobytes(), int(len(higher) + len(tied) > 32)


def _cdf(prob):
    # Match the FP64 cumulative sum and right-sided search of Generator.choice.
    cumulative = np.cumsum(prob, dtype=np.float64)
    cumulative /= cumulative[-1]
    return cumulative


def _resample(observed, uniforms):
    """Only masses of observed IDs enter the conditional encoder."""
    from c23 import _law

    outcomes, weights = _law(observed, 6)
    indices = np.searchsorted(_cdf(weights), uniforms, side="right")
    return tuple(np.asarray(outcomes)[indices].sum(axis=0).tolist())


def _check_packets(plain, packet, singleton, vocab, support, counts, summed, first, mass):
    from packet_codec import decode_packet

    mc = decode_packet(plain, vocab=vocab, copies=0)
    joint = decode_packet(packet, vocab=vocab, copies=23)
    hit = np.frombuffer(singleton, dtype=SINGLE)
    if mc[:2] != joint[:2] or joint != (support, counts, summed) or any(mc[2]):
        raise ValueError("Decoded support, K or conditional aggregate changed")
    if len(hit) != 1 or hit["id"][0] != first or hit["prob"][0] != mass:
        raise ValueError("First auxiliary draw or its FP64 mass changed")


def encode_block(q, positions, key, *, timing=None):
    """Emit packets in input order, deriving randomness only from global positions."""
    from c23 import _rng, normalized
    from packet_codec import encode_packet

    n, vocab = _shape(q)
    positions = np.asarray(positions)
    if (positions.shape != (n,) or positions.dtype.kind not in "iu"
            or np.any(positions < 0) or np.any(positions >= 8192)
            or len(np.unique(positions)) != n):
        raise ValueError("Expected unique, valid response-major positions")
    if timing is None:
        timing = {}
    wire = {name: bytearray() for name in WIRE_BYTES}
    stream = hashlib.sha256()
    support_sizes = [[0] * 6 for _ in range(2)]
    max_error = 0.
    zeros = ties = 0
    for raw, position in zip(q, positions.tolist(), strict=True):
        start = perf_counter()
        prob = normalized(raw)
        max_error = max(max_error, abs(float(raw.sum(dtype=np.float64)) - 1.))
        zeros += vocab - int(np.count_nonzero(raw))
        start = _elapsed(timing, "common_s", start)
        top, tied = _top32(prob)
        wire["TOP32.0"].extend(top)
        ties += tied
        start = _elapsed(timing, "encode_top32_s", start)
        cumulative = _cdf(prob)
        start = _elapsed(timing, "cdf_s", start)
        for replica in (0, 1):
            winners = _rng(key, replica, position, "winners").random(6)
            ids = np.searchsorted(cumulative, winners, side="right")
            first = int(ids[0])
            observed, frequencies = np.unique(ids, return_counts=True)
            support = tuple(observed.tolist())
            counts = tuple(frequencies.tolist())
            masses = prob[observed]
            if np.any(masses <= 0):
                raise ArithmeticError("Auxiliary draw landed on a zero mass")
            start = _elapsed(timing, "draw6_s", start)
            singleton = np.array((first, prob[first]), dtype=SINGLE).tobytes()
            wire[f"Ptail.{replica}"].extend(singleton)
            start = _elapsed(timing, "encode_ptail_s", start)
            plain = encode_packet(support, counts, (0,) * len(support), vocab=vocab, copies=0)
            wire[f"MC6.{replica}"].extend(plain)
            start = _elapsed(timing, "encode_mc6_s", start)
            conditional = _rng(key, replica, position, "conditional").random(23)
            summed = _resample(masses, conditional)
            start = _elapsed(timing, "conditional_s", start)
            packet = encode_packet(support, counts, summed, vocab=vocab, copies=23)
            wire[f"C23.{replica}"].extend(packet)
            start = _elapsed(timing, "encode_c23_s", start)
            _check_packets(plain, packet, singleton, vocab, support, counts, summed, first, prob[first])
            support_sizes[replica][len(support) - 1] += 1
            stream.update(winners.astype("<f8", copy=False))
            stream.update(conditional.astype("<f8", copy=False))
            start = _elapsed(timing, "audit_s", start)

    payloads = {name: bytes(value) for name, value in wire.items()}
    for name, width in WIRE_BYTES.items():
        _check_payload(payloads[name], n * width)
    audit = dict(
        positions=positions.tolist(), rows=n, vocab=vocab,
        q_sha256=hashlib.sha256(np.ascontiguousarray(q)).hexdigest(),
        q_row_error=max_error, q_zeros=zeros, cutoff_ties=ties,
        aux_sha256=stream.hexdigest(), support_sizes=support_sizes,
        uniforms_per_replica={"winners": 6*n, "conditional": 23*n},
        wire_bytes={k: len(v) for k, v in payloads.items()},
        wire_sha256={k: hashlib.sha256(v).hexdigest() for k, v in payloads.items()},
    )
    _elapsed(timing, "audit_s", start)
    return payloads, audit


def verify_block(wire, q, positions, key):
    """Replay on the behavior side. The candidate decoders never receive this key."""
    expected, audit = encode_block(q, positions, key)
    if set(wire) != set(expected):
        raise ValueError("Wire labels changed")
    for name, payload in expected.items():
        _check_payload(wire[name], len(payload))
        if wire[name] != payload:
            raise ValueError(f"Wire replay mismatch for {name}")
    return audit


def histogram_scores(actions, payload, *, vocab, conditional):
    """Decode one MC6 or C23 stream, using only the packet and public format."""
    from gradient_c23 import decode_estimate

    actions = _actions(actions, vocab)
    _check_payload(payload, 12 * len(actions))
    scores = np.empty((len(actions), vocab), dtype=np.float32)
    for row, action in enumerate(actions):
        packet = payload[12*row:12*(row+1)]
        estimate = decode_estimate(packet, vocab, conditional=conditional)
        estimate[action] -= 1.
        np.negative(estimate, out=scores[row])
    return scores


def _head_inputs(payload, *, rows, vocab, top):
    """Reconstruct author head evidence using this method's bytes alone."""
    width, dtype = (32, TOP) if top else (1, SINGLE)
    _check_payload(payload, rows * width * dtype.itemsize)
    packet = np.frombuffer(payload, dtype=dtype).reshape(rows, width)
    ids = packet["id"]
    if np.any(ids < 0) or np.any(ids >= vocab):
        raise ValueError("Head ID out of range")
    if top:
        logs = packet["logprob"]
        if np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0) or np.any(np.diff(logs, axis=1) > 0):
            raise ValueError("Repeated or unordered TOP32 head")
    else:
        masses = packet["prob"]
        if not np.all((masses > 0) & (masses <= 1)):
            raise ValueError("Invalid Ptail mass")
        logs = np.log(masses).astype(np.float32)
    if not np.all(np.isfinite(logs) & (logs <= 0)):
        raise ValueError("Invalid head log probabilities")
    return ids, logs


def _read_into(source, array):
    view = memoryview(array).cast("B")
    offset = 0
    while offset < len(view):
        count = source.readinto(view[offset:])
        if not count:
            raise EOFError("Incomplete JAX batch")
        offset += count


def _write_all(stream, value):
    view = memoryview(value).cast("B")
    offset = 0
    while offset < len(view):
        offset += stream.write(view[offset:])


def _author_derivative(lane):
    """Import and differentiate only the pinned source in the isolated CPU worker."""
    if hasattr(os, "sched_getaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        pair_start = int(os.environ.get("EXP002_PAIR", "0,1").split(",")[0])
        offset = (pair_start + lane) * 6
        os.sched_setaffinity(0, {cores[(offset + i) % len(cores)] for i in range(6)})
    import jax
    import jax.numpy as jnp

    if jax.__version__ != "0.7.2" or jax.default_backend() != "cpu":
        raise RuntimeError("Expected JAX 0.7.2 on CPU")
    if hashlib.sha256(LOSSES.read_bytes()).hexdigest() != LOSSES_SHA256:
        raise ValueError("Pinned losses.py digest mismatch")
    spec = importlib.util.spec_from_file_location("losses", LOSSES)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)

    def score(logits, evidence):
        hidden = jnp.stack((logits, logits), axis=1)
        loss, _ = upstream.loss_fn_rl(hidden, lambda x: x, evidence, score_center=True, chunk=1)
        # Exactly one unmasked token per item. Cancel the negative mean.
        return -len(logits) * loss

    return jax.jit(jax.grad(score))


def _jax_batches(source, sink, rows, vocab, derivative):
    """One request and four responses per batch. Pad only the last compilation shape."""
    seconds = np.zeros(len(AUTHOR_LABELS), dtype="<f8")
    for start in range(0, rows, BATCH):
        n = min(BATCH, rows - start)
        keep = np.minimum(np.arange(BATCH), n - 1)
        z = np.empty((BATCH, vocab), dtype="<f4")
        actions = np.empty(BATCH, dtype="<i4")
        logq = np.empty_like(z)
        for array in (z, actions, logq):
            _read_into(source, array[:n])
            array[n:] = array[n - 1]
        heads = {}
        for label in AUTHOR_LABELS[1:]:
            payload = bytearray(n * WIRE_BYTES[label])
            _read_into(source, payload)
            payload = bytes(payload)
            heads[label] = _head_inputs(payload, rows=n, vocab=vocab, top=label == "TOP32.0")
        sampled_logq = logq[np.arange(BATCH), actions]
        base = dict(
            tokens=np.stack((np.zeros_like(actions), actions), axis=1),
            mask=np.broadcast_to(np.array([[False, True]]), (BATCH, 2)),
            advantages=np.ones(BATCH, np.float32),
            sampling_token_logprobs=np.repeat(sampled_logq[:, None], 2, axis=1),
        )
        for index, label in enumerate(AUTHOR_LABELS):
            before = perf_counter()
            if label == "L0":
                evidence = dict(base, sampling_vocab_logprobs=np.repeat(logq[:, None], 2, axis=1))
            else:
                ids, logs = heads[label]
                evidence = dict(base, center_ids=np.repeat(ids[keep, None], 2, axis=1),
                                center_logprobs=np.repeat(logs[keep, None], 2, axis=1))
            values = np.asarray(derivative(z, evidence))
            seconds[index] += perf_counter() - before
            if values.dtype != np.float32 or values.shape != z.shape or not np.isfinite(values).all():
                raise ArithmeticError(f"Invalid JAX score for {label}")
            sink.write(np.ascontiguousarray(values[:n]))
        sink.flush()
    sink.write(seconds)
    sink.flush()


def _full_logs(raw, actions):
    truth = raw.astype(np.float64)
    total = truth.sum(axis=1)
    if (not np.isfinite(total).all() or np.any(abs(total - 1.) > 2e-6)
            or np.any(truth < 0) or np.any(truth[np.arange(len(raw)), actions] <= 0)):
        raise ValueError("Invalid full row or sampled-action probability")
    truth /= total[:, None]
    # A zero unsampled mass maps exactly to exp(-inf) in the full reference.
    with np.errstate(divide="ignore"):
        np.log(truth, out=truth)
    return truth.astype("<f4")


def author_scores(logits, actions, q, wire, *, lane=0, timing=None):
    """Differentiate L0/TOP32/both Ptail replicas on real, valid learner rows.

    Each pair uses a private CPU process and two anonymous pipes. Only a
    single fixed-size batch is in flight. No device process imports JAX.
    """
    rows, vocab = _shape(q)
    actions = _actions(actions, vocab)
    if (lane not in (0, 1) or len(actions) != rows or not isinstance(logits, np.ndarray)
            or logits.shape != q.shape or logits.dtype != np.float32):
        raise ValueError("Incompatible learner, actions or lane")
    for label in AUTHOR_LABELS[1:]:
        _check_payload(wire[label], rows * WIRE_BYTES[label])
    if timing is None:
        timing = {}
    scores = {name: np.empty((rows, vocab), dtype="<f4") for name in AUTHOR_LABELS}
    cmd = [sys.executable, "-IB", str(Path(__file__).resolve()), "--jax",
           str(rows), str(vocab), str(lane)]
    env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            for start in range(0, rows, BATCH):
                stop = min(rows, start + BATCH)
                batch = slice(start, stop)
                z = np.ascontiguousarray(logits[batch])
                if not np.isfinite(z).all():
                    raise ValueError("Nonfinite learner logits")
                logq = _full_logs(q[batch], actions[batch])
                _write_all(child.stdin, z)
                _write_all(child.stdin, actions[batch])
                _write_all(child.stdin, logq)
                for label in AUTHOR_LABELS[1:]:
                    width = WIRE_BYTES[label]
                    _write_all(child.stdin, wire[label][width*start:width*stop])
                child.stdin.flush()
                for label in AUTHOR_LABELS:
                    _read_into(child.stdout, scores[label][batch])
            child.stdin.close()
            seconds = np.empty(len(AUTHOR_LABELS), dtype="<f8")
            _read_into(child.stdout, seconds)
            if child.stdout.read(1) or child.wait() != 0:
                raise RuntimeError("Unexpected JAX output or exit status")
        except BaseException:
            child.kill()
            raise
    for label, elapsed in zip(AUTHOR_LABELS, seconds, strict=True):
        method = label.split(".")[0].lower()
        key = f"jax_{method}_s"
        timing[key] = timing.get(key, 0.) + float(elapsed)
    return scores


if __name__ == "__main__":
    if len(sys.argv) != 5 or sys.argv[1] != "--jax":
        raise SystemExit("Invoke author_scores from the measure worker")
    nrows, width, lane_id = map(int, sys.argv[2:])
    _jax_batches(sys.stdin.buffer, sys.stdout.buffer, nrows, width, _author_derivative(lane_id))
