"""Full A32 group reconstruction, on the two logical devices of one seed.

Payload files use response order. The logits and graph roots use time-major
order inside each width-two pair. Keep the two indices together all the way
from the behavior rows to the decoder and back to the padded graph.
"""
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import threading
from time import perf_counter

import numpy as np
import torch

from measure12 import _gram, _host_add, _logits, _positions, _ranges, _validate, _vjp
from runtime11 import check_time, digest, publish
from stats14 import CALLS, LABELS, WIDTHS
import wires14


PARAMETERS = 596049920
VOCAB = 151936
WIRE_WIDTHS = {label: WIDTHS[label.split(".")[0]] for label in LABELS[1:8]}


@dataclass
class Pair:
    rows: np.ndarray
    positions: np.ndarray
    wire: dict
    audit: dict
    timing: dict


def _sha(array):
    return hashlib.sha256(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def _coefficients(rewards, smoke):
    if (not isinstance(rewards, list) or len(rewards) != 8
            or any(type(r) is not int or r not in (0, 1) for r in rewards)):
        raise ValueError("Expected eight binary rewards")
    synthetic = smoke and len(set(rewards)) == 1
    scores = np.array([1] + [0] * 7 if synthetic else rewards, dtype=np.float64)
    return (scores - scores.mean()) / 7, synthetic


def _encode(part, pair, lengths, key):
    started = perf_counter()
    tokens, normalized, pair_lengths = part
    rows, positions = _positions(lengths, pair)
    if len(rows) != sum(pair_lengths) or list(pair_lengths) != lengths[2*pair:2*pair+2]:
        raise ValueError("Invalid active response mapping")
    q = normalized.raw_rows.numpy().reshape(-1, VOCAB)[rows]
    actions = tokens.numpy().reshape(-1)[rows]
    seconds = {}
    wire, audit = wires14.encode_block(q, positions, key, timing=seconds)
    if (wire.keys() != WIRE_WIDTHS.keys() or audit["positions"] != positions.tolist()
            or audit["q_sha256"] != _sha(q)):
        raise ValueError("Encoder changed the position, row or method set")
    for label, width in WIRE_WIDTHS.items():
        payload = wire[label]
        if (not isinstance(payload, bytes) or len(payload) != len(rows) * width
                or hashlib.sha256(payload).hexdigest() != audit["wire_sha256"][label]):
            raise ValueError(f"Incorrect encoded payload for {label}")
    # This is evaluator evidence. No action probability enters a histogram decoder.
    main = q[np.arange(len(rows)), actions] / q.sum(axis=1, dtype=np.float64)
    if not np.all((main > 0) & (main <= 1)):
        raise ValueError("Invalid sampled action probability")
    audit = dict(audit, pair=pair, main_q=main.tolist())
    timing = dict(pair=pair, valid_tokens=len(rows), build_s=perf_counter()-started,
                  encode_s=seconds, vjp_s={}, decode_s={}, cotangent_s={}, sum_error=0.)
    return Pair(rows, positions, wire, audit, timing)


def _save_messages(folder, pairs, total):
    """Commit all actual packets before backward and check the inverse permutation."""
    positions = np.concatenate([pair.positions for pair in pairs])
    order = np.argsort(positions)
    if not np.array_equal(positions[order], np.arange(total)):
        raise ValueError("Duplicate or missing unpadded position")
    folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink() or any(folder.iterdir()):
        raise ValueError("Expected a fresh payload directory")
    hashes = {}
    for label, width in WIRE_WIDTHS.items():
        source = b"".join(pair.wire[label] for pair in pairs)
        packed = np.frombuffer(source, np.uint8).reshape(total, width)[order].tobytes()
        path = folder / (label.replace(".", "_") + ".bin")
        with path.open("xb") as stream:
            stream.write(packed)
            stream.flush()
            os.fsync(stream.fileno())
        stored = path.read_bytes()
        if (stored != packed or
                np.frombuffer(stored, np.uint8).reshape(total, width)[positions].tobytes() != source):
            raise ValueError(f"Serialized payload differs from decoder input for {label}")
        hashes[path.name] = hashlib.sha256(stored).hexdigest()
    return hashes


def _directions(author, actions, pair):
    """Reuse each decoded candidate for its direct and differenced VJPs."""
    if author.keys() != set(wires14.AUTHOR_LABELS):
        raise ValueError("Missing or unexpected author score")
    reference = author.pop("L0")
    yield "L0", reference, None
    for label in LABELS[1:8]:
        if label in author:
            yield label, author.pop(label), None
            continue
        started = perf_counter()
        candidate = wires14.histogram_scores(
            actions, pair.wire[label], vocab=VOCAB, conditional=label.startswith("C23."))
        pair.timing["decode_s"][label] = perf_counter() - started
        yield label, candidate, None
        yield "D" + label, candidate, reference
        del candidate


def _dense(scores, reference, rows, factors, steps):
    """Subtract in FP32 on logits, then scale in FP64 and scatter into FP32 roots."""
    if scores.shape != (len(rows), VOCAB) or scores.dtype != np.float32:
        raise ValueError("Expected one FP32 score per valid logit row")
    dense = np.zeros((2 * steps, VOCAB), dtype=np.float32)
    residual = 0.
    for start in range(0, len(rows), 32):
        take = slice(start, start + 32)
        active = rows[take]
        values = scores[take]
        if reference is not None:
            values = values - reference[take]
        balance = values.sum(axis=1, dtype=np.float64)
        if not np.isfinite(balance).all():
            raise ArithmeticError("Nonfinite logit derivative")
        residual = max(residual, float(np.abs(balance).max()))
        with np.errstate(over="raise", invalid="raise"):
            dense[active] = values * factors[active % 2, None]
    return torch.from_numpy(dense).view(steps, 2, VOCAB), residual


def _check_running(stop):
    if stop.is_set():
        raise CancelledError("Peer device failed")
    check_time()


def _backward(author, actions, pair, factors, intervals, params, totals, stop):
    timing = pair.timing
    for label, scores, reference in _directions(author, actions, pair):
        _check_running(stop)
        started = perf_counter()
        weights, residue = _dense(scores, reference, pair.rows, factors, intervals[-1][1])
        timing["sum_error"] = max(timing["sum_error"], residue)
        timing["cotangent_s"][label] = perf_counter() - started
        started = perf_counter()
        vector = _vjp(intervals, weights.to(params[0].device), params)
        totals[label] = _host_add(totals.get(label), vector)
        del weights, vector
        flat = totals[label]
        if (flat.shape != (PARAMETERS,) or flat.dtype != torch.float32
                or flat.device.type != "cpu" or not all(math.isfinite(v) for v in torch.aminmax(flat))):
            raise ArithmeticError(f"Invalid full-parameter gradient for {label}")
        timing["vjp_s"][label] = perf_counter() - started
        print("VJP", timing["pair"], label, round(timing["vjp_s"][label], 2), flush=True)
        del scores
    if timing["vjp_s"].keys() != set(LABELS):
        raise ValueError("Missing direction in a width-two pair")


def _microbatch(model, prompt, part, pair, factors, totals, stop, *, replay):
    started = perf_counter()
    tokens, normalized, _ = part
    params = tuple(model.parameters())
    device = params[0].device
    prefix = torch.tensor([prompt] * 2, dtype=torch.long, device=device)
    chunks = _logits(model, prefix, tokens.to(device))
    intervals = _ranges(chunks, len(tokens))
    logits = torch.cat([tile.detach().cpu() for _, tile in chunks])
    if (logits.shape != (len(tokens), 2, VOCAB) or logits.dtype != torch.float32
            or not all(math.isfinite(v) for v in torch.aminmax(logits))):
        raise ArithmeticError("Invalid learner logits")
    logits = logits.numpy().reshape(-1, VOCAB)[pair.rows]
    pair.audit["logits_sha256"] = _sha(logits)
    timing = pair.timing
    timing.update(device=str(device), forward_s=perf_counter()-started, author_s={}, jax_s=0.)
    if not replay and np.any(factors):
        _check_running(stop)
        before = perf_counter()
        actions = tokens.numpy().reshape(-1)[pair.rows]
        q = normalized.raw_rows.numpy().reshape(-1, VOCAB)[pair.rows]
        if _sha(q) != pair.audit["q_sha256"]:
            raise ValueError("Behavior rows changed after encoding")
        author = wires14.author_scores(logits, actions, q, pair.wire, lane=timing["pair"] % 2,
                                       timing=timing["author_s"])
        del q, logits
        timing["jax_s"] = perf_counter() - before
        _backward(author, actions, pair, factors, intervals, params, totals, stop)
    timing["elapsed_s"] = perf_counter() - started + timing["build_s"]


def _check_models(models):
    if len(models) != 2 or torch.npu.device_count() != 2:
        raise RuntimeError("Expected exactly two process-local learners and NPUs")
    layouts = []
    for device, model in enumerate(models):
        params = tuple(model.named_parameters())
        if (model.training or sum(p.numel() for _, p in params) != PARAMETERS
                or any(p.device.type != "npu" or p.device.index != device or not p.requires_grad
                       or p.dtype != torch.bfloat16 for _, p in params)):
            raise RuntimeError("Wrong A32 device, parameter count, precision or trainability")
        layouts.append([(name, p.shape) for name, p in params])
    if layouts[0] != layouts[1]:
        raise RuntimeError("Learner parameter order differs across the pair")


def _branches(models, prompt, parts, pairs, factors, *, replay):
    stop = threading.Event()

    def branch(device):
        try:
            torch.npu.set_device(device)
            torch.npu.reset_peak_memory_stats()
            totals = {}
            for index in (device, device + 2):
                _check_running(stop)
                _microbatch(models[device], prompt, parts[index], pairs[index],
                            factors[2*index:2*index+2], totals, stop, replay=replay)
            torch.npu.synchronize()
            return totals, int(torch.npu.max_memory_allocated())
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=1) as pool:
        right = pool.submit(branch, 1)
        try:
            first, peak0 = branch(0)
        except CancelledError:
            right.result()
            raise
        second, peak1 = right.result()
    return first, second, [peak0, peak1]


def _reduce(first, second, factors):
    if not np.any(factors):
        if first or second:
            raise ValueError("Unexpected gradient for an all-zero group")
        return np.zeros((len(LABELS), len(LABELS)), dtype=np.float64)
    if first.keys() != set(LABELS) or second.keys() != set(LABELS):
        raise ValueError("Incomplete device gradients")
    for name in LABELS:
        first[name].add_(second.pop(name))
    matrix = _gram(first, LABELS)
    if not matrix[0, 0] > 0:
        raise ValueError("Nonpositive reference energy for nonzero coefficients")
    return matrix


def measure(models, trace, parts, key, folder, *, smoke=False, replay=False):
    """Recreate the full auxiliary receipt on replay, skipping differentiation."""
    import resource

    check_time()
    _check_models(models)
    lengths = _validate(parts, trace)
    total = sum(lengths)
    factors, synthetic = _coefficients(trace["rewards"], smoke)
    folder = Path(folder)
    pairs = []
    for i, part in enumerate(parts):
        check_time()
        pairs.append(_encode(part, i, lengths, key))
    before = perf_counter()
    hashes = _save_messages(folder, pairs, total)
    serialization_s = perf_counter() - before
    print("AUX_READY", total, round(serialization_s, 3), flush=True)
    first, second, peak = _branches(models, trace["prompt"], parts, pairs, factors, replay=replay)

    # Per-method charges are for a single replica. C23 and MC6 share draws
    # in the simulation. L0 is the equivalent full FP32 row transfer.
    costs = dict(payload_bytes={name: total * width for name, width in WIDTHS.items()},
                 auxiliary_calls={name: total * calls for name, calls in CALLS.items()},
                 conditional_resamples=23*total, wire_bytes=sum(WIRE_WIDTHS.values())*total,
                 audit_replica_bytes=sum(width for name, width in WIRE_WIDTHS.items()
                                         if name.endswith(".1")) * total)
    proof = dict(key=key, lengths=lengths, valid_tokens=total, blocks=[p.audit for p in pairs],
                 payload_sha256=hashes, **costs)
    publish(folder / "auxiliary.json", proof)
    timing = [pair.timing for pair in pairs]
    publish(folder / "cost.json", dict(timing=timing, serialization_s=serialization_s))
    result = dict(aux_sha256=digest(proof), rewards=trace["rewards"], lengths=lengths,
                  valid_tokens=total, timing=timing, hbm_peak_bytes=peak,
                  smoke_coefficients=synthetic, coefficients=factors.tolist(),
                  serialization_s=serialization_s,
                  audit_json_bytes=sum((folder / name).stat().st_size
                                       for name in ("auxiliary.json", "cost.json")), **costs)
    if replay:
        return result
    check_time()
    before = perf_counter()
    matrix = _reduce(first, second, factors)
    result.update(gram_s=perf_counter()-before, labels=list(LABELS), gram=matrix.tolist(),
                  max_rss_kib=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    return result
