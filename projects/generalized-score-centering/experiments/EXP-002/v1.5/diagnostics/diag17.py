"""Frozen 1.7B confirmation with full causal VJPs and a tiled FP64 Gram.

The sampler's four width-two microbatches are encoded before differentiation.
Each replay graph serves all requested directions, then goes out of scope.
Only the current group's FP32 sums live across microbatches.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np


VOCAB = 151936
PARAMETERS = 1720574976
COPY_ELEMENTS = 1 << 26  # 256 MiB of FP32 values
METHODS = (
    "L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0", "C23.1",
    "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1",
)
RANDOM_METHODS = ("MC6.0", "MC6.1", "C23.0", "C23.1")
AUTHOR_METHODS = ("L0", "TOP32.0", "Ptail.0", "Ptail.1")


def encode_parts(parts, trace, key):
    """Use the same raw-row, action, mask and packet checks as the v1.4 worker."""
    import measure14

    lengths = measure14._validate(parts, trace)
    pairs = []
    for index, part in enumerate(parts):
        pair = measure14._encode(part, index, lengths, key)
        pair.audit["group_key"] = key
        pairs.append(pair)
    return pairs, lengths


def decoded_candidate(parts, pairs, lengths, label):
    """Return detached CPU q_hat parts for MC6 or C23."""
    import torch
    import measure12
    from gradient_c23 import decode_estimate

    if label not in RANDOM_METHODS:
        raise ValueError("Only full q-hat packet methods are supported by this adapter")
    conditional = label.startswith("C23")
    result = []
    for pair, (part, packet) in enumerate(zip(parts, pairs, strict=True)):
        tokens, _, pair_lengths = part
        rows, _ = measure12._positions(lengths, pair)
        payload = packet.wire[label]
        if len(payload) != 12 * len(rows) or len(rows) != sum(pair_lengths):
            raise ValueError("Histogram byte count or active lane count changed")
        dense = np.zeros((len(tokens), 2, VOCAB), dtype=np.float32)
        # Payload rows are time-major, interleaving lanes until the first EOS.
        for index, row in enumerate(rows):
            message = payload[12*index:12*(index+1)]
            dense[row // 2, row % 2] = decode_estimate(message, VOCAB, conditional=conditional)
        result.append((tokens, torch.from_numpy(dense), pair_lengths))
    return result


def _logits(model, prefix, tokens):
    """Retain the A32 learner's accelerated teacher-forced roots before loss."""
    import accelerated_learner
    from probe_paired_step import scoped

    def roots(chunks, *args, **kwargs):
        return chunks

    # Keep the 1.7B attention, projection and graph contexts from training.
    # Supplying our own cotangents only replaces the final score computation.
    replay = scoped(accelerated_learner.replay, loss_terms=roots)
    return replay(model, prefix, tokens, None, None, "A", trace=True)


def _host_add(total, gradients):
    """Batch small D2H copies. Large projections transfer directly."""
    import torch

    initial = total is None
    if initial:
        total = torch.empty(PARAMETERS, device="cpu", dtype=torch.float32)
    offset = 0
    pending = []
    size = 0

    def copy_batch():
        nonlocal offset, size
        flat = pending[0] if len(pending) == 1 else torch.cat(pending)
        slot = total.narrow(0, offset, size)
        if initial:
            slot.copy_(flat)
        else:
            slot.add_(flat.cpu())
        pending.clear()
        offset += size
        size = 0

    for gradient in gradients:
        if pending and size + gradient.numel() > COPY_ELEMENTS:
            copy_batch()
        pending.append(gradient.reshape(-1))
        size += gradient.numel()
    if pending:
        copy_batch()
    if offset != PARAMETERS:
        raise ValueError("Incomplete Qwen3-1.7B gradient")
    return total


def _measure(model, prompt, parts, pairs, lengths, factors, labels, key):
    """Run the v1.4 directions on a single frozen 1.7B learner per seed."""
    import measure12
    import measure14
    import torch
    from probe_paired_step import scoped

    params = tuple(model.parameters())
    if (model.training or sum(p.numel() for p in params) != PARAMETERS
            or any(not p.requires_grad or p.device != params[0].device for p in params)):
        raise ValueError("Expected a full-parameter eval-mode 1.7B learner")
    if params[0].device.type == "npu":
        torch.npu.set_device(params[0].device.index)
        if any(p.dtype != torch.bfloat16 for p in params):
            raise ValueError("Expected a BF16 learner")
    if tuple(measure14.LABELS) != METHODS or len(parts) != 4 or len(pairs) != 4:
        raise ValueError("Unexpected Gram labels or microbatch count")

    def directions(author, actions, pair):
        for label, values, reference in measure14._directions(author, actions, pair):
            if label in labels:
                yield label, values, reference
            del values

    # Scope the v1.4 size check to this learner, without mutating shared modules.
    backward = scoped(measure14._backward, PARAMETERS=PARAMETERS, LABELS=labels,
                      _directions=directions, _host_add=_host_add)
    microbatch = scoped(measure14._microbatch, _logits=_logits, _backward=backward)
    totals = {}
    timing = []
    stop = Event()
    for index, (part, pair) in enumerate(zip(parts, pairs, strict=True)):
        measure14.check_time()
        rows, positions = measure12._positions(lengths, index)
        if (pair.audit.get("group_key") != key or pair.audit["pair"] != index
                or not np.array_equal(pair.rows, rows)
                or not np.array_equal(pair.positions, positions)
                or {name: sha256(data).hexdigest() for name, data in pair.wire.items()}
                != pair.audit["wire_sha256"]):
            raise ValueError("Packet bytes, group or active row mapping changed")
        # The v1.4 worker annotates its copy with a learner logit digest.
        # Preserve the packet receipt that was already sealed before replay.
        scratch = replace(pair, audit=pair.audit.copy(),
                          timing=dict(pair.timing, vjp_s={}, decode_s={}, cotangent_s={}))
        microbatch(model, prompt, part, scratch, factors[2*index:2*index+2],
                   totals, stop, replay=False)
        timing.append(dict(scratch.timing, logits_sha256=scratch.audit["logits_sha256"]))
    return totals, timing


def _accumulate(model, prompt, parts, trace, pairs, label, gradients):
    import measure14
    import torch

    if trace["prompt"] != prompt:
        raise ValueError("Prompt changed since sampling")
    lengths = measure14._validate(parts, trace)
    factors, _ = measure14._coefficients(trace["rewards"], False)
    totals, _ = _measure(model, prompt, parts, pairs, lengths, factors, (label,),
                         pairs[0].audit["group_key"])
    offset = 0
    for name, param in model.named_parameters():
        if label in totals:
            value = totals[label].narrow(0, offset, param.numel()).view(param.shape)
        else:
            if np.any(factors):
                raise ValueError("Missing nonzero group direction")
            value = torch.zeros(param.shape, device="cpu", dtype=torch.float32)
        if name in gradients:
            gradients[name].add_(value)
        else:
            gradients[name] = value
        offset += param.numel()


def accumulate_method(model, prompt, parts, trace, pairs, label, gradients):
    """Accumulate one method as named CPU FP32 gradients for direct checks."""
    if label not in AUTHOR_METHODS + RANDOM_METHODS:
        raise ValueError(f"Unknown score method {label}")
    _accumulate(model, prompt, parts, trace, pairs, label, gradients)


def accumulate_difference(model, prompt, parts, trace, pairs, label, gradients):
    """Subtract L0 in score space before backpropagation."""
    if label in RANDOM_METHODS:
        label = "D" + label
    if label not in ("DMC6.0", "DMC6.1", "DC23.0", "DC23.1"):
        raise ValueError("Difference requires MC6 or C23")
    _accumulate(model, prompt, parts, trace, pairs, label, gradients)


def smoke_decode_check(parts, trace, pairs):
    """CPU-only packet invariant used before a real NPU VJP."""
    lengths = [len(x["tokens"]) for x in trace["outcomes"]]
    result = {}
    for label in RANDOM_METHODS:
        digest = sha256()
        for _, distribution, _ in decoded_candidate(parts, pairs, lengths, label):
            digest.update(memoryview(distribution.numpy()).cast("B"))
        result[label] = digest.hexdigest()
    return result


def run_group(model, prompt, parts, trace, key, *, output=None, pairs=None, smoke=False):
    """Reduce a whole group before publishing any Gram, including cross-pair terms."""
    import measure12
    import measure14

    if pairs is None:
        pairs, lengths = encode_parts(parts, trace, key)
    else:
        lengths = measure14._validate(parts, trace)
    if trace["prompt"] != prompt:
        raise ValueError("Prompt changed since sampling")
    factors, synthetic = measure14._coefficients(trace["rewards"], smoke)
    totals, timing = _measure(model, prompt, parts, pairs, lengths, factors, METHODS, key)
    started = perf_counter()
    if np.any(factors):
        matrix = measure12._gram(totals, METHODS)
        if not matrix[0, 0] > 0:
            raise ArithmeticError("Nonpositive L0 energy in a mixed group")
    else:
        if totals:
            raise ArithmeticError("Unexpected gradients for constant rewards")
        matrix = np.zeros((len(METHODS), len(METHODS)), dtype=np.float64)
    gram_s = perf_counter() - started
    del totals
    result = dict(key=key, labels=list(METHODS), lengths=lengths, rewards=trace["rewards"],
                  valid_tokens=trace["valid_tokens"], gram=matrix.tolist(),
                  coefficients=factors.tolist(), smoke_coefficients=synthetic)
    if output is not None:
        from runtime11 import publish

        publish(Path(output) / "group.json", result)
    return dict(result, gram_s=gram_s, timing=timing)

