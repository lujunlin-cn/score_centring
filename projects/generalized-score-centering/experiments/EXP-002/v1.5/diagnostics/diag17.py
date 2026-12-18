"""Exact 1.7B fixed-trajectory C23/MC6 replay adapter.

The adapter is intentionally independent of the v1.4 0.6B worker.  It consumes
one width-two behavior microbatch and uses the already reviewed Qwen3-1.7B
``fast_learner.replay`` path.  C23 and MC6 packets are decoded into a detached
full-vocabulary distribution before they are passed to the B score path.

The parent controller supplies the flat release imports and a fresh pair of
NPU-local learner models.  This module never updates model parameters.
"""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Iterable

import numpy as np


VOCAB = 151936
PARAMETERS = 1720574976
METHODS = ("L0", "MC6.0", "MC6.1", "C23.0", "C23.1")
RANDOM_METHODS = ("MC6.0", "MC6.1", "C23.0", "C23.1")


def _array_sha(value: np.ndarray) -> str:
    return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def encode_parts(parts, trace, key):
    """Encode all four microbatches with the frozen v1.4 packet encoder."""
    import measure14

    lengths = [len(item["tokens"]) for item in trace["outcomes"]]
    if len(parts) != 4 or len(lengths) != 8:
        raise ValueError("Expected four width-two parts and eight outcomes")
    pairs = []
    for pair, part in enumerate(parts):
        pair_lengths = list(part[2])
        if pair_lengths != lengths[2 * pair:2 * pair + 2]:
            raise ValueError("Sampler lengths differ from the trace")
        pairs.append(measure14._encode(part, pair, lengths, key))
    return pairs, lengths


def _decoded_distribution(actions: np.ndarray, payload: bytes, *, conditional: bool,
                          rows: int) -> np.ndarray:
    """Decode a packet to q_hat without access to the behavior q rows."""
    import wires14

    scores = wires14.histogram_scores(actions, payload, vocab=VOCAB,
                                      conditional=conditional)
    q_hat = -scores
    q_hat[np.arange(rows), actions] += 1.0
    if q_hat.shape != (rows, VOCAB) or q_hat.dtype != np.float32:
        raise ValueError("Invalid decoded score shape")
    if not np.isfinite(q_hat).all() or np.any(q_hat < -3e-6):
        raise ArithmeticError("Decoded distribution is non-finite or negative")
    q_hat[q_hat < 0] = 0
    row_sums = q_hat.sum(axis=1, dtype=np.float64)
    if np.any(np.abs(row_sums - 1) > 2e-6):
        raise ArithmeticError("Decoded distribution is not normalized")
    q_hat /= row_sums[:, None].astype(np.float32)
    return q_hat


def decoded_candidate(parts, pairs, lengths, label):
    """Return detached CPU q_hat parts for MC6 or C23."""
    import torch

    if label not in RANDOM_METHODS:
        raise ValueError("Only full q-hat packet methods are supported by this adapter")
    conditional = label.startswith("C23")
    replica = int(label[-1])
    result = []
    import measure12
    for pair, (part, packet) in enumerate(zip(parts, pairs, strict=True)):
        tokens, _, pair_lengths = part
        active = sum(pair_lengths)
        rows, _ = measure12._positions(lengths, pair)
        flat_tokens = tokens.numpy().reshape(-1)
        actions = flat_tokens[rows]
        payload = packet.wire[label]
        q_hat = _decoded_distribution(actions, payload, conditional=conditional, rows=active)
        dense = np.zeros((len(tokens), 2, VOCAB), dtype=np.float32)
        cursor = 0
        for lane, length in enumerate(pair_lengths):
            dense[:length, lane] = q_hat[cursor:cursor + length]
            cursor += length
        result.append((tokens, torch.from_numpy(dense), pair_lengths))
    return result


def _loss_terms(model, prompt, part, factors, *, q, arm):
    """Build differentiable score terms with the pinned 1.7B replay."""
    import torch
    from fast_learner import replay

    tokens, q_rows, lengths = part
    device = next(model.parameters()).device
    ids = tokens.to(device)
    center = None if q is None else q.to(device)
    factors = torch.as_tensor(factors, dtype=torch.float32, device=device)
    mask = torch.arange(len(tokens), device=device)[:, None] < torch.tensor(
        lengths, device=device)
    factors = factors * mask
    return replay(model, torch.tensor([prompt] * 2, device=device), ids, center,
                  factors, arm, tail=True, vector_b=True)


def accumulate_method(model, prompt, parts, trace, pairs, label, gradients):
    """Accumulate one method's full parameter VJP into a CPU FP32 dictionary.

    The function supports L0, MC6 and C23.  TOP32/Ptail require a separate
    sparse-head objective because their packets do not identify the unknown
    tail.  They are rejected explicitly instead of silently substituting the
    behavior distribution.
    """
    rewards = trace["rewards"]
    factors = (np.asarray(rewards, dtype=np.float32) - np.mean(rewards)) / 7.0
    if label == "L0":
        candidate_parts = [None] * 4
        arm = "A"
    elif label.startswith(("MC6", "C23")):
        candidate_parts = decoded_candidate(parts, pairs, [len(x["tokens"]) for x in trace["outcomes"]], label)
        arm = "B"
    else:
        raise NotImplementedError(
            "TOP32 and Ptail need the pinned sparse-head objective for 1.7B")
    from objective import backward_fp32
    for pair, part in enumerate(parts):
        pair_factors = factors[2 * pair:2 * pair + 2]
        q_part = None if candidate_parts[pair] is None else candidate_parts[pair][1]
        terms = _loss_terms(model, prompt, part, pair_factors, q=q_part, arm=arm)
        backward_fp32(model, terms, gradients)
        del terms, q_part
    flat = sum(value.numel() for value in gradients.values())
    if flat != PARAMETERS:
        raise ValueError(f"Unexpected 1.7B gradient size {flat}")


def accumulate_difference(model, prompt, parts, trace, pairs, label, gradients):
    """Accumulate candidate minus L0 in one autograd pass per microbatch."""
    from objective import backward_fp32

    if not label.startswith(("MC6", "C23")):
        raise ValueError("Difference requires a full q-hat candidate")
    candidate_parts = decoded_candidate(parts, pairs, [len(x["tokens"]) for x in trace["outcomes"]], label)
    rewards = np.asarray(trace["rewards"], dtype=np.float32)
    factors = (rewards - rewards.mean()) / 7.0
    for pair, part in enumerate(parts):
        pair_factors = factors[2 * pair:2 * pair + 2]
        candidate = _loss_terms(model, prompt, part, pair_factors,
                                q=candidate_parts[pair][1], arm="B")
        reference = _loss_terms(model, prompt, part, pair_factors, q=None, arm="A")
        if len(candidate) != len(reference):
            raise ValueError("Candidate and L0 score term lengths differ")
        terms = [left - right for left, right in zip(candidate, reference, strict=True)]
        backward_fp32(model, terms, gradients)
        del candidate, reference, terms
    flat = sum(value.numel() for value in gradients.values())
    if flat != PARAMETERS:
        raise ValueError(f"Unexpected 1.7B difference gradient size {flat}")


def smoke_decode_check(parts, trace, pairs):
    """CPU-only packet invariant used before a real NPU VJP."""
    for label in ("MC6.0", "C23.0", "MC6.1", "C23.1"):
        decoded_candidate(parts, pairs, [len(x["tokens"]) for x in trace["outcomes"]], label)
    return {label: _array_sha(np.asarray(pairs[0].audit["positions"], dtype="<i8"))
            for label in RANDOM_METHODS}

