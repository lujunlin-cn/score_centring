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
METHODS = (
    "L0", "MC6.0", "MC6.1", "Ptail.0", "Ptail.1", "C23.0", "C23.1",
    "TOP32.0", "DMC6.0", "DMC6.1", "DC23.0", "DC23.1",
)
RANDOM_METHODS = ("MC6.0", "MC6.1", "C23.0", "C23.1")
AUTHOR_METHODS = ("L0", "TOP32.0", "Ptail.0", "Ptail.1")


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


def _scores_for_label(logits, actions, q, wire, label):
    import wires14

    if label in AUTHOR_METHODS:
        return wires14.author_scores(logits, actions, q, wire, lane=0)[label]
    if label.startswith("MC6"):
        return wires14.histogram_scores(actions, wire[label], vocab=VOCAB, conditional=False)
    if label.startswith("C23"):
        return wires14.histogram_scores(actions, wire[label], vocab=VOCAB, conditional=True)
    raise ValueError(f"Unknown score method {label}")


def _dense_vjp(model, prompt, part, pair, lengths, factors, wire, label, *, reference=None):
    """Run one exact 1.7B causal VJP from a frozen score derivative."""
    import torch
    from block_replay import teacher_logits
    import measure12

    tokens, normalized, pair_lengths = part
    device = next(model.parameters()).device
    prefix = torch.tensor([prompt] * 2, dtype=torch.long, device=device)
    ids = tokens.to(device)
    chunks = teacher_logits(model, prefix, ids, 128, align=True)
    flat = np.concatenate([chunk.detach().cpu().numpy() for _, chunk in chunks], axis=0)
    rows, _ = measure12._positions(lengths, pair)
    actions = tokens.numpy().reshape(-1)[rows]
    q = normalized.raw_rows.numpy().reshape(-1, VOCAB)[rows]
    score = _scores_for_label(flat.reshape(-1, VOCAB)[rows], actions, q, wire, label)
    if reference is not None:
        score = score - reference
    if score.dtype != np.float32 or score.shape != (len(rows), VOCAB):
        raise ValueError("Invalid score derivative")
    dense = np.zeros((len(tokens), 2, VOCAB), dtype=np.float32)
    lane_factors = np.asarray(factors, dtype=np.float32)
    dense.reshape(-1, VOCAB)[rows] = score * lane_factors[rows % 2, None]
    gradients = {}
    for chunk_index, (start, logits) in enumerate(chunks):
        grad = torch.from_numpy(dense[start:start + len(logits)]).to(device)
        torch.autograd.backward(logits, grad, retain_graph=chunk_index + 1 < len(chunks))
        for name, parameter in model.named_parameters():
            if parameter.grad is None:
                raise ValueError(f"Missing gradient for {name}")
            value = parameter.grad.detach().to(torch.float32).cpu()
            if name in gradients:
                gradients[name].add_(value)
            else:
                gradients[name] = value.clone()
            parameter.grad = None
        del grad
    del chunks, flat, dense
    return gradients


def accumulate_method(model, prompt, parts, trace, pairs, label, gradients):
    """Accumulate one method's exact full-parameter VJP on a Qwen3-1.7B model."""
    if label not in AUTHOR_METHODS + RANDOM_METHODS:
        raise ValueError(f"Unknown score method {label}")
    lengths = [len(item["tokens"]) for item in trace["outcomes"]]
    factors = (np.asarray(trace["rewards"], dtype=np.float32) - np.mean(trace["rewards"])) / 7.0
    for pair, part in enumerate(parts):
        local = _dense_vjp(model, prompt, part, pair, lengths,
                           factors[2 * pair:2 * pair + 2], pairs[pair].wire, label)
        for name, value in local.items():
            if name in gradients:
                gradients[name].add_(value)
            else:
                gradients[name] = value
    if sum(value.numel() for value in gradients.values()) != PARAMETERS:
        raise ValueError("Unexpected 1.7B gradient size")


def accumulate_difference(model, prompt, parts, trace, pairs, label, gradients):
    """Accumulate candidate minus L0 in one autograd pass per microbatch."""
    if label not in ("DMC6.0", "DMC6.1", "DC23.0", "DC23.1"):
        raise ValueError("Difference requires MC6 or C23")
    base_label = label[1:]
    lengths = [len(item["tokens"]) for item in trace["outcomes"]]
    factors = (np.asarray(trace["rewards"], dtype=np.float32) - np.mean(trace["rewards"])) / 7.0
    for pair, part in enumerate(parts):
        pair_factors = factors[2 * pair:2 * pair + 2]
        import torch
        from block_replay import teacher_logits
        import measure12
        tokens, normalized, _ = part
        device = next(model.parameters()).device
        prefix = torch.tensor([prompt] * 2, dtype=torch.long, device=device)
        ids = tokens.to(device)
        chunks = teacher_logits(model, prefix, ids, 128, align=True)
        flat = np.concatenate([chunk.detach().cpu().numpy() for _, chunk in chunks], axis=0)
        rows, _ = measure12._positions(lengths, pair)
        actions = tokens.numpy().reshape(-1)[rows]
        q = normalized.raw_rows.numpy().reshape(-1, VOCAB)[rows]
        candidate = _scores_for_label(flat.reshape(-1, VOCAB)[rows], actions, q,
                                      pairs[pair].wire, base_label)
        # L0 is the full behavior row and does not consume a wire payload.
        import wires14
        reference = wires14.author_scores(flat.reshape(-1, VOCAB)[rows], actions, q,
                                          pairs[pair].wire, lane=0)["L0"]
        dense = np.zeros((len(tokens), 2, VOCAB), dtype=np.float32)
        dense.reshape(-1, VOCAB)[rows] = (candidate - reference) * pair_factors[rows % 2, None]
        for chunk_index, (start, logits) in enumerate(chunks):
            grad = torch.from_numpy(dense[start:start + len(logits)]).to(device)
            torch.autograd.backward(logits, grad, retain_graph=chunk_index + 1 < len(chunks))
            for name, parameter in model.named_parameters():
                if parameter.grad is None:
                    raise ValueError(f"Missing gradient for {name}")
                value = parameter.grad.detach().to(torch.float32).cpu()
                if name in gradients:
                    gradients[name].add_(value)
                else:
                    gradients[name] = value.clone()
                parameter.grad = None
        del chunks, flat, dense, candidate, reference
    flat = sum(value.numel() for value in gradients.values())
    if flat != PARAMETERS:
        raise ValueError(f"Unexpected 1.7B difference gradient size {flat}")


def smoke_decode_check(parts, trace, pairs):
    """CPU-only packet invariant used before a real NPU VJP."""
    for label in ("MC6.0", "C23.0", "MC6.1", "C23.1"):
        decoded_candidate(parts, pairs, [len(x["tokens"]) for x in trace["outcomes"]], label)
    return {label: _array_sha(np.asarray(pairs[0].audit["positions"], dtype="<i8"))
            for label in RANDOM_METHODS}


def run_group(model, prompt, parts, trace, key, *, output=None):
    """Compute and return the frozen twelve-direction Gram for one group.

    `output` is an optional directory where the caller can place packet and
    gradient receipts. The adapter itself does not write checkpoints or mutate
    the learner. The returned gradients are CPU FP32 named tensors, which lets
    the parent worker retain bounded one-group evidence and discard them after
    its Gram reduction.
    """
    pairs, lengths = encode_parts(parts, trace, key)
    gradients = {}
    for label in METHODS:
        current = {}
        if label.startswith("D"):
            accumulate_difference(model, prompt, parts, trace, pairs, label, current)
        else:
            accumulate_method(model, prompt, parts, trace, pairs, label, current)
        gradients[label] = current
    import torch

    flat = {label: torch.cat([value.reshape(-1) for _, value in sorted(items.items())])
            for label, items in gradients.items()}
    matrix = torch.empty((len(METHODS), len(METHODS)), dtype=torch.float64)
    for i, left in enumerate(METHODS):
        for j, right in enumerate(METHODS):
            matrix[i, j] = torch.dot(flat[left].double(), flat[right].double())
    if not torch.isfinite(matrix).all().item() or (matrix.diag() < 0).any().item():
        raise ArithmeticError("Non-finite or negative Gram diagonal")
    if output is not None:
        from runtime11 import publish

        folder = Path(output)
        folder.mkdir(parents=True, exist_ok=True)
        publish(folder / "group.json", dict(key=key, labels=list(METHODS), lengths=lengths,
                                             rewards=trace["rewards"], valid_tokens=trace["valid_tokens"],
                                             gram=matrix.tolist()))
    return dict(key=key, labels=list(METHODS), lengths=lengths, rewards=trace["rewards"],
                valid_tokens=trace["valid_tokens"], gram=matrix.numpy().tolist(), gradients=gradients)

