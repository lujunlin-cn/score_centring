"""Differentiable, tiled HF teacher forcing for an isolated EXP-002 engineering comparison.

The sampler and the sequence of BF16 VJPs are unchanged. Tile boundaries limit
forward tensor shapes, while every loss retains its complete causal history.
"""
from pathlib import Path
import sys

import torch

if Path(__file__).resolve().parent.name == 'engineering':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))

from objective import objective, time_intervals


def tiles(length, block, align=True):
    """Position zero is the prefill logit. Subsequent positions consume token[t-1]."""
    if not 1 <= length <= 1024 or type(block) is not int or not 1 <= block <= 1024:
        raise ValueError('Invalid response length or block')
    intervals = time_intervals(length) if align else [(0, length)]
    for start, stop in intervals:
        for t in range(max(start, 1), stop, block):
            yield t, min(t + block, stop)


def teacher_logits(model, prompt, tokens, block, *, align=True):
    """Keep the original prompt shape and the same DynamicCache throughout."""
    if (model.training or tokens.ndim != 3 or prompt.ndim != 2 or prompt.shape[1] == 0
            or tokens.shape[1:] != (len(prompt), 1) or tokens.dtype != torch.long
            or prompt.dtype != torch.long or prompt.device != tokens.device):
        raise ValueError('Invalid incremental teacher forcing inputs')
    spans = list(tiles(len(tokens), block, align))
    prefill = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
    past = prefill.past_key_values
    result = [(0, prefill.logits[:, -1].float().unsqueeze(0))]
    for start, stop in spans:
        inputs = tokens[start - 1:stop - 1, :, 0].t().contiguous()
        current = model(input_ids=inputs, past_key_values=past, use_cache=True)
        past = current.past_key_values
        if current.logits.shape[:2] != inputs.shape:
            raise RuntimeError('Missing teacher-forced logits')
        result.append((start, current.logits.transpose(0, 1).contiguous().float()))
    history = [(entry[0], entry[1]) for entry in past]
    expected = prompt.shape[1] + len(tokens) - 1
    if len(history) != model.config.num_hidden_layers or any(
            not x.requires_grad or x.shape[-2] != expected for pair in history for x in pair):
        raise RuntimeError('Missing or detached prefix history')
    return result


def loss_terms(chunks, tokens, q, factors, arm, *, trace=False, vectorized=True):
    """Keep token-level losses separately addressable by the existing eight VJPs."""
    if arm not in ('A', 'B') or (not trace and factors.shape != tokens.shape[:2]):
        raise ValueError('Unexpected arm or advantage mask')
    if arm == 'B' and (q is None or q.ndim != 3 or q.shape[:2] != tokens.shape[:2]
                       or q.dtype != torch.float32 or q.device != tokens.device):
        raise ValueError('Missing or malformed full-vocabulary q')
    terms = []
    for start, logits in chunks:
        stop = start + len(logits)
        if (start != len(terms) or logits.ndim != 3 or logits.shape[1] != tokens.shape[1]
                or stop > len(tokens) or len(logits) == 0 or (arm == 'B' and q.shape[2] != logits.shape[2])):
            raise ValueError('Unpaired trajectory, logits or q')
        if vectorized:
            probabilities = q[start:stop] if arm == 'B' else None
            score = objective(logits, tokens[start:stop], probabilities, arm)
            if trace:
                terms.extend(zip(score.unbind(), logits.unbind(), strict=True))
            else:
                terms.extend((-(score * factors[start:stop]).sum(-1)).unbind())
        else:
            for position, row in enumerate(logits.unbind(), start):
                score = objective(row, tokens[position], q[position] if arm == 'B' else None, arm)
                terms.append((score, row) if trace else -(score * factors[position]).sum())
    if len(terms) != len(tokens) or not terms:
        raise ValueError('Incomplete replay')
    return tuple(terms)


def block_replay(model, prompt, tokens, q, factors, arm, *, block, align=True, trace=False, vectorized=True):
    chunks = teacher_logits(model, prompt, tokens, block, align=align)
    return loss_terms(chunks, tokens, q, factors, arm, trace=trace, vectorized=vectorized)
