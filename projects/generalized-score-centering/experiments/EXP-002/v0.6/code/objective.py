"""Summed policy objectives and differentiable, checkpointed incremental replay."""
import torch
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache

from policy import incremental


def _checkpoint_part(part, start, stop, kv, splits):
    """Pass the differentiable KV history as flat tensor arguments to limit saved-container overhead."""
    flat = tuple(tensor for key, value in kv for tensor in (key, value))

    def replay_part(begin, end, *history):
        restored = tuple(zip(history[::2], history[1::2], strict=True))
        return part(begin, end, restored, splits)

    return checkpoint(replay_part, start, stop, *flat, use_reentrant=False, preserve_rng_state=False)


def objective(logits, ids, q, arm):
    if arm == 'A':
        return logits.log_softmax(-1).gather(-1, ids).squeeze(-1)
    if arm == 'B':
        chosen = logits.gather(-1, ids).squeeze(-1)
        return chosen - (q.detach() * logits).sum(-1)
    raise ValueError(arm)


def verify_equivalence():
    z = torch.tensor([[0.5, 1.2, -2.0], [4., 0., -0.5]], dtype=torch.float64, requires_grad=True)
    ids = torch.tensor([[0], [2]])
    advantage = torch.tensor([-1.5, 0.5], dtype=z.dtype)
    q = torch.tensor([[.1, .2, .7], [.5, .25, .25]], dtype=z.dtype, requires_grad=True)
    logs = z.log_softmax(-1)
    direct = logs.gather(-1, ids).squeeze(-1) - (q.detach() * logs).sum(-1)
    expected, = torch.autograd.grad(-(advantage * direct).sum(), z)
    actual, qgrad = torch.autograd.grad(-(advantage * objective(z, ids, q, 'B')).sum(), (z, q),
                                       allow_unused=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)
    if qgrad is not None:
        raise RuntimeError('q must be detached')
    return (actual - expected).abs().max().item()


def replay(model, prompt, tokens, q, factors, arm, *, blocks=(128, 16, 2), trace=False):
    """Return per-position losses, or scores and logits for sequence diagnostics."""
    def part(start, stop, kv, splits):
        if splits:
            terms = []
            width = splits[0]
            for i in range(start, stop, width):
                loss, kv = _checkpoint_part(part, i, min(stop, i + width), kv, splits[1:])
                terms.extend(loss)
            return tuple(terms), kv
        past = DynamicCache(kv) if kv else None
        terms = []
        for i in range(start, stop):
            inputs = prompt if i == 0 else tokens[i-1]
            logits, past = incremental(model, inputs, past)
            score = objective(logits, tokens[i], None if arm == 'A' else q[i], arm)
            terms.append((score, logits) if trace else -(score * factors[i]).sum())
        return tuple(terms), tuple((k, v) for k, v, _ in past)

    loss, history = part(0, len(tokens), (), blocks)
    if len(history) != model.config.num_hidden_layers or not all(x.requires_grad for pair in history for x in pair):
        raise RuntimeError('Missing layer or disconnected KV graph')
    return loss


def prefix_reference(model, prompt, tokens, q, factors, arm, *, monolithic=False):
    """Rebuild each prefix independently. The packed-prefix variant exposes BF16 shape effects."""
    terms = []
    for end in range(len(tokens)):
        if monolithic:
            prefix = torch.cat([prompt, *(tokens[t] for t in range(end))], dim=1)
            output = model(input_ids=prefix, use_cache=True, logits_to_keep=1)
        else:
            output = model(input_ids=prompt, use_cache=True, logits_to_keep=1)
            for t in range(end):
                output = model(input_ids=tokens[t], past_key_values=output.past_key_values,
                               use_cache=True, logits_to_keep=1)
        logits = output.logits[:, -1].float()
        logs = logits.log_softmax(-1)
        chosen = logs.gather(-1, tokens[end]).squeeze(-1)
        if arm == 'B':
            chosen = chosen - (q[end].detach() * logs).sum(-1)
        terms.append(-(chosen * factors[end]).sum())
    return tuple(terms)


def time_intervals(length):
    if length < 1:
        raise ValueError('Empty response')
    # Short losses share BF16 prefix adjoints. Split before the FP32 reduction.
    count = min(8, length)
    return [(i*length//count, (i+1)*length//count) for i in range(count)]


def backward_fp32(model, terms, accumulated):
    """Split the loss in time, preserving the entire causal graph for every VJP."""
    for start, stop in time_intervals(len(terms)):
        model.zero_grad(set_to_none=True)
        loss = torch.stack(terms[start:stop]).sum()
        loss.backward(retain_graph=stop < len(terms))
        for key, param in model.named_parameters():
            if not param.requires_grad or param.grad is None:
                raise RuntimeError(f'Missing gradient for {key}')
            if key not in accumulated:
                accumulated[key] = param.grad.detach().to(torch.float32, copy=True)
            else:
                accumulated[key].add_(param.grad)
            param.grad = None
