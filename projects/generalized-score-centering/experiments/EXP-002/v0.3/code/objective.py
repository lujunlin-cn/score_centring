"""Summed policy objectives and differentiable, checkpointed incremental replay."""
import torch
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache

from policy import incremental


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


def replay(model, prompt, tokens, q, factors, arm, *, blocks=(128, 16, 2)):
    """Sum token losses. Each checkpoint recreates its own mutable cache wrapper."""
    def part(start, stop, kv, splits):
        if splits:
            terms = []
            width = splits[0]
            for i in range(start, stop, width):
                loss, kv = checkpoint(part, i, min(stop, i + width), kv, splits[1:],
                                      use_reentrant=False, preserve_rng_state=False)
                terms.append(loss)
            return torch.stack(terms).sum(), kv
        past = DynamicCache(kv) if kv else None
        terms = []
        for i in range(start, stop):
            inputs = prompt if i == 0 else tokens[i-1]
            logits, past = incremental(model, inputs, past)
            score = objective(logits, tokens[i], None if arm == 'A' else q[i], arm)
            terms.append(-(score * factors[i]).sum())
        return torch.stack(terms).sum(), tuple((k, v) for k, v, _ in past)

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
    return torch.stack(terms).sum()
