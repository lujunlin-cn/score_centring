"""Decode-only Qwen3 engineering candidates. Keep the sampler and prefill untouched."""
from contextlib import contextmanager, ExitStack
from functools import partial

import torch
from torch.nn import functional as F

from exact_forward import _restore, tiled_linear


def _variance(squared, mode):
    """Return [B, T, 1]. 'token' exactly follows down8_mean on the same operand."""
    if mode == 'token':
        rows = squared.transpose(0, 1).contiguous()
        return torch.cat([row.unsqueeze(1).mean(-1, keepdim=True) for row in rows.unbind(0)], dim=1)
    if mode == 'native':
        return squared.mean(-1, keepdim=True)
    if mode == 'sum':
        return squared.sum(-1, keepdim=True) / squared.shape[-1]
    kind, _, suffix = mode.partition('_')
    if not suffix.isdecimal() or int(suffix) < 1:
        raise ValueError(f'Unknown variance method {mode}')
    size = int(suffix)
    if kind == 'tile':
        return torch.cat([group.contiguous().mean(-1, keepdim=True)
                          for group in squared.split(size, dim=1)], dim=1)
    # Two-stage reductions are diagnostic candidates only. The FP32 mean and
    # full q hashes must agree with the reference before a layout is eligible.
    if squared.shape[-1] % size:
        raise ValueError('Nonintegral variance group')
    grouped = squared.unflatten(-1, (-1, size))
    if kind == 'inner':
        partials = grouped.sum(-1)
    elif kind == 'outer':
        partials = grouped.sum(-2)
    elif kind == 'fold':
        partials = squared
        while partials.shape[-1] > size:
            left, right = partials.chunk(2, dim=-1)
            partials = left + right
    else:
        raise ValueError(f'Unknown variance method {mode}')
    return partials.sum(-1, keepdim=True) / squared.shape[-1]


class OrderedMean(torch.autograd.Function):
    """Mean over the final axis with one broadcast for the entire VJP."""
    @staticmethod
    def forward(ctx, squared, mode):
        ctx.shape = squared.shape
        return _variance(squared, mode)

    @staticmethod
    def backward(ctx, incoming):
        return (incoming / ctx.shape[-1]).expand(ctx.shape), None


class TiledDown(torch.autograd.Function):
    """Keep narrow forward GEMMs and evaluate the two adjoints once per tile.

    Finite-precision BF16 weight accumulation changes order compared with
    summing per-chunk gradients. Validate against the incremental full gradient.
    """
    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(hidden, weight)
        return tiled_linear(partial(F.linear, weight=weight), 8, hidden)

    @staticmethod
    def backward(ctx, incoming):
        hidden, weight = ctx.saved_tensors
        flat = incoming.reshape(-1, incoming.shape[-1])
        dx = flat.mm(weight).view_as(hidden) if ctx.needs_input_grad[0] else None
        dw = flat.t().mm(hidden.reshape(-1, hidden.shape[-1])) if ctx.needs_input_grad[1] else None
        return dx, dw


def _norm(x, module, mode):
    values = x.float()
    variance = OrderedMean.apply(values.pow(2), mode)
    normalized = values * torch.rsqrt(variance + module.variance_epsilon)
    return module.weight * normalized.to(x.dtype)


@contextmanager
def fast_layout(model, *, mean='token', batch_down=True):
    """Wrap one teacher-forced forward. Parameter identity and autograd edges persist."""
    if model.training:
        raise ValueError('Evaluation mode required')
    decoding = False

    def start(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(start, with_kwargs=True).remove)
        for name, module in model.named_modules():
            old = module.forward
            if name.endswith('.down_proj'):
                if module.bias is not None:
                    raise ValueError('Expected a bias-free Qwen3 down projection')
                if batch_down:
                    def modified(x, weight=module.weight):
                        return TiledDown.apply(x, weight)
                else:
                    modified = partial(tiled_linear, old, 8)
            elif name.endswith(('layernorm', '.norm')):
                modified = partial(_norm, module=module, mode=mean)
            else:
                continue

            def apply(x, original=old, replacement=modified):
                if decoding and x.shape[1] > 1:
                    return replacement(x)
                return original(x)

            stack.callback(_restore, module, module.__dict__.get('forward'))
            module.forward = apply
        yield
