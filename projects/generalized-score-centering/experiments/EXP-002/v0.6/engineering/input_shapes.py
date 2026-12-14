"""Decode-only controls for the shapes of Qwen3 input adjoints.

The Linear input VJP can be reduced on the original [batch, K] operands without
splitting the weight VJP. The broadcast multiply inside RMSNorm reduces the
adjoint of rsqrt on its original per-position [batch, 1, ..., hidden] operand.
"""
from contextlib import contextmanager, ExitStack
from functools import partial

import torch


PROJECTIONS = ('lm_head', 'down_proj', 'gate_proj', 'up_proj', 'o_proj', 'q_proj', 'k_proj', 'v_proj')
NORMS = ('norm', 'input_layernorm', 'post_attention_layernorm', 'q_norm', 'k_norm')


class ShapeLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, width, original):
        ctx.save_for_backward(x, weight)
        ctx.width = width
        return original(x)

    @staticmethod
    def backward(ctx, incoming):
        x, weight = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            # The reference multiplies [batch, out] by [out, in] once per
            # position. Time-major packing avoids an input copy at every step.
            rows = incoming.transpose(0, 1).contiguous()
            products = [torch.mm(part.flatten(0, 1), weight) for part in rows.split(ctx.width, dim=0)]
            dx = torch.cat(products, dim=0).view(x.shape[1], x.shape[0], x.shape[-1])
            dx = dx.transpose(0, 1).contiguous()
        if ctx.needs_input_grad[1]:
            dw = torch.mm(incoming.flatten(0, 1).t(), x.flatten(0, 1))
        return dx, dw, None, None


class ShapeScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, width):
        ctx.save_for_backward(x, scale)
        ctx.width = width
        return x * scale

    @staticmethod
    def backward(ctx, incoming):
        x, scale = ctx.saved_tensors
        values = incoming * x
        if ctx.width == 1:
            rows = values.transpose(0, 1).contiguous()
            terms = [row.unsqueeze(1).sum(-1, keepdim=True) for row in rows.unbind(0)]
        else:
            terms = [row.contiguous().sum(-1, keepdim=True) for row in values.split(ctx.width, dim=1)]
        return incoming * scale, torch.cat(terms, dim=1), None


def rmsnorm(module, x, width, per_token_mean):
    values = x.float()
    squares = values.pow(2)
    if per_token_mean:
        rows = squares.transpose(0, 1).contiguous()
        variance = torch.cat([row.unsqueeze(1).mean(-1, keepdim=True) for row in rows.unbind(0)], dim=1)
    else:
        variance = squares.mean(-1, keepdim=True)
    scale = torch.rsqrt(variance + module.variance_epsilon)
    return module.weight * ShapeScale.apply(values, scale, width).to(x.dtype)


def _restore(module, original):
    if original is None:
        del module.forward
    else:
        module.forward = original


@contextmanager
def input_shapes(model, *, projections=(), norms=(), width=1, norm_width=1, per_token_mean=False,
                 full_norm=False):
    """Wrap only the cached learner calls inside any previously selected decode layout."""
    if model.training or min(width, norm_width) < 1:
        raise ValueError('Expected evaluation mode and positive widths')
    projections, norms = set(projections), set(norms)
    if projections.difference(PROJECTIONS) or norms.difference(NORMS):
        raise ValueError('Unexpected projection or norm family')
    decoding = False
    found = set()

    def start(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(start, with_kwargs=True).remove)
        for name, module in model.named_modules():
            family = name.split('.')[-1]
            old = module.forward
            if family in projections:
                if not isinstance(module, torch.nn.Linear) or module.bias is not None:
                    raise ValueError('Bias-free projections required')

                def modified(x, original=old, weight=module.weight):
                    return ShapeLinear.apply(x, weight, width, original)
            elif family in norms:
                if full_norm:
                    def modified(x, original=old):
                        return torch.cat([original(part.contiguous()) for part in x.split(1, dim=1)], dim=1)
                else:
                    has_token_mean = per_token_mean and family not in ('q_norm', 'k_norm')
                    modified = partial(rmsnorm, module, width=norm_width, per_token_mean=has_token_mean)
            else:
                continue
            found.add(family)

            def apply(x, original=old, replacement=modified):
                if not decoding or x.shape[1] == 1:
                    return original(x)
                return replacement(x)

            stack.callback(_restore, module, module.__dict__.get('forward'))
            module.forward = apply
        if found != projections.union(norms):
            raise ValueError('Missing requested projections or RMSNorms')
        yield
