"""Width-two reverse-time, per-token BF16 projection adjoints for Ascend.

The first token contribution counted is the last time index. Passing an existing
later adjoint extends the same reverse left fold across model calls. Forward
prefill and all input adjoints retain the reviewed PyTorch operations.
"""
from contextlib import contextmanager, ExitStack
from functools import partial

import torch


def _validate(x, dy, later):
    if (x.ndim != 3 or dy.ndim != 3 or x.shape[0] != 2 or x.shape[:2] != dy.shape[:2]
            or x.dtype != torch.bfloat16 or dy.dtype != torch.bfloat16 or x.device != dy.device):
        raise ValueError('Expected paired BF16 input and adjoint shaped [2, time, dimension]')
    time, rows, cols = x.shape[1], dy.shape[-1], x.shape[-1]
    if min(time, rows, cols) < 1 or max(x.numel(), dy.numel(), rows * cols) >= 2**31:
        raise ValueError('Empty or unsupported tensor size')
    if later is not None and (later.shape != (rows, cols) or later.dtype != x.dtype or later.device != x.device):
        raise ValueError('Invalid later weight adjoint')
    return time, rows, cols


def torch_reference(x, dy, later=None):
    time, _, _ = _validate(x, dy, later)
    state = None if later is None else later.clone()
    for index in reversed(range(time)):
        update = torch.mm(dy[:, index].T, x[:, index])
        if state is None:
            state = update
        else:
            state.add_(update)
    return state


def pair_reference(x, dy, later=None, *, pack=8):
    """CPU oracle for the kernel's two rounding points and packed/remainder order."""
    time, rows, cols = _validate(x, dy, later)
    if pack < 1:
        raise ValueError('Positive pack size required')
    state = x.new_zeros((rows, cols)) if later is None else later.clone()
    for stop in range(time, 0, -pack):
        begin = max(0, stop - pack)
        lhs = dy[:, begin:stop].float().unsqueeze(-1)
        rhs = x[:, begin:stop].float().unsqueeze(-2)
        increments = (lhs[0] * rhs[0] + lhs[1] * rhs[1]).bfloat16()
        for update in reversed(increments.unbind(0)):
            state = (state.float() + update.float()).bfloat16()
    return state


def triton_vjp(x, dy, later=None, *, bm=32, bn=64, pack=1, cores=48, rounding='carry'):
    time, rows, cols = _validate(x, dy, later)
    if x.device.type != 'npu':
        raise ValueError('Expected an NPU tensor')
    if (bm not in (16, 32, 64, 128) or bn not in (16, 32, 64, 128, 256)
            or rows % bm or cols % bn or bm * bn > 4096
            or pack not in (1, 2, 4, 8, 16, 32) or not 1 <= cores <= 1024):
        raise ValueError('Unsupported NPU tiling')
    modes = {'carry': 1, 'both': 2, 'bits16': 3}
    if rounding not in modes:
        raise ValueError('Expected carry, both or bits16')
    from triton_weight_kernel import reverse_weight_kernel
    out = x.new_empty((rows, cols))
    carry = later.contiguous() if later is not None else out
    programs = min(cores, (rows//bm) * (cols//bn))
    reverse_weight_kernel[(programs,)](x.contiguous(), dy.contiguous(), carry, out, time, rows, cols,
                                      BM=bm, BN=bn, PACK=pack, CARRY=later is not None, MODE=modes[rounding])
    return out


class _OrderedProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, forward, vjp):
        ctx.save_for_backward(x, weight)
        ctx.vjp = vjp
        ctx.set_materialize_grads(False)
        return forward(x), weight.view_as(weight)

    @staticmethod
    def backward(ctx, grad, later):
        if grad is None:
            return None, later, None, None
        x, weight = ctx.saved_tensors
        dy = grad.contiguous()
        dx = torch.matmul(dy, weight)
        dw = ctx.vjp(x, dy, later)
        return dx, dw, None, None


@contextmanager
def projection_order(model, names, *, vjp=triton_vjp, **options):
    """Bind one ordered VJP chain per selected projection during a single replay."""
    if model.training or not names:
        raise ValueError('Expected eval-mode learner and selected projections')
    decoding = False
    names = set(names)
    found = set()
    weights = {}
    reduce = partial(vjp, **options)

    def update(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None
        if not decoding:
            weights.clear()

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(update, with_kwargs=True).remove)
        for name, module in model.named_modules():
            family = name.split('.')[-1]
            key = family if family in names else name
            if key not in names:
                continue
            if not isinstance(module, torch.nn.Linear) or module.bias is not None:
                raise ValueError(f'Expected a bias-free projection {name}')
            found.add(key)

            def forward(x, layer=module, original=module.forward):
                if not decoding:
                    return original(x)
                previous = weights.get(layer, layer.weight)
                output, weights[layer] = _OrderedProjection.apply(x, previous, original, reduce)
                return output

            if 'forward' in module.__dict__:
                stack.callback(setattr, module, 'forward', module.forward)
            else:
                stack.callback(delattr, module, 'forward')
            module.forward = forward
        if found != names:
            raise ValueError(f'Missing projection families {sorted(names - found)}')
        yield
