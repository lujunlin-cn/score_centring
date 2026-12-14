"""Independent input and weight adjoint tiling for paired Qwen3 projections.

Only the cached decode calls of one learner are wrapped. Prefill, the forward
projection, and the original eight FP32 reduction boundaries stay unchanged.
"""
from contextlib import contextmanager, ExitStack
from functools import partial

import torch

from input_shapes import input_shapes, PROJECTIONS
from triton_weight import projection_order, triton_vjp


class OrderedWithInputTiles(torch.autograd.Function):
    """One ordered dW chain, with the same time-major dX slices as ShapeLinear."""
    @staticmethod
    def forward(ctx, x, weight, forward, width, reduce):
        ctx.save_for_backward(x, weight)
        ctx.width = width
        ctx.reduce = reduce
        ctx.set_materialize_grads(False)
        return forward(x), weight.view_as(weight)

    @staticmethod
    def backward(ctx, grad, later):
        if grad is None:
            return None, later, None, None, None
        x, weight = ctx.saved_tensors
        incoming = grad.contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            if x.size(1) == 1:
                dx = torch.matmul(incoming, weight)
            else:
                rows = incoming.transpose(0, 1).contiguous()
                products = [torch.mm(part.flatten(0, 1), weight) for part in rows.split(ctx.width, dim=0)]
                dx = torch.cat(products, dim=0).view(x.size(1), x.size(0), x.size(-1))
                dx = dx.transpose(0, 1).contiguous()
        return dx, ctx.reduce(x, incoming, later), None, None, None


@contextmanager
def simultaneous(model, widths, reduce):
    """Propagate the identity output from each tile to the next tile of that layer."""
    decoding = False
    matched = set()
    weights = {}

    def update(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None
        if not decoding:
            weights.clear()

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(update, with_kwargs=True).remove)
        for name, module in model.named_modules():
            family = name.split('.')[-1]
            if family not in widths:
                continue
            if not isinstance(module, torch.nn.Linear) or module.bias is not None:
                raise ValueError(f'Expected bias-free projection {name}')
            matched.add(family)

            def apply(x, layer=module, original=module.forward, width=widths[family]):
                if not decoding:
                    return original(x)
                previous = weights.get(layer, layer.weight)
                value, weights[layer] = OrderedWithInputTiles.apply(x, previous, original, width, reduce)
                return value

            if 'forward' in vars(module):
                stack.callback(setattr, module, 'forward', module.forward)
            else:
                stack.callback(delattr, module, 'forward')
            module.forward = apply
        if matched != set(widths):
            raise ValueError(f'Missing requested projections {sorted(set(widths) - matched)}')
        yield


@contextmanager
def projection_shapes(model, *, order, dx_widths, norms=(), norm_width=1,
                      per_token_mean=False, full_norm=False, vjp=triton_vjp, **options):
    """Choose dX and dW independently by family, including their intersection.

    Widths count time positions, each with two BF16 rows. Omitted dX families
    use the native input adjoint. Omitted dW families keep the original GEMM.
    """
    ordered = set(order)
    if (model.training or not ordered or len(ordered) != len(order) or 'lm_head' in ordered
            or not ordered.union(dx_widths).issubset(PROJECTIONS)
            or any(type(width) is not int or width < 1 for width in dx_widths.values())):
        raise ValueError('Invalid ordered or input-tiled projection selection')
    simultaneous_widths = {key: w for key, w in dx_widths.items() if key in ordered}
    native_dx = ordered.difference(dx_widths)
    native_dw = {key: w for key, w in dx_widths.items() if key not in ordered}
    with ExitStack() as stack:
        if native_dx:
            stack.enter_context(projection_order(model, native_dx, vjp=vjp, **options))
        if simultaneous_widths:
            stack.enter_context(simultaneous(model, simultaneous_widths, partial(vjp, **options)))
        for width in sorted(set(native_dw.values())):
            projections = [key for key, w in native_dw.items() if w == width]
            stack.enter_context(input_shapes(model, projections=projections, width=width))
        if norms:
            stack.enter_context(input_shapes(model, norms=norms, norm_width=norm_width,
                                             per_token_mean=per_token_mean, full_norm=full_norm))
        yield
