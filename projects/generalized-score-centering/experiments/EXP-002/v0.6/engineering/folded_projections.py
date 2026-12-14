"""Coalesce the original Qwen3 BF16 reverse dW folds inside each causal VJP.

A scalar dependency orders each projection's decode tiles. Each tile retains
its own four-position dX. The earliest tile returns the coalesced gradient to
the original prefill parameter edge. All BF16 additions remain in triton_vjp.
"""
from contextlib import contextmanager, ExitStack

import torch

from exact_forward import _restore
from graph_dx import tiled_dx
from input_shapes import input_shapes, PROJECTIONS
from triton_weight import triton_vjp


ORDERED = frozenset(PROJECTIONS) - {'lm_head'}


class ProjectionFold:
    """One layer and parameter. A new state is created on each teacher replay."""
    def __init__(self, layer, reduce, limit, counts):
        self.layer = layer
        self.reduce = reduce
        self.limit = limit
        self.counts = counts
        self.link = layer.weight
        self.tiles = []
        self.carry = None
        self.index = 0

    def forward(self, x, original):
        out, self.link = FoldProjection.apply(x, self.link, self, original, self.index)
        self.index += 1
        return out

    def flush(self):
        if not self.tiles:
            return
        if len(self.tiles) == 1:
            x, dy = self.tiles[0]
        else:
            # Later tiles arrive first. The kernel walks the packed span backwards.
            inputs, incoming = zip(*reversed(self.tiles), strict=True)
            x = torch.cat(inputs, dim=1)
            dy = torch.cat(incoming, dim=1)
        self.carry = self.reduce(x, dy, self.carry)
        self.counts['kernel_calls'] += 1
        self.counts['max_span'] = max(self.counts['max_span'], x.size(1))
        self.tiles.clear()

    def accept(self, x, incoming, index, marker):
        if incoming is not None:
            self.tiles.append((x, incoming))
            self.counts['original_calls'] += 1
            self.counts['positions'] += x.size(1)
        if index == 0 or len(self.tiles) == self.limit:
            self.flush()
        if index:
            return marker if incoming is not None or self.tiles or self.carry is not None else None
        gradient = self.carry
        self.carry = None
        return gradient


class FoldProjection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, previous, state, original, index):
        ctx.save_for_backward(x, state.layer.weight)
        ctx.state = state
        ctx.index = index
        ctx.set_materialize_grads(False)
        return original(x), previous.reshape(-1)[:1]

    @staticmethod
    def backward(ctx, incoming, _later):
        x, weight = ctx.saved_tensors
        dx = None
        if incoming is not None:
            incoming = incoming.contiguous()
            if ctx.needs_input_grad[0]:
                dx = torch.matmul(incoming, weight) if x.size(1) == 1 else tiled_dx(incoming, weight)
        # The one-element marker carries only the backward ordering dependency.
        marker = weight.reshape(-1)[:1] if ctx.index else None
        gradient = ctx.state.accept(x, incoming, ctx.index, marker)
        return dx, gradient, None, None, None


@contextmanager
def folded_projections(model, *, order, dx_widths, vjp=triton_vjp, limit=8, counts=None):
    """Replacement for the existing seven-all projection_shapes context only."""
    if (model.training or len(order) != 7 or set(order) != ORDERED
            or dx_widths != dict.fromkeys(PROJECTIONS, 4) or type(limit) is not int or not 1 <= limit <= 8):
        raise ValueError('Expected the seven ordered projections, four-position dX and 1..8 tile folds')
    if counts is None:
        counts = {}
    for key in ('original_calls', 'kernel_calls', 'positions', 'max_span'):
        counts.setdefault(key, 0)
    decoding = False
    states = {}

    def prepare(_owner, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None
        if not decoding:
            states.clear()

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(prepare, with_kwargs=True).remove)
        found = set()
        for name, layer in model.named_modules():
            family = name.split('.')[-1]
            if family not in ORDERED:
                continue
            if not isinstance(layer, torch.nn.Linear) or layer.bias is not None or not layer.weight.requires_grad:
                raise ValueError(f'Expected a trainable bias-free linear layer at {name}')
            found.add(family)

            def apply(x, module=layer, original=layer.forward):
                if not decoding:
                    return original(x)
                if module not in states:
                    states[module] = ProjectionFold(module, vjp, limit, counts)
                return states[module].forward(x, original)

            stack.callback(_restore, layer, layer.__dict__.get('forward'))
            layer.forward = apply
        if found != ORDERED:
            raise ValueError('Missing one or more ordered projections')
        stack.enter_context(input_shapes(model, projections=('lm_head',), width=4))
        try:
            yield
        finally:
            for state in states.values():
                state.link = None
