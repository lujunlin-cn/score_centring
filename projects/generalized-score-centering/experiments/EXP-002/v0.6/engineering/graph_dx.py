"""Fixed-shape NPU graph replay of the width-two Qwen3 projection input VJP.

Capture only the original four-position GEMMs and repacking. The weight is
referenced at its existing address. Every replay owns its returned gradient.
Install in place of input_shapes for the selected linear families only.
"""
from contextlib import contextmanager, ExitStack
from functools import partial

import torch

from exact_forward import _restore
from input_shapes import PROJECTIONS
from parallel_sampling import Captured


WIDTH = 4


def tiled_dx(incoming, weight):
    """Same row order, reduction shapes and tail as ShapeLinear.backward."""
    rows = incoming.transpose(0, 1).contiguous()
    parts = [torch.mm(part.flatten(0, 1), weight) for part in rows.split(WIDTH, dim=0)]
    dx = torch.cat(parts, dim=0).view(rows.shape[0], 2, weight.shape[1])
    return dx.transpose(0, 1).contiguous()


class DxGraphs:
    """One reusable graph per projection and stream, for one live learner."""
    @torch.no_grad()
    def __init__(self, model, tile, *, families=PROJECTIONS, capture=Captured):
        self.families = frozenset(families)
        if (model.training or type(tile) is not int or not 8 <= tile <= 128 or tile % WIDTH
                or not self.families or self.families.difference(PROJECTIONS)):
            raise ValueError('Expected an eval learner, selected projections and a multiple of four positions')
        self.model = model
        self.tile = tile
        self.device = next(model.parameters()).device
        self.stream = None
        if self.device.type == 'npu':
            self.stream = torch.npu.current_stream(self.device.index)
        elif capture is Captured:
            raise ValueError('Expected NPU graph capture')
        self.calls = dict(replays=0, graph_mm=0, eager_mm=0)
        self.graphs = {}
        seen = set()
        for name, layer in model.named_modules():
            family = name.split('.')[-1]
            if family not in self.families:
                continue
            if (not isinstance(layer, torch.nn.Linear) or layer.bias is not None
                    or layer.weight.device != self.device or layer.weight.dtype != torch.bfloat16
                    or not layer.weight.is_contiguous()):
                raise ValueError(f'Expected a contiguous BF16 bias-free projection at {name}')
            sample = layer.weight.new_zeros((2, tile, layer.out_features))
            # Captured clones all inputs. Keep the large weight out of that tuple.
            fn = partial(tiled_dx, weight=layer.weight)
            self.graphs[layer] = (layer.weight.data_ptr(), capture(fn, (sample,)))
            seen.add(family)
        if seen != self.families:
            raise ValueError(f'Missing projections {sorted(self.families - seen)}')

    def check_stream(self):
        if self.stream is not None and torch.npu.current_stream(self.device.index) != self.stream:
            raise RuntimeError('Use the learner stream that owns these graphs')

    @torch.no_grad()
    def apply(self, layer, incoming, weight):
        pointer, compiled = self.graphs[layer]
        if (weight.data_ptr() != pointer or layer.weight.data_ptr() != pointer
                or weight.device != self.device or weight.dtype != torch.bfloat16
                or weight.shape != (layer.out_features, layer.in_features) or not weight.is_contiguous()):
            raise RuntimeError('Projection storage changed, rebuild the dX graphs')
        if (incoming.device != self.device or incoming.dtype != weight.dtype or incoming.ndim != 3
                or incoming.shape[0] != 2 or incoming.shape[1] < 1 or incoming.shape[2] != layer.out_features):
            raise ValueError('Expected a width-two BF16 input adjoint')
        self.check_stream()
        length = incoming.shape[1]
        if length == self.tile:
            self.calls['replays'] += 1
            self.calls['graph_mm'] += self.tile // WIDTH
            return compiled(incoming).clone()
        if length < self.tile:
            self.calls['eager_mm'] += (length + WIDTH - 1) // WIDTH
            return tiled_dx(incoming, weight)
        # Full chunks end on a four-position boundary. The tail retains the
        # reference's original final GEMM, even if it has just two rows.
        parts = [self.apply(layer, piece, weight) for piece in incoming.split(self.tile, dim=1)]
        return torch.cat(parts, dim=1)


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, forward, layer, bank, reduce):
        ctx.save_for_backward(x, weight)
        ctx.layer, ctx.bank, ctx.reduce = layer, bank, reduce
        ctx.set_materialize_grads(False)
        return forward(x), weight.view_as(weight) if reduce is not None else None

    @staticmethod
    def backward(ctx, incoming, later):
        if incoming is None:
            return None, later, None, None, None, None
        x, weight = ctx.saved_tensors
        if ctx.reduce is not None:
            incoming = incoming.contiguous()
        dx = dw = None
        if ctx.needs_input_grad[0]:
            if x.size(1) == 1:
                dx = torch.matmul(incoming, weight)
            else:
                dx = ctx.bank.apply(ctx.layer, incoming, weight)
        if ctx.needs_input_grad[1]:
            if ctx.reduce is None:
                dw = torch.mm(incoming.flatten(0, 1).t(), x.flatten(0, 1))
            else:
                dw = ctx.reduce(x, incoming, later)
        return dx, dw, None, None, None, None


@contextmanager
def graph_dx(model, bank, *, order=(), vjp=None):
    """Apply to a single teacher-forced replay. Norm and KV choices are independent."""
    ordered = set(order)
    if (bank.model is not model or model.training or not ordered.issubset(bank.families)
            or 'lm_head' in ordered or (ordered and vjp is None)):
        raise ValueError('Invalid learner or ordered weight families for dX graphs')
    bank.check_stream()
    decoding = False
    previous = {}

    def begin(_model, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None
        if not decoding:
            previous.clear()

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(begin, with_kwargs=True).remove)
        seen = set()
        for name, layer in model.named_modules():
            family = name.split('.')[-1]
            if family not in bank.families:
                continue
            if layer not in bank.graphs or layer.weight.data_ptr() != bank.graphs[layer][0]:
                raise RuntimeError(f'Rebuild dX graph after replacing {name}')
            seen.add(layer)
            reducer = vjp if family in ordered else None

            def apply(x, module=layer, forward=layer.forward, reduce=reducer):
                if not decoding or (x.shape[1] == 1 and reduce is None):
                    return forward(x)
                weight = previous.get(module, module.weight)
                output, carry = Projection.apply(x, weight, forward, module, bank, reduce)
                if reduce is not None:
                    previous[module] = carry
                return output

            stack.callback(_restore, layer, layer.__dict__.get('forward'))
            layer.forward = apply
        if seen != bank.graphs.keys():
            raise RuntimeError('Learner topology changed after graph capture')
        yield
