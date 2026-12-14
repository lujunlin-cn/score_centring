"""Capture the exact 1.7B RMSNorm row reductions on reusable NPU graphs.

Allocate one ReductionGraphs per learner stream, before the first replay.
Each BF16 loss VJP recomputes its scale adjoint from its own saved values.
Capture contains no parameters or model state. Replaying another layer or
another VJP cannot overwrite the returned row statistics.
"""
from contextlib import contextmanager, ExitStack
from functools import partial

import torch

from input_shapes import NORMS, _restore
from parallel_sampling import Captured


@contextmanager
def learner_graph_stream():
    """Keep model loading, graph capture, forward and every VJP on one NPU stream."""
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        try:
            yield
        finally:
            stream.synchronize()


def _rows(values, mean):
    rows = values.transpose(0, 1).contiguous().unbind(0)
    if mean:
        return torch.cat([row.unsqueeze(1).mean(-1, keepdim=True) for row in rows], dim=1)
    return torch.cat([row.unsqueeze(1).sum(-1, keepdim=True) for row in rows], dim=1)


class ReductionGraphs:
    """One forward mean graph and three backward sum graphs at a fixed tile size."""
    def __init__(self, model, tile=32, capture=Captured):
        config = model.config
        self.device = next(model.parameters()).device
        self.tile = tile
        self.stream = None
        if model.training or tile < 2:
            raise ValueError('Expected eval-mode Qwen3 with nontrivial tiles')
        if self.device.type == 'npu':
            self.stream = torch.npu.current_stream(self.device.index)
        elif capture is Captured:
            raise ValueError('Expected an NPU for graph capture')
        heads = config.num_attention_heads
        kv_heads = config.num_key_value_heads
        sizes = ((config.hidden_size,), (heads, config.head_dim), (kv_heads, config.head_dim))
        self.graphs = {}
        self.calls = {'mean': 0, 'sum': 0}
        with torch.no_grad():
            for shape in dict.fromkeys(sizes):
                sample = torch.zeros(2, tile, *shape, device=self.device, dtype=torch.float32)
                for mean in ((False, True) if len(shape) == 1 else (False,)):
                    self.graphs[shape, mean] = capture(partial(_rows, mean=mean), (sample,))

    @torch.no_grad()
    def reduce(self, values, *, mean):
        if (values.device != self.device or values.shape[0] != 2 or values.dtype != torch.float32
                or not 1 <= values.shape[1] <= self.tile):
            raise ValueError('Unexpected RMSNorm graph operand')
        if self.stream is not None and torch.npu.current_stream(self.device.index) != self.stream:
            raise RuntimeError('Use one RMSNorm graph bank per learner stream')
        key = tuple(values.shape[2:]), mean
        compiled = self.graphs[key]
        width = values.shape[1]
        # Every row is reduced independently. Tail slots are never read back.
        compiled.inputs[0][:, :width].copy_(values)
        compiled.graph.replay()
        self.calls['mean' if mean else 'sum'] += 1
        return compiled.outputs[:, :width].clone()


class GraphMean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, squared, bank):
        ctx.shape = squared.shape
        return bank.reduce(squared, mean=True)

    @staticmethod
    def backward(ctx, dy):
        # The only nontrivial reduction in mean's VJP is a broadcast.
        return (dy / ctx.shape[-1]).expand(ctx.shape), None


class GraphScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, scale, bank):
        ctx.save_for_backward(values, scale)
        ctx.bank = bank
        return values * scale

    @staticmethod
    def backward(ctx, incoming):
        values, scale = ctx.saved_tensors
        return incoming * scale, ctx.bank.reduce(incoming * values, mean=False), None


def normalize(module, x, bank):
    values = x.float()
    squared = values.pow(2)
    if x.ndim == 3:
        variance = GraphMean.apply(squared, bank)
    else:
        # The working down8_mean path keeps the original packed Q/K forward.
        variance = squared.mean(-1, keepdim=True)
    scale = torch.rsqrt(variance + module.variance_epsilon)
    normalized = GraphScale.apply(values, scale, bank)
    return module.weight * normalized.to(x.dtype)


@contextmanager
def graph_norms(model, bank):
    """Install last, inside the tested down8_mean and projection contexts."""
    decoding = False

    def start(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None

    found = set()
    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(start, with_kwargs=True).remove)
        for name, module in model.named_modules():
            family = name.split('.')[-1]
            if family not in NORMS:
                continue
            found.add(family)

            def apply(x, layer=module, original=module.forward):
                if not decoding or x.shape[1] == 1:
                    return original(x)
                return normalize(layer, x, bank)

            stack.callback(_restore, module, module.__dict__.get('forward'))
            module.forward = apply
        if found != set(NORMS):
            raise ValueError('Missing Qwen3 RMSNorm modules')
        yield
