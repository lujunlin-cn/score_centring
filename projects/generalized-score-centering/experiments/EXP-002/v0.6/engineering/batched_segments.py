"""Batched cotangent engineering controls, with per-direction custom BF16 kernels.

Wrap only one isolated learner during evaluation. Batched autograd uses the
legacy vmap backend, so custom Triton kernels receive ordinary per-lane tensors
and never receive a wrapped tensor. Every tensor returned by each custom VJP is
stacked back in the original order. The FP32 accumulation is left to the caller.
"""
from contextlib import contextmanager, ExitStack
from dataclasses import dataclass
from functools import wraps
from unittest.mock import patch

import torch

from objective import time_intervals


def _stack(values, level):
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise RuntimeError('Inconsistent custom VJP outputs')
    return torch._add_batch_dim(torch.stack(values, dim=0), 0, level)


def _directions(original, size):
    @wraps(original)
    def per_direction(ctx, *incoming):
        # The probe deliberately avoids any surrounding vmap. Verify that a
        # single removal at level 1 exposes the requested number of directions.
        level = 1
        lanes = []
        for value in incoming:
            if value is None:
                lanes.append((None,) * size)
                continue
            if not torch._C._functorch.is_legacy_batchedtensor(value):
                # An unused output can receive an ordinary materialized zero.
                lanes.append((value,) * size)
                continue
            plain = torch._remove_batch_dim(value, level, size, 0)
            if plain.size(0) != size or torch._C._functorch.is_legacy_batchedtensor(plain):
                raise RuntimeError('Unsupported nested cotangents')
            lanes.append(plain.unbind(0))
        if all(value is None or not torch._C._functorch.is_legacy_batchedtensor(value) for value in incoming):
            return original(ctx, *incoming)
        answers = [original(ctx, *direction) for direction in zip(*lanes, strict=True)]
        return tuple(_stack(values, level) for values in zip(*answers, strict=True))
    return per_direction


@contextmanager
def custom_vjps(size):
    """Dispatch the already tested custom kernels independently for each direction."""
    from input_shapes import ShapeLinear, ShapeScale
    from ordered_attention import ReverseKV
    from triton_projection import OrderedWithInputTiles
    from triton_weight import _OrderedProjection
    with ExitStack() as stack:
        for operator in (ShapeLinear, ShapeScale, ReverseKV, OrderedWithInputTiles, _OrderedProjection):
            stack.enter_context(patch.object(operator, 'backward', staticmethod(_directions(operator.backward, size))))
        yield


@dataclass(frozen=True)
class Segment:
    ordinal: int
    start: int
    stop: int


def segments(length):
    return tuple(Segment(i, a, b) for i, (a, b) in enumerate(time_intervals(length)))


def segment_sets(length, width):
    if type(width) is not int or width not in (1, 2, 4, 8):
        raise ValueError('Unsupported VJP batch size')
    parts = segments(length)
    return [parts[i:i+width] for i in range(0, len(parts), width)]


def batch_vjp(terms, params, group, *, retain_graph=True):
    """Use a separate root per segment; avoid linking the graph to all future tiles."""
    available = segments(len(terms))
    if not group or tuple(group) != available[group[0].ordinal:group[0].ordinal + len(group)]:
        raise ValueError('Expected consecutive original time intervals')
    losses = [torch.stack(terms[part.start:part.stop]).sum() for part in group]
    if len(group) == 1:
        grad = torch.autograd.grad(losses[0], params, retain_graph=retain_graph)
        return tuple(g.unsqueeze(0) for g in grad)
    basis = torch.eye(len(group), dtype=losses[0].dtype, device=losses[0].device)
    with custom_vjps(len(group)):
        return torch.autograd.grad(torch.stack(losses), params, grad_outputs=basis,
                                   is_grads_batched=True, retain_graph=retain_graph)


class OrderedSegments:
    """Require a complete ordered batch before acknowledging its final ordinal."""
    def __init__(self, model, length):
        self.named = tuple(model.named_parameters())
        self.expected = segments(length)
        self.position = 0
        self.gradients = {}
        self.failed = False

    def accept(self, group, gradients):
        if self.failed or not group or tuple(group) != self.expected[self.position:self.position + len(group)]:
            raise RuntimeError('Missing, replayed, or out-of-order segment receipt')
        if len(gradients) != len(self.named):
            raise ValueError('Missing parameter gradients')
        for (name, parameter), tensor in zip(self.named, gradients, strict=True):
            if (tensor.shape != (len(group), *parameter.shape) or tensor.dtype != parameter.dtype
                    or tensor.device != parameter.device or not parameter.requires_grad):
                raise ValueError(f'Malformed gradient for {name}')
        self.failed = True
        for (name, _), tensor in zip(self.named, gradients, strict=True):
            for value in tensor.unbind(0):
                if name not in self.gradients:
                    self.gradients[name] = value.detach().to(torch.float32, copy=True)
                else:
                    self.gradients[name].add_(value)
        self.position += len(group)
        self.failed = False
        return group[-1].ordinal

    def finish(self):
        if self.failed or self.position != len(self.expected):
            raise RuntimeError('Incomplete ordinal receipt sequence')
        return self.gradients
