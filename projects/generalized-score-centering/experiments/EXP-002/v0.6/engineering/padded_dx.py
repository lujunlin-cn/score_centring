"""Replay four-position dX GEMMs on real variable-length teacher-forcing tiles.

Only full original four-position GEMMs go into graphs. A residual one-, two-
or three-position GEMM always uses its original shape. Unread graph outputs
are independent of the live ones because no GEMM reduces along the time axis.
"""
from functools import lru_cache

import torch

from graph_dx import DxGraphs, WIDTH, tiled_dx
from input_shapes import PROJECTIONS
from parallel_sampling import Captured


BUCKETS = (16, 32, 64, 128)


@lru_cache(maxsize=1024)
def route(length, buckets=BUCKETS, *, max_padding=4):
    """Return (bucket, live positions) chunks. Bucket zero denotes an eager tail.

    max_padding=0 greedily composes exact buckets. A positive allowance can
    join small leftover groups into a larger graph at a bounded extra cost.
    """
    if (type(length) is not int or not 1 <= length <= 128 or type(max_padding) is not int
            or max_padding < 0 or max_padding % WIDTH or not buckets
            or any(type(b) is not int or b not in BUCKETS for b in buckets)
            or tuple(sorted(set(buckets))) != buckets):
        raise ValueError('Expected 1..128 positions and sorted distinct dX buckets')
    remaining = length - length % WIDTH
    pieces = []
    while remaining >= buckets[0]:
        # Round up only to a whole GEMM and only when the overrun is allowed.
        upper = next((b for b in buckets if remaining <= b <= remaining + max_padding), None)
        if upper is not None:
            pieces.append((upper, remaining))
            remaining = 0
            break
        lower = max(b for b in buckets if b <= remaining)
        pieces.append((lower, lower))
        remaining -= lower
    tail = remaining + length % WIDTH
    if tail:
        pieces.append((0, tail))
    return tuple(pieces)


class PaddedDx(DxGraphs):
    """A graph bank for use with graph_dx.graph_dx, optionally reusing a 128 bank."""
    def __init__(self, model, *, buckets=BUCKETS, max_padding=4, families=PROJECTIONS,
                 capture=Captured, reuse=None):
        self.buckets = tuple(buckets)
        self.max_padding = max_padding
        route(128, self.buckets, max_padding=max_padding)
        self.model = model
        self.families = frozenset(families)
        self.device = next(model.parameters()).device
        self.stream = torch.npu.current_stream(self.device.index) if self.device.type == 'npu' else None
        if reuse is not None and (reuse.model is not model or reuse.families != self.families
                                  or reuse.device != self.device or reuse.tile not in self.buckets):
            raise ValueError('Can only reuse a compatible graph for this live learner')
        self.graphs = {}
        self.tile = self.buckets[-1]
        for tile in self.buckets:
            if reuse is not None and tile == reuse.tile:
                bank = reuse
            else:
                bank = DxGraphs(model, tile, families=self.families, capture=capture)
            for layer, (pointer, compiled) in bank.graphs.items():
                expected, entries = self.graphs.setdefault(layer, (pointer, {}))
                if pointer != expected or layer.weight.data_ptr() != expected:
                    raise RuntimeError('Learner weights moved during graph capture')
                entries[tile] = compiled
        self.reset_counts()

    def reset_counts(self):
        self.calls = dict(replays=0, graph_mm=0, live_graph_mm=0, eager_mm=0,
                          residual_mm=0, live_positions=0, discarded_positions=0)
        self.calls.update({f'bucket_{size}': 0 for size in self.buckets})

    @torch.no_grad()
    def apply(self, layer, incoming, weight):
        pointer, graphs = self.graphs[layer]
        if (layer.weight.data_ptr() != pointer or weight.data_ptr() != pointer
                or weight.device != self.device or weight.dtype != torch.bfloat16
                or weight.shape != (layer.out_features, layer.in_features) or not weight.is_contiguous()):
            raise RuntimeError('Projection storage changed, rebuild padded dX graphs')
        if (incoming.device != self.device or incoming.dtype != weight.dtype or incoming.ndim != 3
                or incoming.shape[0] != 2 or incoming.shape[2] != layer.out_features):
            raise ValueError('Expected [2, positions, out_features] BF16 adjoints')
        self.check_stream()
        length = incoming.shape[1]
        # The tied head has a very large reduction dimension. Avoid wasted head GEMMs.
        allowance = 0 if layer.out_features == 151936 else self.max_padding
        plan = route(length, self.buckets, max_padding=allowance)
        calls = self.calls
        calls['live_positions'] += length
        calls['residual_mm'] += int(length % WIDTH != 0)
        if plan[0][0] == 0:
            calls['eager_mm'] += (length + WIDTH - 1)//WIDTH
            return tiled_dx(incoming, weight)
        # Own all returned bytes. For multiple pieces, copy each output once into
        # its final slice before another replay can reuse the same static buffer.
        result = None if len(plan) == 1 else incoming.new_empty((2, length, layer.in_features))
        offset = 0
        for tile, live in plan:
            end = offset + live
            piece = incoming[:, offset:end]
            if tile:
                compiled = graphs[tile]
                compiled.inputs[0][:, :live].copy_(piece)
                compiled.graph.replay()
                dx = compiled.outputs[:, :live]
                calls['replays'] += 1
                calls[f'bucket_{tile}'] += 1
                calls['graph_mm'] += tile//WIDTH
                calls['live_graph_mm'] += live//WIDTH
                calls['discarded_positions'] += tile-live
                if result is None:
                    return dx.clone(memory_format=torch.contiguous_format)
            else:
                dx = tiled_dx(piece, weight)
                calls['eager_mm'] += (live + WIDTH - 1)//WIDTH
            result[:, offset:end].copy_(dx)
            offset = end
        return result
