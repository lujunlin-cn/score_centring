"""Wider decode tiles with a separate cap on the forward reduction shape.

Loss intervals still have their original time_intervals(length) boundaries. No
weight or activation is detached. The cap applies only to cached linear/normalizer
forward calls; projection_shapes and input_shapes choose the adjoint tiling.
"""
from contextlib import contextmanager, ExitStack
from functools import partial

import torch

from exact_forward import _restore, decode_layout
from input_shapes import NORMS, PROJECTIONS, input_shapes
from ordered_attention import ordered_attention
from triton_projection import projection_shapes
from triton_weight import torch_reference, triton_vjp


ORDERED = ('v_proj', 'k_proj', 'q_proj', 'down_proj')
INPUT_TILES = {'gate_proj': 4, 'up_proj': 4, 'o_proj': 4}


def _split(old, width, inputs):
    if inputs.shape[1] <= width:
        return old(inputs)
    return torch.cat([old(x.contiguous()) for x in inputs.split(width, dim=1)], dim=1)


@contextmanager
def forward_caps(model, names, width):
    if width < 1 or model.training or set(names).difference((*NORMS, *PROJECTIONS)):
        raise ValueError('Unexpected forward family, model mode or tile cap')
    decoding = False
    seen = set()

    def start(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(start, with_kwargs=True).remove)
        for name, module in model.named_modules():
            family = name.split('.')[-1]
            if family not in names:
                continue
            seen.add(family)
            old = module.forward
            sliced = partial(_split, old, width)

            def wrapped(inputs, original=old, grouped=sliced):
                return grouped(inputs) if decoding else original(inputs)

            stack.callback(_restore, module, module.__dict__.get('forward'))
            module.forward = wrapped
        if seen != set(names):
            raise ValueError(f'Missing requested operators {sorted(set(names) - seen)}')
        yield


def families(cap):
    return {'none': (), 'norm': NORMS, 'down': ('down_proj',), 'head': ('lm_head',),
            'linear': PROJECTIONS, 'all': (*PROJECTIONS, *NORMS)}[cap]


@contextmanager
def wide_replay(model, *, large, cap='all', cap_width=32, bank=None, bm=32, bn=64,
                pack=1, cores=48, chunk=8, which='both'):
    """Use the measured v0.6 learner layout, with optional forward shape control."""
    with ExitStack() as stack:
        if large:
            stack.enter_context(decode_layout(model, 'down8_mean'))
        if cap != 'none':
            stack.enter_context(forward_caps(model, families(cap), cap_width))
        stack.enter_context(ordered_attention(model, chunk=chunk, which=which))
        if large:
            stack.enter_context(input_shapes(model, projections=PROJECTIONS, norms=NORMS,
                                             width=4, norm_width=1, per_token_mean=True))
            if bank is not None:
                from graph_norms import graph_norms
                stack.enter_context(graph_norms(model, bank))
        else:
            reduce = torch_reference
            if next(model.parameters()).device.type == 'npu':
                reduce = partial(triton_vjp, bm=bm, bn=bn, pack=pack, cores=cores, rounding='carry')
            stack.enter_context(projection_shapes(model, order=ORDERED, dx_widths=INPUT_TILES, vjp=reduce))
        yield
