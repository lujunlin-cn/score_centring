"""Isolate forward-only shape changes on the large Qwen3 learner.

Use this context around teacher_logits in an isolated engineering process.
Each split attention row sees exactly the original causal prefix. The saved
softmax is padded back to the wide tile for the existing ReverseKV VJP.
"""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch

import torch
from transformers.models.qwen3.modeling_qwen3 import repeat_kv

from input_shapes import PROJECTIONS
import ordered_attention
from wide_replay import forward_caps, wide_replay


QK = ('q_norm', 'k_norm')
FAMILIES = {
    'none': (), 'qk': QK, 'qkv': ('q_proj', 'k_proj', 'v_proj'),
    'mlp': ('gate_proj', 'up_proj'), 'linear': PROJECTIONS,
    'all': (*PROJECTIONS, *QK, 'attention'),
}


def operators(repair):
    requested = set()
    for family in repair.split('+'):
        requested.update(FAMILIES.get(family, (family,)))
    if requested.difference((*PROJECTIONS, *QK, 'attention')):
        raise ValueError(f'Unknown repair {repair!r}')
    return requested


def attention_class(width):
    """Keep the existing wide-tile adjoint, including the ordered KV reduction."""
    if type(width) is not int or width < 1:
        raise ValueError('Expected a positive attention width')
    base = ordered_attention.ReverseKV

    class SlicedAttention(base):
        @staticmethod
        def forward(ctx, q, k, v, mask, scale, groups, chunk, which):
            time, history = q.shape[-2], k.shape[-2]
            if time <= width:
                return base.forward(ctx, q, k, v, mask, scale, groups, chunk, which)
            if mask is None or mask.shape[-2:] != (time, history) or history < time:
                raise ValueError('Expected the full additive causal mask for multi-query decode')
            rows, probabilities = [], []
            for begin in range(0, time, width):
                end = min(begin + width, time)
                past = history - time + end
                queries = q[:, :, begin:end].contiguous()
                keys = repeat_kv(k[:, :, :past].contiguous(), groups)
                values = repeat_kv(v[:, :, :past].contiguous(), groups)
                scores = torch.matmul(queries, keys.transpose(2, 3)) * scale
                scores = scores + mask[..., begin:end, :past].contiguous()
                weights = scores.softmax(dim=-1, dtype=torch.float32)
                rows.append(torch.matmul(weights.to(q.dtype), values))
                probabilities.append(torch.nn.functional.pad(weights, (0, history - past)))
            ctx.save_for_backward(q, k, v, torch.cat(probabilities, dim=2))
            ctx.scale, ctx.groups, ctx.chunk, ctx.which = scale, groups, chunk, which
            ctx.set_materialize_grads(False)
            context = torch.cat(rows, dim=2).transpose(1, 2).contiguous()
            return context, k.view_as(k), v.view_as(v)

    return SlicedAttention


@contextmanager
def exact_layout(model, repair='none', width=32):
    """Control projections under ShapeLinear and Q/K means over input_shapes."""
    requested = operators(repair)
    if type(width) is not int or width < 1:
        raise ValueError('Expected a positive forward width')
    with ExitStack() as stack:
        linear = requested.intersection(PROJECTIONS)
        if linear:
            stack.enter_context(forward_caps(model, linear, width))
        stack.enter_context(wide_replay(model, large=True, cap='none'))
        norms = requested.intersection(QK)
        if norms:
            # input_shapes replaces the entire RMSNorm forward. Cap the final callable.
            stack.enter_context(forward_caps(model, norms, width))
        if 'attention' in requested:
            stack.enter_context(patch.object(ordered_attention, 'ReverseKV', attention_class(width)))
        yield
