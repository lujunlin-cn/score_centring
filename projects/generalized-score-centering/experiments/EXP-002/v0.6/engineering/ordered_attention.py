"""Reverse-time BF16 KV-cache adjoints for the isolated Qwen3 eager replay.

An attention operation returns two additional identity outputs, the joined K and
V in the DynamicCache. The next decode tile uses those outputs, allowing the
local VJP to add this tile's contributions to the later cache adjoint in order.
"""
from contextlib import contextmanager, ExitStack

import torch
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv


def fold_heads(product, groups):
    if groups == 1:
        return product
    heads = product.shape[1] // groups
    return product.unflatten(1, (heads, groups)).sum(2)


def accumulate(state, left, right, groups, chunk):
    """One rounded outer product per KV head and timestep, latest query first."""
    batch, heads, time, history = left.shape
    if state is None:
        result = left.new_zeros((batch, heads//groups, history, right.shape[-1]))
    else:
        # Gradients belonging to later tiles may be views shared with autograd.
        result = state.contiguous().clone()
    for end in range(time, 0, -chunk):
        begin = max(0, end-chunk)
        per_query = left[:, :, begin:end, :, None] * right[:, :, begin:end, None, :]
        contribution = fold_heads(per_query, groups)
        for value in reversed(contribution.unbind(2)):
            result.add_(value)
    return result


class ReverseKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, mask, scale, groups, chunk, which):
        keys = repeat_kv(k, groups)
        values = repeat_kv(v, groups)
        scores = torch.matmul(q, keys.transpose(2, 3)) * scale
        if mask is not None:
            scores = scores + mask
        softmax = scores.softmax(dim=-1, dtype=torch.float32)
        context = torch.matmul(softmax.to(q.dtype), values)
        ctx.save_for_backward(q, k, v, softmax)
        ctx.scale, ctx.groups, ctx.chunk, ctx.which = scale, groups, chunk, which
        ctx.set_materialize_grads(False)
        return context.transpose(1, 2).contiguous(), k.view_as(k), v.view_as(v)

    @staticmethod
    def backward(ctx, incoming, later_k, later_v):
        if incoming is None:
            return None, later_k, later_v, None, None, None, None, None
        q, k, v, softmax = ctx.saved_tensors
        groups = ctx.groups
        dy = incoming.transpose(1, 2)
        dp = torch.matmul(dy, repeat_kv(v, groups).transpose(2, 3))
        ds = torch.ops.aten._softmax_backward_data(dp.float(), softmax, -1, torch.float32)
        ds = ds.to(q.dtype) * ctx.scale
        dq = torch.matmul(ds, repeat_kv(k, groups))
        weights = softmax.to(q.dtype)
        reduce = accumulate
        if ctx.which == 'triton':
            from triton_kv import accumulate as reduce
        if ctx.which in ('both', 'key', 'triton'):
            dk = reduce(later_k, ds, q, groups, ctx.chunk)
        else:
            dk = fold_heads(torch.matmul(ds.transpose(2, 3), q), groups)
            if later_k is not None:
                dk = dk + later_k
        if ctx.which in ('both', 'value', 'triton'):
            dv = reduce(later_v, weights, dy, groups, ctx.chunk)
        else:
            dv = fold_heads(torch.matmul(weights.transpose(2, 3), dy), groups)
            if later_v is not None:
                dv = dv + later_v
        return dq, dk, dv, None, None, None, None, None


def cached_attention(attn, hidden_states, position_embeddings, attention_mask, cache, chunk, which):
    """Keep Qwen3 transformations and the original cache concatenation in the graph."""
    dims = hidden_states.shape[:-1]
    head_shape = (*dims, -1, attn.head_dim)
    q = attn.q_norm(attn.q_proj(hidden_states).view(head_shape)).transpose(1, 2)
    k = attn.k_norm(attn.k_proj(hidden_states).view(head_shape)).transpose(1, 2)
    v = attn.v_proj(hidden_states).view(head_shape).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
    k, v = cache.update(k, v, attn.layer_idx)
    if attention_mask is not None:
        attention_mask = attention_mask[..., :k.shape[-2]]
    context, next_k, next_v = ReverseKV.apply(q, k, v, attention_mask, attn.scaling,
                                             attn.num_key_value_groups, chunk, which)
    if hasattr(cache, 'layers'):
        entry = cache.layers[attn.layer_idx]
        entry.keys, entry.values = next_k, next_v
    else:
        # Transformers 4.53, used for local CPU tests.
        cache.key_cache[attn.layer_idx] = next_k
        cache.value_cache[attn.layer_idx] = next_v
    return attn.o_proj(context.reshape(*dims, -1).contiguous()), None


def _restore(module, original):
    if original is None:
        del module.forward
    else:
        module.forward = original


@contextmanager
def ordered_attention(model, *, chunk=8, which='both', layers=None):
    """Use inside the engineering teacher_logits call, never around the sampler."""
    if model.training or chunk < 1 or which not in ('both', 'key', 'value', 'control', 'triton'):
        raise ValueError('Expected an ordered KV experiment in eval mode')
    if model.config._attn_implementation != 'eager':
        raise ValueError('Requires the frozen eager attention backend')
    selected = set(range(len(model.model.layers))) if layers is None else set(layers)
    if not selected or not selected <= set(range(len(model.model.layers))):
        raise ValueError('Invalid layer subset')
    decoding = False

    def start(_module, _args, kwargs):
        nonlocal decoding
        decoding = kwargs.get('past_key_values') is not None

    with ExitStack() as stack:
        stack.callback(model.register_forward_pre_hook(start, with_kwargs=True).remove)
        for index in sorted(selected):
            module = model.model.layers[index].self_attn

            def apply(*args, original=module.forward, attn=module, **kwargs):
                if not decoding:
                    return original(*args, **kwargs)
                if args or kwargs.get('output_attentions'):
                    raise RuntimeError('Unexpected attention arguments')
                cache = kwargs.get('past_key_values', kwargs.get('past_key_value'))
                if cache is None:
                    raise RuntimeError('Expected DynamicCache during decode')
                return cached_attention(attn, kwargs['hidden_states'], kwargs['position_embeddings'],
                                        kwargs.get('attention_mask'), cache, chunk, which)

            stack.callback(_restore, module, module.__dict__.get('forward'))
            module.forward = apply
        yield
