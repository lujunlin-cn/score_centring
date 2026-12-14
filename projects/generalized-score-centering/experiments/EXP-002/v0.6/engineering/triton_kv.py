"""Triton replacement for ordered_attention.accumulate for the two Qwen3 learners."""
import torch


def layout(state, left, right, groups, chunk):
    """Validate both query-head assignments and the strided incoming cache view."""
    if (left.ndim != 4 or left.shape[:2] != (2, 16) or right.shape != (*left.shape[:3], 128)
            or groups != 2 or chunk < 1 or left.dtype != torch.bfloat16 or right.dtype != torch.bfloat16
            or left.device != right.device):
        raise ValueError('Expected two lanes, sixteen queries, eight KV heads, and D=128 in BF16')
    time, history = left.shape[-2:]
    if not 1 <= time <= history <= 1536:
        raise ValueError('Invalid cached history or query length')
    if state is not None and (state.shape != (2, 8, history, 128) or state.dtype != torch.bfloat16
                              or state.device != left.device):
        raise ValueError('Invalid incoming cache gradient')
    return time, history


def oracle(state, left, right, groups, chunk):
    """Explicit CPU reference of the product, head sum and temporal rounding points."""
    time, history = layout(state, left, right, groups, chunk)
    result = left.new_zeros((2, 8, history, 128)) if state is None else state.clone()
    for pos in reversed(range(time)):
        products = (left[:, :, pos, :, None].float() * right[:, :, pos, None, :].float()).bfloat16()
        heads = (products[:, ::2].float() + products[:, 1::2].float()).bfloat16()
        result = (result.float() + heads.float()).bfloat16()
    return result


def accumulate(state, left, right, groups, chunk, *, bm=32, bn=64, cores=48, strict=False):
    time, history = layout(state, left, right, groups, chunk)
    if (left.device.type != 'npu' or bm not in (16, 32, 64, 128) or bn not in (16, 32, 64, 128)
            or bm * bn > 4096 or not 1 <= cores <= 1024):
        raise ValueError('Expected supported Ascend vector tiling')
    from triton_kv_kernel import reverse_kv_kernel
    # torch.cat backward returns a slice of the next tile's [B, H, history, D].
    # Preserve the head pitch of this view, avoiding a full cache copy.
    if state is not None:
        pitch = state.stride(1)
        if state.stride() != (8 * pitch, pitch, 128, 1) or not history * 128 <= pitch <= 1536 * 128:
            state = state.contiguous()
    result = left.new_empty((2, 8, history, 128))
    later = result if state is None else state
    programs = min(cores, 16 * ((history + bm - 1) // bm) * (128 // bn))
    reverse_kv_kernel[(programs,)](left.contiguous(), right.contiguous(), later, result,
                                   time, history, later.stride(1), BM=bm, BN=bn,
                                   CARRY=state is not None, STRICT=strict)
    return result
