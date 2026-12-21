"""Ascend GQA adjoint for Qwen3-14B. One owner per KV-head tile, reverse query order."""
import torch
import triton
import triton.language as tl

from triton_weight_kernel import _rtne


@triton.jit(do_not_specialize=['T', 'S', 'PITCH'])
def reverse_five_kernel(LEFT, RIGHT, LATER, OUT, T, S, PITCH, BM: tl.constexpr, BN: tl.constexpr,
                        CARRY: tl.constexpr):
    pid = tl.program_id(0)
    per_head = ((S + BM - 1) // BM) * (128 // BN)
    for tile in range(pid, 16 * per_head, tl.num_programs(0)):
        head = tile // per_head
        slot = tile % per_head
        row = (slot // (128 // BN)) * BM + tl.arange(0, BM)
        col = (slot % (128 // BN)) * BN + tl.arange(0, BN)
        local = row[:, None] * 128 + col[None, :]
        valid = row < S
        if CARRY:
            state = tl.load(LATER + head * PITCH + local, mask=valid[:, None], other=0.).to(tl.float32)
        else:
            state = tl.full((BM, BN), 0., tl.float32)
        for step in range(T):
            pos = T - 1 - step
            total = tl.full((BM, BN), 0., tl.float32)
            for h in tl.static_range(5):
                offset = (head * 5 + h) * T + pos
                x = tl.load(LEFT + offset * S + row, mask=valid, other=0.).to(tl.float32)
                y = tl.load(RIGHT + offset * 128 + col).to(tl.float32)
                total += _rtne(x[:, None] * y[None, :])
            state = _rtne(state + _rtne(total))
        tl.store(OUT + head * S * 128 + local, state.to(tl.bfloat16), mask=valid[:, None])


def accumulate(state, left, right, groups, chunk, *, bm=32, bn=64, cores=48):
    if (left.ndim != 4 or left.shape[:2] != (2, 40) or right.shape != (*left.shape[:3], 128)
            or groups != 5 or chunk < 1 or left.device.type != 'npu' or right.device != left.device
            or right.dtype != torch.bfloat16 or left.dtype != torch.bfloat16
            or bm not in (16, 32, 64) or bn not in (32, 64, 128) or bm * bn > 2048
            or type(cores) is not int or not 1 <= cores <= 48):
        raise ValueError('Expected BF16, two lanes and 40 query heads with five per KV head')
    length, history = left.shape[-2:]
    shape = (2, 8, history, 128)
    if not 1 <= length <= history <= 1536:
        raise ValueError('Invalid query and cache length')
    if state is not None:
        if state.device != left.device or state.dtype != left.dtype or state.shape != shape:
            raise ValueError('Invalid cache adjoint')
        pitch = state.stride(1)
        if state.stride() != (8 * pitch, pitch, 128, 1) or not history * 128 <= pitch <= 1536 * 128:
            state = state.contiguous()
    result = left.new_empty(shape)
    prior = result if state is None else state
    grid = min(cores, 16 * ((history + bm - 1) // bm) * (128 // bn))
    reverse_five_kernel[(grid,)](left.contiguous(), right.contiguous(), prior, result,
                                 length, history, prior.stride(1), BM=bm, BN=bn, CARRY=state is not None)
    return result
