"""Ascend vector kernel for the width-two Qwen3 linear weight VJP.

Imported lazily by triton_weight after selecting the device. All matrices are
contiguous; the host checks complete tiles and the 32-bit index domain.
"""
import triton
import triton.language as tl
from triton.language.extra.cann import extension


@triton.jit
def _rtne(value):
    # Preserve the leading 16 bits with ties to even. This is exact for finite
    # FP32 values and normalizes the loop-carried value after every addition.
    bits = value.to(tl.int32, bitcast=True)
    parity = (bits >> 16) & 1
    rounded = (bits + 32767 + parity) & -65536
    return rounded.to(tl.float32, bitcast=True)


@triton.jit
def _pair_update(state, x0, x1, dy0, dy1, MODE: tl.constexpr):
    p0 = dy0[:, None] * x0[None, :]
    p1 = dy1[:, None] * x1[None, :]
    if MODE == 2:
        update = _rtne(p0 + p1)
    else:
        update = (p0 + p1).to(tl.bfloat16).to(tl.float32)
    if MODE == 3:
        prior = state.to(tl.bfloat16, bitcast=True).to(tl.float32)
        return (prior + update).to(tl.bfloat16).to(tl.int16, bitcast=True)
    else:
        return _rtne(state + update)


@triton.jit(do_not_specialize=['T', 'M', 'N'])
def reverse_weight_kernel(X, DY, LATER, OUT, T, M, N, BM: tl.constexpr, BN: tl.constexpr,
                          PACK: tl.constexpr, CARRY: tl.constexpr, MODE: tl.constexpr):
    """Each program owns disjoint BM by BN rectangles throughout the reverse fold."""
    pid = tl.program_id(0)
    num_cores = tl.num_programs(0)
    columns = N // BN
    count = (M // BM) * columns
    for tile in range(pid, count, num_cores):
        row = (tile // columns) * BM + tl.arange(0, BM)
        col = (tile % columns) * BN + tl.arange(0, BN)
        output_index = row[:, None] * N + col[None, :]
        if CARRY:
            initial = tl.load(LATER + output_index)
        else:
            initial = tl.full((BM, BN), 0.0, tl.bfloat16)
        if MODE == 3:
            state = initial.to(tl.int16, bitcast=True)
        else:
            state = initial.to(tl.float32)
        if PACK > 1:
            # Consecutive token vectors are loaded together. Only the original
            # inputs are packed; no temporary [T, M, N] tensor is materialized.
            pts = tl.arange(0, PACK)
            for part in range(T // PACK):
                start = T - (part + 1) * PACK
                x_index = (start + pts[:, None]) * N + col[None, :]
                dy_index = (start + pts[:, None]) * M + row[None, :]
                xs0 = tl.load(X + x_index).to(tl.float32)
                xs1 = tl.load(X + T * N + x_index).to(tl.float32)
                gradients0 = tl.load(DY + dy_index).to(tl.float32)
                gradients1 = tl.load(DY + T * M + dy_index).to(tl.float32)
                for inner in range(PACK):
                    pos = PACK - 1 - inner
                    xv0 = extension.extract_slice(xs0, (pos, 0), (1, BN), (1, 1))
                    xv1 = extension.extract_slice(xs1, (pos, 0), (1, BN), (1, 1))
                    dv0 = extension.extract_slice(gradients0, (pos, 0), (1, BM), (1, 1))
                    dv1 = extension.extract_slice(gradients1, (pos, 0), (1, BM), (1, 1))
                    state = _pair_update(state, tl.reshape(xv0, (BN,)), tl.reshape(xv1, (BN,)),
                                         tl.reshape(dv0, (BM,)), tl.reshape(dv1, (BM,)), MODE)
            remainder = T % PACK
        else:
            remainder = T
        for index in range(remainder):
            offset = remainder - 1 - index
            x0 = tl.load(X + offset * N + col).to(tl.float32)
            x1 = tl.load(X + (T + offset) * N + col).to(tl.float32)
            dy0 = tl.load(DY + offset * M + row).to(tl.float32)
            dy1 = tl.load(DY + (T + offset) * M + row).to(tl.float32)
            state = _pair_update(state, x0, x1, dy0, dy1, MODE)
        if MODE == 3:
            tl.store(OUT + output_index, state.to(tl.bfloat16, bitcast=True))
        else:
            tl.store(OUT + output_index, state.to(tl.bfloat16))
