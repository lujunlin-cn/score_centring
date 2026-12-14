"""Ascend reverse KV adjoint with two query heads per KV head, D=128."""
import triton
import triton.language as tl

from triton_weight_kernel import _rtne


@triton.jit(do_not_specialize=['T', 'S', 'PITCH'])
def reverse_kv_kernel(LEFT, RIGHT, LATER, OUT, T, S, PITCH, BM: tl.constexpr, BN: tl.constexpr,
                      CARRY: tl.constexpr, STRICT: tl.constexpr):
    """Keep a single output tile on-chip for the complete decreasing-time fold."""
    pid = tl.program_id(0)
    num_cores = tl.num_programs(0)
    row_tiles = (S + BM - 1) // BM
    col_tiles = 128 // BN
    per_head = row_tiles * col_tiles
    # Two lanes and eight KV heads per lane. No inter-core reductions.
    for tile in range(pid, 16 * per_head, num_cores):
        head = tile // per_head
        slot = tile % per_head
        row = (slot // col_tiles) * BM + tl.arange(0, BM)
        col = (slot % col_tiles) * BN + tl.arange(0, BN)
        valid = row < S
        local = row[:, None] * 128 + col[None, :]
        if CARRY:
            previous = tl.load(LATER + head * PITCH + local, mask=valid[:, None], other=0.)
            state = previous.to(tl.float32)
        else:
            state = tl.full((BM, BN), 0.0, tl.float32)
        for index in range(T):
            pos = T - 1 - index
            offset = head * 2 * T + pos
            left0 = tl.load(LEFT + offset * S + row, mask=valid, other=0.).to(tl.float32)
            left1 = tl.load(LEFT + (offset + T) * S + row, mask=valid, other=0.).to(tl.float32)
            right0 = tl.load(RIGHT + offset * 128 + col).to(tl.float32)
            right1 = tl.load(RIGHT + (offset + T) * 128 + col).to(tl.float32)
            product0 = left0[:, None] * right0[None, :]
            product1 = left1[:, None] * right1[None, :]
            # Eager attention first rounds the outer products, then their
            # sum over two query heads, and finally every temporal addition.
            if STRICT:
                contribution = _rtne(_rtne(product0) + _rtne(product1))
            else:
                first = product0.to(tl.bfloat16).to(tl.float32)
                second = product1.to(tl.bfloat16).to(tl.float32)
                contribution = (first + second).to(tl.bfloat16).to(tl.float32)
            state = _rtne(state + contribution)
        tl.store(OUT + head * S * 128 + local, state.to(tl.bfloat16), mask=valid[:, None])
