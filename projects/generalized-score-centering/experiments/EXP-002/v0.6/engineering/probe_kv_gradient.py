"""Compare the fused cache adjoint against a full saved FP32 gradient on author_smoke."""
import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--bm', type=int, default=32)
    parser.add_argument('--bn', type=int, default=64)
    parser.add_argument('--cores', type=int, default=48)
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--sgd', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    parser.add_argument('--eager-kv', action='store_true', help='Measure the original ordered attention control')
    args = parser.parse_args()
    if args.checkpoint and not args.sgd:
        parser.error('--checkpoint requires --sgd')
    folder, output = args.reference.resolve(), args.output.resolve()
    node = bind(args.device, args.arm)
    output.mkdir()
    import torch
    import torch_npu
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise RuntimeError('Expected a single visible NPU')
    import block_replay
    import ordered_attention
    from build_data import record
    from input_shapes import PROJECTIONS, NORMS, input_shapes
    from probe_block_grad import compare
    from probe_triton_kv import operands
    from probe_triton_projection import FOUR, THREE, warmup, widths
    from triton_kv import accumulate
    from triton_projection import projection_shapes
    args.preset = 'down8_mean' if node else None
    args.scalar = args.arm == 'B'
    args.block = 32
    args.unaligned = False
    options = dict(bm=args.bm, bn=args.bn, cores=args.cores, strict=args.strict)
    modules = ('block_replay', 'ordered_attention', 'input_shapes', 'probe_block_reference', 'probe_block_grad',
               'probe_triton_kv', 'probe_triton_weight', 'probe_triton_projection', 'triton_kv', 'triton_kv_kernel',
               'triton_projection', 'triton_weight', 'triton_weight_kernel', 'exact_forward')
    sources = [Path(__file__), *(Path(__file__).with_name(name + '.py') for name in modules)]
    record(output/'controls.json', dict(command=sys.argv, eager=args.eager_kv, kernel=options,
                                        files={p.name: checksum(p) for p in sources}))
    start = time.monotonic()
    reducer = partial(accumulate, **options)
    if not node:
        warmup(dict(rounding='carry', pack=1))
    if not args.eager_kv:
        for carry in (True, False):
            tensors = operands(3, 136, device='npu:0', carry=carry)
            actual = reducer(*tensors)
            baseline = ordered_attention.accumulate(*tensors)
            if not torch.equal(actual.view(torch.int16), baseline.view(torch.int16)):
                raise RuntimeError('KV gradient mismatch on preflight')
    elapsed = time.monotonic() - start
    print('PREFLIGHT', elapsed, options, flush=True)
    record(output/'warmup.json', dict(seconds=elapsed))
    forward = block_replay.teacher_logits

    def measured(model, *inputs, **kwargs):
        with ExitStack() as stack:
            stack.enter_context(ordered_attention.ordered_attention(model, chunk=8, which='both'))
            if node:
                stack.enter_context(input_shapes(model, projections=PROJECTIONS, norms=NORMS,
                                                 width=4, norm_width=1, per_token_mean=True))
            else:
                stack.enter_context(projection_shapes(model, order=FOUR, dx_widths=widths(THREE, 4)))
            return forward(model, *inputs, **kwargs)

    with ExitStack() as stack:
        if not args.eager_kv:
            stack.enter_context(patch.object(ordered_attention, 'accumulate', reducer))
        stack.enter_context(patch.object(block_replay, 'teacher_logits', measured))
        compare(args, output, folder, node)


if __name__ == '__main__':
    main()
