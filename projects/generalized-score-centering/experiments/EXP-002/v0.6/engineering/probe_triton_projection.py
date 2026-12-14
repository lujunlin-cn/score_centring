"""Test ordered dW and independently tiled dX on the frozen 1024-position smoke trace."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum


FOUR = ('v_proj', 'k_proj', 'q_proj', 'down_proj')
THREE = ('gate_proj', 'up_proj', 'o_proj')
SEVEN = (*FOUR, *THREE)


def widths(selected, default):
    result = {}
    for item in selected:
        name, delimiter, raw = item.partition('=')
        width = int(raw) if delimiter else default
        if name not in (*SEVEN, 'lm_head') or name in result or width < 1:
            raise ValueError(f'Invalid projection width {item}')
        result[name] = width
    return result


def warmup(options):
    """Check the exact first-failure operands before timing full-model gradients."""
    import torch
    import torch_npu
    from triton_weight import torch_reference, triton_vjp
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise RuntimeError('Expected one visible NPU')
    rng = torch.Generator().manual_seed(20261214)
    x = torch.randn((2, 3, 256), generator=rng).bfloat16().to('npu:0')
    dy = torch.randn((2, 3, 128), generator=rng).bfloat16().to('npu:0')
    started = time.monotonic()
    for later in (None, torch.randn((128, 256), generator=rng).bfloat16().to('npu:0')):
        expected = torch_reference(x, dy, later)
        actual = triton_vjp(x, dy, later, **options)
        if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
            raise RuntimeError('Ordered BF16 weight VJP differs in preflight')
    return time.monotonic() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--device', choices=(2, 3), type=int, required=True)
    parser.add_argument('--block', type=int, default=32)
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--which', choices=('both', 'key', 'value', 'control', 'eager'), default='both')
    parser.add_argument('--preset', choices=('down8_mean',))
    parser.add_argument('--order', choices=SEVEN, nargs='+', default=FOUR)
    parser.add_argument('--dx', nargs='*', help='Linear families or family=width entries')
    parser.add_argument('--width', type=int, default=4)
    parser.add_argument('--rms', nargs='*', help='RMSNorm families with ordered input gradients')
    parser.add_argument('--norm-width', type=int, default=1)
    parser.add_argument('--full-norm', action='store_true')
    parser.add_argument('--bm', type=int, default=32)
    parser.add_argument('--bn', type=int, default=64)
    parser.add_argument('--cores', type=int, default=48)
    parser.add_argument('--unaligned', action='store_true')
    parser.add_argument('--scalar', action='store_true')
    parser.add_argument('--sgd', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    if args.checkpoint and not args.sgd:
        parser.error('--checkpoint requires --sgd')
    output, folder = args.output.resolve(), args.reference.resolve()
    output.mkdir()
    node = bind(args.device, args.arm)
    import block_replay
    from build_data import record
    from input_shapes import PROJECTIONS, NORMS
    from ordered_attention import ordered_attention
    from probe_block_grad import compare
    from triton_projection import projection_shapes
    if args.dx is None:
        args.dx = PROJECTIONS if node else THREE
    if args.rms is None:
        args.rms = NORMS if node else ()
    dx_widths = widths(args.dx, args.width)
    kernel = dict(bm=args.bm, bn=args.bn, cores=args.cores, pack=1, rounding='carry')
    options = dict(order=list(args.order), dx_widths=dx_widths, norms=args.rms, norm_width=args.norm_width,
                   full_norm=args.full_norm, per_token_mean=args.preset == 'down8_mean', **kernel)
    modules = ['probe_block_reference', 'block_replay', 'probe_block_grad', 'ordered_attention',
               'input_shapes', 'triton_projection', 'triton_weight', 'triton_weight_kernel']
    if args.preset:
        modules.append('exact_forward')
    files = [Path(__file__), *(Path(__file__).with_name(f'{name}.py') for name in modules)]
    record(output/'controls.json', dict(command=sys.argv, host=socket.gethostname(), which=args.which,
                                         options=options, files={p.name: checksum(p) for p in files}))
    print('CONTROLS', args.which, options, flush=True)
    elapsed = warmup(kernel)
    record(output/'warmup.json', dict(seconds=elapsed, verified_carry=[False, True]))
    print('KERNEL_VERIFIED', elapsed, flush=True)
    original = block_replay.teacher_logits

    def transformed(model, *positional, **kwargs):
        with ExitStack() as stack:
            if args.which != 'eager':
                stack.enter_context(ordered_attention(model, chunk=args.chunk, which=args.which))
            stack.enter_context(projection_shapes(model, **options))
            return original(model, *positional, **kwargs)

    try:
        with patch.object(block_replay, 'teacher_logits', transformed):
            compare(args, output, folder, node)
    finally:
        if (output/'gradient.json').is_file():
            result = json.loads((output/'gradient.json').read_bytes())
            print('ORDER_RESULT', result['delta']['rel_l2'], result['within_tolerance'],
                  result['timing']['elapsed_s'], flush=True)


if __name__ == '__main__':
    main()
