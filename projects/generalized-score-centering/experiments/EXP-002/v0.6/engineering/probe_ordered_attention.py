"""Compare ordered, chunked Qwen3 cache adjoints against a frozen FP32 smoke gradient."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys

from probe_block_reference import bind, checksum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--device', choices=(2, 3), type=int, required=True)
    parser.add_argument('--block', type=int, default=32)
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--which', choices=('both', 'key', 'value', 'control'), default='both')
    parser.add_argument('--layers', type=int, nargs='+')
    parser.add_argument('--preset')
    parser.add_argument('--fast', action='store_true', help='Enable merged down8_mean VJPs for 1.7B')
    parser.add_argument('--order', nargs='+', help='Also test ordered projections')
    parser.add_argument('--unaligned', action='store_true')
    parser.add_argument('--scalar', action='store_true')
    parser.add_argument('--sgd', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    if args.checkpoint and not args.sgd:
        parser.error('--checkpoint requires --sgd')
    if args.fast and args.preset:
        parser.error('Choose just one layout')
    output, folder = args.output.resolve(), args.reference.resolve()
    output.mkdir()
    node = bind(args.device, args.arm)
    import block_replay
    import ordered_attention as attention
    import probe_block_grad as probe
    from build_data import record
    files = [__file__, probe.__file__, attention.__file__]
    if args.fast:
        import fast_layout
        import exact_forward
        files.extend((fast_layout.__file__, exact_forward.__file__))
    if args.order:
        import gradient_variants
        files.append(gradient_variants.__file__)
    forward = block_replay.teacher_logits

    def ordered(model, *positional, **options):
        with ExitStack() as stack:
            if args.fast:
                stack.enter_context(fast_layout.fast_layout(model))
            if args.order:
                stack.enter_context(gradient_variants.weight_order(model, args.order, 1))
            stack.enter_context(attention.ordered_attention(model, chunk=args.chunk, which=args.which,
                                                            layers=args.layers))
            return forward(model, *positional, **options)

    record(output/'controls.json', dict(command=sys.argv, files={Path(path).name: checksum(Path(path))
                                                                 for path in files}))
    block_replay.teacher_logits = ordered
    try:
        probe.compare(args, output, folder, node)
    finally:
        block_replay.teacher_logits = forward
        if (output/'gradient.json').is_file():
            result = json.loads((output/'gradient.json').read_bytes())
            print('KV_RESULT', args.which, args.chunk, args.layers, result['delta']['rel_l2'],
                  result['within_tolerance'], flush=True)


if __name__ == '__main__':
    main()
