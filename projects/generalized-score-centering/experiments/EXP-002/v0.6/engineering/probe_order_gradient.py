"""Run one isolated ordered-weight VJP against a pinned, full FP32 baseline."""
import argparse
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
    parser.add_argument('--chunk', type=int, default=1)
    parser.add_argument('--order', nargs='+', default=['model.layers.2.mlp.down_proj'])
    parser.add_argument('--preset')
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
    import gradient_variants as variants
    import probe_block_grad as probe
    from build_data import record
    forward = block_replay.teacher_logits

    def ordered(model, *positional, **options):
        with variants.weight_order(model, args.order, args.chunk):
            return forward(model, *positional, **options)

    record(output / 'controls.json', dict(command=sys.argv, files={Path(path).name: checksum(Path(path))
                                         for path in (__file__, probe.__file__, variants.__file__)}))
    block_replay.teacher_logits = ordered
    try:
        probe.compare(args, output, folder, node)
    finally:
        block_replay.teacher_logits = forward
        if (output / 'gradient.json').is_file():
            gradient = json.loads((output / 'gradient.json').read_bytes())
            report = variants.groups(gradient['by_tensor'])
            record(output / 'breakdown.json', report)
            for field in ('projection', 'layer'):
                top = list(report[field].items())[:5]
                print(field.upper(), [(k, v['rel_l2'], v['fraction_of_error_sq']) for k, v in top], flush=True)


if __name__ == '__main__':
    main()
