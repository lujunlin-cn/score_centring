"""Wide teacher-forcing probe on the pinned width-two g02 author_smoke trace.

The main comparison uses the existing full-parameter reference archive. An
optional forward-only scan checks candidate shape controls without backward.
"""
import argparse
from contextlib import ExitStack
from functools import partial
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum, q_hash, smoke


def schedule(length, tile):
    from block_replay import tiles
    from objective import time_intervals
    spans = list(tiles(length, tile, align=True))
    rows = []
    for i, (start, stop) in enumerate(time_intervals(length)):
        count = sum(end <= stop for _, end in spans)
        rows.append(dict(ordinal=i, start=start, stop=stop, decode_tiles=count, decode_positions=stop-1))
    return dict(length=length, tile=tile, intervals=rows, decode_tiles=len(spans),
                upper_bound_decode_visits=sum(v['decode_tiles'] for v in rows),
                upper_bound_decode_positions=sum(v['decode_positions'] for v in rows))


def scan(args, output, node, options):
    import torch
    from build_data import record
    from block_replay import teacher_logits
    from policy import probabilities
    from wide_replay import wide_replay
    identity, model, prompt, tokens, factors = smoke(node, args.arm)
    for cap in args.scan:
        model.zero_grad(set_to_none=True)
        torch.npu.empty_cache()
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats(0)
        started = time.monotonic()
        with wide_replay(model, **(options | dict(cap=cap))):
            chunks = teacher_logits(model, prompt, tokens, args.block, align=True)
        torch.npu.synchronize()
        elapsed = time.monotonic() - started
        with torch.no_grad():
            q = torch.stack([probabilities(row) for _, logits in chunks for row in logits.unbind()])
            digest = q_hash(q)
        exact = digest == identity['q_sha256']
        record(output / f'forward_{cap}.json', dict(identity=identity, cap=cap, forward_s=elapsed,
                 q_sha256=digest, exact=exact, peak_bytes=torch.npu.max_memory_allocated(0)))
        print('LAYOUT', cap, args.block, elapsed, digest, exact, flush=True)
        del chunks, q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--block', type=int, default=128, choices=(32, 64, 96, 128))
    caps = ('all', 'none', 'norm', 'down', 'head', 'linear')
    parser.add_argument('--cap', default='all', choices=caps)
    parser.add_argument('--scan', choices=caps, nargs='+', help='Forward-only layout screen')
    parser.add_argument('--cap-width', type=int, default=32)
    parser.add_argument('--graph-norms', action='store_true')
    parser.add_argument('--triton-kv', action='store_true')
    parser.add_argument('--strict-kv', action='store_true')
    parser.add_argument('--kv-bm', type=int, default=32)
    parser.add_argument('--kv-bn', type=int, default=64)
    parser.add_argument('--bm', type=int, default=32)
    parser.add_argument('--bn', type=int, default=64)
    parser.add_argument('--pack', type=int, default=1)
    parser.add_argument('--chunk', type=int, default=8)
    parser.add_argument('--sgd', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    if bool(args.reference) == bool(args.scan):
        parser.error('Choose either --reference or --scan')
    if args.scan and (args.sgd or args.checkpoint or args.triton_kv or args.graph_norms):
        parser.error('Use --reference for gradient and graph checks')
    if args.checkpoint and not args.sgd:
        parser.error('--checkpoint requires --sgd')
    if args.strict_kv and not args.triton_kv:
        parser.error('--strict-kv requires --triton-kv')
    output = args.output.resolve()
    folder = args.reference.resolve() if args.reference else None
    node = bind(args.device, args.arm)
    output.mkdir()
    import block_replay
    import ordered_attention
    import torch
    import torch_npu
    from build_data import record
    from probe_block_grad import compare
    from wide_replay import wide_replay
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1 or (args.graph_norms and not node):
        raise ValueError('Expected one NPU, with optional graph norms for the large model only')
    args.preset = None
    args.scalar = args.arm == 'B'
    args.unaligned = False
    options = dict(large=bool(node), cap=args.cap, cap_width=args.cap_width, bm=args.bm, bn=args.bn,
                   pack=args.pack, chunk=args.chunk)
    kv_options = dict(bm=args.kv_bm, bn=args.kv_bn, strict=args.strict_kv)
    modules = ['block_replay', 'ordered_attention', 'input_shapes', 'probe_block_reference',
               'probe_block_grad', 'triton_projection', 'triton_weight', 'triton_weight_kernel',
               'exact_forward', 'wide_replay']
    if args.triton_kv:
        modules.extend(('triton_kv', 'triton_kv_kernel', 'probe_triton_kv', 'probe_triton_weight'))
    if args.graph_norms:
        modules.extend(('graph_norms', 'parallel_sampling'))
    if not node and not args.scan:
        modules.append('probe_triton_projection')
    sources = [Path(__file__), *(Path(__file__).with_name(name + '.py') for name in modules)]
    config = dict(command=sys.argv, options=options, graph_norms=args.graph_norms,
                  kv=kv_options if args.triton_kv else 'eager_ordered', schedule=schedule(1024, args.block),
                  files={p.name: checksum(p) for p in sources})
    record(output / 'controls.json', config)
    print('CONTROLS', options, config['schedule'], flush=True)
    if args.scan:
        scan(args, output, node, options)
        return
    original = block_replay.teacher_logits
    bank = None

    def transformed(model, *inputs, **kwargs):
        nonlocal bank
        start = time.monotonic()
        if args.graph_norms:
            from graph_norms import ReductionGraphs
            bank = ReductionGraphs(model, tile=args.block)
        torch.npu.synchronize()
        elapsed = time.monotonic()-start
        record(output/'capture.json', dict(seconds_inside_forward=elapsed, graph_norms=args.graph_norms))
        with wide_replay(model, bank=bank, **options):
            return original(model, *inputs, **kwargs)

    started = time.monotonic()
    with ExitStack() as stack:
        if args.graph_norms:
            from graph_norms import learner_graph_stream
            stack.enter_context(learner_graph_stream())
        if not node:
            from probe_triton_projection import warmup
            warmup(dict(bm=args.bm, bn=args.bn, pack=args.pack, cores=48, rounding='carry'))
        if args.triton_kv:
            from triton_kv import accumulate
            from probe_triton_kv import operands
            reducer = partial(accumulate, **kv_options)
            for carry in (False, True):
                inputs = operands(3, 136, device='npu:0', carry=carry)
                expected, actual = ordered_attention.accumulate(*inputs), reducer(*inputs)
                if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
                    raise RuntimeError('KV preflight changed')
            stack.enter_context(patch.object(ordered_attention, 'accumulate', reducer))
        record(output / 'warmup.json', dict(seconds=time.monotonic()-started))
        stack.enter_context(patch.object(block_replay, 'teacher_logits', transformed))
        compare(args, output, folder, node)
        if bank is not None:
            record(output / 'graph_calls.json', bank.calls)


if __name__ == '__main__':
    main()
