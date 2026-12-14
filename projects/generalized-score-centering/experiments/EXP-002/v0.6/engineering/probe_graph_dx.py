"""Paired dX graph probe on the frozen width-two author_smoke input.

python3 -Bu probe_graph_dx.py NEW_DIR --device 2 --length 128
python3 -Bu probe_graph_dx.py NEW_DIR --device 2 --length 1024 --reference DIR --sgd --checkpoint

The short comparison uses the same model and ordered VJPs for both paths.
The optional full archive is the g03 incremental reference from probe_block_reference.
"""
import argparse
from contextlib import contextmanager, ExitStack
from functools import partial
import gc
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import GATE, bind, checksum, q_hash, smoke
from probe_triton_projection import SEVEN


@contextmanager
def layout(model, args, dx, norms, reducer):
    """Same controls on both legs. Only the selected dX execution changes."""
    from exact_forward import decode_layout
    from graph_dx import graph_dx
    from input_shapes import input_shapes, NORMS, PROJECTIONS
    from ordered_attention import ordered_attention
    from triton_projection import projection_shapes
    from wide_replay import families, forward_caps
    graphed = dx.families if dx is not None else frozenset()
    eager = [key for key in PROJECTIONS if key not in graphed]
    ordered = () if args.large else SEVEN
    eager_order = [key for key in ordered if key in eager]
    graph_order = [key for key in ordered if key in graphed]
    with ExitStack() as stack:
        if args.large:
            stack.enter_context(decode_layout(model, 'down8_mean'))
        if args.cap != 'none':
            stack.enter_context(forward_caps(model, families(args.cap), args.cap_width))
        stack.enter_context(ordered_attention(model, chunk=8, which='both'))
        if eager_order:
            stack.enter_context(projection_shapes(model, order=eager_order,
                                                  dx_widths=dict.fromkeys(eager, 4), vjp=reducer))
        elif eager:
            stack.enter_context(input_shapes(model, projections=eager, width=4))
        if dx is not None:
            stack.enter_context(graph_dx(model, dx, order=graph_order, vjp=reducer))
        if norms is not None:
            from graph_norms import graph_norms
            stack.enter_context(graph_norms(model, norms))
        elif args.large:
            stack.enter_context(input_shapes(model, norms=NORMS, norm_width=1, per_token_mean=True))
        yield


def capture(model, args, output):
    import torch
    from build_data import record
    from graph_dx import DxGraphs, tiled_dx
    from graph_norms import ReductionGraphs
    torch.npu.synchronize()
    before = torch.npu.memory_allocated(0)
    started = time.monotonic()
    norms = ReductionGraphs(model, tile=args.block) if args.graph_norms else None
    bank = None if args.eager_dx else DxGraphs(model, args.tile, families=args.families)
    torch.npu.synchronize()
    elapsed = time.monotonic() - started
    description = dict(seconds=elapsed, additional_bytes=torch.npu.memory_allocated(0)-before,
                       graphs=len(bank.graphs) if bank else 0, tile=args.tile,
                       graph_norms=args.graph_norms, eager_dx=args.eager_dx)
    record(output/'capture.json', description)
    print('DX_CAPTURE', description, flush=True)
    if bank is not None:
        with torch.no_grad():
            seen = set()
            for name, layer in model.named_modules():
                family = name.split('.')[-1]
                if layer not in bank.graphs or family in seen:
                    continue
                seen.add(family)
                # Exercise distinct inputs and make sure replaying does not alter earlier outputs.
                incoming = layer.weight.new_zeros((2, args.tile, layer.out_features))
                incoming[0, :, 0] = 1
                incoming[1, :, -1] = -1
                expected = tiled_dx(incoming, layer.weight)
                first = bank.apply(layer, incoming, layer.weight)
                second = bank.apply(layer, -incoming, layer.weight)
                if (not torch.equal(first.view(torch.int16), expected.view(torch.int16)) or
                        not torch.equal(second.view(torch.int16), tiled_dx(-incoming, layer.weight).view(torch.int16))):
                    raise RuntimeError(f'dX graph preflight mismatch for {family}')
            record(output/'preflight.json', dict(families=sorted(seen), calls=dict(bank.calls)))
            bank.calls = dict.fromkeys(bank.calls, 0)
    return bank, norms


def measured(model, prompt, tokens, factors, args, bank, norms, reducer, expected, losses=None):
    import torch
    from block_replay import teacher_logits, loss_terms
    from gradient_gate import inspect
    from objective import backward_fp32
    from policy import probabilities
    from recovery_gate import tensor_digest
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    start = time.monotonic()
    with layout(model, args, bank, norms, reducer):
        rows = teacher_logits(model, prompt, tokens, args.block, align=True)
    torch.npu.synchronize()
    forward_s = time.monotonic()-start
    with torch.no_grad():
        q = torch.stack([probabilities(row) for _, part in rows for row in part.unbind()])
        digest = q_hash(q)
    if digest != expected:
        raise RuntimeError(f'Full q changed {digest} vs {expected}')
    start = time.monotonic()
    terms = loss_terms(rows, tokens, q if args.arm == 'B' else None, factors, args.arm,
                       vectorized=args.arm == 'A')
    torch.npu.synchronize()
    loss_s = time.monotonic()-start
    actual = torch.stack(terms).detach().cpu()
    del q, rows
    if not torch.isfinite(actual).all() or (losses is not None and not torch.equal(losses, actual)):
        raise RuntimeError('Per-token loss mismatch')
    grads = {}
    torch.npu.synchronize()
    start = time.monotonic()
    backward_fp32(model, terms, grads)
    torch.npu.synchronize()
    backward_s = time.monotonic()-start
    peak = torch.npu.max_memory_allocated(0)
    stats = inspect(model, grads)
    host = {key: grad.detach().cpu() for key, grad in grads.items()}
    calls = dict(bank.calls) if bank is not None else {}
    info = dict(forward_s=forward_s, loss_s=loss_s, backward_s=backward_s,
                elapsed_s=forward_s+loss_s+backward_s, peak_bytes=peak, q_sha256=digest,
                gradient_sha256=tensor_digest(host), norm=stats['norm'], calls=calls)
    print('DX_MEASURED', info, flush=True)
    return info, host, actual


def pair(output, args, node, reducer):
    from build_data import record
    from probe_block_grad import distances
    identity, model, prompt, tokens, factors = smoke(node, args.arm)
    rows = json.loads((GATE/'parity/merged/summary.json').read_bytes())
    expected, = [row['q_sha256'] for row in rows if (row['model'], row['batch'], row['length']) ==
                 (identity['model'], 2, args.length)]
    args_in = model, prompt, tokens[:args.length], factors[:args.length], args
    bank, norms = capture(model, args, output)
    baseline, reference, losses = measured(*args_in, None, norms, reducer, expected)
    record(output/'baseline.json', dict(**baseline, identity=identity, losses=losses.tolist()))
    results = []
    for index in range(args.repeats):
        bank.calls = dict.fromkeys(bank.calls, 0)
        item, actual, _ = measured(*args_in, bank, norms, reducer, expected, losses)
        delta, details = distances(reference, actual)
        del actual
        item.update(delta=delta, hash_equal=item['gradient_sha256']==baseline['gradient_sha256'],
                    speedup=baseline['elapsed_s']/item['elapsed_s'],
                    backward_speedup=baseline['backward_s']/item['backward_s'])
        record(output/f'candidate_{index}.json', dict(**item, by_tensor=details))
        print('DX_RESULT', index, item['speedup'], item['backward_speedup'], item['hash_equal'],
              delta['rel_l2'], flush=True)
        if not item['calls']['replays'] or not item['hash_equal'] or delta['bit_changes']:
            raise RuntimeError('Graph substitution failed to reproduce the ungraphed tiled gradient')
        results.append(item)
    record(output/'summary.json', dict(identity=identity, length=args.length, baseline=baseline,
                                        candidates=results))


def full(output, folder, args, node, reducer):
    import block_replay
    import probe_block_grad
    from build_data import record
    original = block_replay.teacher_logits
    # Create graphs before compare starts its forward timer. It will independently
    # verify the input identity, reference archive, q, every loss and all gradients.
    inputs = smoke(node, args.arm)
    bank, norms = capture(inputs[1], args, output)

    def wrapped(model, *positional, **kwargs):
        with layout(model, args, bank, norms, reducer):
            return original(model, *positional, **kwargs)

    with patch.object(probe_block_grad, 'smoke', return_value=inputs), \
            patch.object(block_replay, 'teacher_logits', wrapped):
        try:
            probe_block_grad.compare(args, output, folder, node)
        finally:
            record(output/'graph_calls.json', dict(dx=bank.calls if bank else {},
                                                    norms=norms.calls if norms else {}))
    if bank is not None and not bank.calls['replays']:
        raise RuntimeError('No dX graph replayed')


def run(args, node, output, folder):
    import torch
    import ordered_attention
    from build_data import record
    from probe_triton_projection import warmup
    from triton_weight import triton_vjp
    options = dict(bm=args.bm, bn=args.bn, pack=1, cores=48, rounding='carry')
    reducer = partial(triton_vjp, **options) if not args.large else None
    started = time.monotonic()
    with ExitStack() as stack:
        if reducer is not None:
            warmup(options)
        if args.triton_kv:
            from triton_kv import accumulate
            from probe_triton_kv import operands
            kv = partial(accumulate, bm=args.kv_bm, bn=args.kv_bn, strict=args.strict_kv)
            for carry in (False, True):
                example = operands(3, 136, device='npu:0', carry=carry)
                actual = kv(*example)
                expected = ordered_attention.accumulate(*example)
                if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                    raise RuntimeError('KV preflight mismatch')
            stack.enter_context(patch.object(ordered_attention, 'accumulate', kv))
        record(output/'warmup.json', dict(seconds=time.monotonic()-started))
        if folder:
            full(output, folder, args, node, reducer)
        else:
            pair(output, args, node, reducer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(0, 1, 2, 3), required=True)
    parser.add_argument('--length', type=int, choices=(128, 512, 1024), default=128)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--block', type=int, choices=(16, 32, 64, 128))
    parser.add_argument('--tile', type=int, choices=(8, 16, 32, 64, 128))
    parser.add_argument('--families', nargs='+', help='Graph only the selected projection families')
    parser.add_argument('--cap', choices=('all', 'none', 'norm', 'down', 'head', 'linear'))
    parser.add_argument('--cap-width', type=int, default=32)
    parser.add_argument('--graph-norms', action='store_true')
    parser.add_argument('--triton-kv', action='store_true')
    parser.add_argument('--strict-kv', action='store_true')
    parser.add_argument('--kv-bm', type=int, default=32)
    parser.add_argument('--kv-bn', type=int, default=64)
    parser.add_argument('--bm', type=int, default=32)
    parser.add_argument('--bn', type=int, default=64)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--eager-dx', action='store_true', help='Ungraphed full-archive control')
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=1)
    parser.add_argument('--sgd', action='store_true')
    parser.add_argument('--checkpoint', action='store_true')
    args = parser.parse_args()
    if args.reference and (args.length != 1024 or args.repeats != 1):
        parser.error('Use --length 1024 with --reference and one run')
    if (args.eager_dx or args.sgd or args.checkpoint) and not args.reference:
        parser.error('Use --reference for --eager-dx, --sgd or --checkpoint')
    if args.checkpoint and not args.sgd:
        parser.error('--checkpoint requires --sgd')
    if args.strict_kv and not args.triton_kv:
        parser.error('--strict-kv requires --triton-kv')
    output = args.output.resolve()
    folder = args.reference.resolve() if args.reference else None
    node = bind(args.device, args.arm)
    args.large = bool(node)
    args.block = args.block or (32 if node else 128)
    args.tile = args.tile or min(args.block, args.length//8)
    args.cap = args.cap or ('none' if args.block <= 32 else 'all')
    if args.tile > min(args.block, args.length//8) or (args.graph_norms and not args.large):
        parser.error('Graph must fit the causal tile, and graph norms require 1.7B')
    import torch
    import torch_npu
    from build_data import record
    from input_shapes import PROJECTIONS
    args.families = args.families or list(PROJECTIONS)
    if len(args.families) != len(set(args.families)) or set(args.families).difference(PROJECTIONS):
        parser.error('Expected distinct known projection names')
    args.preset = None
    args.scalar = args.arm == 'B'
    args.unaligned = False
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise RuntimeError('Expected one visible NPU')
    output.mkdir()
    names = ['graph_dx', 'graph_norms', 'parallel_sampling', 'block_replay', 'probe_block_reference',
             'probe_block_grad', 'probe_triton_projection', 'triton_projection', 'input_shapes',
             'exact_forward', 'wide_replay', 'ordered_attention', 'triton_weight']
    if not args.large:
        names.append('triton_weight_kernel')
    if args.triton_kv:
        names.extend(('probe_triton_kv', 'probe_triton_weight', 'triton_kv', 'triton_kv_kernel'))
    files = [Path(__file__), *(Path(__file__).with_name(f'{key}.py') for key in names)]
    controls = dict(command=sys.argv, host=socket.gethostname(), device=args.device, large=args.large,
                    block=args.block, length=args.length, tile=args.tile, cap=args.cap,
                    cap_width=args.cap_width, families=args.families, order=[] if args.large else SEVEN,
                    dx_widths=dict.fromkeys(PROJECTIONS, 4), files={p.name: checksum(p) for p in files})
    record(output/'controls.json', controls)
    print('DX_CONTROLS', controls, flush=True)
    try:
        stream = torch.npu.Stream()
        with torch.npu.stream(stream):
            run(args, node, output, folder)
            stream.synchronize()
    except BaseException as exc:
        record(output/'failure.json', dict(error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
