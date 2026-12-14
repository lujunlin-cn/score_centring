"""Paired, width-two 1.7B norm-graph test on the author_smoke g02 trajectory.

Without --reference, compare the tested all-projection learner with graph
reductions over all eight causal VJPs. With --reference, run the frozen
1024-position vector gate instead using the provided incremental gradient.
"""
import argparse
from contextlib import ExitStack
import gc
import json
from pathlib import Path
import socket
import sys
import time
from unittest.mock import patch

from probe_block_reference import GATE, bind, checksum, q_hash, smoke


def logits(model, prompt, ids, block, bank):
    from block_replay import teacher_logits
    from exact_forward import decode_layout
    from graph_norms import graph_norms
    from input_shapes import input_shapes, NORMS, PROJECTIONS
    from ordered_attention import ordered_attention
    with ExitStack() as stack:
        stack.enter_context(decode_layout(model, 'down8_mean'))
        stack.enter_context(ordered_attention(model, chunk=8, which='both'))
        stack.enter_context(input_shapes(model, projections=PROJECTIONS, norms=NORMS,
                                         width=4, norm_width=1, per_token_mean=True))
        if bank is not None:
            stack.enter_context(graph_norms(model, bank))
        return teacher_logits(model, prompt, ids, block, align=True)


def capture(model, tile):
    import torch
    from graph_norms import ReductionGraphs
    torch.npu.synchronize()
    start = time.monotonic()
    bank = ReductionGraphs(model, tile=tile)
    torch.npu.synchronize()
    seconds = time.monotonic()-start
    print('GRAPH_CAPTURE', seconds, len(bank.graphs), flush=True)
    return bank, seconds


def run_once(model, prompt, tokens, factors, block, bank, expected, losses=None):
    import torch
    from block_replay import loss_terms
    from objective import backward_fp32
    from policy import probabilities
    from recovery_gate import tensor_digest
    model.zero_grad(set_to_none=True)
    gc.collect()
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats(0)
    start = time.monotonic()
    rows = logits(model, prompt, tokens, block, bank)
    torch.npu.synchronize()
    forward_s = time.monotonic()-start
    with torch.no_grad():
        q = torch.stack([probabilities(row) for _, part in rows for row in part.unbind()])
        digest = q_hash(q)
        del q
    if digest != expected:
        raise RuntimeError(f'Full q changed {digest} vs {expected}')
    terms = loss_terms(rows, tokens, None, factors, 'A', vectorized=True)
    actual = torch.stack(terms).detach().cpu()
    if not torch.isfinite(actual).all() or (losses is not None and not torch.equal(actual, losses)):
        raise RuntimeError('Per-token loss mismatch')
    print('FORWARD', forward_s, digest, flush=True)
    grads = {}
    torch.npu.synchronize()
    start = time.monotonic()
    backward_fp32(model, terms, grads)
    torch.npu.synchronize()
    backward_s = time.monotonic()-start
    peak = torch.npu.max_memory_allocated(0)
    host = {key: grad.detach().cpu() for key, grad in grads.items()}
    if list(host) != list(dict(model.named_parameters())):
        raise ValueError('Incomplete gradients')
    info = dict(forward_s=forward_s, backward_s=backward_s, total_s=forward_s+backward_s,
                peak_bytes=peak, q_sha256=digest, gradient_sha256=tensor_digest(host),
                calls=dict(bank.calls) if bank is not None else {})
    print('BACKWARD', info, flush=True)
    return info, host, actual


def pair(output, args, node):
    from build_data import record
    from probe_block_grad import distances
    identity, model, prompt, tokens, factors = smoke(node, 'A')
    rows = json.loads((GATE/'parity/merged/summary.json').read_bytes())
    expected, = [row['q_sha256'] for row in rows if (row['model'], row['batch'], row['length']) ==
                 (identity['model'], 2, args.length)]
    inputs = model, prompt, tokens[:args.length], factors[:args.length], args.block
    bank, capture_s = capture(model, args.block)
    record(output/'capture.json', dict(seconds=capture_s, graphs=len(bank.graphs), identity=identity))
    baseline, reference, losses = run_once(*inputs, None, expected)
    record(output/'baseline.json', dict(**baseline, losses=losses.tolist()))
    tests = []
    for idx in range(args.repeats):
        item, measured, _ = run_once(*inputs, bank, expected, losses)
        delta, details = distances(reference, measured)
        item.update(speedup=baseline['total_s']/item['total_s'], delta=delta,
                    hash_equal=baseline['gradient_sha256'] == item['gradient_sha256'])
        record(output/f'candidate_{idx}.json', dict(**item, by_tensor=details))
        print('RESULT', idx, item['speedup'], delta['rel_l2'], item['hash_equal'], flush=True)
        tests.append(item)
        del measured
        if delta['rel_l2'] > 0.015625:
            raise RuntimeError('Graph norm adjoint differs from tested path')
    record(output/'summary.json', dict(reference='all_width4_down8_mean', baseline=baseline,
                                        capture_s=capture_s, candidates=tests))


def full(output, folder, args, node):
    import block_replay
    from build_data import record
    from probe_block_grad import compare
    from graph_norms import graph_norms
    from input_shapes import input_shapes, PROJECTIONS
    from ordered_attention import ordered_attention
    original = block_replay.teacher_logits
    bank = None

    def accelerated(model, *positional, **kwargs):
        nonlocal bank
        bank, elapsed = capture(model, args.block)
        record(output/'capture.json', dict(seconds=elapsed, graphs=len(bank.graphs)))
        with ordered_attention(model, chunk=8, which='both'), input_shapes(model, projections=PROJECTIONS,
                width=4), graph_norms(model, bank):
            return original(model, *positional, **kwargs)

    with patch.object(block_replay, 'teacher_logits', accelerated):
        compare(args, output, folder, node)
    record(output/'graph_calls.json', bank.calls)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--length', type=int, choices=(32, 128, 512, 1024), default=128)
    parser.add_argument('--block', type=int, default=32, choices=(16, 32, 64, 128))
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--repeats', type=int, default=1, choices=(1, 2, 3))
    parser.set_defaults(arm='A', preset='down8_mean', unaligned=False, scalar=False, sgd=False, checkpoint=False)
    args = parser.parse_args()
    if args.reference and (args.length != 1024 or args.repeats != 1):
        parser.error('Use --length 1024 with --reference and one run')
    output = args.output.resolve()
    folder = args.reference.resolve() if args.reference else None
    output.mkdir()
    node = bind(args.device, args.arm)
    if node != 1:
        raise ValueError('This candidate is restricted to the 1.7B Worker')
    import torch
    import torch_npu
    from build_data import record
    from parallel_sampling import Captured
    torch.npu.set_device(0)
    names = ['probe_block_reference', 'probe_block_grad', 'graph_norms', 'block_replay',
             'exact_forward', 'input_shapes', 'ordered_attention']
    files = [Path(__file__), Path(sys.modules[Captured.__module__].__file__),
             *(Path(__file__).with_name(f'{key}.py') for key in names)]
    record(output/'controls.json', dict(command=sys.argv, host=socket.gethostname(), device=args.device,
           files={p.name: checksum(p) for p in files}))
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        if folder:
            full(output, folder, args, node)
        else:
            pair(output, args, node)
        stream.synchronize()


if __name__ == '__main__':
    main()
