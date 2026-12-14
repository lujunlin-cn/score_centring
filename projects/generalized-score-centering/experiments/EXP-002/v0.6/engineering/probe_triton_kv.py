"""Compare the Qwen3 grouped-query KV reverse fold to ordered_attention.accumulate.

The original 133-token prompt has 164 cache entries at the first tile boundary
and 1156 at the last. The tests cover key/value-like strides, a carry view into
a longer tile, and incomplete final blocks. No model or trajectory is required.
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import socket
import statistics
import sys

from probe_triton_weight import differences, record, timed


def operands(steps, history, *, seed=20261214, device='cpu', carry=True, masked=True):
    import torch
    if not 1 <= steps <= history <= 1536:
        raise ValueError('Expected 1 <= steps <= history <= 1536')
    rng = torch.Generator().manual_seed(seed)
    left = torch.randn((2, 16, steps, history), generator=rng)
    if masked:
        causal = torch.ones((steps, history), dtype=torch.bool).tril(history - steps)
        left = left.masked_fill(~causal, -torch.inf).softmax(-1)
    right = torch.randn((2, steps, 16, 128), generator=rng).bfloat16().to(device).transpose(1, 2)
    state = None
    if carry:
        extent = min(history + 32, 1536)
        state = torch.randn((2, 8, extent, 128), generator=rng).bfloat16().to(device)[:, :, :history]
    return state, left.bfloat16().to(device), right, 2, 8


def parse_shape(raw):
    try:
        time, history = map(int, raw.split('x'))
    except ValueError as error:
        raise argparse.ArgumentTypeError('Use TxS for query tile size and cache length') from error
    if not 1 <= time <= history <= 1536:
        raise argparse.ArgumentTypeError('Expected 1 <= T <= S <= 1536')
    return time, history


def probe(args, output):
    import torch
    import torch_npu
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise RuntimeError('Expected exactly one NPU')
    import triton
    import ordered_attention
    import triton_kv
    import triton_kv_kernel
    import triton_weight_kernel
    import probe_triton_weight
    import hashlib
    sources = [__file__, triton_kv.__file__, triton_kv_kernel.__file__, triton_weight_kernel.__file__,
               ordered_attention.__file__, probe_triton_weight.__file__]
    config = dict(bm=args.bm, bn=args.bn, cores=args.cores, strict=args.strict)
    metadata = dict(host=socket.gethostname(), torch=torch.__version__, torch_npu=torch_npu.__version__,
                    triton=triton.__version__, command=sys.argv, python=sys.version, device=args.device,
                    kernel=config, source={Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest()
                                           for p in sources})
    record(output / 'input.json', metadata)
    print('CONFIG', config, flush=True)
    results = []
    for i, (steps, history) in enumerate(args.shapes):
        for carry in (False, True):
            for masked in (False, True):
                name = f'case_{i}_{int(carry)}_{int(masked)}'
                tensors = operands(steps, history, seed=20261214 + i, device='npu:0', carry=carry, masked=masked)
                prior = tensors[0].clone() if carry else None
                eager = partial(ordered_attention.accumulate, *tensors)
                candidate = partial(triton_kv.accumulate, *tensors, **config)
                expected, reference_first = timed(eager, 1)
                measured, candidate_first = timed(candidate, 1)
                diff = differences(measured, expected)
                report = dict(steps=steps, history=history, seed=20261214 + i, carry=carry, masked=masked,
                              first_us=dict(eager=reference_first, candidate=candidate_first), comparison=diff,
                              immutable=(not carry or torch.equal(tensors[0].view(torch.int16), prior.view(torch.int16))))
                record(output / f'{name}_parity.json', report)
                print('PARITY', name, steps, history, diff['bit_changes'], diff['max_abs'],
                      round(candidate_first, 1), flush=True)
                if diff['bit_changes'] or not report['immutable']:
                    cpu = tuple(v.cpu() if torch.is_tensor(v) else v for v in tensors)
                    reference = triton_kv.oracle(*cpu)
                    record(output / 'difference.json', dict(eager=differences(expected, reference),
                                                            candidate=differences(measured, reference)))
                    raise RuntimeError('Ordered KV mismatch')
                times = {'eager': [], 'candidate': []}
                for round_id in range(args.rounds):
                    variants = [('eager', eager), ('candidate', candidate)]
                    if round_id % 2:
                        variants.reverse()
                    for key, fn in variants:
                        actual, duration = timed(fn, args.repeat)
                        times[key].append(duration)
                        if not torch.equal(actual.view(torch.int16), expected.view(torch.int16)):
                            raise RuntimeError('Repeated KV gradient changed')
                median = {key: statistics.median(value) for key, value in times.items()}
                report.update(rounds_us=times, median_us=median, ratio=median['eager']/median['candidate'])
                record(output / f'{name}_timing.json', report)
                print('TIMING_US', name, steps, history, median, report['ratio'], flush=True)
                results.append(report)
    record(output / 'summary.json', dict(metadata=metadata, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--shapes', nargs='+', type=parse_shape,
                        default=[(3, 136), (31, 164), (32, 612), (32, 1156)])
    parser.add_argument('--bm', type=int, default=32)
    parser.add_argument('--bn', type=int, default=64)
    parser.add_argument('--strict', action='store_true')
    parser.add_argument('--cores', type=int, default=48)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--repeat', type=int, default=5)
    args = parser.parse_args()
    if min(args.rounds, args.repeat) < 1:
        parser.error('Expected positive rounds and repeats')
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    output = args.output.resolve()
    output.mkdir()
    probe(args, output)


if __name__ == '__main__':
    main()
