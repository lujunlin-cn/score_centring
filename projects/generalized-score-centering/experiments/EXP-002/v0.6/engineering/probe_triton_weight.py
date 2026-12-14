"""Compare a local Ascend Triton kernel to the original width-two BF16 addmm loop.

One device per process. No files outside the new output directory are opened as
experiment inputs. Uses fixed synthetic operands and never loads a model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import sys
import time


def record(path, value):
    with path.open('x', encoding='utf8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def case_shape(value):
    try:
        time_steps, rows, cols = [int(item) for item in value.split('x')]
    except ValueError as error:
        raise argparse.ArgumentTypeError('Use TxMxN for time, output, input') from error
    if not (1 <= time_steps <= 1024 and 1 <= rows <= 8192 and 1 <= cols <= 8192):
        raise argparse.ArgumentTypeError('Unsupported benchmark size')
    return time_steps, rows, cols


def timed(function, repeats):
    import torch
    torch.npu.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        result = function()
    torch.npu.synchronize()
    return result, (time.perf_counter() - started) * 1e6 / repeats


def differences(actual, expected):
    import torch
    if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.dtype != torch.bfloat16:
        raise ValueError('Invalid result type or shape')
    left = expected.detach().cpu().contiguous()
    right = actual.detach().cpu().contiguous()
    if not torch.isfinite(left).all() or not torch.isfinite(right).all():
        raise ValueError('Nonfinite gradient output')
    changed = left.view(torch.int16) != right.view(torch.int16)
    delta = right.float() - left.float()
    result = dict(bit_changes=int(changed.sum()), value_changes=int(torch.count_nonzero(delta)),
                  max_abs=delta.abs().max().item(), elements=left.numel())
    if result['bit_changes']:
        index = int(changed.view(-1).int().argmax())
        result['first'] = dict(flat=index, expected=left.view(-1)[index].item(),
                               actual=right.view(-1)[index].item())
    for key, value in [('expected', left), ('actual', right)]:
        data = memoryview(value.view(torch.uint8).numpy()).cast('B')
        result[key + '_sha256'] = hashlib.sha256(data).hexdigest()
    return result


def benchmark(args, output):
    import torch
    import torch_npu
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1:
        raise RuntimeError('One visible device required')
    import triton
    import triton_weight
    import triton_weight_kernel
    sources = {Path(path).name: hashlib.sha256(Path(path).read_bytes()).hexdigest()
               for path in (__file__, triton_weight.__file__, triton_weight_kernel.__file__)}
    metadata = dict(host=socket.gethostname(), torch=torch.__version__, torch_npu=torch_npu.__version__,
                    triton=triton.__version__, python=sys.version, command=sys.argv, files=sources,
                    model=torch.npu.get_device_name(0), seed=20261214, device=args.device)
    record(output / 'input.json', metadata)
    print('DEVICE', metadata, flush=True)
    rng = torch.Generator(device='cpu').manual_seed(metadata['seed'])

    def tensor(*shape):
        return torch.randn(shape, generator=rng).bfloat16().to('npu:0')

    results = []
    for ordinal, (steps, rows, columns) in enumerate(args.shapes):
        x, dy = tensor(2, steps, columns), tensor(2, steps, rows)
        for carry in (False, True):
            name = f'case_{ordinal}_{int(carry)}'
            later = tensor(rows, columns) if carry else None
            original = later.clone() if carry else None

            def baseline():
                return triton_weight.torch_reference(x, dy, later)

            def candidate():
                return triton_weight.triton_vjp(x, dy, later, bm=args.bm, bn=args.bn,
                                                pack=args.pack, cores=args.cores, rounding=args.rounding)

            reference, reference_first = timed(baseline, 1)
            trial, candidate_first = timed(candidate, 1)
            comparison = differences(trial, reference)
            report = dict(name=name, steps=steps, rows=rows, columns=columns, carry=carry,
                          first_us=dict(reference=reference_first, candidate=candidate_first),
                          comparison=comparison, immutable=(not carry or torch.equal(later, original)))
            record(output / f'{name}_parity.json', report)
            print('PARITY', name, steps, rows, columns, comparison['bit_changes'], comparison['max_abs'],
                  candidate_first, flush=True)
            if comparison['bit_changes'] or not report['immutable']:
                if rows * columns <= 4194304:
                    oracle = triton_weight.pair_reference(x.cpu(), dy.cpu(), later.cpu() if carry else None,
                                                           pack=min(4, args.pack))
                    record(output / 'difference.json', dict(reference=differences(reference, oracle),
                                                            candidate=differences(trial, oracle)))
                raise RuntimeError('BF16 parity failure')
            times = {'reference': [], 'candidate': []}
            for i in range(args.rounds):
                modes = [('reference', baseline), ('candidate', candidate)]
                if i % 2:
                    modes.reverse()
                for method, function in modes:
                    last, elapsed = timed(function, args.repeat)
                    times[method].append(elapsed)
                    if not torch.equal(last.view(torch.int16), reference.view(torch.int16)):
                        raise RuntimeError('Repeated measurements changed BF16 bits')
            medians = {key: statistics.median(values) for key, values in times.items()}
            report.update(rounds_us=times, median_us=medians, ratio=medians['reference']/medians['candidate'])
            record(output / f'{name}_timing.json', report)
            print('TIMING_US', name, steps, rows, columns, medians, report['ratio'], flush=True)
            results.append(report)
    record(output / 'summary.json', dict(metadata=metadata, settings=vars(args) | {'output': str(output)}, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=(2, 3), required=True)
    parser.add_argument('--shapes', type=case_shape, nargs='+',
                        default=[(3, 128, 256), (31, 1024, 1024), (32, 1024, 3072), (32, 3072, 1024)])
    parser.add_argument('--bm', type=int, default=32)
    parser.add_argument('--bn', type=int, default=64)
    parser.add_argument('--pack', type=int, default=1)
    parser.add_argument('--cores', type=int, default=48)
    parser.add_argument('--rounding', choices=('carry', 'both', 'bits16'), default='carry')
    parser.add_argument('--repeat', type=int, default=5)
    parser.add_argument('--rounds', type=int, default=3)
    args = parser.parse_args()
    if min(args.repeat, args.rounds) < 1:
        parser.error('Positive measurement counts required')
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(args.device), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1')
    output = args.output.resolve()
    output.mkdir()
    benchmark(args, output)


if __name__ == '__main__':
    main()
