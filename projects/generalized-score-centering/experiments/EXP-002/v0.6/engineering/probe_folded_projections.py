"""Compare original seven-projection dW and ordered cross-tile folding on author_smoke.

python3 -Bu probe_folded_projections.py NEW_DIR --device 2 --lengths 32 128 384
python3 -Bu probe_folded_projections.py NEW_DIR --device 3 --arm B --real-group

Only the primary 0.6B host is eligible. Timers include concatenation, dX,
weight and KV VJPs, and FP32 accumulation. No changes to model parameters.
"""
import argparse
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import socket
from statistics import median
import sys
from unittest.mock import patch

from probe_block_reference import bind, checksum


def candidate(limit, counts):
    import accelerated_learner as learner
    from folded_projections import folded_projections
    if limit == 0:
        return nullcontext()
    return patch.object(learner, 'projection_shapes', partial(folded_projections, limit=limit, counts=counts))


def compare(output, title, args, measure):
    from build_data import record
    runs = {value: [] for value in [0, *args.limit]}
    first = None
    for repeat in range(args.repeats+1):
        limits = list(runs)
        if repeat % 2:
            limits.reverse()
        for limit in limits:
            counts = {}
            with candidate(limit, counts):
                result = measure(repeat == 0)
            result.update(limit=limit, counts=counts, trial=repeat)
            if first is None:
                first = result
            mismatch = [key for key in ('loss_sha256', 'q_sha256', 'gradient_sha256', 'tensors', 'elements')
                        if first.get(key) != result.get(key)]
            result['mismatch'] = mismatch
            record(output/f'{title}_{repeat}_{limit}.json', result)
            print('FOLD_RESULT', title, repeat, limit, result['elapsed_s'], result.get('backward_s'),
                  result['peak_bytes'], counts, mismatch, flush=True)
            if mismatch:
                raise RuntimeError(f'Changed original {mismatch} at {title} limit {limit}')
            if limit and (not counts.get('kernel_calls') or counts['kernel_calls'] > counts['original_calls']):
                raise RuntimeError('Fold path did not run or exceeded original launch count')
            if repeat:
                runs[limit].append(result)
    clocks = {key: median(item['elapsed_s'] for item in values) for key, values in runs.items()}
    speedups = {key: clocks[0]/value for key, value in clocks.items()}
    results = dict(median_s=clocks, speedup=speedups, exact_hashes=True, runs=runs)
    print('FOLD_COMPARISON', title, clocks, speedups, flush=True)
    record(output/f'{title}_comparison.json', results)
    return results


def bench(args, output):
    import torch
    import torch_npu
    import accelerated_learner as learner
    from build_data import record
    from policy import MODELS, load
    torch.npu.set_device(0)
    modules = ['probe_block_reference', 'accelerated_learner', 'folded_projections', 'graph_dx', 'block_replay',
               'exact_forward', 'input_shapes', 'ordered_attention', 'triton_projection', 'triton_weight',
               'triton_weight_kernel', 'triton_kv', 'triton_kv_kernel', 'wide_replay']
    if args.real_group:
        modules.extend(['probe_padded_dx', 'probe_fused_rollout', 'fused_behavior', 'fused_rollout'])
    else:
        modules.append('probe_small_profile')
    files = [Path(__file__), *(Path(__file__).with_name(name+'.py') for name in modules)]
    if torch.npu.device_count() != 1 or learner.TILE != 128 or len(learner.ORDERED) != 7:
        raise RuntimeError('Expected a single visible NPU and the existing 128-position seven-projection learner')
    record(output/'controls.json', dict(engineering_only=True, training_updates=0, command=sys.argv,
           host=socket.gethostname(), model=MODELS[0], device=args.device, arm=args.arm, plan=learner.plan(),
           files={path.name: checksum(path) for path in files}))
    if args.real_group:
        from probe_padded_dx import draw, measure
        model = load(MODELS[0], 0, learner=True)
        group = draw(model, 0, args.seed, output)

        def run(verify):
            return measure(model, group, args.arm, None, verify=verify)

        results = {'group': compare(output, 'group', args, run)}
    else:
        from probe_small_profile import pin_trace, run_pass, smoke
        identity, model, prompt, tokens, factors = smoke(0, args.arm)
        q = pin_trace(model, prompt, tokens, identity)
        record(output/'input.json', identity)
        results = {}
        for length in args.lengths:
            def run(_verify, extent=length):
                info = run_pass(model, prompt, tokens[:extent], q[:extent], factors[:extent], args.arm)
                info['elapsed_s'] = info['forward_loss_s'] + info['backward_s']
                info['fixed_width_positions_per_s'] = extent/info['elapsed_s']
                return info

            results[str(length)] = compare(output, str(length), args, run)
    record(output/'summary.json', dict(results=results, engineering_only=True, training_updates=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--limit', type=int, choices=range(1, 9), nargs='+', default=[8])
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=1)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--lengths', type=int, nargs='+', choices=(32, 128, 384, 1024), default=[32, 128])
    selection.add_argument('--real-group', action='store_true')
    parser.add_argument('--seed', type=int, choices=(2026121102, 2026121103, 2026121104), default=2026121102)
    args = parser.parse_args()
    if len(set(args.limit)) != len(args.limit) or len(set(args.lengths)) != len(args.lengths):
        parser.error('Unique fold limits and trajectory lengths required')
    output = args.output.resolve()
    if bind(args.device, args.arm) != 0:
        parser.error('Expected the 0.6B primary host')
    output.mkdir()
    try:
        bench(args, output)
    except BaseException as exc:
        from build_data import record
        record(output/'failure.json', dict(error=repr(exc), command=sys.argv))
        raise


if __name__ == '__main__':
    main()
