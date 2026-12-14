"""One 0.6B author_smoke comparison with a different spatial tile in the same dW kernel.

    python3 -Bu probe_dw_tiles.py NEW_DIR --device 2 --length 384 --tile 64x64
    python3 -Bu probe_dw_tiles.py NEW_DIR --device 3 --arm B --real-group --tile 32x128

The seven projection families, paired reverse BF16 fold, 4-position dX, eight
VJPs and ordered FP32 accumulation are identical in both paths. Independent
output rectangles use different BM x BN. No sampling or training change.
"""
import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import socket
from statistics import median
import sys
import time
from unittest.mock import patch

from probe_block_reference import bind, checksum


BASELINE = '32x64'
CANDIDATES = ('64x64', '32x128', '16x128', '64x32')


def reducer(kernel, tile):
    if tile not in (BASELINE, *CANDIDATES):
        raise ValueError('Unsupported dW tile')
    bm, bn = map(int, tile.split('x'))
    return partial(kernel, bm=bm, bn=bn, pack=1, cores=48, rounding='carry')


@contextmanager
def instrument(tile, warmup):
    """Use the learner's runtime triton_weight import. Count actual dW calls on warmup."""
    import torch
    import triton_weight
    launch = reducer(triton_weight.triton_vjp, tile)
    backward = torch.Tensor.backward
    log = dict(vjp=[], dw_calls=0, carry_calls=0)

    def counted(x, dy, later=None):
        log['dw_calls'] += 1
        log['carry_calls'] += int(later is not None)
        return launch(x, dy, later)

    def measured(loss, *args, **kwargs):
        # Retain the original asynchronous submission pattern. Process CPU
        # includes autograd workers. These intervals are host-side timings.
        start = time.perf_counter()
        cpu = time.process_time()
        main = time.thread_time()
        result = backward(loss, *args, **kwargs)
        log['vjp'].append(dict(submit_s=time.perf_counter()-start, process_cpu_s=time.process_time()-cpu,
                               calling_thread_cpu_s=time.thread_time()-main))
        return result

    with patch.object(triton_weight, 'triton_vjp', counted if warmup else launch), \
            patch.object(torch.Tensor, 'backward', measured):
        yield log


def compare(reference, result, group, warmup):
    keys = ['gradient_sha256', 'vjp_count']
    if group:
        keys += ['norm', 'valid_tokens']
        if result['checked_q_pairs'] != (4 if warmup else 0):
            raise RuntimeError('Missing q checks on the real group')
    else:
        keys += ['loss_sha256', 'q_sha256', 'tensors', 'elements', 'gradient_norm']
        if result['tensors'] != 310 or result['elements'] != 596049920:
            raise RuntimeError('Incomplete full-parameter 0.6B gradient')
    if warmup:
        keys += ['dw_calls', 'carry_calls']
        if not 0 < result['carry_calls'] < result['dw_calls']:
            raise RuntimeError('Both Triton carry variants must run')
        if not group and result['dw_calls'] != 6916:
            raise RuntimeError('Unexpected dW call count for the fixed author_smoke prefix')
    if result['vjp_count'] != (32 if group else 8):
        raise RuntimeError('Unexpected number of full causal backward passes')
    for key in keys:
        if reference[key] != result[key]:
            raise RuntimeError(f'Changed {key} at {result["tile"]}')


def run(args, output):
    import torch
    import torch_npu
    import triton
    import accelerated_learner as learner
    import triton_weight
    import triton_weight_kernel
    from build_data import record
    from policy import MODELS, load
    from probe_small_profile import pin_trace, run_pass, smoke
    torch.npu.set_device(0)
    if torch.npu.device_count() != 1 or learner.TILE != 128 or len(learner.ORDERED) != 7:
        raise RuntimeError('Expected the 0.6B single-card seven-projection learner')
    files = [Path(__file__), Path(learner.__file__), Path(triton_weight.__file__), Path(triton_weight_kernel.__file__)]
    files.extend(Path(__file__).with_name(key+'.py') for key in ('probe_small_profile', 'probe_block_reference',
                 'triton_projection', 'block_replay', 'ordered_attention', 'input_shapes', 'wide_replay'))
    if args.real_group:
        files.extend(Path(__file__).with_name(key+'.py') for key in ('probe_padded_dx', 'probe_fused_rollout',
                     'fused_behavior', 'fused_rollout'))
    record(output/'controls.json', dict(engineering_only=True, training_updates=0, command=sys.argv,
           host=socket.gethostname(), model=MODELS[0], device=args.device, arm=args.arm, plan=learner.plan(),
           baseline=BASELINE, candidate=args.tile, torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
           triton=triton.__version__, files={file.name: checksum(file) for file in files}))
    if args.real_group:
        from probe_padded_dx import draw, measure
        model = load(MODELS[0], 0, learner=True)
        group = draw(model, 0, 2026121102, output)

        def execute(verify):
            return measure(model, group, args.arm, None, verify=verify)
    else:
        identity, model, prompt, tokens, factors = smoke(0, args.arm)
        q = pin_trace(model, prompt, tokens, identity)
        record(output/'input.json', identity)
        length = args.length

        def execute(_verify):
            result = run_pass(model, prompt, tokens[:length], q[:length], factors[:length], args.arm)
            result['elapsed_s'] = result['forward_loss_s'] + result['backward_s']
            return result

    reference = None
    runs = {BASELINE: [], args.tile: []}
    for repeat in range(args.repeats+1):
        warmup = repeat == 0
        order = list(runs) if repeat % 2 == 0 else list(reversed(runs))
        for tile in order:
            with instrument(tile, warmup) as audit:
                result = execute(warmup)
            result.update(tile=tile, warmup=warmup, vjp=audit['vjp'], vjp_count=len(audit['vjp']))
            if warmup:
                result.update(dw_calls=audit['dw_calls'], carry_calls=audit['carry_calls'])
            if reference is None:
                reference = result
            record(output/f'{tile}_{repeat}.json', result)
            compare(reference, result, args.real_group, warmup)
            if not warmup:
                runs[tile].append(result)
            print('TILE', tile, repeat, result['elapsed_s'], result.get('backward_s'),
                  result['gradient_sha256'], flush=True)
    clocks = {tile: median(row['elapsed_s'] for row in rows) for tile, rows in runs.items()}
    summary = dict(engineering_only=True, training_updates=0, equal=True, repeats=args.repeats,
                   elapsed_median_s=clocks, speedup=clocks[BASELINE]/clocks[args.tile],
                   gradient_sha256=reference['gradient_sha256'])
    if not args.real_group:
        backwards = {tile: median(row['backward_s'] for row in rows) for tile, rows in runs.items()}
        summary.update(backward_median_s=backwards, backward_speedup=backwards[BASELINE]/backwards[args.tile])
    record(output/'summary.json', summary)
    print('RESULT', summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--device', type=int, choices=range(4), required=True)
    parser.add_argument('--arm', choices=('A', 'B'), default='A')
    parser.add_argument('--tile', choices=CANDIDATES, default='64x64')
    parser.add_argument('--repeats', type=int, choices=(1, 2, 3), default=1)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--length', type=int, choices=(32, 128, 256, 384, 1024), default=384)
    selection.add_argument('--real-group', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    if bind(args.device, args.arm) != 0:
        parser.error('Requires the 0.6B primary host')
    output.mkdir()
    try:
        run(args, output)
    except BaseException as error:
        from build_data import record
        record(output/'failure.json', dict(error=repr(error), command=sys.argv))
        raise


if __name__ == '__main__':
    main()
