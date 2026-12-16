"""Bitwise KV checks against Ascend eager, with the Huawei precision-eval test helper."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

from probe import initialize, ROOT


SHAPES = ((1, 1), (3, 136), (31, 164), (48, 383), (128, 1156), (128, 1536))


def operands(length, history, seed, device, carry, masked):
    import torch
    rng = torch.Generator().manual_seed(seed)
    left = torch.randn((2, 40, length, history), generator=rng)
    if masked:
        causal = torch.ones((length, history), dtype=torch.bool).tril(history-length)
        left = left.masked_fill(~causal, -torch.inf).softmax(-1)
    right = torch.randn((2, length, 40, 128), generator=rng).bfloat16().to(device).transpose(1,2)
    state = None
    if carry:
        width = min(history+32, 1536)
        state = torch.randn((2, 8, width, 128), generator=rng).bfloat16().to(device)[:, :, :history]
    return state, left.bfloat16().to(device), right, 5, 8


def run(folder, device, cases):
    import torch
    from test_common import _compute_mere_mare, validate_cmp
    import ordered_attention
    import kv_five
    from runtime11 import publish
    from probe_triton_weight import timed
    torch.npu.set_device(device)
    rows = []
    for i, length, history, carry, masked in cases:
        values = operands(length, history, 3700+i, f'npu:{device}', carry, masked)
        base = partial(ordered_attention.accumulate, *values)
        optimized = partial(kv_five.accumulate, *values)
        prior = values[0].clone() if carry else None
        expected = base()
        actual = optimized()
        mere, mare = _compute_mere_mare(actual, expected, 2**-7)
        equal = (actual.view(torch.int16) == expected.view(torch.int16))
        changes = int((~equal).sum().item())
        immutable = not carry or torch.equal(values[0].view(torch.int16), prior.view(torch.int16))
        report = dict(index=i, device=device, length=length, history=history, carry=carry,
                      masked=masked, seed=3700+i, MERE=mere, MARE=mare, bit_changes=changes,
                      max_abs=(actual.float()-expected.float()).abs().max().item(), immutable=immutable)
        publish(folder / f'precision_{i:02d}.json', report)
        validate_cmp('bfloat16', actual, expected)
        if changes or not immutable:
            raise RuntimeError(f'Ordered KV mismatch {report}')
        samples = {'torch': [], 'triton': []}
        for repeat in range(3):
            order = [('torch', base), ('triton', optimized)]
            if repeat % 2:
                order.reverse()
            for name, fn in order:
                result, us = timed(fn, 5)
                if not torch.equal(result.view(torch.int16), expected.view(torch.int16)):
                    raise ValueError('Repeat mismatch')
                samples[name].append(us)
        report['samples_us'] = samples
        report['ratio'] = median(samples['torch']) / median(samples['triton'])
        publish(folder / f'timing_{i:02d}.json', report)
        print('KV', i, length, history, changes, report['ratio'], flush=True)
        rows.append(report)
    return rows


def main(folder):
    import torch
    import triton
    import kv_five
    import test_common
    import ordered_attention
    from runtime11 import publish
    all_cases = [(l,h,c,m) for l,h in SHAPES for c in (False,True) for m in (False,True)]
    cases = [(i,*shape) for i,shape in enumerate(all_cases)]
    paths = [Path(m.__file__) for m in (kv_five, test_common, ordered_attention)]
    publish(folder/'controls.json', dict(dtype='bfloat16', bm=32, bn=64, cores=48, torch=torch.__version__,
            triton=triton.__version__, files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(run, folder, 0, cases[::2])
        second = pool.submit(run, folder, 1, cases[1::2])
        rows = sorted(first.result() + second.result(), key=lambda r:r['index'])
    publish(folder/'done.json', dict(cases=rows))


if __name__ == '__main__':
    folder = ROOT/sys.argv[1]
    initialize(folder)
    main(folder)
