"""Interleaved model-scale comparisons. One learner on each NPU, shared frozen tokens."""
from concurrent.futures import ThreadPoolExecutor
import sys
from time import perf_counter

from probe import initialize, NAME, PARAMS, ROOT, sample_group, smoke


def measure(learner, trace, part, mode, arm, n):
    import torch
    from fast_learner import replay
    from gradient_gate import inspect
    from objective import backward_fp32
    from recovery_gate import tensor_digest
    device = next(learner.parameters()).device
    torch.npu.set_device(device.index)
    prefix = torch.tensor([trace['prompt']] * 2, device=device)
    tokens, q, lengths = part
    ids = tokens[:n].to(device)
    behavior = q[:n].to(device)
    mask = torch.arange(n, device=device)[:, None] < torch.tensor(lengths, device=device)
    factors = mask * torch.tensor([1., -1.], device=device)
    torch.npu.synchronize()
    torch.npu.reset_peak_memory_stats()
    start = perf_counter()
    grads = {}
    if mode == 'baseline':
        from probe import workload
        grads = workload(learner, prefix, ids, behavior, factors, arm)
    else:
        terms = replay(learner, prefix, ids, behavior if arm == 'B' else None, factors, arm, **mode)
        backward_fp32(learner, terms, grads)
        del terms
    torch.npu.synchronize()
    seconds = perf_counter() - start
    peak = torch.npu.max_memory_allocated()
    result = inspect(learner, grads)
    if len(grads) != 310 or result['elements'] != PARAMS:
        raise ValueError('Parameter omission')
    result.pop('data')
    result.update(arm=arm, positions=n, seconds=seconds, peak_bytes=peak, sha256=tensor_digest(grads),
                  variant=mode)
    print('MEASURE', result, flush=True)
    return result


def compare(folder, models, trace, parts, *, variants, lengths):
    from runtime11 import publish
    import torch
    from accelerated_learner import _graphs
    for i, model in enumerate(models):
        torch.npu.set_device(i)
        _graphs(model, torch.device(f'npu:{i}'))
    with ThreadPoolExecutor(max_workers=1) as pool:
        for j, length in enumerate(lengths):
            part = min((p for p in parts if len(p[0]) >= length), key=lambda p: len(p[0]))
            arm0, arm1 = ('A', 'B') if j % 2 == 0 else ('B', 'A')
            reference = {}
            for k, variant in enumerate(variants):
                alternate = pool.submit(measure, models[1], trace, part, variant, arm1, length)
                results = [measure(models[0], trace, part, variant, arm0, length), alternate.result()]
                for row in results:
                    arm = row['arm']
                    reference.setdefault(arm, row['sha256'])
                    row['same_gradient'] = reference[arm] == row['sha256']
                    publish(folder / f'comparison_{j:02d}_{k:02d}_{arm}.json', row)
                    if not row['same_gradient']:
                        raise ValueError(f'Changed gradient for {arm}, length {length}, variant {variant}')
                print('PAIR', j, k, length, [x['same_gradient'] for x in results], flush=True)


def main(folder):
    from runtime11 import publish, read, release_sampler
    from policy import load
    inputs = smoke()
    trace, parts = sample_group(inputs)
    publish(folder/'trace.json', trace)
    if trace != read(ROOT/'baseline01'/'trace.json'):
        raise ValueError('Different behavior input')
    release_sampler(inputs[3])
    del inputs
    models = [load(NAME, i, learner=True) for i in (0, 1)]
    variants = ['baseline', dict(head=False), dict(head=True), dict(head=True, tail=True),
                dict(head=True, tail=True, vector_b=True)]
    compare(folder, models, trace, parts, variants=variants, lengths=[196, 1024, 383, 932])
    publish(folder/'done.json', dict(comparisons=2*len(variants)*4))


if __name__ == '__main__':
    folder = ROOT/sys.argv[1]
    initialize(folder)
    main(folder)
