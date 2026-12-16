"""Reload all 14B paired shards and regenerate the eight behavior groups in a fresh process."""
import gc
import sys
from time import perf_counter

from paired14 import COUNT, optimizer_for, receipts, rng_state, store_for
from probe import ROOT, initialize
from sampler14 import check_files, draw14, model


def restore(folder, name):
    import torch
    from learner_state import layout_rank, load_rank
    from runtime11 import digest, publish, read, release_sampler
    torch.set_num_threads(6)
    check_files()
    checkpoint = store_for(name)
    result = read(ROOT/name/'result.json')
    start = perf_counter()
    path = checkpoint.recover()
    if path != checkpoint.folder(1) or str(path) != result['checkpoint']:
        raise RuntimeError('Paired checkpoint missing')
    trace = read(path/'trace.json')
    groups = trace['groups']
    if (len(groups) != 8 or digest(groups) != result['proof']['trace']
            or trace['updates'] != result['updates'] or trace['step'] != 1):
        raise RuntimeError('Paired trace mismatch')
    reference = rng_state(groups)
    times = []
    for arm in 'AB':
        count = 0
        for index in range(4):
            begin = perf_counter()
            layout = layout_rank(path/f'{arm}_{index:03d}.pt', arm, index)
            master = {k: torch.nn.Parameter(torch.empty(shape, dtype=torch.float32)) for k, shape in layout.items()}
            optimizer = optimizer_for(master)
            state = load_rank(path, arm, index, master, optimizer)
            if receipts(master, optimizer) != result['updates'][arm]['state'][index]:
                raise ValueError('Changed projected parameters or SGD')
            if state.keys() != reference.keys() or any(not torch.equal(x, y) for key in reference
                    for x, y in zip(reference[key], state[key], strict=True)):
                raise ValueError('Different recovered RNG streams')
            count += sum(x.numel() for x in master.values())
            row = dict(arm=arm, shard=index, load_s=perf_counter()-begin)
            times.append(row)
            print('LOADED', row, flush=True)
            del optimizer, master
            gc.collect()
        if count != COUNT:
            raise ValueError('Missing parameters')
    loaded = perf_counter()
    torch.npu.set_device(0)
    sampler = model().requires_grad_(False).to('npu:0')
    for i, expected in enumerate(groups):
        actual, parts = draw14(sampler, i)
        actual.update(position=i, step=1)
        if actual != expected:
            raise ValueError(f'Changed group {i}')
        del parts
        print('REPLAY', i, actual['q_sha256'], flush=True)
    release_sampler(sampler)
    receipt = dict(name=name, times=times, groups=8, arms=2, tensors_per_arm=443,
                   parameters_per_arm=COUNT, load_s=loaded-start, replay_s=perf_counter()-loaded,
                   seal=read(path/'seal.json'), trace=digest(groups))
    publish(folder/'restored.json', receipt)
    print('VERIFIED', receipt, flush=True)


if __name__ == '__main__':
    out = ROOT/sys.argv[1]
    initialize(out)
    restore(out, sys.argv[2])
