"""Recheck both implementations on the identical g02 long trajectory, one arm at a time."""
import argparse
import gc
import hashlib
import importlib.util
import os
from pathlib import Path
import threading
import time


SOURCE = Path('/root/work/hajimi2026/releases/gsc06-prefix-storage-01.py')
PIN = '3b93a99d5b648323dda7eb29b11c2a45c1bb7aecfba6a3135ae9b2e997db0d3b'
if hashlib.sha256(SOURCE.read_text(encoding='ascii').encode('ascii')).hexdigest() != PIN:
    raise ValueError('Engineering code changed')
spec = importlib.util.spec_from_file_location('prefix_storage', SOURCE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.guard()
threading.Thread(target=probe.watch, daemon=True).start()
os.chdir(probe.GATE / f'node_{probe.NODE}')
from build_data import record
from recovery_gate import tensor_digest
from policy import torch


def measure(model, inputs, arm, mode, output, reference=None):
    prompt, ids, q, factors = inputs
    gc.collect()
    torch.npu.empty_cache()
    torch.npu.synchronize(1)
    torch.npu.reset_peak_memory_stats(1)
    start = time.monotonic()
    if mode == 'g02':
        terms = probe.replay(model, *inputs, arm)
    else:
        storage = probe.PrefixStorage(model.config, prompt, len(ids))
        with torch.autograd.graph.saved_tensors_hooks(storage.pack, storage.unpack):
            terms = probe.replay(model, *inputs, arm, blocks=())
        storage.verify()
    loss = torch.stack(terms).detach()
    total = loss.sum().item()
    losses = loss.cpu().tolist()
    fwd = time.monotonic() - start
    print('FORWARD', mode, arm, total, fwd, torch.npu.max_memory_allocated(1), flush=True)
    grads = {}
    probe.backward_fp32(model, terms, grads)
    torch.npu.synchronize(1)
    elapsed = time.monotonic() - start
    peak = torch.npu.max_memory_allocated(1)
    stats = probe.inspect(model, grads, reference)
    digest = tensor_digest(grads)
    result = dict(arm=arm, mode=mode, width=ids.shape[1], length=len(terms), per_token=losses,
                  loss=total, gradient_sha256=digest, stats=stats, elapsed_s=elapsed,
                  forward_s=fwd, peak_bytes=peak)
    record(output / f'{arm}_{mode}.json', result)
    print('RESULT', arm, mode, elapsed, peak, digest, stats['norm'], stats.get('rel_l2'), flush=True)
    if reference is None:
        return result, {key: value.cpu() for key, value in grads.items()}
    return result, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('width', type=int, choices=(1,2))
    parser.add_argument('tag', choices=('a','b','c'))
    args = parser.parse_args()
    folder = probe.GATE / 'parity/merged'
    matrix = probe.verify_matrix(folder)
    name = probe.MODELS[probe.NODE]
    output = Path('/root/work/hajimi2026') / f'gsc06-kv-pair-{probe.NODE}-{args.width}-{args.tag}'
    output.mkdir()
    sampler, learner = probe.load(name, 0), probe.load(name, 1)
    now = time.monotonic()
    prompt, ids, q, checksum = probe.sample_case(sampler, name, args.width, 1024, matrix, folder)
    metadata = dict(model=name, node=probe.NODE, width=args.width, q_sha256=checksum,
                    replay_s=time.monotonic()-now, tokens=ids.squeeze(-1).tolist())
    record(output / 'input.json', metadata)
    print('REPLAY', name, args.width, checksum, metadata['replay_s'], flush=True)
    factors = torch.tensor([[1., -1.] * 4] * len(ids), device='npu:1')[:, :args.width]
    inputs = prompt, ids, q, factors
    for arm in ('A','B') if probe.NODE == 0 else ('A',):
        candidate, reference = measure(learner, inputs, arm, 'prefix', output)
        original, _ = measure(learner, inputs, arm, 'g02', output, reference)
        del reference
        if (original['gradient_sha256'] != candidate['gradient_sha256'] or
                original['per_token'] != candidate['per_token'] or original['stats']['rel_l2'] != 0):
            raise ValueError('Loss or full gradient mismatch')
        print('MATCH',name,args.width,arm,original['elapsed_s']/candidate['elapsed_s'],flush=True)


if __name__ == '__main__':
    main()
