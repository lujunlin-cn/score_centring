"""Long engineering-only comparison using the exact g02 prompt, sampling seed and NPU width."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading
import time


SOURCE = Path('/root/work/hajimi2026/releases/gsc06-prefix-storage-01.py')
if hashlib.sha256(SOURCE.read_text(encoding="ascii").encode("ascii")).hexdigest() != '3b93a99d5b648323dda7eb29b11c2a45c1bb7aecfba6a3135ae9b2e997db0d3b':
    raise ValueError('Prefix storage probe changed')
spec = importlib.util.spec_from_file_location('prefix_storage', SOURCE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.guard()
threading.Thread(target=probe.watch, daemon=True).start()
os.chdir(probe.GATE / f'node_{probe.NODE}')
from build_data import record
from recovery_gate import tensor_digest
from policy import torch


def measure(model, prompt, ids, q, arm):
    width = ids.shape[1]
    factors = torch.tensor([[1., -1.] * 4] * len(ids), device='npu:1')[:, :width]
    torch.npu.reset_peak_memory_stats(1)
    torch.npu.synchronize(1)
    start = time.monotonic()
    storage = probe.PrefixStorage(model.config, prompt, len(ids))
    with torch.autograd.graph.saved_tensors_hooks(storage.pack, storage.unpack):
        terms = probe.replay(model, prompt, ids, q, factors, arm, blocks=())
    storage.verify()
    loss = torch.stack(terms).sum().item()
    forward = time.monotonic() - start
    print('FORWARD', arm, width, loss, forward, storage.count, torch.npu.max_memory_allocated(1), flush=True)
    grads = {}
    probe.backward_fp32(model, terms, grads)
    torch.npu.synchronize(1)
    elapsed = time.monotonic() - start
    peak = torch.npu.max_memory_allocated(1)
    stats = probe.inspect(model, grads)
    grad_digest = tensor_digest(grads)
    print('LONG',arm,width,stats['norm'],elapsed,peak,grad_digest,flush=True)
    return dict(arm=arm, length=len(ids), width=width, loss=loss, stats=stats, elapsed_s=elapsed,
                peak_bytes=peak, forward_s=forward, gradient_sha256=grad_digest, prefix_count=storage.count)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('width', type=int, choices=(1, 2, 4))
    parser.add_argument('tag', choices=('a', 'b', 'c'))
    args = parser.parse_args()
    folder = probe.GATE / 'parity/merged'
    matrix = probe.verify_matrix(folder)
    name = probe.MODELS[probe.NODE]
    result = Path('/root/work/hajimi2026') / f'gsc06-kv-long-{probe.NODE}-{args.width}-{args.tag}'
    result.mkdir()
    sampler, learner = probe.load(name, 0), probe.load(name, 1)
    start = time.monotonic()
    prompt, ids, q, checksum = probe.sample_case(sampler, name, args.width, 1024, matrix, folder)
    replay_time = time.monotonic() - start
    print('REPLAY', name, args.width, checksum, replay_time, flush=True)
    for arm in ('A', 'B') if probe.NODE == 0 else ('A',):
        evidence = measure(learner, prompt, ids, q, arm)
        evidence.update(model=name, q_sha256=checksum, replay_s=replay_time)
        record(result / f'{arm}.json', evidence)
        torch.npu.empty_cache()


if __name__ == '__main__':
    main()
