"""Diagnose g02 smoke gradient reproducibility with the sampler idle and active."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import sys
import threading
import time

import test_overlap_device as probe

CHUNK = 1 << 20


def emit(tag, **data):
    print(tag, json.dumps(data, allow_nan=False, separators=(',', ':')), flush=True)


def coordinate(index, a, b, offset):
    return dict(flat=offset + int(index), reference=float(a[index]), actual=float(b[index]),
                reference_bits=f'{a.view("uint32")[index]:08x}', actual_bits=f'{b.view("uint32")[index]:08x}')


def compare_tensor(tensor, reference):
    """Retain one CPU reference, streaming each later FP32 tensor in 4 MiB slices."""
    import numpy as np
    import torch
    if tensor.dtype != torch.float32:
        raise ValueError('Expected FP32 accumulation')
    flat = tensor.detach().reshape(-1)
    initial = reference is None
    if initial:
        reference = np.empty(flat.numel(), dtype=np.float32)
    if reference.size != flat.numel():
        raise ValueError('Changed gradient size')
    digest = hashlib.sha256()
    norm2 = ref2 = delta2 = maximum = 0.
    bits = values = 0
    examples = {}
    for offset in range(0, flat.numel(), CHUNK):
        b = flat[offset:offset+CHUNK].cpu().contiguous().numpy()
        digest.update(memoryview(b).cast('B'))
        a = reference[offset:offset+b.size]
        if initial:
            a[:] = b
        actual = b.astype(np.float64)
        chunk_norm = float(np.dot(actual, actual))
        if not math.isfinite(chunk_norm):
            raise ValueError('Nonfinite gradient')
        norm2 += chunk_norm
        changed = a.view('uint32') != b.view('uint32')
        count = int(np.count_nonzero(changed))
        if not count:
            ref2 += chunk_norm
            continue
        bits += count
        if 'first_bit' not in examples:
            examples['first_bit'] = coordinate(changed.argmax(), a, b, offset)
        expected = a.astype(np.float64)
        ref2 += float(np.dot(expected, expected))
        difference = actual - expected
        delta2 += float(np.dot(difference, difference))
        changed_values = difference != 0
        values += int(np.count_nonzero(changed_values))
        if changed_values.any() and 'first_value' not in examples:
            examples['first_value'] = coordinate(changed_values.argmax(), a, b, offset)
        np.abs(difference, out=difference)
        index = difference.argmax()
        if difference[index] > maximum:
            maximum = float(difference[index])
            examples['maximum'] = coordinate(index, a, b, offset)
    stats = dict(elements=flat.numel(), shape=list(tensor.shape), sha256=digest.hexdigest(),
                 reference_l2=math.sqrt(ref2), l2=math.sqrt(norm2), delta_l2=math.sqrt(delta2),
                 rel_l2=math.sqrt(delta2/ref2) if ref2 else None, max_abs=maximum,
                 bit_changes=bits, value_changes=values, signed_zero_changes=bits-values, **examples)
    return reference, stats


def summarize(rows):
    ref = math.hypot(*(r['reference_l2'] for r in rows.values()))
    delta = math.hypot(*(r['delta_l2'] for r in rows.values()))
    return dict(tensors=len(rows), elements=sum(r['elements'] for r in rows.values()),
                reference_l2=ref, l2=math.hypot(*(r['l2'] for r in rows.values())),
                delta_l2=delta, rel_l2=delta/ref if ref else None,
                max_abs=max(r['max_abs'] for r in rows.values()),
                tensors_bit_changed=sum(r['bit_changes'] > 0 for r in rows.values()),
                tensors_value_changed=sum(r['value_changes'] > 0 for r in rows.values()),
                bit_changes=sum(r['bit_changes'] for r in rows.values()),
                value_changes=sum(r['value_changes'] for r in rows.values()),
                signed_zero_changes=sum(r['signed_zero_changes'] for r in rows.values()))


def measure(mode, learner, name, prompt, parts, baseline, active):
    from kv_replay import accumulate_prefix
    from overlap_reward import check_gradients
    from policy import torch
    rewards = [1, 0, 0, 0, 0, 1, 0, 0]
    summaries = {}

    def capture(model, prefix, batches, labels, arm, grads):
        if torch.npu.current_device() != 1:
            raise RuntimeError('Wrong learner device')
        begin = time.monotonic()
        active.set()
        try:
            accumulate_prefix(model, prefix, batches, labels, arm, grads)
            torch.npu.synchronize(1)
        finally:
            active.clear()
        end = time.monotonic()
        if torch.npu.current_device() != 1 or len(grads) != 310:
            raise RuntimeError('Wrong device or incomplete gradient')
        ref = baseline.setdefault(arm, {})
        if mode != 'main_1' and ref.keys() != grads.keys():
            raise ValueError('Parameter names changed')
        rows = {}
        for key, gradient in grads.items():
            ref[key], rows[key] = compare_tensor(gradient, ref.get(key))
        summary = summarize(rows)
        summary.update(begin=begin, end=end, seconds=end-begin, worker=threading.get_ident())
        summaries[arm] = summary
        emit('DELTA', mode=mode, arm=arm, against='main_1', **summary)
        for key, row in rows.items():
            emit('TENSOR', mode=mode, arm=arm, key=key, **row)

    norms = check_gradients(learner, prompt, parts, rewards, name, capture)
    for arm, norm in norms.items():
        summaries[arm]['npu_norm'] = norm
    return summaries


def run(name, pair):
    import resource
    from policy import load, seed_for, torch
    from build_data import sha
    prompt, ids, q_hash = probe.smoke_inputs(name)
    seed = seed_for(2026121102, 'parity', name, probe.WIDTH)
    files = ('probe_overlap_delta.py', 'test_overlap_device.py', 'overlap_reward.py', 'kv_replay.py')
    emit('INPUT', name=name, pair=pair, host=socket.gethostname(), seed=seed, tokens=ids,
         q_sha256=q_hash, width=probe.WIDTH, length=probe.LENGTH,
         sources={file: sha(Path(__file__).with_name(file)) for file in files})
    sampler, learner = load(name, 0), load(name, 1)
    torch.npu.synchronize(1)
    torch.npu.set_device(0)

    def sample():
        return probe.draw(sampler, prompt, seed, ids, q_hash)

    tokens, q = sample()
    parts = [(tokens, q, [probe.LENGTH, length]) for length in (3, 6, 1, 8)]
    baseline, summaries = {}, {}
    active = threading.Event()
    args = (learner, name, prompt, parts, baseline, active)
    for mode in ('main_1', 'main_2'):
        summaries[mode] = measure(mode, *args)
        emit('RESULT', mode=mode, arms=summaries[mode])
    torch.npu.set_device(0)
    sampling = []
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='learner') as pool:
        summaries['thread_serial'] = pool.submit(measure, 'thread_serial', *args).result()
        emit('RESULT', mode='thread_serial', arms=summaries['thread_serial'])
        future = pool.submit(measure, 'thread_overlap', *args)
        while not future.done():
            if active.wait(.05):
                begin = time.monotonic()
                sample()
                sampling.append((begin, time.monotonic()))
        summaries['thread_overlap'] = future.result()
    for arm, row in summaries['thread_overlap'].items():
        row['overlapping_draws'] = sum(start < row['end'] and stop > row['begin'] for start, stop in sampling)
        if not row['overlapping_draws']:
            raise RuntimeError(f'No overlapping sampling during arm {arm}')
    sample()
    if probe.tensor_sha(q) != q_hash or tokens.squeeze(-1).tolist() != ids:
        raise RuntimeError('Shared CPU trajectory mutated')
    emit('MEASURED', name=name, pair=pair, against='main_1', results=summaries,
         verified_draws=len(sampling)+2, q_sha256=q_hash, tokens=ids,
         peak_bytes=[torch.npu.max_memory_allocated(i) for i in (0, 1)],
         host_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-index', type=int, choices=(0, 1), required=True)
    parser.add_argument('--pair', choices=('0,1', '2,3'), required=True)
    args = parser.parse_args()
    node = int('worker' in socket.gethostname())
    if not probe.available(node, args.pair):
        raise SystemExit('Selected pair is unavailable during this g02 stage')
    threading.Thread(target=probe.watch, args=(node, args.pair), daemon=True).start()
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=args.pair, EXP002_PAIR=args.pair,
                      OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(probe.CODE))
    os.chdir(probe.GATE / f'node_{node}')
    from policy import MODELS
    run(MODELS[args.model_index], args.pair)


if __name__ == '__main__':
    main()
