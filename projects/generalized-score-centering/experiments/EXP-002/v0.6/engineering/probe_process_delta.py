"""Quantify a failed 1.7B paired hash check on the g02 width-two smoke trace.

The serial archive contains FP32 embedding rows with any nonzero bits. The
second stores only changed rows as an XOR against the serial bits. Matching
all other gradient hashes is required to infer the full-vector distance.
Any failed hash comparison remains a failed comparison, regardless of size.
"""
import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time

import probe_process_overlap as probe

EMBEDDING = 'model.embed_tokens.weight'
CHUNK_ROWS = 1024


def squared_norm(array):
    import numpy as np
    flat = array.reshape(-1)
    return float(np.einsum('i,i->', flat, flat, dtype=np.float64))


def archive_embedding(array, output, mode, reference_sha=None):
    """Stream dense FP32 rows through a bounded CPU workspace and preserve signed zero."""
    from contextlib import ExitStack
    from zipfile import ZIP_DEFLATED, ZipFile
    import numpy as np
    from build_data import sha
    if array.ndim != 2 or array.dtype != np.float32 or not array.flags.c_contiguous:
        raise ValueError('Expected contiguous FP32 matrix')
    serial = output / 'embedding_serial.npz'
    target = serial if mode == 'serial' else output / 'embedding_xor.npz'
    serial_hash = hashlib.sha256()
    row_count = bit_changes = value_changes = 0
    maximum, location = 0., None
    delta2 = []
    with ExitStack() as stack:
        if mode == 'overlap':
            if sha(serial) != reference_sha:
                raise ValueError('Serial embedding archive changed')
            previous = stack.enter_context(np.load(serial, allow_pickle=False))
            if list(previous['shape']) != list(array.shape):
                raise ValueError('Embedding shapes changed')
        archive = stack.enter_context(ZipFile(target, 'x', compression=ZIP_DEFLATED, compresslevel=2))

        def save(key, values):
            with archive.open(key + '.npy', 'w', force_zip64=True) as handle:
                np.lib.format.write_array(handle, np.asarray(values), allow_pickle=False)

        save('shape', array.shape)
        for start in range(0, len(array), CHUNK_ROWS):
            current = array[start:start+CHUNK_ROWS]
            bits = current.view(np.uint32)
            if mode == 'overlap':
                prior = np.zeros_like(bits)
                prior[previous[f'rows_{start}']] = previous[f'bits_{start}']
                serial_hash.update(memoryview(prior).cast('B'))
                bits = bits ^ prior
                diff = current.astype(np.float64) - prior.view(np.float32)
                delta2.append(squared_norm(diff))
                bit_changes += int(np.count_nonzero(bits))
                value_changes += int(np.count_nonzero(diff))
                np.abs(diff, out=diff)
                local = float(diff.max())
                if local > maximum:
                    row, col = map(int, np.unravel_index(diff.argmax(), diff.shape))
                    maximum = local
                    location = dict(row=row+start, col=col, serial=float(prior.view(np.float32)[row, col]),
                                    overlap=float(current[row, col]))
            rows = np.flatnonzero(bits.any(axis=1))
            row_count += len(rows)
            save(f'rows_{start}', rows)
            save(f'bits_{start}', bits[rows])
    result = dict(file=target.name, sha256=sha(target), bytes=target.stat().st_size,
                  shape=list(array.shape), stored_rows=row_count, chunk_rows=CHUNK_ROWS)
    if mode == 'overlap':
        result.update(bit_changes=bit_changes, value_changes=value_changes,
                      signed_zero_changes=bit_changes-value_changes, max_abs=maximum,
                      max_at=location, delta_l2=math.sqrt(math.fsum(delta2)),
                      restored_serial_sha256=serial_hash.hexdigest())
    return result


def evaluate(group, parts, output):
    from kv_replay import accumulate_prefix
    from overlap_reward import check_gradients
    from policy import MODELS, load, torch
    from reward_gate import accumulate_group
    name, mode = group['model'], group['mode']
    if name != MODELS[1] or mode not in ('serial', 'overlap'):
        raise ValueError('Expected 1.7B serial or overlap')
    prompt, ids, q = probe.smoke(name)
    if (group['prompt'] != prompt or group['rewards'] != probe.REWARDS or group['q_sha256'] != q
            or [part[2] for part in parts] != probe.LENGTHS):
        raise ValueError('Changed engineering trajectory')
    for inputs, weights, _ in parts:
        probe.validate(inputs, weights, ids, q)
    learner = load(name, 1, learner=True)
    compute = accumulate_group if mode == 'serial' else accumulate_prefix
    evidence = dict(mode=mode, pid=os.getpid())

    def measure(model, prefix, batches, labels, arm, gradients):
        begin = time.monotonic()
        compute(model, prefix, batches, labels, arm, gradients)
        torch.npu.synchronize(1)
        evidence['interval'] = [begin, time.monotonic()]
        if (arm != 'A' or torch.npu.current_device() != 1 or len(gradients) != 310
                or EMBEDDING not in gradients):
            raise ValueError('Incomplete 1.7B A gradient or wrong device')
        hashes, squares, sizes = {}, {}, {}
        for key, tensor in gradients.items():
            values = tensor.detach().cpu().contiguous().numpy()
            hashes[key] = hashlib.sha256(memoryview(values).cast('B')).hexdigest()
            squares[key] = squared_norm(values)
            sizes[key] = values.size
            if not math.isfinite(squares[key]):
                raise ValueError(f'Nonfinite gradient {key}')
            if key == EMBEDDING:
                evidence['embedding'] = archive_embedding(values, output, mode, group.get('serial_archive_sha256'))
            del values
        evidence.update(hashes=hashes, sizes=sizes, fp64_l2=math.sqrt(math.fsum(squares.values())),
                        embedding_l2=math.sqrt(squares[EMBEDDING]))
        print('GRADIENT', mode, evidence['fp64_l2'], hashes[EMBEDDING], flush=True)

    norms = check_gradients(learner, prompt, parts, probe.REWARDS, name, measure)
    evidence.update(norms=norms, peak_bytes=torch.npu.max_memory_allocated(1))
    return evidence


def summarize(serial, overlap, draws):
    if (serial['mode'] != 'serial' or overlap['mode'] != 'overlap' or serial['sizes'] != overlap['sizes']
            or len(serial['hashes']) != 310 or serial['hashes'].keys() != overlap['hashes'].keys()):
        raise ValueError('Incompatible gradient receipts')
    delta = overlap['embedding']
    if delta['restored_serial_sha256'] != serial['hashes'][EMBEDDING]:
        raise ValueError('Decompressed embedding hash changed')
    differing = [k for k in serial['hashes'] if serial['hashes'][k] != overlap['hashes'][k]]
    if (EMBEDDING in differing) != bool(delta['bit_changes']):
        raise ValueError('Embedding hash comparison contradicts elementwise check')
    others = [k for k in differing if k != EMBEDDING]
    begin, end = overlap['interval']
    count = sum(start < end and stop > begin for start, stop in draws)
    total = delta['delta_l2'] if not others else None
    full_relative = total/serial['fp64_l2'] if total is not None else None
    return dict(hash_match=not differing, changed_tensors=differing, other_changed_tensors=others,
                other_hashes_checked=309, other_hashes_equal=309-len(others), overlapping_draws=count,
                elements=sum(serial['sizes'].values()), serial_l2=serial['fp64_l2'], overlap_l2=overlap['fp64_l2'],
                serial_npu_norm=serial['norms']['A'], overlap_npu_norm=overlap['norms']['A'],
                serial_embedding_l2=serial['embedding_l2'], overlap_embedding_l2=overlap['embedding_l2'],
                embedding_delta_l2=delta['delta_l2'], embedding_max_abs=delta['max_abs'],
                embedding_bit_changes=delta['bit_changes'], embedding_value_changes=delta['value_changes'],
                embedding_signed_zero_changes=delta['signed_zero_changes'], embedding_max_at=delta['max_at'],
                full_delta_l2=total, full_rel_l2=full_relative, full_max_abs=delta['max_abs'] if not others else None,
                full_value_changes=delta['value_changes'] if not others else None)


def run(output, pair):
    from build_data import record, sha
    from graph_sampling import _bind
    from overlap_reward import GuardedSampler, ProcessWitness
    from policy import MODELS, load, sample, seed_for, torch
    name = MODELS[1]
    prompt, ids, q = probe.smoke(name)
    seed = seed_for(2026121102, 'parity', name, probe.WIDTH)
    group = dict(model=name, index=0, prompt=prompt, rewards=probe.REWARDS, q_sha256=q)
    local = Path(__file__).resolve().parent
    sources = {f: sha(local / f) for f in ('probe_process_delta.py', 'probe_process_overlap.py',
               'parallel_sampling.py', 'graph_sampling.py', 'overlap_reward.py', 'kv_replay.py')}
    record(output / 'input.json', dict(group=group, host=socket.gethostname(), pair=pair, seed=seed,
           sources=sources, tokens=ids, lengths=probe.LENGTHS, sampler_pid=os.getpid()))
    sampler = load(name, 0, learner=False)

    @torch.no_grad()
    def draw(model):
        rng = torch.Generator(device='npu:0').manual_seed(seed)
        token = torch.tensor([prompt] * probe.WIDTH, device='npu:0')
        tokens, probabilities = [], []
        past = None
        for _ in range(probe.LENGTH):
            token, weights, past = sample(model, token, past, rng)
            tokens.append(token)
            probabilities.append(weights)
        inputs, weights = torch.stack(tokens).cpu(), torch.stack(probabilities).cpu()
        probe.validate(inputs, weights, ids, q)
        return [(inputs, weights, lengths) for lengths in probe.LENGTHS]

    with closing(ProcessWitness(output, Path(__file__))) as process:
        serial = process.start(dict(group, mode='serial'), draw(sampler), lambda norms: None).result()
    session = _bind(sampler, probe.WIDTH)
    with session.activate() as model:
        batches = draw(model)
    draws = []
    with closing(ProcessWitness(output, Path(__file__))) as process:
        data = dict(group, mode='overlap', serial_archive_sha256=serial['embedding']['sha256'])
        process.start(data, batches, lambda norms: None)
        while not process.done():
            begin = time.monotonic()
            with session.activate() as model:
                draw(GuardedSampler(model, process))
            draws.append((begin, time.monotonic()))
        overlap = process.result()
    if not probe.available(pair):
        raise RuntimeError('Device pair reclaimed')
    summary = summarize(serial, overlap, draws)
    record(output / 'comparison.json', dict(summary=summary, draws=draws, sampler_peak=torch.npu.max_memory_allocated(0)))
    print('DELTA', json.dumps(summary), output, flush=True)
    if not summary['hash_match'] or serial['norms'] != overlap['norms'] or not summary['overlapping_draws']:
        raise ValueError('Changed gradients or missing overlap. Numerical evidence archived.')
    print('MATCH', name, pair, flush=True)


def main():
    sys.path.insert(0, str(probe.CODE))
    if sys.argv[1:2] == ['--learner']:
        from overlap_reward import learner_main
        learner_main(sys.argv[2:], evaluate)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-index', type=int, choices=(1,), default=1)
    parser.add_argument('--pair', choices=('0,1', '2,3'), required=True)
    parser.add_argument('--tag', default='a')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]{1,40}', args.tag) or not probe.available(args.pair):
        raise SystemExit('Invalid label or pair outside the spare window')
    threading.Thread(target=probe.watch, args=(args.pair,), daemon=True).start()
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=args.pair, EXP002_PAIR=args.pair,
                      OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    os.chdir(probe.GATE / f'node_{probe.NODE}')
    output = probe.STORE / f'engineering-process-delta-{args.tag}' / f'node_{probe.NODE}' / f'pair_{args.pair[0]}'
    output.mkdir(parents=True)
    run(output, args.pair)


if __name__ == '__main__':
    main()
