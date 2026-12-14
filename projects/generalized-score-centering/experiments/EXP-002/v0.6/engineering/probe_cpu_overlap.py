"""CPU-only EXP-002 paired-validation probe, with synthetic FP32 q and real smoke lengths.

    python -Bu probe_cpu_overlap.py --output new.json --repeats 3 --group 0

Measures CPU validation only. The synthetic input has the widths, active lane
lengths, EOS padding and completion order of an archived 0.6B engineering
rollout. The trace contains no training data. No NPU, weights or server files
are accessed. The reference path is checked against the actual sampler, learner and
handoff functions in test_cpu_overlap.py. Times exclude synthetic data generation.

'strict' retains the original learner recheck with bounded temporary storage. The callback owns the pair
until the learner accepts it. 'owned' verifies tensor
identity and version counters under this contract. 'reseal' additionally hashes
the full pair again at consumption to catch writes through untracked aliases.
All variants compute the eight active-lane and four paired SHA-256 values.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter

if __name__ == '__main__':
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'

import torch


EOS = 151645
VOCAB = 151936
ATOL = 2e-6
# acceleration_c.tar.gz paired/paired06-one-01/receipts/2026121102/A/measurements.json
LENGTHS = (((374, 116), (18, 24), (23, 122), (129, 181)),
           ((164, 99), (24, 103), (442, 195), (187, 225)),
           ((202, 23), (18, 146), (156, 270), (24, 27)),
           ((60, 256), (286, 911), (177, 264), (233, 211)),
           ((272, 19), (202, 215), (520, 271), (24, 169)),
           ((18, 84), (113, 196), (109, 22), (403, 109)),
           ((125, 324), (139, 27), (263, 295), (151, 217)),
           ((241, 262), (172, 113), (491, 148), (198, 579)))


def synthetic(lengths, *, seed=2026121102, vocab=VOCAB, eos=EOS):
    rng = torch.Generator(device='cpu').manual_seed(seed)
    pairs = []
    if not 1 <= eos < vocab or len(lengths) != 4:
        raise ValueError('Expected a valid vocabulary and four width-two pairs')
    for sizes in lengths:
        if len(sizes) != 2 or not 1 <= min(sizes) <= max(sizes) <= 1024:
            raise ValueError('Invalid response lengths')
        steps = 16*((max(sizes)+15)//16)
        tokens = torch.randint(eos, (steps, 2, 1), generator=rng, device='cpu')
        for lane, length in enumerate(sizes):
            tokens[length-1, lane] = eos
        weights = torch.rand((steps, 2, vocab), dtype=torch.float32, generator=rng, device='cpu')
        weights.add_(.01)
        weights.div_(weights.sum(-1, keepdim=True))
        pairs.append((tokens, weights))
    return pairs


def tensor_hash(value):
    return sha256(memoryview(value.contiguous().numpy()).cast('B')).hexdigest()


def signature(value):
    return (id(value), value.data_ptr(), value._version, value.shape, value.stride(), value.dtype)


def boundaries(pair, vocab, eos):
    ids, q = pair
    if (ids.device.type != 'cpu' or q.device.type != 'cpu' or ids.dtype != torch.long
            or q.dtype != torch.float32 or q.requires_grad or not q.is_contiguous()
            or ids.shape != (len(q), 2, 1) or q.shape != (len(q), 2, vocab)
            or not 1 <= len(q) <= 1024 or len(q)%16):
        raise ValueError('Malformed CPU pair')
    lengths = []
    for lane in range(2):
        tokens = ids[:, lane, 0].tolist()
        if eos not in tokens and len(tokens) < 1024:
            raise ValueError('Missing EOS')
        lengths.append(tokens.index(eos)+1 if eos in tokens else 1024)
    stop = max(lengths)
    if len(q) != ((stop+15)//16)*16 or int(ids[:stop].min()) < 0 or int(ids[:stop].max()) >= vocab:
        raise ValueError('Invalid EOS boundary or token')
    return ids[:stop], q[:stop], tuple(lengths)


def valid_row_error(rows, ids):
    error = (rows.sum(-1, dtype=torch.float64)-1).abs().max().item()
    if not 0 <= error <= ATOL or rows.min().item() < 0 or (rows.gather(1, ids) <= 0).any():
        raise ValueError('Invalid sampled distribution')
    return error


def validate_lanes(part, chunk, counters=None):
    """Read each active lane in order. Bound the contiguous copy for SHA-256."""
    ids, q, sizes = part
    max_error = 0.
    hashes = []
    for lane, length in enumerate(sizes):
        digest = sha256()
        for start in range(0, length, chunk):
            stop = min(start+chunk, length)
            rows = q[start:stop, lane].contiguous()
            start_check = perf_counter()
            max_error = max(max_error, valid_row_error(rows, ids[start:stop, lane]))
            start_hash = perf_counter()
            digest.update(memoryview(rows.numpy()).cast('B'))
            if counters is not None:
                counters['validation_work_s'] += start_hash-start_check
                counters['lane_hash_work_s'] += perf_counter()-start_hash
            del rows
        hashes.append(digest.hexdigest())
    return dict(lane_q=hashes, max_error=max_error)


def tail_check(part, chunk):
    _, q, lengths = part
    for lane, length in enumerate(lengths):
        for start in range(length, len(q), chunk):
            if not torch.isfinite(q[start:start+chunk, lane]).all():
                raise ValueError('Nonfinite row after EOS')


def full_hashes(part):
    ids, q, sizes = part
    return dict(ids=tensor_hash(ids), q=tensor_hash(q), lengths=list(sizes))


def revalidate(part, eos, chunk):
    """The additional learner-side active reduction and finite tail check."""
    ids, q, lengths = part
    for lane, length in enumerate(lengths):
        active = ids[:length, lane]
        if (active[:-1] == eos).any() or (length < 1024 and active[-1].item() != eos):
            raise ValueError('Invalid learner EOS mask')
        for begin in range(0, length, chunk):
            stop = min(begin+chunk, length)
            valid_row_error(q[begin:stop, lane], active[begin:stop])
    tail_check(part, chunk)


def timed(function, *args):
    start = perf_counter()
    result = function(*args)
    return result, perf_counter()-start


@dataclass(frozen=True)
class CheckedPair:
    part: tuple
    versions: tuple
    record: dict

    def consume(self, *, reseal=False):
        current = tuple(signature(v) for v in self.part[:2])
        if current != self.versions or list(self.part[2]) != self.record['lengths']:
            raise RuntimeError('CPU pair changed after validation')
        if reseal and any(self.record[k] != value for k, value in full_hashes(self.part).items()):
            raise RuntimeError('CPU pair digest changed after validation')
        return self.record


def checked_pair(part, versions, chunk, counters):
    result = validate_lanes(part, chunk, counters)
    tail_check(part, chunk)
    if versions != tuple(signature(x) for x in part[:2]):
        raise RuntimeError('CPU pair changed during validation')
    return result


class Group:
    """One scheduled group. Submit pair callbacks in actual completion order."""
    def __init__(self, mode, *, chunk=16, vocab=VOCAB, eos=EOS):
        if mode not in ('reference', 'strict', 'owned', 'reseal') or chunk < 1:
            raise ValueError('Invalid probe mode or chunk')
        self.mode, self.chunk, self.vocab, self.eos = mode, chunk, vocab, eos
        self.pending = {}
        self.finished = False
        self.counters = dict(validation_work_s=0., lane_hash_work_s=0.)

    def __enter__(self):
        self.grade = ThreadPoolExecutor(max_workers=1)
        if self.mode != 'reference':
            self.hash = ThreadPoolExecutor(max_workers=1)
        return self

    def __exit__(self, *_):
        self.grade.shutdown(wait=True, cancel_futures=True)
        if self.mode != 'reference':
            self.hash.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()

    def receive(self, index, pair):
        if self.finished or index not in range(4) or index in self.pending:
            raise ValueError('Unexpected or duplicate pair')
        part = boundaries(pair, self.vocab, self.eos)
        versions = tuple(signature(v) for v in part[:2])
        if self.mode in ('reference', 'strict'):
            width = 1024 if self.mode == 'reference' else self.chunk
            lane_job = self.grade.submit(timed, validate_lanes, part, width, self.counters)
        else:
            lane_job = self.grade.submit(timed, checked_pair, part, versions, self.chunk, self.counters)
        pair_job = None if self.mode == 'reference' else self.hash.submit(timed, full_hashes, part)
        self.pending[index] = part, versions, lane_job, pair_job

    def finish(self):
        if self.finished or len(self.pending) != 4:
            raise RuntimeError('Missing width-two pair or repeated handoff')
        self.finished = True
        # Complete all lane checks before the original serialized group_hashes.
        checks = [self.pending[i][2].result() for i in range(4)]
        checked = []
        hash_times = []
        for i, (record, _) in enumerate(checks):
            part, versions, _, job = self.pending[i]
            hashes, seconds = timed(full_hashes, part) if job is None else job.result()
            checked.append(CheckedPair(part, versions, dict(**record, **hashes)))
            hash_times.append(seconds)
        return checked, dict(**self.counters, lane_work_s=math.fsum(t for _, t in checks), pair_hash_work_s=math.fsum(hash_times))


def validate_group(pairs, mode, *, chunk=16, vocab=VOCAB, eos=EOS):
    started = perf_counter()
    with Group(mode, chunk=chunk, vocab=vocab, eos=eos) as jobs:
        # Earlier EOS pairs become available first. Equal stop lengths retain pair order.
        order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
        for i in order:
            jobs.receive(i, pairs[i])
        checked, clocks = jobs.finish()
    ready = perf_counter()
    records = []
    for entry in checked:
        if mode in ('reference', 'strict'):
            revalidate(entry.part, eos, 1024 if mode == 'reference' else chunk)
        records.append(entry.consume(reseal=mode == 'reseal'))
    finished = perf_counter()
    clocks.update(ready_s=ready-started, consume_s=finished-ready, wall_s=finished-started)
    return records, clocks


def benchmark(pairs, repeats, chunk, *, vocab=VOCAB, eos=EOS):
    records, timings = None, []
    modes = ('reference', 'strict', 'owned', 'reseal')
    for trial in range(repeats+1):
        for mode in modes if trial%2 == 0 else reversed(modes):
            result, clocks = validate_group(pairs, mode, chunk=chunk, vocab=vocab, eos=eos)
            if records is None:
                records = result
            if result != records:
                raise RuntimeError('Changed paired hashes, lane hashes, normalization or EOS')
            timings.append(dict(mode=mode, trial=trial, **clocks))
            print('CPU_VALIDATION', mode, trial, round(clocks['ready_s'], 5),
                  round(clocks['consume_s'], 5), round(clocks['wall_s'], 5), flush=True)
    summary = {}
    for mode in modes:
        rows = [entry for entry in timings if entry['trial'] > 0 and entry['mode'] == mode]
        summary[mode] = {k: median(row[k] for row in rows) for k in clocks}
        summary[mode]['wall_speedup'] = summary['reference']['wall_s']/summary[mode]['wall_s']
    sizes = [value['lengths'] for value in records]
    return dict(input_q_bytes=sum(pair[1].numel()*4 for pair in pairs),
                active_lane_q_bytes=sum(sum(pair) for pair in sizes)*vocab*4,
                paired_q_bytes=sum(max(pair) for pair in sizes)*2*vocab*4,
                reference_max_lane_copy_bytes=max(max(pair) for pair in sizes)*vocab*4,
                candidate_max_lane_copy_bytes=min(chunk, max(max(pair) for pair in sizes))*vocab*4,
                receipt=records, summary=summary, measurements=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--group', type=int, default=0, choices=range(8))
    parser.add_argument('--chunk', type=int, default=16, choices=(8, 16, 32, 64, 128))
    parser.add_argument('--threads', type=int, default=1, choices=(1, 2, 4, 8))
    parser.add_argument('--repeats', type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a fresh engineering output path')
    torch.set_num_threads(args.threads)
    pairs = synthetic(LENGTHS[args.group], seed=2026121102+3*args.group)
    result = benchmark(pairs, args.repeats, args.chunk)
    result.update(engineering_only=True, input='synthetic dense FP32 q using archived author_smoke lengths',
                  model_updates=0, device='cpu', group=args.group, chunk=args.chunk, threads=args.threads,
                  vocab=VOCAB, repeats=args.repeats, torch_version=str(torch.__version__),
                  os=platform.platform(), command=sys.argv, code_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print('CPU_OVERLAP', json.dumps(result['summary'], allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
