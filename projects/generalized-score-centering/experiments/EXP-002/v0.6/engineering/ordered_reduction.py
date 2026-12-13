"""Transport ordered BF16 VJPs for one SGD step without pre-summing worker gradients.

Use one reducer per arm and optimizer step. Only scheduled mixed groups need
jobs. Bind identity to the frozen step, parameters and rollout/q journal. The
caller owns input tensors and the FP32 accumulator. max_host_bytes bounds the
live payload staging buffers, excluding parameter metadata and OS page cache.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import torch

if Path(__file__).resolve().parent.name == 'engineering':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))

from objective import time_intervals

DEFAULT_BUFFER = 64 << 20
FORMAT = 'bf16-' + sys.byteorder


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _sha(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True)
class Microbatch:
    identity: str
    arm: str
    group: int
    offset: int
    length: int

    def __post_init__(self):
        if (not isinstance(self.identity, str) or not self.identity or self.arm not in ('A', 'B')
                or type(self.group) is not int or self.group < 0
                or type(self.offset) is not int or self.offset not in (0, 2, 4, 6)
                or type(self.length) is not int or not 1 <= self.length <= 1024):
            raise ValueError('Invalid width-two microbatch identity')

    def path(self, folder):
        return Path(folder) / _sha(_encode(asdict(self)))


def segment_vjps(model, prompt, ids, q, factors, arm):
    """Inputs are on the learner device. factors already includes EOS masks and group advantages."""
    from kv_replay import prefix_replay
    length = len(ids)
    if (arm not in ('A', 'B') or not 1 <= length <= 1024 or prompt.ndim != 2 or prompt.shape[0] != 2
            or ids.shape != (length, 2, 1) or factors.shape != (length, 2)
            or q.ndim != 3 or q.shape[:2] != (length, 2) or q.dtype != torch.float32):
        raise ValueError('Invalid microbatch inputs')
    terms = prefix_replay(model, prompt, ids, q, factors, arm)
    if len(terms) != length:
        raise ValueError('Incomplete replay')
    try:
        for ordinal, (start, stop) in enumerate(time_intervals(length)):
            model.zero_grad(set_to_none=True)
            loss = torch.stack(terms[start:stop]).sum()
            loss.backward(retain_graph=stop < length)
            gradients = {}
            for key, parameter in model.named_parameters():
                if not parameter.requires_grad or parameter.grad is None or parameter.grad.dtype != torch.bfloat16:
                    raise RuntimeError(f'Missing BF16 gradient for {key}')
                gradients[key] = parameter.grad.detach()
                parameter.grad = None
            yield ordinal, gradients
            del gradients
    finally:
        model.zero_grad(set_to_none=True)


def _layout(named):
    layout = []
    for key, tensor in named:
        if tensor.dtype != torch.bfloat16 or not tensor.is_contiguous() or tensor.numel() == 0:
            raise ValueError(f'Expected a dense contiguous BF16 tensor for {key}')
        layout.append([key, list(tensor.shape)])
    if not layout:
        raise ValueError('Empty parameter set')
    return layout


def _commit(path, value):
    raw = _encode(value)
    pending = path.with_suffix('.json.pending')
    with pending.open('xb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    pending.rename(path)
    return _sha(raw)


def _buffer(limit, count):
    if type(limit) is not int or limit < 4:
        raise ValueError('At least four bytes of payload staging memory required')
    return torch.empty((count, limit // (2 * count)), dtype=torch.bfloat16, device='cpu')


def _raw(tensor):
    return memoryview(tensor.view(torch.uint8).numpy()).cast('B')


def _finite(chunk):
    low, high = torch.aminmax(chunk)
    if not math.isfinite(low.item()) or not math.isfinite(high.item()):
        raise ValueError('Nonfinite gradient data')


def _write(stream, digest, chunk):
    _finite(chunk)
    data = _raw(chunk)
    digest.update(data)
    while data:
        written = stream.write(data)
        if not written:
            raise OSError('Incomplete gradient write')
        data = data[written:]


def _write_segment(path, gradients, buffers):
    # Only the producer touches device tensors. The writer owns a CPU buffer
    # until its future completes, including the digest and short-write retries.
    pending = path.with_suffix('.bf16.pending')
    digest = hashlib.sha256()
    futures = [None, None]
    slot = 0
    with pending.open('xb', buffering=0) as stream, ThreadPoolExecutor(max_workers=1) as writer:
        for gradient in gradients.values():
            flat = gradient.detach().view(-1)
            for start in range(0, flat.numel(), buffers.shape[1]):
                source = flat[start:start+buffers.shape[1]]
                if futures[slot] is not None:
                    futures[slot].result()
                target = buffers[slot, :source.numel()]
                target.copy_(source, non_blocking=False)
                futures[slot] = writer.submit(_write, stream, digest, target)
                slot = 1 - slot
        for task in futures:
            if task is not None:
                task.result()
        os.fsync(stream.fileno())
        size = stream.tell()
    pending.rename(path)
    return size, digest.hexdigest()


def publish_microbatch(folder, job, segments, *, max_host_bytes=DEFAULT_BUFFER):
    """Publish each segment atomically and return the final manifest SHA-256.

    Different producers can finish in any order. An interrupted job directory
    remains uncommitted for inspection. Retry in a fresh attempt directory.
    """
    buffers = _buffer(max_host_bytes, 2)
    path = job.path(folder)
    path.mkdir(parents=True, exist_ok=False)
    entries = []
    intervals = time_intervals(job.length)
    layout = None
    iterator = iter(segments)
    try:
        for index, interval in enumerate(intervals):
            item = next(iterator, None)
            if item is None or item[0] != index:
                raise ValueError('Missing or out-of-order gradient segment')
            gradients = item[1]
            current = _layout(gradients.items())
            if layout is None:
                layout = current
            elif layout != current:
                raise ValueError('Changed gradient layout within microbatch')
            size, checksum = _write_segment(path/f'{index}.bf16', gradients, buffers)
            descriptor = dict(job=path.name, segment=index, interval=list(interval), size=size, sha256=checksum)
            entries.append(_commit(path/f'{index}.json', descriptor))
            del gradients, item
        if next(iterator, None) is not None:
            raise ValueError('Unexpected extra gradient segment')
    finally:
        if hasattr(iterator, 'close'):
            iterator.close()
    return _commit(path/'ready.json', dict(format=FORMAT, job=asdict(job), layout=layout, segments=entries))


class OrderedReducer:
    """Single-owner reducer. Abandon the instance on an I/O or integrity failure."""
    def __init__(self, model, jobs, *, max_host_bytes=DEFAULT_BUFFER):
        self.jobs = tuple(jobs)
        keys = [(job.group, job.offset) for job in self.jobs]
        if keys != sorted(set(keys)) or len({job.arm for job in self.jobs}) > 1:
            raise ValueError('Expected ordered unique microbatches for one arm')
        self.layout = _layout(model.named_parameters())
        self.devices = {key: p.device for key, p in model.named_parameters()}
        self.buffer = _buffer(max_host_bytes, 1)[0]
        self._total = {}
        self._next = 0
        self._failed = False

    def _read_segment(self, path, entry, first):
        expected = sum(math.prod(shape) for _, shape in self.layout) * 2
        if entry['size'] != expected or path.stat().st_size != expected:
            raise ValueError('Unexpected gradient file size')
        checksum = hashlib.sha256()
        with path.open('rb', buffering=0) as stream:
            for key, shape in self.layout:
                device = self.devices[key]
                if first:
                    self._total[key] = torch.empty(shape, device=device, dtype=torch.float32)
                flat = self._total[key].view(-1)
                size = self.buffer.numel()
                for start in range(0, flat.numel(), size):
                    target = flat[start:start+size]
                    cpu = self.buffer[:target.numel()]
                    data = _raw(cpu)
                    offset = 0
                    while offset < len(data):
                        read = stream.readinto(data[offset:])
                        if not read:
                            raise ValueError('Truncated gradient payload')
                        offset += read
                    checksum.update(data)
                    _finite(cpu)
                    gradient = cpu.to(device=device, non_blocking=False)
                    if first:
                        target.copy_(gradient)
                    else:
                        target.add_(gradient)
            if stream.read(1) or checksum.hexdigest() != entry['sha256']:
                raise ValueError('Gradient payload digest mismatch')

    def _expect(self, job):
        if self._failed or self._next >= len(self.jobs) or self.jobs[self._next] != job:
            raise ValueError('Wrong order, duplicate or unavailable reducer')

    def consume_local(self, job, segments):
        """Apply resident learner segments in the same schedule, avoiding physical I/O."""
        self._expect(job)
        self._failed = True
        iterator = iter(segments)
        try:
            for ordinal in range(len(time_intervals(job.length))):
                item = next(iterator, None)
                if item is None or item[0] != ordinal or _layout(item[1].items()) != self.layout:
                    raise ValueError('Wrong local gradient segment or layout')
                for key, gradient in item[1].items():
                    if gradient.device != self.devices[key]:
                        raise ValueError('Unexpected learner device')
                    if key in self._total:
                        self._total[key].add_(gradient.detach())
                    else:
                        self._total[key] = gradient.detach().to(torch.float32, copy=True)
                del item, gradient
            if next(iterator, None) is not None:
                raise ValueError('Unexpected extra local gradient segment')
        finally:
            if hasattr(iterator, 'close'):
                iterator.close()
        self._next += 1
        self._failed = False

    def consume(self, folder, job, *, expected_sha256=None):
        """Consume one committed microbatch. Supply the producer receipt when available."""
        self._expect(job)
        path = job.path(folder)
        raw = (path/'ready.json').read_bytes()
        receipt = _sha(raw)
        if expected_sha256 is not None and expected_sha256 != receipt:
            raise ValueError('Changed microbatch receipt')
        manifest = json.loads(raw)
        intervals = time_intervals(job.length)
        if (manifest['job'] != asdict(job) or manifest['format'] != FORMAT or manifest['layout'] != self.layout
                or len(manifest['segments']) != len(intervals)):
            raise ValueError('Wrong job, segment count or parameter layout')
        # A failed stream may have added part of a tensor. Never expose that accumulator.
        self._failed = True
        for index, interval in enumerate(intervals):
            raw = (path/f'{index}.json').read_bytes()
            entry = json.loads(raw)
            if (manifest['segments'][index] != _sha(raw) or entry['job'] != path.name
                    or entry['segment'] != index or entry['interval'] != list(interval)):
                raise ValueError('Wrong gradient segment or digest')
            self._read_segment(path/f'{index}.bf16', entry, self._next == 0 and index == 0)
        self._next += 1
        self._failed = False
        return receipt

    def finish(self):
        if self._failed or self._next != len(self.jobs):
            raise RuntimeError('Incomplete or invalid reduction')
        self._failed = True
        if self._total:
            finite = torch.stack([torch.isfinite(t.amin()) & torch.isfinite(t.amax()) for t in self._total.values()])
            if not finite.all().item():
                raise ValueError('Nonfinite FP32 reduction')
        return self._total
