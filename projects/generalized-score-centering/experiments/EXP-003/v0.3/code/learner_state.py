"""One CPU FP32 master shard at a completed SGD update boundary.

The step coordinator owns the directory transaction, freezes the shard map,
waits for all writers and verifies file SHA-256 before loading. After load_rank,
project the masters to BF16 and restore the returned generator states.
"""

import json
import math
import os
from pathlib import Path
import re
import tempfile

import torch


def _filename(arm, rank):
    if arm not in ('A', 'B') or type(rank) is not int or rank < 0:
        raise ValueError('Invalid arm or rank')
    return f'{arm}_{rank:03d}.pt'


def _binding(directory):
    path = directory / 'binding.json'
    if not path.is_file() or path.is_symlink():
        raise ValueError('Missing or redirected step binding')
    value = json.loads(path.read_bytes())
    if not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value):
        raise ValueError('Invalid step binding')
    return value


def _compact(value):
    return (value.is_contiguous() and value.storage_offset() == 0
            and value.untyped_storage().nbytes() == value.numel() * value.element_size())


def _master_count(master, *, saved):
    if not isinstance(master, dict) or not master:
        raise ValueError('Expected a nonempty named master shard')
    spans = []
    count = 0
    for name, value in master.items():
        if (not isinstance(name, str) or not name or not isinstance(value, torch.Tensor)
                or value.dtype != torch.float32 or value.layout != torch.strided
                or value.device.type != 'cpu' or not value.numel()
                or (saved and not _compact(value))):
            raise ValueError(f'Expected a dense CPU FP32 master for {name}')
        # Accept disjoint slices of a flat backing buffer, including transposes.
        span = 1
        for stride, size in sorted(zip(value.stride(), value.shape)):
            if size > 1:
                if stride < span:
                    raise ValueError(f'Overlapping parameter view for {name}')
                span += (size - 1) * stride
        spans.append((value.data_ptr(), value.data_ptr() + span * value.element_size()))
        count += value.numel()
    spans.sort()
    if any(end > start for (_, end), (start, _) in zip(spans, spans[1:])):
        raise ValueError('Overlapping parameter storage')
    return count


def _check_sgd(state, size):
    if (not isinstance(state, dict) or set(state) != {'state', 'param_groups'}
            or state['state'] != {} or not isinstance(state['param_groups'], list)):
        raise ValueError('Expected stateless SGD')
    indices = []
    for group in state['param_groups']:
        if (not isinstance(group, dict) or group.get('momentum') != 0
                or group.get('weight_decay') != 0 or group.get('nesterov') is not False
                or type(group.get('lr')) not in (float, int) or not math.isfinite(group['lr'])
                or group['lr'] <= 0 or not isinstance(group.get('params'), list)):
            raise ValueError('Invalid SGD configuration')
        indices.extend(group['params'])
    if indices != list(range(size)):
        raise ValueError('SGD parameter order changed')


def _optimizer_state(master, optimizer):
    if type(optimizer) is not torch.optim.SGD:
        raise ValueError('Expected a torch.optim.SGD instance')
    params = [p for group in optimizer.param_groups for p in group['params']]
    if list(map(id, params)) != list(map(id, master.values())):
        raise ValueError('Optimizer must own the ordered master shard')
    state = optimizer.state_dict()
    _check_sgd(state, len(master))
    return state


def _rng_copy(value, *, nested=False):
    """Detach byte states from caller storage and from the mapped checkpoint."""
    if isinstance(value, torch.Tensor):
        if (value.dtype != torch.uint8 or value.ndim != 1 or not value.numel()
                or value.layout != torch.strided):
            raise ValueError('Expected a nonempty RNG byte state')
        return value.detach().to('cpu', copy=True, memory_format=torch.contiguous_format)
    if isinstance(value, dict) and value and all(isinstance(k, str) and k for k in value):
        return {k: _rng_copy(v, nested=True) for k, v in value.items()}
    if type(value) in (list, tuple) and value:
        return type(value)(_rng_copy(item, nested=True) for item in value)
    if nested and (type(value) in (int, bool, float) or (isinstance(value, str) and value)):
        return value
    raise ValueError('Empty or unsupported RNG state')


def _check_finite(master):
    for name, value in master.items():
        for block in value.view(-1).split(1 << 20):
            if not torch.isfinite(block).all().item():
                raise ValueError(f'Nonfinite master for {name}')


def save_rank(directory, arm, rank, master, optimizer, *, rng_state=None):
    """Write one immutable file in the caller's staging directory. Return numel."""
    path = Path(directory) / _filename(arm, rank)
    if path.exists():
        raise FileExistsError(path)
    binding = _binding(path.parent)
    rng_state = _rng_copy(rng_state)
    count = _master_count(master, saved=False)
    state = _optimizer_state(master, optimizer)
    local = {}
    for name, parameter in master.items():
        value = parameter.detach()
        # torch.save otherwise writes the entire underlying flat allocation.
        local[name] = value if _compact(value) else value.clone(memory_format=torch.contiguous_format)
    _check_finite(local)
    payload = dict(version=1, arm=arm, rank=rank, master=local, optimizer=state,
                   binding=binding, rng_state=rng_state, numel=count)
    handle = tempfile.NamedTemporaryFile(dir=directory, prefix=f'.{path.name}.',
                                         suffix='.tmp', delete=False)
    try:
        with handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)
    return count


def _read(path, arm, rank):
    _filename(arm, rank)
    binding = _binding(Path(path).parent)
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
    if (not isinstance(payload, dict) or payload.get('version') != 1
            or payload.get('arm') != arm or type(payload.get('rank')) is not int
            or payload['rank'] != rank or payload.get('binding') != binding):
        raise ValueError('Invalid rank checkpoint identity')
    payload['rng_state'] = _rng_copy(payload.get('rng_state'))
    count = _master_count(payload.get('master'), saved=True)
    if type(payload.get('numel')) is not int or payload['numel'] != count:
        raise ValueError('Shard parameter count mismatch')
    _check_sgd(payload.get('optimizer'), len(payload['master']))
    return payload


def layout_rank(path, arm, rank):
    """Inspect the ordered shard layout and identity using a memory map."""
    payload = _read(path, arm, rank)
    return {name: tuple(value.shape) for name, value in payload['master'].items()}


@torch.no_grad()
def load_rank(directory, arm, rank, master, optimizer):
    """Validate the entire shard before restoring any parameter in place."""
    payload = _read(Path(directory) / _filename(arm, rank), arm, rank)
    saved = payload['master']
    _master_count(master, saved=False)
    if list(master) != list(saved) or any(p.shape != saved[k].shape for k, p in master.items()):
        raise ValueError('Master shard layout changed')
    if _optimizer_state(master, optimizer) != payload['optimizer']:
        raise ValueError('SGD configuration changed')
    _check_finite(saved)
    optimizer.load_state_dict(payload['optimizer'])
    optimizer.zero_grad(set_to_none=True)
    for name, parameter in master.items():
        parameter.copy_(saved[name])
    return payload['rng_state']
