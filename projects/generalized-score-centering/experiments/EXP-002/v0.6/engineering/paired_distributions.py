"""Independent width-two policy replays with bounded, in-order FP64 CPU reductions.

The supplied learner logits, the frozen initial decoder and the independent
current-policy decoder remain three distinct computations. Neither decoder
has access to the other's history or to the differentiated learner outputs.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from graph_sampling import _bind
from policy import ATOL, incremental, probabilities

CHUNK = 8


def plan():
    return dict(width=2, cpu_chunk=CHUNK, workers=1, initial='graph_sampling._bind(initial, 2)',
                independent='graph_sampling._bind(model, 2)', clone_outputs=True,
                order='original 8-position FP64 row reductions', max_pending=2)


def _signature(model):
    return tuple((p.device, p.dtype, p.data_ptr(), p._version) for p in model.parameters())


def _repeated(session, prefix, ids, sites):
    """Independent causal replay from the actual prompt at current fixed weights."""
    repeats = {}
    if not sites:
        return repeats
    requested = {}
    for t, lane in sites:
        requested.setdefault(t, []).append(lane)
    with session.activate() as decoder:
        past = None
        for t in range(len(ids)):
            logits, past = incremental(decoder, prefix if t == 0 else ids[t-1], past)
            if t in requested:
                # Keep full-vocabulary copies independent of captured graph buffers.
                weights = probabilities(logits.clone())
                for lane in requested[t]:
                    repeats[t, lane] = weights[lane].clone()
    return repeats


def _host_block(decoder, past, prefix, ids, q, outputs, start, cached=None):
    stop = min(start+CHUNK, len(ids))
    if cached is None:
        initial = []
        for t in range(start, stop):
            z0, past = incremental(decoder, prefix if t == 0 else ids[t-1], past)
            initial.append(z0.clone())
    else:
        initial = cached
    current = [outputs[t][1].detach() for t in range(start, stop)]
    # Preserve the [2, vocab] probability call shape. One contiguous host transfer
    # serves all five FP32 arrays, with the original per-row memory layout.
    p0 = [probabilities(x) for x in initial]
    p = [probabilities(x) for x in current]
    payload = torch.stack([*initial, *current, *p0, *p, *q[start:stop].unbind()]).cpu()
    return past, payload.chunk(5)


@torch.no_grad()
def _metrics(block, actions):
    """Keep the operation order, shapes and dtypes of diagnostics.distributions."""
    z0, z, p0, p, weights = block
    if any(t.device.type != 'cpu' or t.dtype != torch.float32 for t in block) or actions.device.type != 'cpu':
        raise ValueError('The FP64 reduction requires independent CPU snapshots')
    log0 = z0.double().log_softmax(-1)
    logp = z.double().log_softmax(-1)
    actual = weights.double()
    for values in (p0, p, weights):
        if (not torch.isfinite(values).all() or values.min() < 0 or
                (values.double().sum(-1) - 1).abs().max() > ATOL):
            raise ValueError('Unnormalized or invalid diagnostic probabilities')
    actual /= actual.sum(-1, keepdim=True)
    logq = torch.where(actual > 0, actual.log(), 0.)
    return torch.stack([(weights-p0).abs().amax(-1), (p0-p).abs().amax(-1),
                        (actual * (logq-logp)).sum(-1), (log0.exp() * (log0-logp)).sum(-1),
                        (logq-logp).gather(-1, actions).squeeze(-1),
                        1 + actual.square().sum(-1) - 2 * actual.gather(-1, actions).squeeze(-1),
                        (actual-weights).norm(dim=-1), (actual-p).norm(dim=-1),
                        (actual-logp.exp()).abs().sum(-1) * .5], -1)


def _save_sites(block, start, repeats, saved, device):
    p0, p = block[2], block[3]
    for (t, lane), repeat in repeats.items():
        if not start <= t < start+len(p):
            continue
        current = p[t-start, lane].to(device, copy=True)
        if (not torch.isfinite(repeat).all() or repeat.min() < 0
                or abs(repeat.cpu().double().sum().item()-1) > ATOL or (current-repeat).abs().max() > ATOL):
            raise ValueError('Changed learner distribution at fixed weights')
        saved[t, lane] = (p0[t-start, lane].to(device, copy=True), current, repeat)


@torch.no_grad()
def distributions(initial, model, prefix, ids, q, outputs, sites, shared, *, workers=1, timings=None, cache=None):
    """Drop-in for fast_diagnostics.distributions. CPU futures own immutable host chunks."""
    if (initial is model or any(p.requires_grad for p in initial.parameters()) or prefix.ndim != 2
            or len(prefix) != 2 or ids.shape[1:] != (2, 1) or not 1 <= len(ids) <= 1024
            or len(outputs) != len(ids) or q.ndim != 3 or q.shape[:2] != ids.shape[:2]
            or q.dtype != torch.float32 or q.requires_grad or len(set(sites)) != len(sites)
            or any(not 0 <= t < len(ids) or lane not in (0, 1) for t, lane in sites)
            or type(workers) is not int or not 1 <= workers <= 4):
        raise ValueError('Expected independent width-two policies and a complete detached FP32 trace')
    before = _signature(initial), _signature(model)
    pointers = [{(row[0], row[2]) for row in signature} for signature in before]
    if not pointers[0].isdisjoint(pointers[1]):
        raise ValueError('Initial and current policies share weight storage')
    blocks = []
    saved_initial = None
    if cache is not None:
        key, saved_initial = cache.lookup(initial, prefix, ids)
    initial_session = _bind(initial, 2)
    current_session = _bind(model, 2) if sites else None
    if initial_session is current_session:
        raise ValueError('Independent policy decoders required')
    started = perf_counter()
    repeats = _repeated(current_session, prefix, ids, sites)
    if set(repeats) != set(sites):
        raise RuntimeError('Missing independent current-policy site')
    repeated_s = perf_counter()-started
    actions = ids.cpu()
    pending = deque()
    rows, saved = [], {}
    wait_s = 0.
    begin = perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool, initial_session.activate() as decoder:
        past = None
        for start in range(0, len(ids), CHUNK):
            cached = None
            if saved_initial is not None:
                cached = cache.unpack(saved_initial[start // CHUNK], ids.device)
            past, block = _host_block(decoder, past, prefix, ids, q, outputs, start, cached)
            if cache is not None and saved_initial is None:
                blocks.append(cache.pack(block[0]))
            pending.append(pool.submit(_metrics, block, actions[start:start+CHUNK]))
            _save_sites(block, start, repeats, saved, q.device)
            del block
            if len(pending) > workers:
                wait_start = perf_counter()
                rows.append(pending.popleft().result())
                wait_s += perf_counter()-wait_start
        while pending:
            wait_start = perf_counter()
            rows.append(pending.popleft().result())
            wait_s += perf_counter()-wait_start
    if (_signature(initial), _signature(model)) != before or set(saved) != set(sites):
        raise RuntimeError('Weights changed during replay or missing diagnostic site')
    values = torch.cat(rows)
    if (not torch.isfinite(values).all() or values[:, :, 0].max() > ATOL
            or (shared and values[:, :, 1].max() != 0)):
        raise RuntimeError('Diagnostic initial policy or probability gate failed')
    if cache is not None:
        cache.check(initial)
        if saved_initial is None:
            cache.store(key, blocks)
    if timings is not None:
        timings.update(current_replay_s=repeated_s, initial_and_metrics_s=perf_counter()-begin,
                       host_wait_s=wait_s, blocks=len(rows), workers=workers, sites=len(saved))
    return values, saved
