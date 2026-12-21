"""Rematerialize one 14B stage at a time with the original eight ordered loss VJPs."""
from contextlib import contextmanager
import gc
from time import perf_counter

from chain14 import pipeline_forward, parity, tensor_hash
from layer14 import build, contexts, release_stage


@contextmanager
def stage_model(index, rank, state_root=None, master_state=None):
    """Keep graph banks separate for short and long microbatches in the same stage."""
    import torch
    torch.npu.set_device(rank)
    model, names = build(index, rank, state_root=state_root, master_state=master_state)
    banks = {}
    device = torch.device('npu', rank)

    @contextmanager
    def activate(length, optimized=True):
        widths = (8, 16, 32, 64, 128)
        width = next(t for t in widths if length <= 8*t) if optimized else 8
        if width in banks:
            model._stage_graphs = banks[width]
        scope = contexts(model, device, optimized, tile=width)
        banks[width] = model._stage_graphs
        with scope:
            yield model
        del model._stage_graphs

    try:
        yield activate, names
    finally:
        for value in banks.values():
            model._stage_graphs = value
            release_stage(model)
        banks.clear()
        # Captured graphs contain references to projection parameters. Drop those
        # references before materializing the next stage.
        model.to_empty(device='meta')
        del model
        gc.collect()
        torch.npu.empty_cache()


def verify_inputs(trace, batch, index):
    import torch
    from gram11 import _hash, _sampler_rows
    tokens, raw, lengths = batch
    receipt = trace['normalization'][index]
    if list(raw.shape) != receipt['shape'] or lengths != receipt['lengths']:
        raise ValueError('Changed sampler payload')
    for lane, length in enumerate(lengths):
        item = trace['outcomes'][2*index + lane]
        if tokens[:length, lane, 0].tolist() != item['tokens']:
            raise ValueError('Changed response tokens')
    center = torch.empty_like(raw)
    for block, target in zip(raw.split(16), center.split(16), strict=True):
        result = block.double()
        target.copy_(result.div_(result.sum(-1, keepdim=True)))
    if _hash(center) != receipt['effective_sha256']:
        raise ValueError('Changed full-vocabulary center')
    center.raw_rows = raw
    _sampler_rows(center, lengths, receipt, trace['outcomes'][2*index:2*index+2])
    return center


def loss_terms(outputs, targets, lengths, center, advantages, arm, *, vectorized):
    import torch
    from objective import objective
    weights = torch.tensor(advantages, device=targets.device, dtype=torch.float32)
    mask = torch.arange(len(targets), device=targets.device)[:, None] < torch.tensor(lengths, device=targets.device)
    factors = mask * weights
    terms = []
    for output in outputs:
        start = len(terms)
        logits = output.transpose(0, 1).contiguous().float()
        stop = start + len(logits)
        if vectorized:
            q = center[start:stop] if arm == 'B' else None
            scores = objective(logits, targets[start:stop], q, arm)
            terms.extend((-(scores * factors[start:stop]).sum(-1)).unbind())
        else:
            for pos, row in enumerate(logits.unbind(), start):
                q = center[pos] if arm == 'B' else None
                score = objective(row, targets[pos], q, arm)
                terms.append(-(score * factors[pos]).sum())
    if len(terms) != len(targets):
        raise ValueError('Missing score')
    return terms


def forward_stage(activate, stage, device, batches, inputs, prefix):
    import torch
    boundaries = []
    records = []
    with torch.no_grad():
        for index, (ids, raw, lengths) in enumerate(batches):
            x = [tensor.to(device) for tensor in inputs[index]]
            targets = ids.to(device)
            with activate(len(ids)) as net:
                torch.npu.synchronize()
                start = perf_counter()
                values = pipeline_forward(net, stage, x, tile=8, prefix=prefix, ids=targets)
                torch.npu.synchronize()
                elapsed = perf_counter() - start
            if stage < 3:
                saved = [value.cpu() for value in values]
                records.append(dict(index=index, seconds=elapsed, hashes=[tensor_hash(y) for y in saved]))
                boundaries.append(saved)
            else:
                proof = parity(values, raw, lengths)
                if not proof['passed']:
                    raise ValueError(f'Changed training distribution at microbatch {index}: {proof}')
                records.append(dict(index=index, seconds=elapsed, parity=proof,
                                    hashes=[tensor_hash(y) for y in values]))
            del values, x
    return boundaries, records


def backward_batch(activate, names, stage, device, inputs, upstream, prefix, batch,
                   trace, index, arm, receipt, gradients, *, optimized):
    import torch
    from objective import time_intervals

    ids, _, lengths = batch
    lane = index % 4
    if len(ids) != max(lengths):
        raise ValueError('Invalid length mask')
    x = [value.to(device).requires_grad_(True) for value in inputs]
    targets = ids.to(device)
    center = None
    if stage == 3:
        normalized = verify_inputs(trace, batch, lane)
        if arm == 'B':
            center = normalized.detach().to(device)
        del normalized
    carry = []
    with activate(len(ids), optimized) as net:
        torch.npu.synchronize()
        start = perf_counter()
        outputs = pipeline_forward(net, stage, x, tile=8, prefix=prefix, ids=targets)
        torch.npu.synchronize()
        forward_s = perf_counter() - start
        if [tensor_hash(value) for value in outputs] != receipt['hashes']:
            raise ValueError(f'Changed rematerialized outputs at stage {stage} batch {index}')
        start = perf_counter()
        if stage == 3:
            factors = trace['advantages'][2*lane:2*lane+2]
            terms = loss_terms(outputs, targets, lengths, center, factors, arm, vectorized=optimized)
        for j, (begin, end) in enumerate(time_intervals(len(ids))):
            for item in x:
                item.grad = None
            if stage == 3:
                torch.stack(terms[begin:end]).sum().backward(retain_graph=end < len(ids))
            else:
                pairs = [(out, g.to(device)) for out, g in zip(outputs, upstream[j], strict=True)
                         if g is not None]
                if not pairs:
                    raise ValueError('Empty stage VJP')
                torch.autograd.backward([p[0] for p in pairs], [p[1] for p in pairs],
                                        retain_graph=end < len(ids))
                del pairs
            if stage:
                if x[0].grad is None:
                    raise ValueError('Missing prefill history')
                carry.append([None if value.grad is None else value.grad.detach().cpu() for value in x])
            for key, param in zip(names, net.parameters(), strict=True):
                if param.grad is None:
                    raise ValueError(f'Missing {key}')
                # Keep accumulated full-parameter gradients on the host. This
                # bounds NPU HBM while retaining FP32 accumulation semantics.
                value = param.grad.detach().float().cpu()
                if key in gradients:
                    gradients[key].add_(value)
                else:
                    gradients[key] = value
                param.grad = None
        torch.npu.synchronize()
        vjp_s = perf_counter() - start
    return carry, dict(index=index, stage=stage, forward_s=forward_s, vjp_s=vjp_s,
                       peak_bytes=torch.npu.max_memory_allocated())


def carry_hash(carry):
    return [[None if x is None else tensor_hash(x) for x in block] for block in carry]


def run_stage(rank, arm, stage, traces, batches, inputs, receipts, upstream, prefix, folder):
    """Do not regroup the FP32 sum. Every parameter sees the original microbatch and time order."""
    import torch
    from runtime11 import publish
    from recovery_gate import tensor_digest
    device = torch.device('npu', rank)
    active = [i for i in range(len(batches)) if any(traces[i//4]['advantages'])]
    if not active:
        raise ValueError('This engineering probe needs at least one mixed group')
    gradients, carry, rows = {}, {}, []
    with stage_model(stage, rank) as (activate, names):
        for index in active:
            args = (activate, names, stage, device, inputs[index], upstream.get(index), prefix,
                    batches[index], traces[index // 4], index, arm, receipts[index])
            torch.npu.reset_peak_memory_stats()
            if index == active[0]:
                baseline = {}
                values, reference = backward_batch(*args, baseline, optimized=False)
                reference.update(gradient=tensor_digest(baseline), carry=carry_hash(values))
                publish(folder/f'ref_{stage}.json', reference)
                del baseline, values
                torch.npu.empty_cache()
            torch.npu.reset_peak_memory_stats()
            values, row = backward_batch(*args, gradients, optimized=True)
            if index == active[0]:
                row.update(gradient=tensor_digest(gradients), carry=carry_hash(values))
                if row['gradient'] != reference['gradient'] or row['carry'] != reference['carry']:
                    publish(folder/f'drift_{stage}.json', row)
                    raise RuntimeError('Changed weighted gradient or stage cotangent')
            carry[index] = values
            rows.append(row)
            print('VJP', arm, stage, index, row['forward_s'], row['vjp_s'], row['peak_bytes'], flush=True)
        cpu_grads = {key: value.detach().cpu() for key, value in gradients.items()}
        gradients.clear()
        with activate(len(batches[active[0]][0])) as net:
            master = {key: torch.nn.Parameter(param.detach().cpu().float())
                      for key, param in zip(names, net.parameters(), strict=True)}
        if list(master) != list(cpu_grads):
            raise ValueError('Wrong gradient parameter order')
        report = dict(rows=rows, stage=stage, tensors=len(master), elements=sum(x.numel() for x in master.values()),
                      grad_sha256=tensor_digest(cpu_grads))
        publish(folder/f'back_{stage}.json', report)
    return master, cpu_grads, carry, report
