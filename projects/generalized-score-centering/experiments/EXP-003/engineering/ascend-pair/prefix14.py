"""Check short two-lane VJPs against independent prefix rebuilds on two 910B2s."""
from contextlib import ExitStack
import gc
import math
import sys
from time import perf_counter

from chain14 import draw_source, pipeline_forward
from layer14 import build, contexts, release_stage
from probe import ROOT, initialize
from sampler14 import check_files


def transfer(value, rank):
    """Keep autograd connected across the real stage boundary."""
    if value.device.index == rank:
        return value
    return value.cpu().to(f'npu:{rank}')


def rebuild(stages, prefix, ids, end):
    """Each position has its own new, eager KV history. No custom VJP is invoked."""
    import torch
    history = [None] * 4
    for pos in range(end+1):
        for index, net in enumerate(stages):
            rank = index // 2
            torch.npu.set_device(rank)
            if index == 0:
                inputs = dict(input_ids=prefix if pos == 0 else ids[pos-1])
            else:
                inputs = dict(inputs_embeds=transfer(hidden, rank))
            output = net(**inputs, past_key_values=history[index], use_cache=True,
                         logits_to_keep=1 if index == 3 else 0)
            hidden = output.logits
            history[index] = output.past_key_values
    return hidden[:, -1].float()


def accumulate(grads, params, names, result):
    import torch
    with torch.no_grad():
        for name, grad, param in zip(names, grads, params, strict=True):
            if grad is None or grad.shape != param.shape or grad.dtype != torch.bfloat16:
                raise ValueError('Incomplete BF16 prefix gradient')
            host = grad.detach().cpu()
            if name in result:
                result[name].add_(host)
            else:
                result[name] = host.float()


def independent(stages, params, names, prefix, ids, q, factors, arm):
    import torch
    result = {}
    for end in range(len(ids)):
        z = rebuild(stages, prefix, ids, end)
        logs = z.log_softmax(-1)
        score = logs.gather(-1, ids[end].to('npu:1')).squeeze(-1)
        if arm == 'B':
            score = score - (q[end].detach() * logs).sum(-1)
        loss = -(score * factors[end]).sum()
        block = torch.autograd.grad(loss, params)
        accumulate(block, params, names, result)
        del block, loss, score, logs, z
    return result


def candidate(stages, params, names, prefix, ids, q, factors, arm):
    import torch
    from objective import objective, time_intervals
    result = {}
    with ExitStack() as stack:
        values = []
        for index, net in enumerate(stages):
            rank = index // 2
            torch.npu.set_device(rank)
            device = torch.device(f'npu:{rank}')
            stack.enter_context(contexts(net, device, True, tile=8))
            inputs = [transfer(tensor, rank) for tensor in values]
            values = pipeline_forward(net, index, inputs, tile=128, prefix=prefix.to(device), ids=ids.to(device))
        scores = []
        for part in values:
            begin = len(scores)
            z = part.transpose(0, 1).contiguous().float()
            end = begin + len(z)
            center = q[begin:end] if arm == 'B' else None
            score = objective(z, ids[begin:end].to(device), center, arm)
            scores.extend((-(score * factors[begin:end]).sum(-1)).unbind())
        if len(scores) != len(ids):
            raise ValueError('Incomplete prefix loss')
        for begin, end in time_intervals(len(scores)):
            loss = torch.stack(scores[begin:end]).sum()
            block = torch.autograd.grad(loss, params, retain_graph=end < len(scores))
            accumulate(block, params, names, result)
            del block
    return result


def compare(actual, reference):
    if (list(actual) != list(reference) or len(actual) != 443
            or sum(v.numel() for v in actual.values()) != 14_768_307_200):
        raise ValueError('Parameter layout mismatch')
    norms = []
    for name, value in actual.items():
        expected = reference[name]
        norms.append([value.norm().item(), expected.norm().item(), (value - expected).norm().item()])
    a, b, d = [math.sqrt(math.fsum(x*x for x in row)) for row in zip(*norms)]
    if min(a, b) <= 0 or not all(math.isfinite(x) for x in (a, b, d)):
        raise ValueError('Nonfinite or degenerate prefix result')
    return dict(norm=a, reference_norm=b, delta_l2=d, rel_l2=d/b, tensors=len(actual),
                elements=sum(v.numel() for v in actual.values()))


def run(folder):
    import torch
    from runtime11 import publish
    torch.set_num_threads(6)
    check_files()
    prefix, ids, _, q, _ = draw_source()
    gc.collect()
    torch.npu.empty_cache()
    prefix, ids = prefix.to('npu:0'), ids[:8].to('npu:0')
    center = q[:8].to('npu:1')
    stages, names = [], []
    for index in range(4):
        torch.npu.set_device(index//2)
        net, keys = build(index, index//2)
        stages.append(net)
        names.extend(keys)
    params = tuple(p for net in stages for p in net.parameters())
    if len(set(names)) != 443 or len(params) != 443:
        raise ValueError('Expected 443 unique parameters')
    reports = []
    for length in (3, 8):
        for arm in ('A', 'B'):
            factors = torch.tensor([[1., -1.]] * length, device='npu:1')
            args = (stages, params, names, prefix, ids[:length], center[:length], factors, arm)
            start = perf_counter()
            reference = independent(*args)
            ready = perf_counter()
            print('REFERENCE', length, arm, ready-start, flush=True)
            actual = candidate(*args)
            elapsed = perf_counter() - ready
            proof = compare(actual, reference)
            proof.update(length=length, arm=arm, independent_s=ready-start, candidate_s=elapsed)
            publish(folder/f'prefix_{length}_{arm}.json', proof)
            print('CHECK', proof, flush=True)
            if proof['rel_l2'] > 0.015625:
                raise RuntimeError('Independent prefix gate failed')
            reports.append(proof)
            del actual, reference
    for net in stages:
        release_stage(net)
    publish(folder/'done.json', dict(rows=reports, tolerance=0.015625))


if __name__ == '__main__':
    if len(sys.argv) == 3:
        from check_series import wait_for
        wait_for(sys.argv[2])
    folder = ROOT/sys.argv[1]
    initialize(folder)
    run(folder)
