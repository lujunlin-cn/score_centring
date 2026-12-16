"""Exact four-stage VJP over actual Qwen3-14B behavior, with CPU handoff on two NPUs.

Each stage is materialized only while active. The forward saves BF16 boundaries.
The reverse sweep reconstructs the stage, verifies its output, and passes eight
independent BF16 cotangents across the same boundaries, one per loss interval.
"""
import gc
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

from layer14 import build, contexts, release_stage
from probe import ROOT, initialize
from sampler14 import check_files, draw14, model


def tensor_hash(value):
    import torch
    buf = value.detach().cpu().contiguous().view(torch.uint8).numpy()
    return sha256(memoryview(buf).cast('B')).hexdigest()


def draw_source():
    import torch
    from runtime11 import read, release_sampler
    torch.npu.set_device(0)
    sampler = model().requires_grad_(False).to('npu:0')
    trace, parts = draw14(sampler)
    if trace != read(ROOT/'sample14a/trace.json'):
        raise RuntimeError('Different engineering trace')
    ids, q, lengths = parts[0]
    raw = q.raw_rows
    release_sampler(sampler)
    prefix = torch.tensor([trace['prompt']]*2)
    return prefix, ids, raw, q, lengths


def pipeline_forward(m, stage, inputs, *, tile, prefix, ids):
    from block_replay import tiles
    import torch
    past = None
    results = []
    for begin, end in [(0,1), *tiles(len(ids), tile)]:
        if stage:
            x = inputs[len(results)]
            kwargs = dict(inputs_embeds=x)
        else:
            value = prefix if begin == 0 else ids[begin-1:end-1, :, 0].T.contiguous()
            kwargs = dict(input_ids=value)
        out = m(**kwargs, past_key_values=past, use_cache=True,
                logits_to_keep=1 if stage==3 and begin==0 else 0)
        past = out.past_key_values
        results.append(out.logits)
    if any(t.dtype!=torch.bfloat16 for t in results):
        raise ValueError('Changed BF16 boundary')
    return results


def parity(logits, raw, lengths):
    from policy import probabilities
    import torch
    active = torch.arange(len(raw))[:,None]<torch.tensor(lengths)
    maximum = 0.
    seen = 0
    with torch.no_grad():
        t = 0
        for chunk in logits:
            for group in chunk.transpose(0,1).split(16):
                dist = torch.stack([probabilities(x.contiguous().float()) for x in group]).cpu()
                valid = active[t:t+len(dist)]
                delta = (dist[valid]-raw[t:t+len(dist)][valid]).abs().max().item()
                if not delta >= 0:
                    raise ValueError('Nonfinite replay')
                maximum = max(maximum, delta)
                seen += int(valid.sum())
                t += len(dist)
    if t != len(raw) or seen != sum(lengths):
        raise ValueError('Lost positions')
    return dict(checked=seen, max_error=maximum, passed=maximum<=2e-6)


def sweep(folder, prefix, ids, raw, lengths, *, tile):
    import torch
    from runtime11 import publish
    boundaries = [[]]
    forward = []
    for i in range(4):
        rank = i % 2
        torch.npu.set_device(rank)
        device = torch.device('npu',rank)
        m, names = build(i,rank)
        x = [u.to(device) for u in boundaries[-1]]
        with contexts(m, device, True, tile=graph_tile(len(ids))), torch.no_grad():
            torch.npu.synchronize()
            t = perf_counter()
            values = pipeline_forward(m,i,x,tile=tile,prefix=prefix.to(device),ids=ids.to(device))
            torch.npu.synchronize()
            row = dict(stage=i,seconds=perf_counter()-t, shapes=[list(z.shape) for z in values],
                       hashes=[tensor_hash(z) for z in values])
            if i < 3:
                boundaries.append([z.cpu() for z in values])
        print('FORWARD', i, row['seconds'], flush=True)
        if i==3:
            row['parity'] = parity(values, raw, lengths)
        forward.append(row)
        publish(folder/f'forward_{i}.json', row)
        release_stage(m)
        del m,x,values
        gc.collect()
        torch.npu.empty_cache()
    return boundaries,forward


def graph_tile(length):
    return max(8, (length+31)//32*4)


def reverse(folder, prefix, ids, q, lengths, boundaries, forward, *, tile, arm, fast):
    import torch
    from runtime11 import publish
    from recovery_gate import tensor_digest
    from objective import objective,time_intervals
    intervals = time_intervals(lengths[0])
    if lengths[0]!=len(ids):
        raise ValueError('The first lane must span this probe')
    upstream = None
    reports = []
    for i in reversed(range(4)):
        rank = i%2
        torch.npu.set_device(rank)
        device = torch.device('npu',rank)
        m,names = build(i,rank)
        x = [t.to(device).requires_grad_(True) for t in boundaries[i]]
        targets = ids.to(device)
        behavior = q.to(device) if i==3 and arm=='B' else None
        torch.npu.reset_peak_memory_stats()
        with contexts(m,device,fast,tile=graph_tile(len(ids)) if fast else 128):
            torch.npu.synchronize()
            t = perf_counter()
            values = pipeline_forward(m,i,x,tile=tile,prefix=prefix.to(device),ids=targets)
            torch.npu.synchronize()
            runtime = perf_counter()-t
            if [tensor_hash(tensor) for tensor in values]!=forward[i]['hashes']:
                raise ValueError(f'Rematerialized stage differs: {i}')
            grad = {}
            down = []
            terms = []
            if i==3:
                for z in values:
                    start = len(terms)
                    logits = z.transpose(0,1).contiguous().float()
                    for tpos,logit in enumerate(logits.unbind(),start):
                        center = behavior[tpos] if behavior is not None else None
                        terms.append(objective(logit,targets[tpos],center,arm)[0])
            torch.npu.synchronize()
            t = perf_counter()
            for j,(begin,end) in enumerate(intervals):
                m.zero_grad(set_to_none=True)
                for value in x:
                    value.grad = None
                if i==3:
                    torch.stack(terms[begin:end]).sum().backward(retain_graph=end<len(ids))
                else:
                    selected = [(z,g.to(device)) for z,g in zip(values,upstream[j],strict=True) if g is not None]
                    torch.autograd.backward([z for z,_ in selected], [g for _,g in selected],
                                            retain_graph=end<len(ids))
                    del selected
                if i>0:
                    carry = [None if a.grad is None else a.grad.detach().cpu() for a in x]
                    if carry[0] is None:
                        raise ValueError('Detached causal history')
                    down.append(carry)
                for key,p in zip(names,m.parameters(),strict=True):
                    if p.grad is None:
                        raise ValueError(f'Missing {key}')
                    if key not in grad:
                        grad[key] = p.grad.detach().float()
                    else:
                        grad[key].add_(p.grad)
                    p.grad = None
            torch.npu.synchronize()
            vjp = perf_counter()-t
            peak = torch.npu.max_memory_allocated()
        norm = torch.stack([g.norm() for g in grad.values()]).cpu().double().norm()
        if not torch.isfinite(norm) or norm.item()<=0:
            raise RuntimeError('Stage gradient not finite or zero')
        report = dict(stage=i,arm=arm,fast=fast,forward_s=runtime,vjp_s=vjp,peak_bytes=peak,
                      gradient=tensor_digest(grad),tensors=len(grad),parameters=sum(g.numel() for g in grad.values()),
                      grad_norm=norm.item(),cotangents=[[None if v is None else tensor_hash(v) for v in r]
                                                      for r in down])
        publish(folder/f'backward_{arm}_{int(fast)}_{i}.json',report)
        print('REVERSE',i,arm,fast,runtime,vjp,peak,norm.item(),flush=True)
        reports.append(report)
        upstream = down
        release_stage(m)
        del m,grad,terms,values,x
        gc.collect()
        torch.npu.empty_cache()
    if sum(r['parameters'] for r in reports)!=14768307200 or sum(r['tensors'] for r in reports)!=443:
        raise RuntimeError('Incomplete full score')
    return reports


def main(folder, tile):
    import torch
    from runtime11 import publish
    check_files()
    prefix,ids,raw,q,lengths=draw_source()
    gc.collect()
    torch.npu.empty_cache()
    print('DRAW',lengths,flush=True)
    boundaries,forward=sweep(folder,prefix,ids,raw,lengths,tile=tile)
    check=forward[-1]['parity']
    print('PARITY',check,flush=True)
    if not check['passed']:
        raise RuntimeError('14B teacher-forced probabilities differ')
    stats={}
    for arm in ('A','B'):
        baseline=reverse(folder,prefix,ids,q,lengths,boundaries,forward,tile=tile,arm=arm,fast=False)
        fast=reverse(folder,prefix,ids,q,lengths,boundaries,forward,tile=tile,arm=arm,fast=True)
        for a,b in zip(baseline,fast,strict=True):
            if any(a[k]!=b[k] for k in ('stage','gradient','grad_norm','cotangents','tensors','parameters')):
                raise ValueError('Changed full VJP')
        stats[arm]=dict(reference_s=sum(v['forward_s']+v['vjp_s'] for v in baseline),
                        optimized_s=sum(v['forward_s']+v['vjp_s'] for v in fast))
    publish(folder/'done.json',dict(lengths=lengths, parity=check, times=stats))
    print('VERIFIED',stats,flush=True)


if __name__ == '__main__':
    folder=ROOT/sys.argv[1]
    initialize(folder)
    main(folder,int(sys.argv[2]))
