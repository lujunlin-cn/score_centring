"""One two-NPU 14B rehearsal. Two independent arms, four serial stages per arm."""
from concurrent.futures import ThreadPoolExecutor
import gc
import argparse
import math
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter
import traceback

from probe import ROOT, initialize
from sampler14 import check_files, model, draw14

STORE = Path('/root/work/filestorage/ckpt/exp003/engineering-opt2-20261215')
COUNT = 14_768_307_200


def store_for(name):
    from checkpoints import Checkpoints, digest, file_hash
    from policy_storage import Policy
    from runtime11 import SEEDS
    release = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.iterdir())
               if p.suffix in ('.py', '.json')}
    return Checkpoints(STORE, Policy.for_model('14B', name, SEEDS[0], digest(release), ranks=4, milestones=(1,)))


def rng_state(traces):
    import torch
    return {str(i): [torch.tensor(list(bytes.fromhex(s['end'])), dtype=torch.uint8)
                     for s in t['rng']['streams']] for i, t in enumerate(traces)}


def draw_all(folder, reference):
    import torch
    from accelerated_learner import _check_group
    from runtime11 import publish, read, release_sampler
    from train11 import _batch
    from gram11 import _sampler_rows

    torch.npu.set_device(0)
    sampler = model().requires_grad_(False).to('npu:0')
    traces, batches, records = [], [], []
    for i in range(8):
        start = perf_counter()
        trace, parts = draw14(sampler, i)
        sample_s = perf_counter() - start
        if i == 0 and trace != read(ROOT/'sample14a/trace.json'):
            raise ValueError('Different first draw')
        trace.update(position=i, step=1)
        publish(folder/f'group_{i}.json', trace)
        if reference and trace != read(ROOT/reference/f'group_{i}.json'):
            raise ValueError('Changed engineering rollout after restart')
        _check_group(parts, sampler.config.vocab_size)
        for j, (ids, center, lengths) in enumerate(parts):
            source = _sampler_rows(center, lengths, trace['normalization'][j], trace['outcomes'][2*j:2*j+2])
            # Share only original multinomial rows. Each arm independently verifies the
            # normalized FP32 image against the behavior receipt before backpropagation.
            batches.append((ids.detach().share_memory_(), source.detach().share_memory_(), lengths))
        traces.append(trace)
        records.append(dict(position=i, tokens=trace['valid_tokens'], rewards=trace['rewards'],
                            sample_s=sample_s, total_s=perf_counter()-start))
        print('SAMPLE', records[-1], flush=True)
        del parts, center, source
    release_sampler(sampler)
    del sampler
    gc.collect()
    torch.npu.empty_cache()
    stats = _batch(traces, 0)
    publish(folder/'draw.json', dict(rows=records, stats=stats))
    if not stats['mixed_groups']:
        raise RuntimeError('No nonzero reward contrast on this fixed engineering step')
    return traces, batches


def optimizer_for(master):
    import torch
    return torch.optim.SGD(master.values(), lr=0.01, momentum=0, weight_decay=0, foreach=False)


def receipts(master, optimizer):
    import torch
    from runtime11 import digest
    from recovery_gate import tensor_digest
    from hashlib import sha256
    if not all(v.dtype == torch.float32 and v.device.type == 'cpu' for v in master.values()):
        raise ValueError('Expected FP32 master weights on the host')
    table = sha256()
    for key, param in master.items():
        projected = param.detach().bfloat16().contiguous().view(torch.uint8).numpy()
        table.update(key.encode())
        table.update(memoryview(projected).cast('B'))
    return dict(master_sha256=tensor_digest(master), bf16_sha256=table.hexdigest(),
                optimizer_sha256=digest(optimizer.state_dict()))


def update(shards, stats):
    """Match full-model global clipping, then apply the original stateless SGD in named order."""
    import torch
    ordered = [param for index in range(4) for param in shards[index][0].values()]
    if len(ordered) != 443 or sum(p.numel() for p in ordered) != COUNT:
        raise ValueError('Missing 14B master parameters')
    for param in ordered:
        if param.grad is None:
            raise ValueError('Missing accumulated gradient')
        param.grad.div_(stats['valid_tokens'])
    norm = torch.nn.utils.clip_grad_norm_(ordered, 1., error_if_nonfinite=True).item()
    if norm <= 0:
        raise ValueError('Degenerate unscaled gradient')
    state = []
    delta = 0.
    changes = 0
    for index in range(4):
        master, optimizer = shards[index]
        before = {name: p.detach().clone() for name, p in master.items()}
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for name, p in master.items():
            initial = before.pop(name)
            delta += (p.detach() - initial).norm().item() ** 2
            changes += (p.detach().bfloat16() != initial.bfloat16()).sum().item()
        state.append(receipts(master, optimizer))
    if not math.isfinite(delta) or delta <= 0:
        raise ValueError('Invalid FP32 displacement')
    return dict(norm=norm, clipped=norm+1e-6 > 1., delta_l2=math.sqrt(delta), bf16_changes=changes,
                valid_tokens=stats['valid_tokens'], state=state, parameters=COUNT, tensors=len(ordered))


def worker(rank, folder, traces, batches, signature, peer):
    arm = 'AB'[rank]
    dest = folder/arm
    try:
        initialize(dest)
        import torch
        from learner_state import save_rank
        from runtime11 import digest, publish
        from stage14 import forward_stage, run_stage, stage_model
        from train11 import _batch
        from gram11 import _hash
        torch.set_num_threads(6)
        torch.npu.set_device(rank)
        device = torch.device('npu', rank)
        if (digest(traces) != signature or len(traces) != 8 or len(batches) != 32
                or any(t['prompt'] != traces[0]['prompt'] or i != t['position'] for i, t in enumerate(traces))):
            raise RuntimeError('Changed rollout at handoff')
        for i, (tokens, rows, lengths) in enumerate(batches):
            record = traces[i//4]['normalization'][i%4]
            if record['raw_sha256'] != _hash(rows) or record['lengths'] != lengths:
                raise RuntimeError('Changed sampling rows')
            for lane, length in enumerate(lengths):
                if tokens[:length, lane, 0].tolist() != traces[i//4]['outcomes'][2*(i%4)+lane]['tokens']:
                    raise RuntimeError('Different token trajectory')
        stats = _batch(traces, 0)
        prefix = torch.tensor([traces[0]['prompt']]*2, device=device)
        history = [[[] for _ in batches]]
        forward = []
        start = perf_counter()
        for index in range(4):
            with stage_model(index, rank) as (activate, _):
                values, records = forward_stage(activate, index, device, batches, history[-1], prefix)
            if index < 3:
                history.append(values)
            forward.append(records)
            publish(dest/f'forward_{index}.json', records)
            peer.send(('progress', ('forward', index)))
            print('FORWARD', arm, index, perf_counter()-start, flush=True)
        checks = [r['parity'] for r in forward[3]]
        if sum(r['checked'] for r in checks) != stats['valid_tokens']:
            raise RuntimeError('Missing probabilities')
        initial = dict(trace=signature, outputs=digest([[r['hashes'] for r in stage] for stage in forward]),
                       stats=stats, max_error=max(r['max_error'] for r in checks))
        peer.send(('initial', initial))
        if peer.recv() != 'backward':
            raise RuntimeError('Initial model mismatch')
        ready = perf_counter()
        shards, reports, carries = {}, {}, {}
        for index in reversed(range(4)):
            master, grads, carries, report = run_stage(rank, arm, index, traces, batches, history.pop(),
                                                       forward[index], carries, prefix, dest)
            for key, param in master.items():
                param.grad = grads.pop(key)
            shards[index] = master, optimizer_for(master)
            reports[index] = report
            peer.send(('progress', ('backward', index)))
            print('BACKWARD', arm, index, perf_counter()-ready, flush=True)
        del carries
        computed = perf_counter()
        result = update(shards, stats)
        result.update(arm=arm, trace=signature, forward_s=ready-start, backward_s=computed-ready,
                      update_s=perf_counter()-computed, grad_shards=[reports[i]['grad_sha256'] for i in range(4)])
        publish(dest/'update.json', result)
        print('UPDATED', arm, result['norm'], result['delta_l2'], result['update_s'], flush=True)
        peer.send(('updated', result))
        directory = peer.recv()
        rng = rng_state(traces)

        def write(index):
            return save_rank(directory, arm, index, *shards[index], rng_state=rng)

        with ThreadPoolExecutor(2) as pool:
            saved = sum(pool.map(write, range(4)))
        peer.send(('saved', saved))
    except BaseException:
        peer.send(('failure', traceback.format_exc()))
        raise
    finally:
        peer.close()


def gather(ports, expected):
    from multiprocessing.connection import wait
    waiting = dict(ports)
    results = {}
    while waiting:
        ready = wait(list(waiting.values()), timeout=3600)
        if not ready:
            raise TimeoutError(f'Missing {expected} from {list(waiting)}')
        for arm, port in list(waiting.items()):
            if port in ready:
                tag, value = port.recv()
                if tag == 'progress':
                    print('PROGRESS', arm, value, flush=True)
                    continue
                if tag != expected:
                    raise RuntimeError(f'Expected {expected} from {arm}, got {tag}: {value}')
                results[arm] = value
                del waiting[arm]
    return results


def run(name, folder, reference=None):
    from runtime11 import digest, publish, read
    check_files()
    store = store_for(name)
    start = perf_counter()
    traces, batches = draw_all(folder, reference)
    sampled = perf_counter()
    key = digest(traces)
    context = mp.get_context('spawn')
    children, ports = [], {}
    try:
        for rank, arm in enumerate('AB'):
            local, remote = context.Pipe()
            child = context.Process(target=worker, args=(rank, folder, traces, batches, key, remote))
            child.start()
            children.append(child)
            remote.close()
            ports[arm] = local
        proofs = gather(ports, 'initial')
        if proofs['A'] != proofs['B'] or proofs['A']['trace'] != key:
            raise RuntimeError('A/B forward or trajectory mismatch')
        publish(folder/'probabilities.json', proofs)
        if reference and proofs != read(ROOT/reference/'probabilities.json'):
            raise RuntimeError('Changed initial outputs after rerun')
        for pipe in ports.values():
            pipe.send('backward')
        updates = gather(ports, 'updated')
        if any(updates[a]['trace'] != key or updates[a]['arm'] != a for a in 'AB'):
            raise RuntimeError('Wrong A/B identity')
        computed = perf_counter()
        with store.stage(1, dict(step=1, groups=traces, updates=updates)) as pending:
            for pipe in ports.values():
                pipe.send(pending)
            if gather(ports, 'saved') != {'A': COUNT, 'B': COUNT}:
                raise ValueError('Incomplete shard save')
        finished = perf_counter()
        for child in children:
            child.join(180)
            if child.exitcode != 0:
                raise RuntimeError('Learner exit error')
        report = dict(proof=proofs['A'], updates=updates, checkpoint=str(store.folder(1)),
                      draw_s=sampled-start, compute_s=computed-sampled, save_s=finished-computed,
                      total_s=finished-start)
        publish(folder/'result.json', report)
        print('COMMITTED', report['total_s'], report['save_s'], key, flush=True)
    finally:
        for pipe in ports.values():
            pipe.close()
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('--reference')
    args = parser.parse_args()
    dest = ROOT/args.name
    initialize(dest)
    run(args.name, dest, args.reference)
