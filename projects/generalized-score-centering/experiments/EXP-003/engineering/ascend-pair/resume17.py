"""Two real updates on author_smoke, uninterrupted versus a fresh-interpreter restart."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import multiprocessing as mp
from pathlib import Path
import sys
from time import perf_counter
import traceback

from paired_step import ARMS, PARAMS, STORE, checked_draw, consume, learner_for, receive, save, step
from probe import ROOT, initialize, sample_group, smoke


def store_for(name):
    from checkpoints import Checkpoints, digest, file_hash
    from policy_storage import Policy
    from runtime11 import SEEDS
    files = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    return Checkpoints(STORE, Policy.for_model('1.7B', name, SEEDS[0], digest(files), milestones=(2,)),
                       hash_workers=2)


def resume(learner, arm, path):
    from checkpoints import read
    from learner_state import load_rank
    from train11 import _model_receipt
    payload = read(path/'trace.json')
    rng = load_rank(path, arm, 0, learner.master, learner.optimizer)
    learner.project()
    if _model_receipt(learner) != payload['updates'][arm]['update']['state']:
        raise RuntimeError('Lost committed parameters or optimizer')
    if len(payload['groups']) != 8 or len(rng) != 8:
        raise RuntimeError('Partial RNG state')
    for i, trace in enumerate(payload['groups']):
        for actual, record in zip(rng[str(i)], trace['rng']['streams'], strict=True):
            if actual.numpy().tobytes().hex() != record['end']:
                raise RuntimeError('Changed RNG state')
    return payload['stats']['empty_streak']


def worker(arm, peer, folder, start, end, recovered):
    try:
        initialize(folder/arm)
        import torch
        from fast_learner import prepare_buckets, release_buckets
        from train11 import _batch
        torch.set_num_threads(6)
        learner = learner_for(arm)
        streak = 0 if recovered is None else resume(learner, arm, recovered)
        prepare_buckets(learner.model)
        peer.send(('ready', arm))
        for current in range(start, end+1):
            gradients, traces = {}, []
            for position in range((current-1)*8, current*8):
                trace, parts, key = peer.recv()
                if trace['position'] != position or trace['step'] != current:
                    raise ValueError('Different group or update order')
                info = consume(learner, arm, trace, parts, key, gradients, optimized=True)
                traces.append(trace)
                del parts
                peer.send(('group', info))
            if peer.recv() != 'update':
                raise RuntimeError('Unexpected update command')
            updated = step(learner, arm, gradients, traces, streak)
            gradients.clear()
            streak = _batch(traces, streak)['empty_streak']
            peer.send(('updated', updated))
            folder = peer.recv()
            peer.send(('saved', save(learner, arm, folder, traces)))
        release_buckets(learner.model)
    except BaseException:
        peer.send(('failure', traceback.format_exc()))
        raise
    finally:
        peer.close()


def send_group(ports, trace, key, parts):
    shared = [(ids.contiguous().share_memory_(), q.detach().share_memory_(), lengths)
              for ids, q, lengths in parts]
    for port in ports.values():
        port.send((trace, shared, key))
    values = {arm: receive(port, 'group') for arm, port in ports.items()}
    if any(info['trace_sha256'] != key or info['position'] != trace['position'] for info in values.values()):
        raise ValueError('Different behavior')
    return values


def update(current, ports, inputs, folder, store, previous, streak):
    from runtime11 import publish, digest
    from single_training import prefetched
    from train11 import _batch
    traces, rows = [], []
    start = perf_counter()
    with ThreadPoolExecutor(1) as pool:
        def draw(i):
            return checked_draw(inputs, i)

        with closing(prefetched(draw, (current-1)*8, current*8, pool, depth=2)) as stream:
            for position, (trace, parts, draw_s, key), wait_s in stream:
                if previous is not None and previous['keys'][position % 8] != key:
                    raise ValueError('Resumed sampler changed')
                begin = perf_counter()
                publish(folder/f'group_{position}.json', trace)
                values = send_group(ports, trace, key, parts)
                del parts
                traces.append(trace)
                rows.append(dict(position=position, wait_s=wait_s, draw_s=draw_s,
                                 seconds=perf_counter()-begin, arms=values, tokens=trace['valid_tokens']))
                print('GROUP', current, position, rows[-1]['seconds'], flush=True)
    end = perf_counter()
    stats = _batch(traces, streak)
    for port in ports.values():
        port.send('update')
    updates = {arm: receive(port, 'updated') for arm, port in ports.items()}
    computed = perf_counter()
    if previous and (previous['stats'] != stats or any(
            updates[a][k] != previous['updates'][a][k] for a in ARMS for k in ('grad_sha256', 'update'))):
        publish(folder/'mismatch.json', dict(updates=updates, stats=stats))
        raise ValueError('Changed full gradient or update')
    with store.stage(current, dict(step=current, groups=traces, stats=stats, updates=updates)) as stage:
        for port in ports.values():
            port.send(stage)
        if [receive(port, 'saved') for port in ports.values()] != [PARAMS, PARAMS]:
            raise ValueError('Lost paired parameters')
    done = perf_counter()
    record = dict(step=current, keys=[digest(t) for t in traces], timing=rows, stats=stats, updates=updates,
                  forward_backward_s=end-start, update_s=computed-end, save_s=done-computed, total_s=done-start,
                  checkpoint=str(store.folder(current)))
    publish(folder/f'step_{current}.json', record)
    print('COMMITTED', current, stats, record['total_s'], flush=True)
    return stats['empty_streak']


def run(name, folder, end, reference):
    import torch
    from runtime11 import read, publish, release_sampler
    from train11 import _batch
    torch.set_num_threads(6)
    launch = perf_counter()
    store = store_for(name)
    recovered = store.recover()
    start = 1 if recovered is None else int(recovered.name)+1
    if not 1 <= start <= end <= 2:
        raise ValueError('Unexpected committed step')
    streak = 0
    if recovered:
        saved = read(recovered/'trace.json')
        reference_row = read(ROOT/reference/'step_1.json')
        if saved['stats'] != _batch(saved['groups'], 0) or saved['stats'] != reference_row['stats']:
            raise ValueError('Restored statistics differ')
        streak = saved['stats']['empty_streak']
    context = mp.get_context('spawn')
    ports, jobs = {}, []
    try:
        for arm in ARMS:
            port, peer = context.Pipe()
            job = context.Process(target=worker, args=(arm, peer, folder, start, end, recovered))
            job.start()
            peer.close()
            jobs.append(job)
            ports[arm] = port
        inputs = smoke()
        for arm, port in ports.items():
            if receive(port, 'ready') != arm:
                raise ValueError('Unexpected learner')
        warm, parts = sample_group(inputs)
        if warm != read(ROOT/'baseline01/trace.json'):
            raise ValueError('Changed engineering inputs')
        del parts
        # The random stream is derived afresh per group, with no mutable cross-step cursor.
        # A restored run additionally reproduces the last committed group before step two.
        if recovered:
            last, parts, _, key = checked_draw(inputs, 7)
            if last != saved['groups'][-1] or key != reference_row['keys'][-1]:
                raise ValueError('Replayed group mismatch')
            del parts
        publish(folder/'startup.json', dict(name=name, start=start, end=end, loaded=recovered is not None,
                                            startup_s=perf_counter()-launch))
        for current in range(start, end+1):
            expected = None
            if reference:
                expected = read(ROOT/reference/f'step_{current}.json')
            elif current == 1:
                expected = read(ROOT/'step01ref/result.json')
            streak = update(current, ports, inputs, folder, store, expected, streak)
        release_sampler(inputs[3])
        for job in jobs:
            job.join(120)
            if job.exitcode != 0:
                raise RuntimeError('Unclean learner exit')
        publish(folder/'done.json', dict(start=start, end=end, reference=reference, run=name))
    finally:
        for port in ports.values():
            port.close()
        for job in jobs:
            if job.is_alive():
                job.terminate()
            job.join(15)


if __name__ == '__main__':
    out = ROOT/sys.argv[1]
    initialize(out)
    run(sys.argv[2], out, int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
