"""Restartable three-step Qwen3-1.7B engineering exercise on author_smoke only.

In a deployed bundle run rolling_six17.py LABEL --through 1, 2, then 3.
Reusing the same run ID resumes the last sealed pair for each seed. A fresh
deployment label may use --run-id to refer to the same engineering run.
"""
import argparse
from contextlib import contextmanager
import multiprocessing as mp
import re
import signal
import uuid

from checkpoints import Checkpoints, digest, publish, read, writer
from paired_step import ARMS, STORE, checked_draw, receive
from policy_storage import Policy
from probe import initialize, pair_slot, smoke
from resume17 import update, worker
from six17 import inventory, phase

STORAGE = STORE.with_name('engineering-rolling-17')
LAST = 3


def checkpoint_store(identity, slot):
    policy = Policy.for_model('1.7B', identity['run_id'], identity['seeds'][slot],
                              digest(identity), milestones=(LAST,))
    return Checkpoints(STORAGE, policy, hash_workers=2)


@contextmanager
def learners(folder, start, through, recovered):
    context = mp.get_context('spawn')
    jobs, ports = [], {}
    try:
        for arm in ARMS:
            port, peer = context.Pipe()
            job = context.Process(target=worker, args=(arm, peer, folder, start, through, recovered))
            job.start()
            peer.close()
            jobs.append(job)
            ports[arm] = port
        for arm, port in ports.items():
            if receive(port, 'ready') != arm:
                raise ValueError('Unexpected learner')
        yield ports
        for job in jobs:
            job.join(120)
            if job.exitcode != 0:
                raise RuntimeError('Incomplete learner exit')
    finally:
        for port in ports.values():
            port.close()
        for job in jobs:
            if job.is_alive():
                job.terminate()
            job.join(15)


def replay_previous(store, path, inputs):
    from train11 import _batch
    previous = read(path/'trace.json')
    last = int(path.name)
    streak = 0 if last == 1 else read(store.folder(last-1)/'trace.json')['stats']['empty_streak']
    groups = previous['groups']
    expected = list(range((last-1)*8, last*8))
    if ([g['position'] for g in groups] != expected or any(g['step'] != last for g in groups)
            or _batch(groups, streak) != previous['stats']):
        raise ValueError('Different committed schedule or statistics')
    # The sampler derives a fresh RNG stream per semantic key. The learner
    # workers verify every saved stream end and both projected model receipts.
    trace, parts, _, _ = checked_draw(inputs, expected[-1])
    del parts
    if trace != groups[-1]:
        raise ValueError('Restored behavior changed')
    return previous['stats']['empty_streak']


def run_seed(store, through, folder):
    from runtime11 import release_sampler
    recovered = store.recover()
    committed = int(recovered.name) if recovered else 0
    publish(folder/'start.json', dict(seed=store.policy.seed, committed=committed, through=through))
    if committed < through:
        with learners(folder, committed+1, through, recovered) as ports:
            inputs = smoke()
            try:
                if recovered:
                    streak = replay_previous(store, recovered, inputs)
                else:
                    # Warm the sampler's graph on its owning thread before prefetch.
                    checked_draw(inputs, 0)
                    streak = 0
                for current in range(committed+1, through+1):
                    streak = update(current, ports, inputs, folder, store, None, streak)
            finally:
                release_sampler(inputs[3])
    last = max(committed, through)
    seal = read(store.folder(last)/'seal.json')
    if seal != read(store.case/f'head_{last:06d}.json'):
        raise ValueError('Missing or inconsistent checkpoint witness')
    result = dict(seed=store.policy.seed, step=last, seal=seal)
    publish(folder/'result.json', result)
    return result


def run_pair(root, attempt, through):
    slot = pair_slot()
    folder = root/'attempts'/attempt/f'pair_{slot}'
    initialize(folder)
    import torch
    from runtime11 import SEEDS, pair_for
    torch.set_num_threads(6)
    identity = read(root/'identity.json')
    if (identity['run_id'] != root.name or identity['source'] != 'author_smoke'
            or identity['seeds'][slot] != SEEDS[slot] or identity['pairs'][slot] != pair_for(slot)):
        raise ValueError('Inconsistent seed binding')
    store = checkpoint_store(identity, slot)
    store.case.mkdir(exist_ok=True, parents=True)
    # A surviving pair from an interrupted controller must finish or exit before
    # the next attempt reads that seed's cursor. Checkpoint I/O locks STORAGE.
    with writer(store.case):
        run_seed(store, through, folder)


def controller(root, through):
    meta = inventory()
    meta.update(run_id=root.name, steps=LAST)
    # Physical IDs can change on reschedule. Logical pairs and execution inputs cannot.
    identity = {k: meta[k] for k in ('run_id', 'model', 'source', 'steps', 'seeds', 'pairs', 'release', 'scripts')}
    root.mkdir(exist_ok=True, parents=True)
    with writer(root):
        publish(root/'identity.json', identity)
        completion = root/'complete.json'
        if completion.exists():
            rows = read(completion)['pairs']
            for slot, (row, seed) in enumerate(zip(rows, identity['seeds'], strict=True)):
                store = checkpoint_store(identity, slot)
                if (store.recover() != store.folder(LAST)
                        or row != dict(seed=seed, step=LAST, seal=read(store.folder(LAST)/'seal.json'))):
                    raise ValueError('Changed completed checkpoint')
            print('ALREADY_COMPLETE', root, flush=True)
            return
        attempt = root/'attempts'/uuid.uuid4().hex
        attempt.mkdir(parents=True)
        publish(attempt/'run_manifest.json', dict(meta, through=through))
        command = ('rolling_six17.py', root.name, '--child', attempt.name, '--through', str(through))
        seconds = phase(attempt, 'update', identity['pairs'], [command] * len(identity['pairs']))
        rows = [read(attempt/f'pair_{i}'/'result.json') for i in range(len(identity['seeds']))]
        for row, seed in zip(rows, identity['seeds'], strict=True):
            if row['seed'] != seed or not through <= row['step'] <= LAST:
                raise ValueError('Incomplete seed progress')
        publish(attempt/'result.json', dict(pairs=rows, seconds=seconds))
        if all(row['step'] == LAST for row in rows):
            publish(completion, dict(pairs=rows, attempt=attempt.name))
        print('VERIFIED', attempt, rows, flush=True)


def interrupted(signum, frame):
    raise InterruptedError(f'Controller received signal {signum}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label')
    parser.add_argument('--run-id')
    parser.add_argument('--through', type=int, choices=range(1, LAST+1), default=LAST)
    parser.add_argument('--child')
    options = parser.parse_args()
    run_id = options.run_id or options.label
    if not re.fullmatch('[a-z][a-z0-9-]{1,39}', run_id):
        parser.error('Invalid engineering run ID')
    directory = STORAGE/'1.7B'/run_id
    if options.child:
        if not re.fullmatch('[0-9a-f]{32}', options.child):
            parser.error('Invalid attempt')
        run_pair(directory, options.child, options.through)
    else:
        signal.signal(signal.SIGTERM, interrupted)
        controller(directory, options.through)
