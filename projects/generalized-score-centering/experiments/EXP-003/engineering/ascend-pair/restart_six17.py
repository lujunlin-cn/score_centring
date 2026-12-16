"""Compare uninterrupted updates 1–2 with the archived six17a update 1 and a resumed update 2.

The six17a checkpoints are read-only. Persist the new trajectories and full-state
hashes, keeping both trajectories of parameters in memory only during computation.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import time
import traceback

from paired_step import ARMS, STORE, checked_draw, consume, learner_for, receive, step
from probe import ROOT, initialize, pair_slot, smoke
from resume17 import send_group
from six17 import inventory, phase


SOURCE = 'six17a'
SOURCE_SHA = 'b57c56f2ba53aca844b6aed283db0349aff015bed243c2b407c740cae7ec0b93'
MANIFEST_SHA = 'dbd0ca263c8c9b8b93922217a1dad2af7ce92cf3f94dc4adfa5392a64bc5d71d'


def original():
    manifest = (ROOT/SOURCE/'run_manifest.json').read_bytes()
    result = (ROOT/SOURCE/'result.json').read_bytes()
    if sha256(result).hexdigest() != SOURCE_SHA or sha256(manifest).hexdigest() != MANIFEST_SHA:
        raise ValueError('Different first-step evidence')
    return json.loads(manifest), json.loads(result)['pairs']


def load_checkpoint(meta, row):
    from checkpoints import Checkpoints, digest, read
    from policy_storage import Policy
    from train11 import _batch

    policy = Policy.for_model('1.7B', row['run'], row['seed'], digest(meta['scripts']), milestones=(1,))
    store = Checkpoints(STORE.with_name('engineering-six-20261216'), policy, hash_workers=2)
    if str(store.folder(1)) != row['checkpoint']:
        raise ValueError('Wrong source checkpoint')
    # recover() also repairs pending writes. Here the existing history must already be sealed.
    head, = store._history(repair=False)
    if digest(head) != row['restore']['seal']:
        raise ValueError('Wrong original checkpoint seal')
    path = store._check_weights(head)
    payload = read(path/'trace.json')
    if (payload['step'] != 1 or len(payload['groups']) != 8 or payload['updates'] != row['updates']
            or _batch(payload['groups'], 0) != row['stats']):
        raise ValueError('Inconsistent step-one payload')
    return path, payload


def restore(learner, arm, path):
    from learner_state import load_rank
    from runtime11 import read, digest
    from train11 import _model_receipt

    payload = read(path/'trace.json')
    rng = load_rank(path, arm, 0, learner.master, learner.optimizer)
    learner.project()
    state = _model_receipt(learner)
    if state != payload['updates'][arm]['update']['state']:
        raise ValueError('Different projected, FP32 or optimizer state')
    actual = [[stream.numpy().tobytes().hex() for stream in rng[str(i)]] for i in range(8)]
    expected = [[stream['end'] for stream in trace['rng']['streams']] for trace in payload['groups']]
    if len(rng) != 8 or actual != expected:
        raise ValueError('Different committed RNG states')
    return dict(state=state, rng_ends_sha256=digest(actual))


def learner_worker(arm, channel, folder, checkpoint, streak):
    try:
        initialize(folder/arm)
        import torch
        from fast_learner import prepare_buckets, release_buckets
        from train11 import _batch
        torch.set_num_threads(6)
        learner = learner_for(arm)
        restored = restore(learner, arm, checkpoint) if checkpoint else None
        prepare_buckets(learner.model)
        channel.send(('ready', dict(arm=arm, restored=restored)))
        for current in range(2 if checkpoint else 1, 3):
            gradients, traces = {}, []
            for position in range(8*(current-1), 8*current):
                trace, parts, key = channel.recv()
                if trace['position'] != position or trace['step'] != current:
                    raise ValueError('Out-of-order step or group')
                info = consume(learner, arm, trace, parts, key, gradients, optimized=True)
                del parts
                traces.append(trace)
                channel.send(('group', info))
            if channel.recv() != 'update':
                raise ValueError('Unexpected command')
            result = step(learner, arm, gradients, traces, streak)
            gradients.clear()
            streak = _batch(traces, streak)['empty_streak']
            channel.send(('updated', result))
        release_buckets(learner.model)
    except BaseException:
        channel.send(('failure', traceback.format_exc()))
        raise
    finally:
        channel.close()


def fingerprint(traces, updates, stats):
    from runtime11 import digest
    if not stats['mixed_groups'] or len(traces) != 8 or len({t['semantic_id'] for t in traces}) != 8:
        raise ValueError('Expected eight independent groups with a learning signal')
    return dict(trace_sha256=digest(traces), rng_sha256=digest([t['rng'] for t in traces]),
                normalization_sha256=digest([t['normalization'] for t in traces]), stats=stats,
                arms={a: dict(grad_sha256=updates[a]['grad_sha256'], update=updates[a]['update'])
                      for a in ARMS})


def advance(folder, inputs, channels, current, streak, expected):
    from runtime11 import publish
    from single_training import prefetched
    from train11 import _batch
    traces, timings = [], []
    started = time.monotonic()
    with ThreadPoolExecutor(1) as pool:
        jobs = prefetched(lambda i: checked_draw(inputs, i), 8*(current-1), 8*current, pool, depth=2)
        with closing(jobs) as stream:
            for position, (trace, parts, draw_s, key), wait_s in stream:
                publish(folder/f'group_{position}.json', trace)
                if expected is not None and trace != expected[position % 8]:
                    raise ValueError(f'Changed behavior, q, RNG, reward or advantage at {position}')
                values = send_group(channels, trace, key, parts)
                del parts
                traces.append(trace)
                timings.append(dict(position=position, arms=values, draw_s=draw_s, wait_s=wait_s))
                print('GROUP', current, position, trace['valid_tokens'], flush=True)
    stats = _batch(traces, streak)
    for port in channels.values():
        port.send('update')
    updates = {a: receive(port, 'updated') for a, port in channels.items()}
    elapsed = time.monotonic() - started
    publish(folder/f'updates_{current}.json', dict(updates=updates, stats=stats, timing=timings, seconds=elapsed))
    signature = fingerprint(traces, updates, stats)
    publish(folder/f'step_{current}.json', signature)
    print('UPDATE', current, stats, elapsed, flush=True)
    return signature


def run_pair(root, mode):
    slot = pair_slot()
    folder = root/f'{mode}_{slot}'
    initialize(folder)
    import torch
    from runtime11 import SEEDS, publish, read, release_sampler
    torch.set_num_threads(6)
    meta, pairs = original()
    row = pairs[slot]
    if row['seed'] != SEEDS[slot] or row['pair'] != os.environ['ASCEND_RT_VISIBLE_DEVICES']:
        raise ValueError('Wrong seed or pair')
    path, payload = load_checkpoint(meta, row)
    reference = root/f'continuous_{slot}'
    first = fingerprint(payload['groups'], payload['updates'], row['stats'])
    resumed = mode == 'restarted'
    if resumed and first != read(reference/'step_1.json'):
        raise ValueError('Recomputed first step differs from archived checkpoint')
    streak = row['stats']['empty_streak'] if resumed else 0
    context = mp.get_context('spawn')
    channels, jobs = {}, []
    try:
        for arm in ARMS:
            port, child = context.Pipe()
            job = context.Process(target=learner_worker,
                                  args=(arm, child, folder, path if resumed else None, streak))
            job.start()
            child.close()
            channels[arm] = port
            jobs.append(job)
        inputs = smoke()
        ready = {a: receive(port, 'ready') for a, port in channels.items()}
        for arm, info in ready.items():
            if info['arm'] != arm or (info['restored'] is not None) != resumed:
                raise ValueError('Wrong learner or recovery mode')
        publish(folder/'ready.json', dict(seed=row['seed'], pair=row['pair'], mode=mode,
                                          seal=row['restore']['seal'], learners=ready))
        # runtime11.draw derives a fresh stream per semantic key. Reproduce the
        # last committed group on restart, then begin with new group number 8.
        warm_index = 7 if resumed else 0
        warm, parts, _, _ = checked_draw(inputs, warm_index)
        if warm != payload['groups'][warm_index]:
            raise ValueError('First-step replay changed')
        del parts
        if not resumed:
            actual = advance(folder, inputs, channels, 1, 0, payload['groups'])
            if actual != first:
                raise ValueError('First full gradient or paired update changed')
            streak = actual['stats']['empty_streak']
        expected = [read(reference/f'group_{i}.json') for i in range(8, 16)] if resumed else None
        actual = advance(folder, inputs, channels, 2, streak, expected)
        if resumed and actual != read(reference/'step_2.json'):
            raise ValueError('Second full gradient or paired update changed')
        release_sampler(inputs[3])
        for job in jobs:
            job.join(120)
            if job.exitcode != 0:
                raise RuntimeError('Learner did not finish cleanly')
    finally:
        for channel in channels.values():
            channel.close()
        for job in jobs:
            if job.is_alive():
                job.terminate()
            job.join(15)


def main(label):
    meta = inventory()
    from runtime11 import publish, read
    prior, pairs = original()
    if (any(prior[k] != meta[k] for k in ('model', 'source', 'release', 'pairs', 'seeds'))
            or any(meta['scripts'].get(k) != v for k, v in prior['scripts'].items())):
        raise ValueError('Changed learner, source or seed')
    root = ROOT/label
    root.mkdir(exist_ok=False)
    meta.update(steps=2, source_result_sha256=SOURCE_SHA, source_manifest_sha256=MANIFEST_SHA,
                source_run=SOURCE, new_weight_files=0)
    publish(root/'run_manifest.json', meta)
    times = {}
    for mode in ('continuous', 'restarted'):
        commands = [(Path(__file__).name, label, '--child', mode) for _ in pairs]
        times[mode] = phase(root, mode, meta['pairs'], commands)
    rows = []
    for slot, entry in enumerate(pairs):
        intact = read(root/f'continuous_{slot}'/'step_2.json')
        after = read(root/f'restarted_{slot}'/'step_2.json')
        if intact != after:
            raise ValueError('Second update receipts differ')
        rows.append(dict(seed=entry['seed'], pair=entry['pair'], checkpoint_seal=entry['restore']['seal'],
                         source_run=entry['run'], step_2=after))
    publish(root/'result.json', dict(pairs=rows, wall_s=times, source_run=SOURCE))
    print('VERIFIED', root/'result.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    parser.add_argument('--child', choices=('continuous', 'restarted'))
    args = parser.parse_args()
    if not re.fullmatch('[a-z][a-z0-9-]{1,39}', args.label):
        parser.error('Choose a fresh lowercase label')
    if args.child:
        run_pair(ROOT/args.label, args.child)
    else:
        main(args.label)
