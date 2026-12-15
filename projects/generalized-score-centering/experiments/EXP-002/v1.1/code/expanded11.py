"""Reuse the sealed engineering stages from the budget-only stop for RUN-002."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import time

import job11 as job
import qualification11 as q
import six11 as first
from runtime11 import SEEDS, digest, dual, pair_for, publish, read


SOURCE = Path('/root/work/hajimi2026/releases/gsc11-six-7317a42220')
SOURCE_HASH = '934f18190de6852be54f4de4398b5a006faace768e3a0fe530ce506b6bd7c925'
MEASURED = 1797270927.5928736
DURATION = 28 * 3600
STAGES = ('continuous', 'first', 'restarted', 'compare', 'gram', 'eval_initial', 'eval_a2', 'eval_b2')


def verify_parent():
    folder = first.PREFLIGHT
    parent = first.verify_dispatch(SOURCE, SOURCE_HASH)
    stop = read(folder/'stop.json')
    if (stop['status'] != 'BLOCKED' or not stop['error'].strip().endswith(
            'ValueError: Neither frozen tier fits remaining time') or read(folder/'dispatch.json') != parent
            or (folder/'failed.json').exists() or (folder/'sealed.json').exists() or job.FORMAL.exists()):
        raise ValueError('Expected the single budget-only pre-training stop')
    proof = read(folder/'qualification.json')
    prior = first.decision(parent, proof, MEASURED)
    source = dict(commit=parent['commit'], release_sha256=parent['release_sha256'], layout='six')
    identity = dict(engineering=True, sources=source, seeds=list(SEEDS), deadline=first.END)
    forecast = prior['forecast']['projections']['large']
    if (prior != read(folder/'decision.json') or prior['tier'] != 'BLOCKED'
            or forecast['total_s'] != 105240.25470063806 or proof['identity'] != identity
            or read(folder/'identity.json') != identity or set(proof['stages']) != set(STAGES)):
        raise ValueError('Qualification identity or recorded timing mismatch')
    return parent, proof


def check_stages(parent, proof, deadline):
    folder = first.PREFLIGHT
    previous = digest(parent)
    paths = {}
    for name in ('numerical', *STAGES):
        receipt = read(folder/'completed'/f'{name}.json')
        if (receipt['name'] != name or receipt['previous'] != previous
                or not re.fullmatch('[a-f0-9]{32}', receipt['attempt'])):
            raise ValueError(f'Invalid qualification chain at {name}')
        attempt = folder/'attempts'/name/receipt['attempt']
        work = attempt/'work'
        seal = digest(receipt)
        if (read(attempt/'prepared.json') != receipt or read(attempt/'sealed.json') != {'sha256':seal}
                or q._inventory(work, deadline) != receipt['files']):
            raise ValueError(f'Invalid qualification inventory at {name}')
        if name == 'numerical':
            first.numerical_gate(work)
            if read(folder/'numerical.json') != {'receipt':seal}:
                raise ValueError('Numerical gate binding changed')
            previous = digest(proof['identity'])
        else:
            if proof['stages'][name] != dict(work=str(work), receipt_sha256=seal):
                raise ValueError(f'Qualification binding changed at {name}')
            previous = seal
        paths[name] = work
        print('VERIFIED', name, seal, flush=True)
    for name, steps, resumed in [('continuous',2,0), ('first',1,0), ('restarted',2,1)]:
        q._check_smoke(paths[name], steps, resumed)
    parity = read(paths['compare']/'parity.json')
    if (parity['status'] != 'COMPLETE' or parity['exact'] is not True
            or [row['seed'] for row in parity['seeds']] != list(SEEDS)
            or proof['parity_sha256'] != job.sha(paths['compare']/'parity.json')):
        raise ValueError('Restart evidence mismatch')
    if q._check_gram(paths['gram'], paths['restarted']) != proof['error_bounds']:
        raise ValueError('Gram validation bounds changed')
    evaluations = []
    for label in ('initial', 'A2', 'B2'):
        work = paths['eval_'+label.lower()]
        q._check_eval(work, paths['restarted'], label)
        evaluations.append(work)
    clocks = q._clocks(paths['continuous'], paths['gram'], evaluations)
    if any(proof[key] != value for key, value in clocks.items()):
        raise ValueError('Changed timing evidence')


def configuration(folder, checksum, parent, proof):
    manifest = job.verify_release(folder)
    spec = read(folder/'dispatch.json')
    required = dict(protocol=parent['protocol'], commit=manifest['commit'], review='PASS',
                    release_sha256=job.sha(folder/'release.json'), audit_sha256=job.sha(folder/'implementation_audit.md'),
                    amendment_sha256=job.sha(folder/'execution_amendment.md'), parent_sha256=SOURCE_HASH,
                    path=str(folder), run=str(job.EXPANDED), runtime_seconds=DURATION,
                    tier='large', priority='high', retry_limit=20, resume=True, resource_hours=168)
    for key in ('model', 'layout', 'pairs', 'seeds', 'image', 'dataset', 'training', 'optimizer',
                'qualification', 'protocol_freeze_sha256', 'inputs_sha256'):
        required[key] = parent[key]
    if (not dual() or [pair_for(i) for i in range(3)] != first.PAIRS
            or job.sha(folder/'dispatch.json') != checksum or spec != required):
        raise ValueError('Unexpected RUN-002 dispatch')
    clock = read(job.EXPANDED/'allocation.json')
    start = clock['started']
    if not MEASURED < start <= time.time() < clock['end'] or clock['end'] != start+DURATION:
        raise TimeoutError('Invalid or expired RUN-002 allocation')
    return dict(spec, window_start=start, end=clock['end'], qualification_sha256=digest(proof),
                timings=proof['timings'], error_bounds=proof['error_bounds'])


def validate_expanded(folder, checksum):
    config = configuration(folder, checksum, *verify_parent())
    if read(job.EXPANDED/'verified.json') != {'execution':digest(config)}:
        raise ValueError('Invalid qualification seal')
    return config


def launch(checksum):
    root = job.EXPANDED
    root.mkdir(parents=True, exist_ok=True)
    with (root/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'stop.json').exists():
            raise RuntimeError('RUN-002 stopped')
        clock = root/'allocation.json'
        if not clock.exists():
            if any((root/name).exists() for name in ('verified.json','execution_freeze.json','attempts','seeds')):
                raise ValueError('Lost allocation clock')
            start = time.time()
            publish(clock, dict(started=start, end=start+DURATION))
        parent, proof = verify_parent()
        config = configuration(job.RELEASE, checksum, parent, proof)
        for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
            signal.signal(number, job.interrupt)
        signal.setitimer(signal.ITIMER_REAL, max(.01, config['end']-time.time()))
        print('EXPANDED', json.dumps(config), flush=True)
        if not (root/'verified.json').exists():
            job.verify_inputs(job.RELEASE)
            check_stages(parent, proof, config['end'])
            publish(root/'verified.json', {'execution':digest(config)})
        config = validate_expanded(job.RELEASE, checksum)
        os.environ['GSC_FREEZE'] = checksum
        os.environ['GSC_TIMINGS'] = json.dumps(config['timings'])
        job.launch(root, config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dispatch-sha256', required=True)
    launch(parser.parse_args().dispatch_sha256)
