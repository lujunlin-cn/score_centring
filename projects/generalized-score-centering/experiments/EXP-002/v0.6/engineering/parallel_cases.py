"""Ordered model stages with concurrent seeds and two-host A/B training.

The coordinator in parallel_entry.py holds the allocation and per-node locks.
The 0.6B stage splits paired arms. The 1.7B stage overlaps shared0 with A-only training.
"""
import argparse
import ctypes
import os
from pathlib import Path
import re
import signal
import socket
import threading
import time

from build_data import CORPUS, MODELS, digest, encode, sha
from preflight_2x4 import Rendezvous, chain
from training import SEEDS, publish, read

PAIRS = ('0,1', '0,2', '0,3')
TIMEOUT = 60
JOIN_TIMEOUT = 600
STAGES = ('cases_0', 'verify_0', 'cases_1', 'summary')
OWNERS = ((0, 1), (1,), (1, 0), (0,))
PRODUCTS = ('metrics.csv', 'checkpoint_manifest.json', 'paired_summary.json', 'planning.json')


def plan():
    """Freeze the device roles and order before allocating any case."""
    from large_training import plan as large_plan
    from parallel_diagnostics import parallel_plan
    return dict(models=list(MODELS), seeds=list(SEEDS), visible=list(PAIRS),
                jobs=[jobs('RUN_ID', node, 'FREEZE_SHA256', 'ROUND') for node in (0, 1)],
                worker_command=['python', '-Bu', 'code/SCRIPT', 'RUN_ID', 'NODE', 'KEY',
                                'FREEZE_SHA256', 'ROUND'], peer_timeout_s=TIMEOUT,
                join_timeout_s=JOIN_TIMEOUT, stages=list(STAGES), owners=[list(v) for v in OWNERS],
                paired=dict(model=MODELS[0], arms=['A', 'B'], script='code/paired_training_entry.py',
                            replay='fused_rollout.generate', gradient='accelerated_learner.accumulate_group',
                            paired_hashes='rollout and every width-two token and FP32 q tensor',
                            diagnostics=parallel_plan()),
                large=large_plan(), sampler=0, learner=1, aggregate_node=0)


def jobs(run_id, node, pin, session):
    def task(key, visible, script='parallel_cases.py'):
        return dict(key=key, visible=visible, args=[script, run_id, str(node), key, pin, session])

    paired = [task(f'B_{seed}' if node else str(seed), pair, 'paired_training_entry.py')
              for seed, pair in zip(SEEDS, PAIRS, strict=True)]
    cases = [task(str(seed) if node else f'shared0_{seed}', pair) for seed, pair in zip(SEEDS, PAIRS, strict=True)]
    if node == 0:
        return dict(cases_0=paired, cases_1=cases, summary=[task('aggregate', PAIRS[0])])
    return dict(cases_0=paired, verify_0=[task('verify_0', PAIRS[0])], cases_1=cases)


def handshake(root, attempt, node, pin, timeout=JOIN_TIMEOUT):
    """Only a live peer can acknowledge this attempt's new UUID. Keep all prior attempts."""
    if attempt.parent != root / 'attempts' or not re.fullmatch('[0-9a-f]{32}', attempt.name):
        raise ValueError('Unexpected attempt directory')
    identity = dict(run=root.name, freeze=pin)
    publish(attempt / f'join_{node}.json', identity)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for marker in attempt.parent.glob(f'*/join_{1-node}.json'):
            peer = marker.parent
            if (not re.fullmatch('[0-9a-f]{32}', peer.name) or peer == attempt
                    or read(marker) != identity):
                continue
            publish(attempt / f'ack_{peer.name}.json', identity)
            ack = peer / f'ack_{attempt.name}.json'
            if ack.exists() and read(ack) == identity:
                instances = [attempt.name, peer.name] if node == 0 else [peer.name, attempt.name]
                return instances, digest(encode([identity, instances]))
        time.sleep(min(1., timeout / 10))
    raise TimeoutError('Missing fresh handshake from peer coordinator')


def receipt(root, node, seed, pin, session):
    path = root / MODELS[node] / str(seed) / 'outcome.json'
    info = read(path)
    labels = ['shared0', 'A16', 'B16', 'A64', 'B64'] if node == 0 else ['shared0', 'A64']
    if (info['status'] != 'MEASURED' or info['conditions'] != labels or info['updates'] != 64
            or info['responses'] != 4096 or set(info['measurements']) != set(labels)):
        raise ValueError(f'Incomplete seed case {node}/{seed}')
    return dict(model=MODELS[node], seed=seed, freeze=pin, session=session, outcome=sha(path))


def verify_node(root, folder, node, pin, session):
    for seed in SEEDS:
        expected = receipt(root, node, seed, pin, session)
        if read(folder / f'case_{seed}.json') != expected:
            raise ValueError(f'Changed case receipt {node}/{seed}')


def handoff(root, pin, session):
    return dict(freeze=pin, session=session,
                cases=[receipt(root, 0, seed, pin, session) for seed in SEEDS])


def summary(root, pin):
    return dict(freeze=pin, files={file: sha(root / file) for file in PRODUCTS},
                cases={f'{model}/{seed}': sha(root / model / str(seed) / 'outcome.json')
                       for model in MODELS for seed in SEEDS})


def execute(link, root, freeze, pin):
    """Supervise all three local seeds and monitor the peer through aggregation."""
    state = link.manifest
    if link.node == 0:
        publish(root / 'execution_freeze.json', freeze)
    link.exchange('prepared')
    if sha(root / 'execution_freeze.json') != pin:
        raise ValueError('Execution freeze changed')
    session = state['identity']
    for name in MODELS:
        for seed in SEEDS:
            if (root / name / str(seed) / 'logs/stopped.json').exists():
                raise RuntimeError(f'Frozen training stop recorded for {name} seed {seed}')
    for stage, owners in zip(STAGES, OWNERS, strict=True):
        state['stage'] = stage
        state['model'] = {'cases_0': MODELS[0], 'verify_0': MODELS[0], 'cases_1': MODELS[1]}.get(stage)
        chain.save_manifest(link.out, state)
        link.read_peer()
        if link.node in owners:
            chain.run_parallel(link.out, stage, state['jobs'][stage], check_peer=link.poll)
        # The first owner publishes the canonical receipt after collecting both subsets.
        publisher = owners[0]
        if link.node != publisher:
            link.wait(lambda peer: stage in peer['passed'])
        if stage in ('cases_0', 'cases_1'):
            verify_node(root, link.root / f'node_{publisher}', publisher, pin, session)
        elif stage == 'verify_0':
            if read(link.root / 'node_1' / 'handoff.json') != handoff(root, pin, session):
                raise ValueError('Changed model handoff')
        link.exchange(stage)
    products = summary(root, pin)
    if read(link.root / 'node_0' / 'aggregate.json') != products:
        raise ValueError('Aggregation provenance mismatch')
    link.exchange('verified')
    if link.node == 0:
        publish(root / 'parallel_summary.json', products)
    link.exchange('published')
    if read(root / 'parallel_summary.json') != products:
        raise ValueError('Published summary changed')


def run(args, root, freeze, attempt):
    """Called once on each host after the original paired preflight/recovery checks."""
    node = args.node
    if (freeze['parallel_cases'] != plan() or freeze['devices'] != '0,1,2,3' or freeze['seeds'] != list(SEEDS)
            or freeze['models'] != list(MODELS) or root.name != args.run_id
            or freeze['gates']['hosts'][node] != socket.gethostname()
            or os.environ.get('ASCEND_RT_VISIBLE_DEVICES') != '0,1,2,3' or os.environ.get('EXP002_PAIR')):
        raise ValueError('Unexpected parallel coordinator, devices or frozen seed plan')
    pin = digest(encode(freeze) + b'\n')
    instances, session = handshake(root, attempt, node, pin, JOIN_TIMEOUT)
    state = dict(node=node, host=socket.gethostname(), pid=os.getpid(), models=list(MODELS), model=None,
                 identity=session, instance=instances[node], peer_id=instances[1-node], freeze=pin,
                 run_id=root.name, status='RUNNING', stage='prepare', passed=[], started=chain.now(),
                 jobs=jobs(root.name, node, pin, session))
    link = Rendezvous(root / 'rounds' / session, node, state, TIMEOUT)
    link.out.mkdir(parents=True)
    (link.out / 'logs').mkdir()
    publish(attempt / 'round.json', dict(session=session, freeze=pin, instances=instances))
    chain.save_manifest(link.out, state)
    heartbeat = threading.Thread(target=link.heartbeat, daemon=True)
    heartbeat.start()
    try:
        execute(link, root, freeze, pin)
        state.update(status='NODE_MEASURED', finished=chain.now())
        chain.save_manifest(link.out, state)
    except BaseException as error:
        state.update(status='BLOCKED', finished=chain.now(), error=repr(error))
        chain.save_manifest(link.out, state)
        raise
    finally:
        link.stop.set()
        heartbeat.join()


def validate_worker(root, node, key, pin, session, script=__file__):
    """Bind a subprocess to its live coordinator, the actual release and its device pair."""
    from run_experiment import source_files
    folder = root / 'rounds' / session / f'node_{node}'
    manifest = read(folder / 'run_manifest.json')
    expected = jobs(root.name, node, pin, session)
    stage, = [name for name, tasks in expected.items() if any(task['key'] == key for task in tasks)]
    required = ['prepared', *STAGES[:STAGES.index(stage)]]
    if (manifest['passed'] != required or manifest['status'] != 'RUNNING' or manifest['stage'] != stage
            or manifest['identity'] != session or manifest['node'] != node or manifest['host'] != socket.gethostname()
            or manifest['pid'] != os.getppid() or manifest['freeze'] != pin
            or manifest['jobs'] != expected or sha(root / 'execution_freeze.json') != pin):
        raise RuntimeError('Worker belongs to a different session or coordinator')
    task, = [job for job in expected[stage] if job['key'] == key]
    if Path(script).name != task['args'][0]:
        raise RuntimeError('Worker entry differs from the frozen command')
    if any(os.environ.get(k) != task['visible'] for k in ('ASCEND_RT_VISIBLE_DEVICES', 'EXP002_PAIR')):
        raise RuntimeError('Unexpected child device pair')
    freeze = read(root / 'execution_freeze.json')
    if (freeze['parallel_cases'] != plan() or freeze['gates']['hosts'][node] != manifest['host']
            or freeze['code'] != source_files()):
        raise RuntimeError('Worker release or placement changed')
    return folder, freeze


def worker(root, node, key, pin, session):
    import fcntl
    folder, freeze = validate_worker(root, node, key, pin, session)
    with (root / f'worker_{node}_{key}.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.chdir(CORPUS)
        if key == 'verify_0':
            from verify_case import check_case
            verify_node(root, folder.parent / 'node_0', 0, pin, session)
            for seed in SEEDS:
                check_case(root / MODELS[0] / str(seed))
            publish(folder / 'handoff.json', handoff(root, pin, session))
            return
        if key == 'aggregate':
            from aggregate import aggregate
            for i in (0, 1):
                verify_node(root, folder.parent / f'node_{i}', i, pin, session)
            aggregate(root)
            publish(folder / 'aggregate.json', summary(root, pin))
            return
        from large_training import run_seed
        if read(folder.parent / 'node_1' / 'handoff.json') != handoff(root, pin, session):
            raise RuntimeError('Missing verified 0.6B handoff')
        seed = int(key.removeprefix('shared0_'))
        if seed not in SEEDS or key != (str(seed) if node else f'shared0_{seed}'):
            raise ValueError('Unexpected 1.7B seed or role')
        tokenizer = chain.load_tokenizer(CORPUS / 'data', MODELS[1])
        run_seed(root, freeze, folder.parent, node, seed, tokenizer)
        if node == 1:
            publish(folder / f'case_{seed}.json', receipt(root, node, seed, pin, session))


def main():
    # Linux PR_SET_PDEATHSIG closes the orphan window if the supervisor is killed.
    if ctypes.CDLL(None, use_errno=True).prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'Cannot bind worker lifetime to coordinator')
    signal.signal(signal.SIGTERM, chain.interrupt)
    from continue_recovery import allocation_timer
    from run_experiment import WORK
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_id')
    parser.add_argument('node', type=int, choices=(0, 1))
    parser.add_argument('key', choices=[*(str(s) for s in SEEDS), *(f'shared0_{s}' for s in SEEDS),
                                        'verify_0', 'aggregate'])
    parser.add_argument('pin')
    parser.add_argument('session')
    args = parser.parse_args()
    if (not re.fullmatch('[a-zA-Z0-9_-]+', args.run_id)
            or any(not re.fullmatch('[0-9a-f]{64}', v) for v in (args.pin, args.session))):
        parser.error('Invalid run ID, freeze or session')
    with allocation_timer():
        worker(WORK / 'runs' / args.run_id, args.node, args.key, args.pin, args.session)


if __name__ == '__main__':
    main()
