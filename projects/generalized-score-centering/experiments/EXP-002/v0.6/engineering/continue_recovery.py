"""Continue the interrupted confirmation B in a fresh two-host recovery workspace.

Run from the packaged release. Build the execution freeze only after reviewing
actual interruption logs, checking both hosts and reviewing the new release.
The only device subprocess is the original isolated eight-group recovery.
"""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import socket
import sys
import threading
import time
import uuid

from build_data import digest, encode, record, sha
from inspect_recovery import GATE, SNAPSHOT_SHA, inspect
from preflight_2x4 import Rendezvous, STAGES, chain, collect, local_pairs
from run_experiment import GATED_FILES, ROOT, WORK, check_short, source_files, verify_gates
from training import read
from validate_8card_plan import validate_2x4
from verified_g03 import G03, PIN, check_files, handoff, release, require, sampled_evidence
from verify_inputs import MODELS, verify_matrix

START = datetime(2026, 12, 14, 0, tzinfo=timezone.utc)
END = datetime(2026, 12, 15, 6, tzinfo=timezone.utc)
ORIGINAL = WORK/'workspaces'/GATE


# Both containers were recreated under the same development environment on December 14.
# Historical evidence is still checked against the original hosts by handoff().
RESUMED_HOSTS = ('dl-498b8f9679563a3282887d38768de58a-r0-2d1e85c847f3-0',
                 'dl-498b8f9679563a3282887d38768de58a-worker-2d1e85c847f3-0')


def check_time():
    if not START <= datetime.now(timezone.utc) < END:
        raise RuntimeError('Outside the December 14–15 Beijing allocation')


@contextmanager
def allocation_timer():
    """Bound both device work and barriers on the two Linux hosts."""
    check_time()
    def expire(signum, frame):
        raise TimeoutError('The 30-hour allocation ended')
    previous = signal.signal(signal.SIGALRM, expire)
    try:
        seconds = (END - datetime.now(timezone.utc)).total_seconds()
        if seconds <= 0:
            raise TimeoutError('The 30-hour allocation ended')
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def confirm_stopped(node, proc=Path('/proc')):
    """Record a local stop check without exposing unrelated process arguments."""
    old = ORIGINAL/f'node_{node}'
    scripts = {str(G03/'code'/name) for name in ('resume_gates.py', 'overlap_recovery.py', 'recovery_gate.py')}
    scripts.add(str(ROOT/'code/overlap_recovery.py'))
    for process in proc.glob('[0-9]*'):
        try:
            args = (process/'cmdline').read_bytes().split(b'\0')
            paths = {os.fsdecode(arg) for arg in args if arg.endswith(b'.py')}
            if paths.intersection(scripts):
                raise RuntimeError(f'Original coordinator or recovery still live on node {node}')
        except (FileNotFoundError, ProcessLookupError):
            continue
    beat = old/'heartbeat'
    stamp = beat.stat().st_mtime_ns if beat.exists() else None
    require(stamp is None or time.time_ns() - stamp > 30_000_000_000, 'Original node heartbeat still fresh')
    return dict(node=node, host=socket.gethostname(), observed=chain.now(), old_heartbeat_ns=stamp,
                active_original_jobs=0)


def operation(folder, evidence):
    """Bind an interrupted or a fully committed local recovery to its old receipts."""
    state = read(folder/'run_manifest.json')
    log = folder/'logs/recovery_pair_0_1.log'
    require(not evidence['peer_error_present'] and 'log_sha256' in evidence,
            'Inspect the peer or missing log before restarting')
    traces = log.read_bytes().split(b'Traceback (most recent call last)')[1:]
    require(not traces or (len(traces) == 1 and traces[0].rstrip().endswith(b'KeyboardInterrupt')),
            'Original recovery exception')
    completed = evidence['summary_present']
    if state['status'] == 'BLOCKED':
        reason = state.get('error', '')
        external = ('SystemExit(143)', 'SystemExit(130)', 'KeyboardInterrupt()',
                    "RuntimeError('recovery_pair_0_1.log exited -15')",
                    "RuntimeError('recovery_pair_0_1.log exited -9')")
        require(reason in external or reason.startswith("TimeoutError('No live peer in ")
                or reason in {repr(RuntimeError(f'Peer blocked at recovery: {e}')) for e in external},
                'Inspect original failure before restarting')
    else:
        require(state['status'] in ('RUNNING', 'NODE_PASSED') and 'error' not in state,
                'Unknown original status')
    if evidence['checkpoint_index_present'] or 'recovery' in state['passed'] or state['status'] == 'NODE_PASSED':
        require(completed and evidence['checkpoint_index_present'], 'Missing committed checkpoint evidence')
        summary = read(folder/'recovery/pair_0_1/summary.json')
        require(read(folder/'checkpoint_manifest.json') == {state['model']: summary}, 'Changed original index')
    if completed:
        timings = folder/'recovery/pair_0_1/timings.json'
        if not timings.exists() and not evidence['checkpoint_index_present']:
            # Only the child summary survived, before the original controller committed its result.
            return 'replay'
        verify_replay(folder, evidence)
    return 'reuse' if completed else 'replay'


def inputs(deployment=ROOT):
    """Read-only inventory for the execution freeze and its subsequent rechecks."""
    original = release()
    require(Path(original['destination']) == ORIGINAL and not (ORIGINAL/'run_manifest.json').exists(),
            'Check the original joint result first')
    require(deployment.resolve().parent == G03.parent and deployment.resolve() == deployment,
            'Unexpected recovery release directory')
    plan = validate_2x4(deployment/'device_plan_2x4.json')
    handoff(ORIGINAL, original, plan)
    manifest = read(deployment/'release.json')
    files = manifest['files']
    check_files(deployment, files)
    modules = {p.relative_to(deployment).as_posix() for p in (deployment/'code').glob('*')
               if p.suffix in ('.py', '.json')}
    require(modules == {p for p in files if p.startswith('code/')}
            and re.fullmatch(r'[a-f0-9]{40}|[a-f0-9]{64}', manifest['commit'])
            and manifest['commit'].strip('0'), 'Unexpected recovery deployment')
    current = source_files()
    for name in ('continue_recovery', 'inspect_recovery', 'verified_g03'):
        path = f'code/{name}.py'
        require(files[path] == current[path], 'Recovery verification code changed')
    fixed = [*GATED_FILES, 'graph_sampling.py', 'parallel_sampling.py', 'kv_replay.py', 'overlap_recovery.py']
    for name in [*(f'code/{s}' for s in fixed), 'device_plan_2x4.json', 'spec_v0_6.md',
                 'protocol_freeze.md', 'launch_2x4_preflight.sh']:
        require(current[name] == files[name] == original['files'][name], f'Changed frozen operator or input {name}')
    inventory = inspect(deployment/'g03_confirmation_b.tar.gz', ORIGINAL)['nodes']
    for node, evidence in enumerate(inventory):
        folder = ORIGINAL/f'node_{node}'
        sampled_evidence(folder, node)
        evidence['action'] = operation(folder, evidence)
        if evidence['action'] == 'reuse':
            evidence['timings_sha256'] = sha(folder/'recovery/pair_0_1/timings.json')
    return dict(previous_freeze=PIN, snapshot=SNAPSHOT_SHA, original=str(ORIGINAL),
                original_nodes=inventory, commit=manifest['commit'], deployment=str(deployment),
                release_sha256=sha(deployment/'release.json'),
                original_hosts=original['hosts'], hosts=list(RESUMED_HOSTS),
                start=START.isoformat(), deadline=END.isoformat(),
                environment=dict(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
                                 HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1'),
                commands=[[str(deployment/'code/continue_recovery.py'), str(node), '<freeze_sha256>']
                          for node in (0, 1)])


def recovery_job(plan, node):
    model = MODELS[node]
    job, = chain.jobs_for('recovery', local_pairs(plan, node), {model: 2})
    job['args'][0] = 'overlap_recovery.py'
    return job


def verify_replay(folder, evidence):
    path = folder/'recovery/pair_0_1'
    info = read(path/'summary.json')
    require(info['model'] == evidence['model'] and info['groups'] == evidence['replay_groups']
            and info['token_counts'] == evidence['replay_tokens'] and info['replayed_after_restore'] == 8,
            'Changed recovery block or denominator')
    require(set(info['arms']) == set(chain.arms(info['model'])), 'Incomplete arms')
    for arm, entry in info['arms'].items():
        step = entry['step']
        require(0 < step['delta_l2'] < math.inf and 0 < step['norm'] < math.inf
                and step['valid_tokens'] == evidence['denominator']
                and all(re.fullmatch('[0-9a-f]{64}', entry[key]) for key in ('master', 'model', 'sha256')),
                f'Invalid SGD evidence for {arm}')
    timings = read(path/'timings.json')
    require(len(timings) == 16, 'Missing replays')
    for position, timing in enumerate(timings):
        index = position % 8
        phase = 'before_sgd' if position < 8 else 'after_restore'
        group = read(folder/f'reward/pair_0_1/group_{index:02d}.json')
        mixed = len({answer['reward'] for answer in group['outcomes']}) > 1
        expected = set(info['arms']) if position < 8 and mixed else set()
        require(timing['index'] == index and timing['phase'] == phase
                and set(timing['backward_s']) == expected
                and all(0 < t < math.inf for t in [timing['sampling_s'], *timing['backward_s'].values()]),
                'Recovery order, signal or timing mismatch')
    return {name: sha(path/name) for name in ('summary.json', 'timings.json')}


def freeze_root(freeze):
    run_id = freeze['run_id']
    require(re.fullmatch('exp002-v06-2x4-run001-recovery-[a-z0-9-]{1,24}', run_id), 'Invalid recovery name')
    deployment = Path(freeze['inputs']['deployment'])
    require(freeze['inputs'] == inputs(deployment) and freeze['status'] == 'REVIEWED'
            and freeze['reason'] == 'human_interruption' and freeze['previous_jobs_stopped'] is True,
            'Check interruption, old jobs and reviewed execution freeze')
    return WORK/'workspaces'/run_id


def validate_result(root, tokenizers, pin):
    """Recheck both new controller identities, all inherited inputs and the original four gates."""
    summary = read(root/'run_manifest.json')
    require(summary['execution_freeze'] == pin and summary['topology'] == '2x4'
            and summary['stage'] == 'summary' and len(summary['instances']) == len(set(summary['instances'])) == 2
            and summary['nodes'] == ['node_0/run_manifest.json', 'node_1/run_manifest.json'],
            'Changed recovery summary')
    require(sha(root/'node_0/recovery_freeze.json') == pin, 'Wrong recovery freeze')
    freeze = read(root/'node_0/recovery_freeze.json')
    require(freeze_root(freeze) == root and (root/'parity').samefile(ORIGINAL/'parity'),
            'Different recovery or probability evidence')
    plan = validate_2x4(ROOT/'device_plan_2x4.json')
    deployment = Path(freeze['inputs']['deployment'])
    files = read(deployment/'release.json')['files']
    code = {name: value for name, value in sorted(files.items()) if name != 'launch_experiment.sh'}
    manifests = []
    for node, model in enumerate(MODELS):
        folder = root/f'node_{node}'
        old = ORIGINAL/f'node_{node}'
        evidence = freeze['inputs']['original_nodes'][node]
        state = read(folder/'run_manifest.json')
        expected = dict(mode='preflight_only', topology='2x4', run_id=root.name, model=model,
                        stage='recovery', validation_updates_per_arm=1, training_updates=0,
                        action=evidence['action'], host=freeze['inputs']['hosts'][node],
                        jobs={'recovery': [recovery_job(plan, node)]}, code=code,
                        command=freeze['inputs']['commands'][node][:-1]+[pin],
                        execution_freeze=pin, commit=freeze['inputs']['commit'], verified_microbatch={model: 2})
        require(sha(folder/'recovery_freeze.json') == pin and 'error' not in state
                and not (folder/'confirmation_error.json').exists()
                and all(state.get(k) == v for k, v in expected.items()), 'Changed continuation provenance')
        stopped = state['stop_check']
        require(stopped['node'] == node and stopped['host'] == state['host'] and stopped['active_original_jobs'] == 0,
                'Missing old coordinator exit evidence')
        require(START <= datetime.fromisoformat(stopped['observed']) <= datetime.fromisoformat(state['started'])
                <= datetime.fromisoformat(state['finished']) < END,
                'Invalid recovery timing')
        for stage in ('parity', 'gradient', 'reward'):
            require((folder/stage).samefile(old/stage), f'Changed inherited {stage}')
        directory = folder/'recovery'
        if evidence['action'] == 'reuse':
            require(directory.samefile(old/'recovery'), 'Missing original checkpoint')
        else:
            require(not directory.is_symlink() and not (directory/'pair_0_1').is_symlink(),
                    'Unexpected replay alias')
        require(state['receipts'] == verify_replay(folder, evidence), 'Changed recovery records')
        require(read(folder/'checkpoint_manifest.json') == {model: read(directory/'pair_0_1/summary.json')},
                'Changed checkpoint index')
        manifests.append(sha(folder/'run_manifest.json'))
    result = verify_gates(root, tokenizers)
    result['provenance'] = dict(recovery_freeze=pin, inputs=freeze['inputs'], nodes=manifests)
    return result


def execute(link, freeze, pin):
    node, out, state = link.node, link.out, link.manifest
    plan = state['plan']
    peer = link.wait(lambda other: True)
    require(peer['execution_freeze'] == pin, 'Peer freeze differs')
    state['peer_id'] = peer['instance']
    chain.save_manifest(out, state)
    link.wait(lambda other: other.get('peer_id') == state['instance'])
    old = ORIGINAL/f'node_{node}'
    env = read(old/'parity/pair_0_1/environment.json')
    require(sys.version == env['python'] and platform.platform() == env['os'] and all(
        importlib.metadata.version(key) == env['versions'][key]
        for key in ('torch', 'torch-npu', 'transformers', 'numpy')), 'Device environment changed')
    chain.prepare(out, models=(MODELS[node],), cards=4)
    for stage in ('parity', 'gradient', 'reward'):
        (out/stage).symlink_to(old/stage, target_is_directory=True)
    if node == 0:
        (link.root/'parity').symlink_to(ORIGINAL/'parity', target_is_directory=True)
    link.exchange('prepare')
    link.exchange('parity_files')
    matrix = verify_matrix(link.root/'parity/merged', out/'data')
    link.exchange('parity')
    jobs = list(chain.jobs_for('gradient', local_pairs(plan, node)))
    widths = chain.verify_gradients(out, jobs, matrix)
    require(widths == {MODELS[node]: 2}, 'Changed microbatch')
    check_short(link.root, out/jobs[0]['folder'], MODELS[node], node)
    state['verified_microbatch'] = widths
    link.exchange('gradient')
    sampled_evidence(out, node)
    link.exchange('reward')
    evidence = freeze['inputs']['original_nodes'][node]
    job = recovery_job(plan, node)
    state.update(stage='recovery', action=evidence['action'], jobs={'recovery': [job]})
    chain.save_manifest(out, state)
    if evidence['action'] == 'reuse':
        (out/'recovery').symlink_to(old/'recovery', target_is_directory=True)
    else:
        (out/'recovery').mkdir()
        def poll():
            check_time()
            link.poll()
        poll()
        chain.run_parallel(out, 'recovery', [job], check_peer=poll)
    state['receipts'] = verify_replay(out, evidence)
    chain.verify_recovery(out, [job])
    state['validation_updates_per_arm'] = 1
    link.exchange('recovery')
    if node == 0:
        record(link.root/'reward_summary.json', collect(link.root, 'reward/summary.json'))
        record(link.root/'checkpoint_manifest.json', collect(link.root, 'checkpoint_manifest.json'))


def run(node, pin):
    check_time()
    import fcntl
    # One recovery per original trial and host, even if different run IDs are submitted.
    with (WORK/f'{GATE}_node_{node}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with allocation_timer():
            run_locked(node, pin)


def run_locked(node, pin):
    raw = (ROOT/'recovery_freeze.json').read_bytes()
    require(digest(raw) == pin, 'Wrong recovery freeze')
    freeze = json.loads(raw)
    root = freeze_root(freeze)
    require(freeze['inputs']['deployment'] == str(ROOT) and socket.gethostname() == freeze['inputs']['hosts'][node],
            'Wrong host or recovery release')
    require(sys.argv == freeze['inputs']['commands'][node][:-1]+[pin], 'Unexpected command')
    require(os.getenv('ASCEND_RT_VISIBLE_DEVICES', '0,1,2,3') == '0,1,2,3' and not os.getenv('EXP002_PAIR'),
            'Use four logical devices in the coordinator')
    require(all(os.environ.get(key) == value for key, value in freeze['inputs']['environment'].items()),
            'Unexpected thread limit or offline model setting')
    plan = validate_2x4(ROOT/'device_plan_2x4.json')
    stopped = confirm_stopped(node)
    state = chain.make_manifest(plan, '2x4')
    state['stop_check'] = stopped
    state.update(node=node, model=MODELS[node], run_id=root.name, host=socket.gethostname(),
                 instance=uuid.uuid4().hex, peer_timeout_s=600, execution_freeze=pin,
                 commit=freeze['inputs']['commit'], identity=digest(encode([root.name, state['code'], state['inputs'], plan])))
    link = Rendezvous(root, node, state, 600)
    link.out.mkdir(parents=True, exist_ok=False)
    (link.out/'logs').mkdir()
    with (link.out/'recovery_freeze.json').open('xb') as stream:
        stream.write(raw)
    chain.save_manifest(link.out, state)
    pulse = threading.Thread(target=link.heartbeat, daemon=True)
    pulse.start()
    try:
        execute(link, freeze, pin)
        check_time()
        require(inputs() == freeze['inputs'], 'Original evidence changed during recovery')
        state.update(status='NODE_PASSED', finished=chain.now())
        chain.save_manifest(link.out, state)
        if node == 0:
            link.wait(lambda other: other['status'] == 'NODE_PASSED')
            check_time()
            chain.save_manifest(root, dict(status='GATES_PASSED', topology='2x4', training_updates=0,
                run_id=root.name, identity=state['identity'], stage='summary', execution_freeze=pin,
                instances=[state['instance'], state['peer_id']], passed=STAGES,
                nodes=['node_0/run_manifest.json', 'node_1/run_manifest.json'], finished=chain.now()))
    except BaseException as error:
        state.update(status='BLOCKED', error=repr(error), finished=chain.now())
        chain.save_manifest(link.out, state)
        raise
    else:
        if node == 1:
            link.confirm()
    finally:
        link.stop.set()
        pulse.join()


if __name__ == '__main__':
    if sys.argv[1:] == ['--inspect']:
        print(json.dumps(inputs(), indent=2, allow_nan=False))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('node', type=int, choices=(0, 1))
        parser.add_argument('pin')
        args = parser.parse_args()
        signal.signal(signal.SIGTERM, chain.interrupt)
        run(args.node, args.pin)
