"""EXP-002 v1.1 six-device execution amendment. No scientific data before final freeze."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import time
import traceback
import uuid

import job11 as job
from runtime11 import MODEL, SEEDS, digest, dual, pair_for, publish, read

START = 1797258600  # 2026-12-14 22:30 Asia/Shanghai
END = 1797330600    # 2026-12-15 18:30 Asia/Shanghai
PREFLIGHT = job.FORMAL.parent/'qualification-six-001'
PAIRS = ['0,1', '2,3', '4,5']


def plan(clocks, measured_at):
    if not START <= measured_at <= END:
        raise ValueError('Outside the six-device window')
    if set(clocks) != {'step', 'group', 'detailed', 'repeat', 'evaluation'} or not all(
            math.isfinite(v) and v > 0 for v in clocks.values()):
        raise ValueError('Incomplete timing evidence')
    # The measured step includes checkpoint writes. Retain the analysis/archive reserve.
    fixed = measured_at - START + 5400
    forecasts = {}
    choice = 'BLOCKED'
    for tier, ordinary, reserve in [('large', 80, 5400), ('standard', 56, 0)]:
        work = (32 * clocks['step'] + ordinary * clocks['group'] + 24 * clocks['detailed']
                + 4 * clocks['repeat'] + 1.5 * clocks['evaluation'])
        total = fixed + 1.10 * work
        cap = END - START - reserve
        forecasts[tier] = dict(total_s=total, limit_s=cap, slack_s=cap-total, card_hours=6*total/3600)
        if choice == 'BLOCKED' and total <= cap:
            choice = tier
    return dict(tier=choice, measured_at=measured_at, fixed_s=fixed, projections=forecasts)


def verify_dispatch(folder, checksum):
    release = job.verify_release(folder)
    path = folder/'dispatch.json'
    if not checksum or job.sha(path) != checksum:
        raise ValueError('Dispatch hash mismatch')
    config = read(path)
    required = dict(protocol=release['protocol'], commit=release['commit'],
                    release_sha256=job.sha(folder/'release.json'), review='PASS',
                    audit_sha256=job.sha(folder/'implementation_audit.md'), layout='six',
                    pairs=PAIRS, seeds=list(SEEDS), model=MODEL, window_start=START,
                    runtime_seconds=END-START, end=END, run=str(job.FORMAL),
                    image='rlinfra V3', amendment_sha256=job.sha(folder/'six_card_amendment.md'))
    if any(config.get(key) != value for key,value in required.items()):
        raise ValueError('Unapproved release, review or resource window')
    return config


def numerical_gate(folder):
    for i, expected in enumerate(([1, 4], [2], [8])):
        gate = read(folder/f'gate_{i}.json')
        if gate['widths'] != expected:
            raise ValueError('Missing gate width')
        for width in expected:
            data = read(folder/f'parity_{width}.json')
            if data['width'] != width or set(data['maxima']) != {'32','128','512','1024'}:
                raise ValueError('Missing probability cell')
        if i == 1 and set(gate['gradients']) != {'3','8','1024'}:
            raise ValueError('Missing full-length reference')
        short = read(folder/f'short_{i}.json')
        trace = read(folder/f'trace_{i}.json')
        if (short['seed'] != SEEDS[i] or short['parameters'] != 596049920 or short['master_sgd_slots'] != 310
                or short['replay']['tokens'] != trace['valid_tokens'] or not 0 <= short['replay']['max_abs'] <= 2e-6
                or len(short['short']) != 8 or len(short['shift']) != 4 or len(short['arm_delta']) != 4
                or not all(0 <= x['max_error'] <= 1e-12 for x in short['shift'])
                or not all(0 <= x['rel_l2'] <= .015625 for x in short['short'])
                or not all(0 <= x['difference_relative_to_larger_arm'] <= .015625 for x in short['arm_delta'])):
            raise ValueError('Failed independent behavior or short gradient gate')


def decision(dispatch, result, measured_at):
    forecast = plan(result['timings'], measured_at)
    return dict(dispatch, tier=forecast['tier'], forecast=forecast, error_bounds=result['error_bounds'],
                qualification_sha256=digest(result), timings=result['timings'])


def validate_decision(folder, checksum):
    dispatch = verify_dispatch(folder, checksum)
    chosen = read(PREFLIGHT/'decision.json')
    evidence = read(PREFLIGHT/'qualification.json')
    config = decision(dispatch, evidence, chosen['forecast']['measured_at'])
    if (config != chosen or config['tier'] not in ('standard', 'large')
            or read(PREFLIGHT/'sealed.json') != {'decision':digest(config)}
            or (PREFLIGHT/'stop.json').exists()):
        raise ValueError('Missing or invalid timing and execution freeze')
    return config


def preflight(dispatch):
    from qualification11 import qualify, _stage
    PREFLIGHT.mkdir(parents=True, exist_ok=True)
    with (PREFLIGHT/'run.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        os.environ['GSC_LOCK'] = str(lock.fileno())
        publish(PREFLIGHT/'dispatch.json', dispatch)
        if (PREFLIGHT/'stop.json').exists() or (job.FORMAL/'stop.json').exists():
            raise RuntimeError('Persistent stop exists')
        if (PREFLIGHT/'sealed.json').exists():
            return validate_decision(job.RELEASE, os.environ['GSC_FREEZE'])
        if (job.FORMAL/'execution_freeze.json').exists():
            raise ValueError('Missing qualification seal after execution freeze')
        attempt = PREFLIGHT/'invocations'/uuid.uuid4().hex
        attempt.mkdir(parents=True)
        def run_group(name, work, entry, args):
            job.run_phase(name, attempt, PREFLIGHT, END, engineering=[entry, str(work), args])
        def gates(work):
            job.run_phase('gate', work, PREFLIGHT, END)
            job.run_phase('short', work, PREFLIGHT, END, engineering=['short_probe11.py', str(work), ['0']])
            numerical_gate(work)
        try:
            status = job.verify_inputs(job.RELEASE)
            publish(attempt/'hardware.json', status)
            if status['free_bytes'] < 2*596049920*4*(96+12):
                raise OSError('Not enough persistent storage for qualification and paired snapshots')
            gate, seal = _stage(PREFLIGHT, 'numerical', digest(dispatch), END, gates)
            numerical_gate(gate)
            publish(PREFLIGHT/'numerical.json', {'receipt':seal})
            evidence = qualify(PREFLIGHT, job.RELEASE, run_group, END)
            path = PREFLIGHT/'decision.json'
            when = read(path)['forecast']['measured_at'] if path.exists() else time.time()
            config = decision(dispatch, evidence, when)
            publish(path, config)
            print('BLIND_TIMING', json.dumps(config['forecast']), flush=True)
            if config['tier'] == 'BLOCKED':
                raise ValueError('Neither frozen tier fits remaining time')
            publish(PREFLIGHT/'sealed.json', dict(decision=digest(config)))
            return config
        except Exception as exc:
            failure = dict(error=traceback.format_exc(), at=time.time(), attempt=attempt.name)
            publish(attempt/'interruption.json', failure)
            if isinstance(exc, TimeoutError) or not isinstance(exc, OSError):
                status = 'BLOCKED' if isinstance(exc, TimeoutError) or 'Neither frozen tier' in str(exc) else 'FAILED'
                publish(PREFLIGHT/'stop.json', dict(failure, status=status))
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dispatch-sha256')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--check-test', action='store_true')
    group.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check_test or args.check:
        if args.check_test == dual():
            raise ValueError('Unexpected device mapping')
        job.verify_release(job.RELEASE)
        if args.dispatch_sha256:
            verify_dispatch(job.RELEASE, args.dispatch_sha256)
        status = job.verify_inputs(job.RELEASE)
        status.pop('smi')
        print(json.dumps(status))
        return
    if not dual() or [pair_for(i) for i in range(3)] != PAIRS:
        raise ValueError('Three independent pairs required')
    if not START <= time.time() < END:
        raise TimeoutError('Outside the six-card window')
    dispatch = verify_dispatch(job.RELEASE, args.dispatch_sha256)
    os.environ['GSC_FREEZE'] = args.dispatch_sha256
    for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(number, job.interrupt)
    signal.setitimer(signal.ITIMER_REAL, max(.01, END-time.time()))
    config = preflight(dispatch)
    os.environ['GSC_TIMINGS'] = json.dumps(config['timings'])
    job.launch(job.FORMAL, config)


if __name__ == '__main__':
    main()
