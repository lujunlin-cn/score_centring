"""Run one author_smoke paired SGD step and a fresh-interpreter reload per NPU pair."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from probe import NAME, RELEASE, RELEASE_SHA, ROOT


def inventory():
    if sha256((RELEASE/'release.json').read_bytes()).hexdigest() != RELEASE_SHA:
        raise ValueError('Unexpected frozen dependencies')
    sys.path.insert(0, str(RELEASE/'code'))
    from job11 import physical_devices, verify_release
    from runtime11 import SEEDS, pair_for
    verify_release(RELEASE)
    info = subprocess.check_output(['npu-smi', 'info'], timeout=25, text=True)
    physical = physical_devices(info, 6)
    os.environ['GSC_LAYOUT'] = 'six'
    pairs = [pair_for(i) for i in range(3)]
    return dict(model=NAME, source='author_smoke', steps=1, seeds=list(SEEDS), pairs=pairs,
                physical_ids=physical, visible=os.environ.get('ASCEND_VISIBLE_DEVICES'), smi=info,
                release=RELEASE_SHA, scripts={p.name: sha256(p.read_bytes()).hexdigest()
                                              for p in sorted(Path(__file__).parent.glob('*.py'))})


def terminate(workers):
    # Each controller owns its sampler and spawn children in a dedicated process group.
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for proc in workers:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        for proc in workers:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass


def phase(folder, name, pairs, commands):
    workers = []
    started = time.monotonic()
    next_sample = started
    try:
        for slot, (pair, command) in enumerate(zip(pairs, commands, strict=True)):
            env = dict(os.environ, GSC_ACCEPT17_SLOT=str(slot), ASCEND_RT_VISIBLE_DEVICES=pair,
                       EXP002_PAIR=pair, GSC_OPT_SMALL_PAGES='1')
            script, *args = command
            argv = [sys.executable, '-Bu', str(Path(__file__).with_name(script)), *args]
            with (folder/f'{name}_{slot}.log').open('xb') as log:
                workers.append(subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT,
                                                start_new_session=True))
            print('BEGIN', name, slot, pair, workers[-1].pid, flush=True)
        while True:
            codes = [p.poll() for p in workers]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f'Check {folder}/{name}_*.log for pair failure {codes}')
            if all(code == 0 for code in codes):
                elapsed = time.monotonic() - started
                print('END', name, elapsed, flush=True)
                return elapsed
            if time.monotonic() >= next_sample:
                status = subprocess.run(['npu-smi', 'info'], capture_output=True, text=True, timeout=25)
                with (folder/'devices.jsonl').open('a') as f:
                    print(json.dumps(dict(at=time.time(), phase=name, codes=codes,
                                          smi=status.stdout, returncode=status.returncode)), file=f)
                next_sample = time.monotonic()+30
            time.sleep(2)
    except BaseException:
        terminate(workers)
        raise


def check_step(run, seed, pair):
    from runtime11 import read
    folder = ROOT/run
    step = read(folder/'result.json')
    for loc in (folder, folder/'worker_A', folder/'worker_B'):
        info = read(loc/'environment.json')
        if info['seed'] != seed or info['visible'] != pair or info['process_thp_disabled'] != 1:
            raise ValueError('Unexpected seed, device pair or host setting')
    stats = step['stats']
    if not stats['mixed_groups'] or len(step['timing']) != 8 or len(set(step['keys'])) != 8:
        raise ValueError('Missing groups or learning signal')
    if stats['valid_tokens'] != sum(row['tokens'] for row in step['timing']):
        raise ValueError('Token count changed')
    for i, row in enumerate(step['timing']):
        for arm in 'AB':
            if row['arms'][arm]['trace_sha256'] != step['keys'][i]:
                raise ValueError('Unpaired behavior')
    for arm in 'AB':
        update = step['updates'][arm]['update']
        if not all(0 < update[k] < math.inf for k in ('norm', 'delta_l2')):
            raise ValueError('Invalid gradient or parameter update')
    return dict(run=run, seed=seed, pair=pair, stats=stats, updates=step['updates'],
                checkpoint=step['checkpoint'], seconds=step['total_s'],
                valid_tokens_per_s=stats['valid_tokens']/step['total_s'],
                peak_learner_bytes={a: max(m['arms'][a]['peak'] for m in step['timing']) for a in 'AB'})


def main(label):
    info = inventory()
    from runtime11 import publish, read
    folder = ROOT/label
    folder.mkdir(exist_ok=False)
    publish(folder/'run_manifest.json', info)
    names = [f'{label}-s{i}' for i in range(3)]
    commands = [('paired_step.py', n, 'process') for n in names]
    commands[0] += ('--reference', 'step01ref')
    wall = phase(folder, 'update', info['pairs'], commands)
    rows = [check_step(*args) for args in zip(names, info['seeds'], info['pairs'], strict=True)]
    if len({row['stats']['q_sha256'] for row in rows}) != 3:
        raise ValueError('Seed pairs shared a sampling stream')
    publish(folder/'updates.json', rows)
    reloads = [('paired_step.py', n+'-reload', 'restore', '--reference', n) for n in names]
    restore_wall = phase(folder, 'restore', info['pairs'], reloads)
    for row, run in zip(rows, names, strict=True):
        receipt = read(ROOT/(run+'-reload')/'restored.json')
        if receipt['run'] != run or receipt['arms'] != 2 or receipt['groups'] != 8:
            raise ValueError('Incomplete replay')
        row['restore'] = receipt
    publish(folder/'result.json', dict(pairs=rows, update_wall_s=wall, restore_wall_s=restore_wall,
                                       total_valid_tokens_per_s=sum(r['stats']['valid_tokens'] for r in rows)/wall))
    print('VERIFIED', folder/'result.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('label')
    arg = parser.parse_args()
    if not re.fullmatch('[a-z][a-z0-9-]{1,39}', arg.label):
        parser.error('Choose a fresh lowercase engineering name')
    main(arg.label)
