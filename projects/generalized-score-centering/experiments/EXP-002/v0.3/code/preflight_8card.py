"""Run the eight-device preflight with a barrier between each gate."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

from build_data import record, rows, sha
from merge_parity import merge
from reward_gate import arms, summarize
from validate_8card_plan import validate
from verify_archive import restore_data
from verify_inputs import BATCHES, MANIFESTS, MODELS, verify_matrix

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
DEFAULT_ROOT = Path('/root/work/filestorage/hajimi2026')


def now():
    return datetime.now(timezone.utc).isoformat()


def manifest_io(operation, *args, **kwargs):
    # Windows can briefly deny either a read or a rename during atomic publication.
    for attempt in range(6):
        try:
            return operation(*args, **kwargs)
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.02 * 2**attempt)


def save_manifest(out, manifest):
    tmp = out / 'run_manifest.tmp'
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    manifest_io(tmp.replace, out / 'run_manifest.json')
    # The atomic rename commits this status even when the submitting terminal has closed.
    try:
        print(now(), manifest['stage'], manifest['status'], flush=True)
    except (OSError, ValueError):
        pass


def jobs_for(stage, pairs, widths=None, *, parity_dir='parity/merged'):
    for pair in pairs:
        model = pair['model']
        visible = ','.join(map(str, pair['devices']))
        key = 'pair_' + visible.replace(',', '_')
        folder = f'{stage}/{key}'
        if stage == 'parity':
            args = ['parity.py', folder, '--model', model]
            for size in pair['batches']:
                args.extend(['--batch', str(size)])
            worker = ROOT.parents[1] / 'EXP-003/preflight/alignment'
            if worker.is_dir():
                args.extend(['--legacy-root', str(worker)])
        elif stage == 'gradient':
            if 8 not in pair['batches']:
                continue
            args = ['gradient_gate.py', parity_dir, folder, '--model', model]
        elif stage == 'reward':
            args = ['reward_gate.py', model, str(pair['reward_start']), str(widths[model]), folder]
        elif stage == 'recovery':
            if 8 not in pair['batches']:
                continue
            folders = [job['folder'] for job in jobs_for('reward', pairs, widths) if job['model'] == model]
            args = ['recovery_gate.py', model, folder, *folders]
        else:
            raise ValueError(stage)
        yield dict(key=key, model=model, visible=visible, args=args, folder=folder)


def stop_children(children):
    for child in children:
        if os.name == 'posix':
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        elif child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()
        if os.name == 'posix':
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def interrupt(signum, frame):
    raise SystemExit(128 + signum)


def run_parallel(out, stage, jobs, *, check_peer=None):
    children = {}
    try:
        for job in jobs:
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=job['visible'], EXP002_PAIR=job['visible'])
            script, *args = job['args']
            command = [sys.executable, '-Bu', str(CODE / script), *args]
            log = out / 'logs' / f"{stage}_{job['key']}.log"
            with log.open('xb') as stream:
                child = subprocess.Popen(command, env=env, cwd=out, stdout=stream, stderr=subprocess.STDOUT,
                                         start_new_session=os.name == 'posix')
            children[child] = log
        while children:
            if check_peer is not None:
                check_peer()
            for child, log in list(children.items()):
                code = child.poll()
                if code is None:
                    continue
                if code:
                    raise RuntimeError(f'{log.name} exited {code}')
                del children[child]
            if children:
                time.sleep(0.25)
    finally:
        stop_children(children)


def verify_gradients(out, jobs, matrix):
    widths = {}
    hashes = {(row['model'], row['batch']): row['q_sha256'] for row in matrix if row['length'] == 1024}
    for job in jobs:
        name = job['model']
        folder = out / job['folder']
        result = json.loads((folder / 'summary.json').read_text())
        if set(result['models']) != {name} or not 0 <= result['scalar_grad_error'] <= 1e-12:
            raise ValueError(f'Invalid gradient summary for {name}')
        info = result['models'][name]
        batch = info['batch']
        if batch not in BATCHES or set(info['long']) != set(arms(name)) or set(info['short']) != set(arms(name)):
            raise ValueError(f'Incomplete gradient evidence for {name}')
        for arm, stats in info['long'].items():
            raw = json.loads((folder / f'{name}_{batch}_{arm}_long.json').read_text())
            short = json.loads((folder / f'{name}_{arm}_short.json').read_text())
            if (stats['q_sha256'] != hashes[name, batch] or not math.isfinite(stats['norm'])
                    or stats['norm'] <= 0 or raw['norm'] != stats['norm'] or stats['elements'] <= 0
                    or len(raw['data']) != stats['tensors'] or set(raw['data']) != set(short['cached']['data'])):
                raise ValueError(f'Invalid long gradient evidence for {name} {arm}')
        widths[name] = batch
    return widths


def load_tokenizer(data, name):
    from transformers import AutoTokenizer
    weights = json.loads((data / 'weights.json').read_text())
    return AutoTokenizer.from_pretrained(weights[name]['path'], local_files_only=True)


def verify_rewards(out, jobs, models=MODELS):
    questions = rows(out / 'data/validation.jsonl')
    summaries = {}
    for name in models:
        groups = []
        prompts = rows(out / 'data' / f'{name}_validation.jsonl')
        for job in jobs:
            if job['model'] != name:
                continue
            for path in sorted((out / job['folder']).glob('group_[0-9][0-9].json')):
                group = json.loads(path.read_text())
                if group['prompt'] != prompts[group['index']]:
                    raise ValueError('Reward prompt mismatch')
                groups.append(group)
        summaries[name] = summarize(name, groups, questions, load_tokenizer(out / 'data', name))
    record(out / 'reward/summary.json', summaries)
    if not all(item['passed'] for item in summaries.values()):
        raise RuntimeError('Reward gate failed. See reward/summary.json and per-group outputs.')


def verify_recovery(out, jobs):
    verified = {}
    for job in jobs:
        name = job['model']
        folder = out / job['folder']
        result = json.loads((folder / 'summary.json').read_text())
        if (result['model'] != name or set(result['arms']) != set(arms(name))
                or result['replayed_after_restore'] != 8 or len(result['token_counts']) != 8):
            raise ValueError('Incomplete checkpoint replay')
        for arm, state in result['arms'].items():
            step = state['step']
            if (sha(folder / f'{arm}.pt') != state['sha256'] or step['valid_tokens'] != sum(result['token_counts'])
                    or not math.isfinite(step['delta_l2']) or step['delta_l2'] <= 0):
                raise ValueError(f'Invalid update or checkpoint for {name} {arm}')
        verified[name] = result
    record(out / 'checkpoint_manifest.json', verified)


def execute(out, plan, manifest):
    pairs = plan['preflight_pairs']
    widths = None
    for stage in ('parity', 'gradient', 'reward', 'recovery'):
        jobs = list(jobs_for(stage, pairs, widths))
        manifest['stage'] = stage
        manifest['jobs'][stage] = jobs
        save_manifest(out, manifest)
        (out / stage).mkdir()
        run_parallel(out, stage, jobs)
        if stage == 'parity':
            merged = out / 'parity/merged'
            merge([out / job['folder'] for job in jobs], merged)
            matrix = verify_matrix(merged, out / 'data')
        elif stage == 'gradient':
            widths = verify_gradients(out, jobs, matrix)
            manifest['verified_microbatch'] = widths
        elif stage == 'reward':
            verify_rewards(out, jobs)
        else:
            verify_recovery(out, jobs)
            manifest['validation_updates_per_arm'] = 1
        manifest['passed'].append(stage)
        save_manifest(out, manifest)


def prepare(out, *, models=MODELS, cards=8):
    restore_data(ROOT, out)
    weights = json.loads((out / 'data/weights.json').read_text())
    pins = json.loads((CODE / 'model_pins.json').read_text())
    if sorted(Path(pin['path']).name for pin in pins) != sorted(MODELS):
        raise ValueError('Incomplete model pin list')
    for pin in pins:
        path = Path(pin['path'])
        if path.name not in models:
            continue
        saved = weights[path.name]
        if pin['path'] != saved['path'] or pin['hashes'] != saved['sha256']:
            raise ValueError('Model pins differ from the archive')
        for filename, expected in pin['hashes'].items():
            if sha(path / filename) != expected:
                raise ValueError(f'Changed model input {path / filename}')
    device_info = subprocess.check_output(['npu-smi', 'info'], text=True)
    (out / 'logs/devices.txt').write_text(device_info, encoding='utf-8')
    if device_info.count('910B2') < cards:
        raise RuntimeError(f'Expected {cards} 910B2 cards. See logs/devices.txt')
    visible = os.environ.get('ASCEND_RT_VISIBLE_DEVICES')
    if visible and visible != ','.join(map(str, range(cards))):
        raise RuntimeError(f'Conflicting parent device visibility {visible}')


def make_manifest(plan, topology):
    files = [*CODE.glob('*.py'), CODE / 'model_pins.json', ROOT / f'device_plan_{topology}.json',
             ROOT / f'launch_{topology}_preflight.sh', ROOT / 'spec_v0_3.md', ROOT / 'protocol_freeze.md']
    return dict(mode='preflight_only', topology=topology, status='RUNNING', stage='prepare', jobs={}, passed=[],
                started=now(), command=sys.argv, python=sys.version, system=platform.platform(),
                code={path.relative_to(ROOT).as_posix(): sha(path) for path in sorted(files)},
                inputs=MANIFESTS, plan=plan, training_updates=0)


def run(out, plan):
    manifest = make_manifest(plan, '8card')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'logs').mkdir()
    save_manifest(out, manifest)
    try:
        prepare(out)
        execute(out, plan, manifest)
    except BaseException as exc:
        manifest.update(status='BLOCKED', error=repr(exc))
        raise
    else:
        manifest.update(status='GATES_PASSED')
    finally:
        manifest['finished'] = now()
        save_manifest(out, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path, nargs='?')
    parser.add_argument('--plan', action='store_true', help='Print the device allocation and exit')
    args = parser.parse_args()
    plan = validate(ROOT / 'device_plan_8card.json')
    if args.plan:
        print(json.dumps(plan, indent=2))
    else:
        signal.signal(signal.SIGTERM, interrupt)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        base = Path(os.getenv('HX_EXP_ROOT', DEFAULT_ROOT))
        output = args.output or base / 'workspaces' / f'exp002-v03-8card-{stamp}'
        run(output.resolve(), plan)
