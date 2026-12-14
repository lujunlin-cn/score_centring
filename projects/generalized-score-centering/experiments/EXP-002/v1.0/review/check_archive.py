"""Offline checks of the pre-v1.0 archives. Prints a record to stdout, no NPU or model access."""
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time

REV = '777323dafa73c357d8beba265d994fbb70a7c638'
PROJECT = 'projects/generalized-score-centering'
REPO = Path(__file__).resolve().parents[6]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(path):
    with path.open(encoding='utf8', newline='') as stream:
        return list(csv.DictReader(stream))


def grouped(path, category):
    buckets = collections.defaultdict(list)
    for row in read_csv(path):
        buckets[row['model'] + '/' + row.get(category, 'D')].append(int(row['correct']))
    return {key: dict(groups=len(a), correct=sum(a), mixed=sum(0 < k < 8 for k in a),
                      at_least_two_of_each=sum(2 <= k <= 6 for k in a)) for key, a in buckets.items()}


def run(root):
    paths = subprocess.check_output(['git', 'ls-tree', '-rz', '--name-only', REV, '--', PROJECT],
                                    cwd=REPO).decode().strip('\0').split('\0')
    refs = ''.join(REV + ':' + path + '\n' for path in paths)
    stream = io.BytesIO(subprocess.check_output(['git', 'cat-file', '--batch'], cwd=REPO, input=refs.encode()))
    for name in paths:
        oid, kind, length = stream.readline().split()
        check(kind == b'blob' and (root / name).resolve().is_relative_to(root.resolve()), name)
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(stream.read(int(length)))
        check(stream.read(1) == b'\n', name)
    project = root / PROJECT
    exp = project / 'experiments'
    base = exp / 'EXP-002'
    v6 = base / 'v0.6'
    v5 = base / 'v0.5'
    v4 = base / 'v0.4/runs/RUN-001'
    math_run = exp / 'EXP-001/runs/RUN-001'
    stats = collections.Counter()
    docs = []
    for path in sorted(project.rglob('*')):
        if not path.is_file():
            continue
        stats[path.suffix] += 1
        if path.suffix == '.md':
            docs.append(path.read_text(encoding='utf8'))
        if path.suffix == '.json':
            json.loads(path.read_bytes())
        if path.name.endswith('.tar.gz'):
            with tarfile.open(path) as tf:
                tf.getmembers()
    results = dict(run_id='TASK-032-archive-review', status='completed', workspace=PROJECT,
                   data=dict(inventory=dict(sorted(stats.items())), files=stats.total(),
                             project_tree=subprocess.check_output(['git', 'rev-parse', REV+':'+PROJECT], cwd=REPO, text=True).strip(),
                             markdown_docs=len(docs)), code_version=REV,
                   environment=dict(python=platform.python_version(), platform=platform.platform(), device='CPU',
                                    seeds='replayed from frozen records, no training'), commands=[],
                   expected_artifacts=['source comparisons', 'prompt counts', 'per-step summaries'],
                   exit_status=0, log_path='reproduction_manifest.json#/commands')
    pins = {}
    for folder, name in ((math_run, 'source_sha256'), (v4, 'archives_sha256'), (v5, 'sha256'), (v6, 'files')):
        data = json.loads((folder / 'run_manifest.json').read_bytes())[name]
        for filename, expected in data.items():
            check(sha((folder / filename).read_bytes()) == expected, filename)
        pins[folder.relative_to(exp).as_posix()] = len(data)
    results['matching_digests'] = pins

    def call(folder, *args):
        cmd = [sys.executable, '-B', *args]
        start = time.monotonic()
        completed = subprocess.run(cmd, cwd=folder, env=dict(os.environ, PYTHONUTF8='1',
                                   ASCEND_RT_VISIBLE_DEVICES='', CUDA_VISIBLE_DEVICES=''), capture_output=True)
        log = dict(cwd=folder.relative_to(exp).as_posix(), argv=['python', *cmd[1:]], exit=completed.returncode,
                   wall_s=round(time.monotonic()-start, 3), stdout_sha256=sha(completed.stdout),
                   stderr=completed.stderr.decode('utf8', 'replace').strip())
        results['commands'].append(log)
        check(completed.returncode == 0, log)
        return completed.stdout.replace(b'\r\n', b'\n')

    call(math_run / 'code', '-m', 'unittest', 'discover', '-s', 'tests', '-v', '-f')
    table = read_csv(math_run / 'metrics.csv')
    check(all(r['status']=='CONFIRMED' and float(r['absolute_error']) <= 1e-12 for r in table), 'math')
    results['math'] = dict(count=len(table), by_case=collections.Counter(r['experiment'] for r in table))
    results['attempt_outcomes'] = {p.relative_to(base).as_posix():json.loads(p.read_bytes())['status']
                                   for p in sorted((base / 'runs').rglob('outcome.json'))}
    results['v04'] = grouped(v4/'groups.csv', 'phase')
    call(v5, 'code/recheck.py', 'screen')
    results['v05'] = grouped(v5/'logs/screen_groups.csv', 'cell')
    splits = {}
    with tarfile.open(v5 / 'logs/dataset.tar.gz') as tf:
        for name in json.loads((v5/'data_manifest.json').read_bytes())['splits']:
            ids = [json.loads(line)['semantic_id'] for line in tf.extractfile(name+'.jsonl')]
            check(len(ids)==len(set(ids)), name)
            splits[name] = set(ids)
    check(sum(map(len, splits.values()))==len(set.union(*splits.values())), 'split overlap')
    results['distinct_split_sizes'] = {k:len(v) for k,v in splits.items()}
    parity = call(v6, 'verify_snapshot.py')
    check(parity == (v6 / 'logs/g02_parity_short.csv').read_bytes(), 'g02 parity')
    target = 'g03_confirmation_b.tar.gz'
    frozen = json.loads((v6/'run_manifest.json').read_bytes())
    call(v6, 'verify_confirmation.py', '--snapshot', target, '--pin', frozen['files']['logs/'+target],
         '--output', 'fresh')
    for filename in ('confirmation_results.csv', 'metrics.csv'):
        fresh = read_csv(v6/'fresh'/filename)
        old = read_csv(v6/filename)
        check(all(row in old for row in fresh), 'confirmation: '+filename)
    results['v06_confirmation'] = grouped(v6/'fresh/confirmation_results.csv', None)
    steps = []
    for label in ['start', 'two_steps', 'three_steps', 'stopped']:
        path = 'logs/formal_'+label+'_20261214.tar.gz'
        out = ['--csv','fresh/steps.csv'] if label=='stopped' else []
        snapshot = json.loads(call(v6, 'engineering/verify_formal_progress.py', path, *out))
        steps.append(snapshot['totals']['steps'])
    results['nested_step_counts'] = steps
    check(snapshot['totals'] == frozen['formal_totals'], 'formal totals')
    table = read_csv(v6/'fresh/steps.csv')
    check(table == read_csv(v6/'engineering/formal_progress_20261214.csv'), 'step CSV')
    accepted = {(r['seed'], int(r['step'])) for r in table}
    rows = []
    with tarfile.open(v6/path) as tf:
        for name in tf.getnames():
            if name.startswith('formal/') and '/logs/group_' in name:
                g = json.load(tf.extractfile(name))
                if (name.split('/')[2], g['step']) in accepted:
                    rows.append(g)
    outcomes = [o for r in rows for o in r['outcomes']]
    totals = snapshot['totals']
    check(len(rows)==totals['groups'] and len(outcomes)==totals['responses'] and
          sum(len(o['tokens']) for o in outcomes)==totals['valid_tokens'] and
          sum(o['reward'] for o in outcomes)==totals['correct'], 'independent recount')
    results['committed'] = dict(**totals, distinct_ids=len({r['semantic_id'] for r in rows}),
        histogram_correct_per_group=collections.Counter(sum(r['rewards']) for r in rows),
        outcomes=collections.Counter(o['reason'] for o in outcomes), truncated=sum(o['truncated'] for o in outcomes),
        mean_seed_step_s=statistics.mean(float(r['elapsed_s']) for r in table),
        clipped_steps={a:sum(float(r[a+'_norm'])>1 for r in table) for a in 'AB'})
    clocks = json.loads(call(v6, 'engineering/estimate_dec14.py', '--concurrent'))
    results['timing_anchors'] = [{k:r[k] for k in ('seed','estimated_step_s','A_learner_h','B_learner_h',
                                   'initial_with_eval_h','trained_with_eval_h','evaluation_per_label_h')}
                                 for r in clocks['scenarios'] if r['model']=='Qwen3-0.6B' and
                                 r['mix']=='confirmation' and r['train_fraction']==r['diagnostic_fraction']==0.5]
    results['historical_preflight'] = {}
    for folder in sorted((exp/'EXP-003/preflight/runs').glob('RUN-*')):
        d = json.loads((folder/'run_manifest.json').read_bytes())
        # The two raw bundles are local supplements. Git contains their pinned digests and CSVs.
        raw_file = REPO / folder.relative_to(root) / d['raw']
        if raw_file.is_file():
            check(sha(raw_file.read_bytes()) == d['sha256'], folder.name)
        rows = read_csv(folder/'metrics.csv')
        results['historical_preflight'][folder.name] = dict(local_bundle=d['sha256'] if raw_file.is_file() else 'NOT VERIFIED',
                                                            gates=collections.Counter(r['gate'] for r in rows),
                                                            max_abs=max(float(r['max_abs']) for r in rows))
    return results


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as directory:
        print(json.dumps(run(Path(directory)), indent=2, allow_nan=False))
