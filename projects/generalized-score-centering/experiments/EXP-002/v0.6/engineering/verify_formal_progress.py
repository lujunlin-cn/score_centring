"""Check committed 0.6B paired updates against frozen train inputs and host receipts.

Run from v0.6 with python -B engineering/verify_formal_progress.py logs/FILE.tar.gz
The CLI checks a single formal round. A live snapshot can contain a partial next
step. Only completed journals count. Checkpoint payloads remain on the cluster.
"""
import argparse
import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys
import tarfile

from verify_acceleration_14 import canonical, digest, micro_seeds, read_archive, require, valid_hash

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verify_confirmation import verify_trajectory
from interfaces import advantages

MODEL = 'Qwen3-0.6B'
ARMS = ['A', 'B']
FREEZE = 'dd2bc523f1d12c5fa2039f14618c02228b4871b87d842c9b43db7b379b9fd1c0'
INPUTS = ROOT / 'logs' / 'formal_train_inputs_20261214.tar.gz'


def train_inputs(pins):
    tables = []
    with tarfile.open(INPUTS) as source:
        for prefix, name in (('', 'data_manifest.json'), (MODEL+'_', MODEL+'.json')):
            manifest = source.extractfile(name).read()
            require(digest(manifest) == pins[name], 'Input manifest changed')
            train = json.loads(manifest)['splits']['train']
            raw = source.extractfile(prefix+'train.jsonl').read()
            require(digest(raw) == train['sha256'], 'Training split changed')
            rows = [json.loads(line) for line in raw.splitlines()]
            require(len(rows) == train['count'] == 18897, 'Wrong input size')
            tables.append(rows)
    return tables


def agreement(receipts, name):
    first, second = receipts
    require(first['_hashes'][name] == second['_hashes'][name], f'A/B receipt mismatch {name}')
    return first[name]


def check_group(group, pair, group_hash, question, prompt, seed, pos):
    sid = question['semantic_id']
    require(group['semantic_id'] == sid and group['width'] == 2 and group['prompt'] == prompt
            and group['seeds'] == micro_seeds(seed, 'training', sid), 'Incorrect prompt or RNG')
    require(group['position'] == pos and group['step'] == pos//8+1 and 0 <= group['row_error'] <= 2e-6,
            'Incorrect group position or probability normalization')
    outcomes = group['outcomes']
    require(len(outcomes) == 8 and len(pair['parts']) == 4 and pair['trace'] == group_hash,
            'Invalid paired trace')
    for item in outcomes:
        verify_trajectory(item, question)
    lengths = [len(item['tokens']) for item in outcomes]
    for i, part in enumerate(pair['parts']):
        require(part['lengths'] == lengths[2*i:2*i+2] and valid_hash(part['ids']) and valid_hash(part['q']),
                'Invalid token or q receipt')
    rewards = [item['reward'] for item in outcomes]
    require(group['rewards'] == rewards and group['advantages'] == advantages(rewards)
            and group['valid_tokens'] == sum(lengths)
            and group['q_sha256'] == canonical([item['q_sha256'] for item in outcomes]),
            'Invalid reward, advantage, length or q digest')


def verify_update(log, receipts, step, groups, streak):
    key = f'update_{step:02d}.json'
    update = log[key]
    counts = [group['valid_tokens'] for group in groups]
    mixed = sum(len(set(group['rewards'])) > 1 for group in groups)
    correct = sum(sum(group['rewards']) for group in groups)
    collapsed = sum(len({r['token_sha256'] for r in g['outcomes']}) == 1 for g in groups)
    hashes = [log['_hashes'][f"group_{g['position']:03d}.json"] for g in groups]
    streak = 0 if mixed else streak + 1
    require(streak < 4, 'Update after four empty batches')
    batch = dict(model=MODEL, seed=update['seed'], step=step, prompt_groups=8, responses=64,
                 correct=correct, positive_rate=correct/64, mixed_groups=mixed, empty_streak=streak,
                 collapse_rate=collapsed/8, valid_tokens=sum(counts), mean_length=sum(counts)/64,
                 groups_sha256=hashes, q_sha256=canonical([group['q_sha256'] for group in groups]))
    require(agreement(receipts, f'ready_{step:02d}.json') == dict(batch=batch, counts=counts)
            and all(update[k] == value for k, value in batch.items()), 'Batch mismatch')
    require(agreement(receipts, f'journal_{step:02d}.json') == log['_hashes'][key], 'Invalid journal')
    require(list(update['arms']) == ARMS and 0 < update['elapsed_s'] < math.inf, 'Invalid arm or time')
    for arm, host in zip(ARMS, receipts):
        stats = update['arms'][arm]
        require(stats == host[key]['result'] and stats['valid_tokens'] == sum(counts), 'Bad update receipt')
        norm, delta, changes = stats['norm'], stats['delta_l2'], stats['bf16_changes']
        require(0 <= norm < math.inf and 0 <= delta < math.inf and changes >= 0, 'Nonfinite SGD record')
        require(min(norm, delta) > 0 if mixed else not any((norm, delta, changes)), 'Invalid SGD signal')
    peak = [max(a, b) for a, b in zip(*(r[key]['peak'] for r in receipts), strict=True)]
    require(len(peak) == 2 and min(peak) > 0 and peak == update['peak_bytes'], 'Peak allocation mismatch')
    return streak


def verify_seed(files, pairs, frozen, inputs, seed):
    questions, prompts = inputs
    case = f'formal/{MODEL}/{seed}'
    config = files[case]['run_manifest.json']
    require(config == dict(model=MODEL, seed=seed, width=2, arms=ARMS, execution_sha256=FREEZE),
            'Case binding mismatch')
    schedule_seed = int(canonical([seed, 'schedule'])[:16], 16) & ((1 << 63) - 1)
    indices = random.Random(schedule_seed).sample(range(len(questions)), 512)
    plan = [dict(index=i, semantic_id=questions[i]['semantic_id']) for i in indices]
    require(plan == files[case]['schedule.json'], 'Schedule mismatch')
    receipts = [files[f'{pairs}/{seed}/{arm}'] for arm in ARMS]
    identity = canonical([config, plan])
    require(agreement(receipts, 'identity.json') == dict(identity=identity, weights=frozen['inputs']['weights.json']),
            'Invalid identity')
    log = files[f'{case}/logs']
    require('stopped.json' not in log, 'Recorded training stop')
    checks = files[f'{case}/checkpoints']
    history, steps, checkpoints = [], [], []
    reasons = Counter()
    streak = 0
    updates = sorted(k for k in log if k.startswith('update_'))
    require(0 < len(updates) <= 64, 'Unexpected update count')
    for step, key in enumerate(updates, 1):
        require(key == f'update_{step:02d}.json' and log[key]['seed'] == seed, 'Out-of-order update')
        groups = []
        for pos in range((step-1)*8, step*8):
            name = f'group_{pos:03d}.json'
            group = log[name]
            i = indices[pos]
            check_group(group, agreement(receipts, name), log['_hashes'][name], questions[i], prompts[i], seed, pos)
            reasons.update(item['reason'] for item in group['outcomes'])
            groups.append(group)
        streak = verify_update(log, receipts, step, groups, streak)
        history.append(log['_hashes'][key])
        update = log[key]
        details = {k: update[k] for k in ('step', 'correct', 'mixed_groups', 'collapse_rate', 'valid_tokens',
                                           'arms', 'elapsed_s', 'finished', 'q_sha256')}
        details['max_row_error'] = max(g['row_error'] for g in groups)
        details['zero_reward_tokens'] = sum(g['valid_tokens'] for g in groups if not any(g['rewards']))
        details['zero_reward_groups'] = sum(not any(g['rewards']) for g in groups)
        steps.append(details)
        index = f'step_{step:02d}.json'
        if step % 8 == 0 and (index in checks or step < len(updates)):
            pair = checks[index]
            require(list(pair) == ARMS and agreement(receipts, f'step_{step:02d}_verified.json') == canonical(pair),
                    'Missing checkpoint agreement')
            for arm, host in zip(ARMS, receipts):
                saved = pair[arm]
                metadata = dict(identity=identity, step=step, arm=arm, traces=history)
                require(saved == host[index] and saved['metadata'] == metadata and valid_hash(saved['sha256'])
                        and valid_hash(saved['bf16']) and re.fullmatch(f'step_{step:02d}_[a-f0-9]{{32}}/{arm}\\.pt',
                                                                       saved['path']), 'Bad checkpoint index')
            checkpoints.append(step)
    return dict(seed=seed, completed_steps=len(steps), checkpoint_indices=checkpoints,
                reasons=dict(reasons), updates=steps)


def verify_stop(notice, nodes, frozen, cases, totals):
    require(notice['status'] == 'PARTIAL' and notice['freeze_sha256'] == FREEZE
            and notice['code_commit'] == frozen['git'] and all(node['run_id'] == notice['run_id'] for node in nodes),
            'Stop notice belongs to a different run')
    recorded_nodes = [{key: node[key] for key in ('node', 'host', 'pid', 'status', 'finished', 'error')}
                      for node in nodes]
    require(notice['nodes'] == recorded_nodes and all(node['status'] == 'BLOCKED' for node in nodes)
            and nodes[0]['error'] == 'SystemExit(143)' and 'Peer blocked at cases_0: SystemExit(143)' in nodes[1]['error'],
            'Expected the recorded operator stop and peer exit')
    recorded_cases = []
    for case in cases:
        steps = case['updates']
        counts = {key: sum(step[key] for step in steps) for key in ('correct', 'mixed_groups', 'valid_tokens')}
        recorded_cases.append(dict(seed=case['seed'], updates=len(steps), groups=8*len(steps), responses=64*len(steps),
                                   last_finished=steps[-1]['finished'], **counts))
    require(notice['cases'] == recorded_cases and notice['checkpoints'] == []
            and all(case['completed_steps'] < 8 and not case['checkpoint_indices'] for case in cases),
            'Unexpected progress or checkpoint in the pre-checkpoint stop')
    require(notice['committed_updates'] == totals['steps'] and notice['committed_arm_updates'] == totals['arm_updates']
            and notice['committed_groups'] == totals['groups'] and notice['committed_responses'] == totals['responses']
            and all(notice[k] == totals[k] for k in ('correct', 'mixed_groups', 'valid_tokens')),
            'Stop totals disagree with verified updates')


def verify(path, expected):
    tables = defaultdict(list)
    files = read_archive(path, expected, tables)
    root = files['formal']
    frozen = root['execution_freeze.json']
    require(root['_hashes']['execution_freeze.json'] == FREEZE and
            digest((ROOT/'execution_freeze_20261214.json').read_bytes()) == FREEZE, 'Formal freeze changed')
    # The shutdown bundle stores the same pinned release under a singular prefix.
    releases = [f"{folder}/{frozen['git'][:7]}" for folder in ('release', 'releases')]
    source, = [files[key] for key in releases if key in files]
    require(source['release.json'] == dict(commit=frozen['git'], files=frozen['code']) and
            source['_hashes']['release.json'] == frozen['release_sha256'], 'Release mismatch')
    sessions = {k.split('/')[2] for k in files if k.startswith('formal/rounds/')}
    require(len(sessions) == 1, 'This verifier requires one execution round')
    session = sessions.pop()
    base = 'formal/rounds/'+session
    nodes = [files[f'{base}/node_{i}']['run_manifest.json'] for i in range(2)]
    for i, node in enumerate(nodes):
        env = root[f'environment_{i}.json']
        require(node['node'] == i and node['identity'] == session and node['freeze'] == FREEZE
                and node['peer_id'] == nodes[1-i]['instance'] and node['host'] == env['host'] == frozen['gates']['hosts'][i]
                and env['command'][1:] == frozen['commands'][i][1:] and env['freeze'] == canonical(frozen),
                'Node, session or command mismatch')
    inputs = train_inputs(frozen['inputs'])
    cases = [verify_seed(files, base+'/pairs', frozen, inputs, seed) for seed in frozen['seeds']]
    steps = [row for case in cases for row in case['updates']]
    totals = {k: sum(row[k] for row in steps) for k in ('valid_tokens', 'mixed_groups', 'correct')}
    totals['zero_reward_groups'] = sum(row['zero_reward_groups'] for row in steps)
    totals['zero_reward_tokens'] = sum(row['zero_reward_tokens'] for row in steps)
    totals.update(steps=len(steps), responses=64*len(steps), groups=8*len(steps), arm_updates=2*len(steps),
                  max_row_error=max(row['max_row_error'] for row in steps),
                  nonzero_updates=sum(a['delta_l2'] > 0 for row in steps for a in row['arms'].values()))
    stop = root.get('formal_stop_notice_20261214.json')
    if stop is not None:
        names = [item['member'] for item in tables['members']]
        require(not any('/checkpoints/step_' in name or name.startswith('formal/Qwen3-1.7B/')
                        and '/logs/update_' in name for name in names), 'Unexpected checkpoint or 1.7B update')
        verify_stop(stop, nodes, frozen, cases, totals)
    else:
        require(all(node['status'] == 'RUNNING' for node in nodes), 'Unexpected coordinator status')
    return dict(archive=tables['archives'][0], scope='Committed 0.6B paired journals and checkpoint indices',
                session=session, freeze=FREEZE, totals=totals, cases=cases, stop=stop)


def write_csv(path, cases):
    fields = ['step', 'finished', 'elapsed_s', 'valid_tokens', 'correct', 'mixed_groups', 'zero_reward_groups',
              'zero_reward_tokens', 'collapse_rate', 'max_row_error', 'q_sha256']
    metrics = ['norm', 'delta_l2', 'bf16_changes']
    headings = ['seed', *fields, *(f'{arm}_{metric}' for arm in ARMS for metric in metrics)]
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(headings)
        for case in cases:
            for row in case['updates']:
                values = [row[key] for key in fields]
                arm_values = [row['arms'][arm][metric] for arm in ARMS for metric in metrics]
                writer.writerow([case['seed'], *values, *arm_values])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--sha256', help='Defaults to the archive digest in run_manifest.json')
    parser.add_argument('--csv', type=Path, help='Create a new per-step CSV from verified journals')
    args = parser.parse_args()
    pins = json.loads((ROOT/'run_manifest.json').read_bytes())['files']
    pin = args.sha256 or pins['logs/'+args.archive.name]
    require(digest(INPUTS.read_bytes()) == pins['logs/'+INPUTS.name], 'Training input archive changed')
    result = verify(args.archive, pin)
    if args.csv:
        write_csv(args.csv, result['cases'])
    print(json.dumps(result, indent=2, allow_nan=False))
