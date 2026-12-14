"""Verify both hosts of the one-step 0.6B engineering probes using indexed archives.

    python -B engineering/verify_paired_step.py --baseline-only
    python -B engineering/verify_paired_step.py --output NEW.json

The local artifacts contain token IDs, decoded text, probability and state digests,
plus the receipts of the on-device recovery checks. They permit independent grading
and digest comparisons. Norm differences are scalar differences only. Training,
worker, supervisor and job durations refer to different intervals.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import tarfile

from estimate_dec14 import ARCHIVES, overlap_seconds
from reduce_dec14 import LOGS, PINS, SMALL, verify_paired_groups
from verify_acceleration_14 import SEEDS, canonical, digest, read_archive, require, valid_hash

CODE = LOGS.parent / 'code'
sys.path.insert(0, str(CODE))
from build_data import encode
from interfaces import grade

PIN_E = 'a60b2877c0be8a81a4e16c034437b5ac38155a76ee89deb74e8310d7525164e7'
BASE = 'paired06-one-01'
NOTICE = 'paired06-notice-01'
TRIPLE = 'paired06-tri-01'
REVISIONS = {NOTICE: '819cc78f330ee3c0f5178aed2c7cca2159c8f23a',
             TRIPLE: '6837ca77b7792b6eb24f238f2621007942bcf6eb'}
REMOTE = '/root/work/filestorage/ckpt/exp002-v06/engineering-paired-step'
ARMS = ('A', 'B')
QUESTION = dict(numbers=[65, 19, 60, 77], target=221, interface='tags')
SID = canonical([sorted(QUESTION['numbers']), QUESTION['target']])
INPUTS = dict(source='author_smoke',
              source_sha256='75af791b955bc3af8ff7031e89c1a52f87c670076a6b9c6742f12b98157e0dee',
              prompt_sha256='d0c7edc6dca77d98c6c2246dd3b8aa44adbc494d22eac44e824c709a10d946bf',
              weights_sha256='5c16d9d026dde271187fb560aabe06d061ed55140e8c59fa4b86d418c291326c')


def load(path, pin):
    tables = defaultdict(list)
    data = read_archive(path, pin, tables)
    info, = tables['archives']
    logs = {}
    sha = {item['member']: item['sha256'] for item in tables['members']}
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            name = member.name
            if name.startswith(('paired/', 'jobs/', 'supervisor/')) and name.endswith('.log'):
                raw = archive.extractfile(member).read()
                require(digest(raw) == sha[name], f'Changed log {name}')
                logs[name] = raw.decode('utf8', 'replace')
    return data, logs, sha, info


def instant(value):
    parsed = datetime.fromisoformat(value)
    require(parsed.utcoffset() == timedelta(0), 'Expected a UTC timestamp')
    return parsed


def beijing(value):
    return instant(value).astimezone(timezone(timedelta(hours=8))).isoformat()


def duration(seconds):
    require(type(seconds) in (float, int) and 0 < seconds < math.inf, 'Invalid duration')
    return seconds


def verify_deployment(common, label, jobs, command, sha, release_bundle):
    require(common['label'] == label and common['engineering_only'] is True
            and common['inputs'] == INPUTS and common['jobs'] == jobs, 'Unexpected engineering inputs')
    smoke = json.loads((LOGS.parent/'data_manifest.json').read_bytes())['splits']['author_smoke']
    require(smoke['ids_sha256'] == canonical([SID]) and smoke['count'] == 1, 'Smoke question changed')
    files = common['files']
    require(all(map(valid_hash, files.values())), 'Malformed deployment hash')
    for name in ('countdown.py', 'interfaces.py', 'training.py', 'recovery_gate.py'):
        require(files[name] == digest((CODE/name).read_bytes().replace(b'\r\n', b'\n')),
                f'Local and deployed {name} differ')
    source = PurePosixPath(command[0])
    require(source.name == 'probe_paired_step.py', 'Unexpected probe executable')
    if label == BASE:
        for name in ('probe_paired_step.py', 'paired_training.py'):
            require(sha[f'sources/{source.parent.name}/{name}'] == files[name], f'Archived {name} differs')
        return dict(source=source.parent.name)
    commit = REVISIONS[label]
    folder = f'releases/{commit[:7]}'
    release = release_bundle[0][folder]['release.json']
    require(release['commit'] == commit and source.parent.parent.name == f'gsc06-formal-{commit[:7]}'
            and source.parent.name == 'code' and command[command.index('--code')+1] == str(source.parent),
            'The worker command and release commit differ')
    expected = {}
    for path, pin in release['files'].items():
        name = path.removeprefix('code/')
        if path.startswith('code/') and name.endswith('.py') and not name.startswith(('test_', 'probe_')):
            expected[name] = pin
    expected[source.name] = release['files']['code/'+source.name]
    require(files == expected, 'Deployed Python file set or source hashes differ from release')
    return dict(commit=commit, release_sha256=release_bundle[2][folder+'/release.json'],
                archive=release_bundle[3]['archive'], verified_deployed_files=len(expected))


def verify_notices(text, label, seed, arm):
    """Rebuild notifications from exchange and commit operations in original order."""
    root = f'{REMOTE}/{label}'
    case = f'{root}/cases/{SMALL}/{seed}'
    folder = f'{root}/receipts/{seed}/{arm}'
    paths = []

    def exchange(key):
        paths.append(f'{folder}/{key}.json')

    def commit(key):
        if arm == 'A':
            paths.append(f'{case}/{key}.json')

    for key in ('deployment', 'engineering', 'fresh_case', 'identity'):
        exchange(key)
    for key in ('run_manifest', 'schedule', 'checkpoints/initial'):
        commit(key)
    exchange('restore')
    for index in range(8):
        exchange(f'group_{index:03d}')
        commit(f'logs/group_{index:03d}')
    exchange('ready_01')
    exchange('update_01')
    commit('logs/update_01')
    exchange('journal_01')
    commit('checkpoint_manifest')
    exchange('complete')
    if arm == 'A':
        exchange('step_01_directory')
    exchange('step_01')
    exchange('step_01_verified')
    commit('checkpoints/step_01')
    exchange('restored_step_01')
    for index in range(8):
        exchange(f'replayed_{index:02d}')
    exchange('measurements')
    commit('engineering_summary')
    exchange('engineering_complete')
    require(text == ''.join(digest(path.encode())+'\n' for path in paths), 'Changed publication sequence')
    return len(paths)


def verify_trajectories(logs, receipts, seed, prompt):
    counts = verify_paired_groups(logs, receipts, seed)
    groups = [logs[f'group_{i:03d}.json'] for i in range(8)]
    responses = []
    for index, group in enumerate(groups):
        require(group['semantic_id'] == SID and group['width'] == 2 and group['prompt'] == prompt
                and group['step'] == 1 and group['position'] == index, 'Unexpected trace input')
        require(digest(encode(group)+b'\n') == logs['_hashes'][f'group_{index:03d}.json'],
                'Trace bytes differ from published record')
        for row in group['outcomes']:
            require(type(row['invalid_token']) is bool and type(row['reward']) is int
                    and grade(row['text'], QUESTION, row['invalid_token']) ==
                    (row['reward'], row['reason'], row['detail']), 'Archived text grade differs')
            responses.append(row)
    collapsed = sum(len({o['token_sha256'] for o in g['outcomes']}) == 1 for g in groups)
    correct = sum(r['reward'] for r in responses)
    mixed = sum(len(set(g['rewards'])) == 2 for g in groups)
    require(mixed > 0, 'No nonzero learning signal in the one-step pressure probe')
    batch = dict(model=SMALL, seed=seed, step=1, prompt_groups=8, responses=64, correct=correct,
                 positive_rate=correct/64, mixed_groups=mixed, empty_streak=0, collapse_rate=collapsed/8,
                 valid_tokens=sum(counts), mean_length=sum(counts)/64,
                 groups_sha256=[logs['_hashes'][f'group_{i:03d}.json'] for i in range(8)],
                 q_sha256=canonical([g['q_sha256'] for g in groups]))
    event = logs['update_01.json']
    require(all(event[k] == value for k, value in batch.items()), 'Update statistics differ')
    details = dict(grades=dict(Counter(r['reason'] for r in responses)),
                   truncated=sum(r['truncated'] for r in responses),
                   max_q_row_error=max(g['row_error'] for g in groups),
                   token_sha256=canonical([r['token_sha256'] for r in responses]),
                   parts_sha256=canonical([receipts['A'][f'group_{i:03d}.json']['parts'] for i in range(8)]),
                   rewards=[g['rewards'] for g in groups], advantages=[g['advantages'] for g in groups])
    return batch, counts, details


def verify_groups(files, logs, arm, seed, measured):
    expected_log = []
    sampling, learner = [], []
    require(len(measured['groups']) == 8, 'Missing measurement group')
    for i, item in enumerate(measured['groups']):
        group = logs[f'group_{i:03d}.json']
        sample = files[f'sampled_{i:02d}.json']
        seconds = duration(sample['sampling_and_verification_s'])
        require(sample['position'] == i and sample['engineering_seed'] == seed+3*i
                and sample['valid_tokens'] == group['valid_tokens'], 'Sampling receipt differs')
        expected_log.append(f"STEP_SAMPLE {arm} {i} {seconds} {sample['rewards']}")
        key = f'backward_{i:02d}.json'
        elapsed = 0
        expected = dict(sample)
        if len(set(group['rewards'])) == 2:
            elapsed = duration(files[key]['learner_s'])
            require(files[key]['tensors'] == 310, 'Missing full learner gradient')
            expected['learner_s'] = elapsed
            expected_log.append(f'STEP_BACKWARD {arm} {i} {elapsed}')
        else:
            require(key not in files, 'Unexpected learner step on zero advantage')
        require(item == expected, 'Group measurement differs from worker receipt')
        sampling.append(seconds)
        learner.append(elapsed)
    return sampling, learner, expected_log


def verify_recovery(files, entry, checkpoints, identity, history, arm, directory):
    recovery = files['measurements.json']['recovery']
    index = canonical(checkpoints['step_01.json'])
    require(entry == files['step_01.json'] and entry['path'] == f'{directory}/{arm}.pt'
            and entry['metadata'] == dict(identity=identity, step=1, arm=arm, traces=history)
            and files['step_01_verified.json'] == index
            and files['restored_step_01.json'] == dict(history=history, checkpoints=index),
            'Checkpoint index or restore history mismatch')
    require(recovery['checkpoint_sha256'] == entry['sha256'] and recovery['checkpoint'] == entry['path']
            and recovery['bf16_sha256'] == entry['bf16'] and recovery['optimizer_verified'] is True
            and recovery['verified_groups'] == 8 and all(map(valid_hash, (entry['bf16'], entry['sha256'],
                                                                        recovery['master_sha256']))),
            'Invalid checkpoint recovery evidence')
    for key in ('save_s', 'restore_s', 'replay_s'):
        duration(recovery[key])
    return recovery


def verify_worker_log(text, sample_lines, arm, batch, event, recovery):
    lines = text.splitlines()
    actual = [line for line in lines if line.startswith(('STEP_', 'PAIRED_UPDATE '))]
    seed, tokens, mixed = batch['seed'], batch['valid_tokens'], batch['mixed_groups']
    expected = [f"PAIRED_UPDATE {arm} {seed} 1 {mixed} {event['arms']}",
                f"STEP_RESTORED {arm} {recovery['save_s']} {recovery['restore_s']}",
                f"STEP_VERIFIED {seed} {arm} {event['elapsed_s']} {mixed} {tokens}"]
    # The next group can be sampled while the learner processes its predecessor.
    require(Counter(actual[:-3]) == Counter(sample_lines) and actual[-3:] == expected,
            'Worker stdout differs from sampling, learner or verification receipts')
    before, _, after = text.partition(expected[-1])
    warning = 'destroy rtModel failed, runtime result = 107004'
    return dict(destroy_107004_before_verified=before.count(warning),
                destroy_107004_after_verified=after.count(warning))


def verify_arm(files, arm, summary, logs, checkpoints, batch, counts, directory, worker_log):
    seed = batch['seed']
    measured = files['measurements.json']
    event = logs['update_01.json']
    sgd = files['update_01.json']['result']
    require(files['ready_01.json'] == dict(batch=batch, counts=counts)
            and measured == summary['arms'][arm] and measured['counts'] == counts
            and measured['denominator'] == sgd['valid_tokens'] == sum(counts)
            and sgd == event['arms'][arm] == measured['update'], 'Inconsistent SGD receipts')
    require(0 < sgd['norm'] < math.inf and 0 < sgd['delta_l2'] < math.inf
            and type(sgd['bf16_changes']) is int and 0 < sgd['bf16_changes'] <= 596049920,
            'Invalid SGD or BF16 update')
    peak = files['update_01.json']['peak']
    require(len(peak) == 2 and all(type(n) is int and n > 0 for n in peak), 'Invalid memory peak')
    history = [logs['_hashes']['update_01.json']]
    recovery = verify_recovery(files, checkpoints['step_01.json'][arm], checkpoints,
                               files['identity.json']['identity'], history, arm, directory)
    sampled, learned, lines = verify_groups(files, logs, arm, seed, measured)
    warnings = verify_worker_log(worker_log, lines, arm, batch, event, recovery)
    done = files['done.json']
    worker_s = duration(done['seconds'])
    loader_s = duration(measured['loader_and_train_s'])
    sgd_s = duration(measured['sgd_s'])
    require(worker_s >= loader_s + sum(recovery[k] for k in ('save_s', 'restore_s', 'replay_s'))
            and loader_s >= max(sum(sampled), sum(learned)) + sgd_s, 'Inconsistent worker timing intervals')
    # A simple overlap model. Task launch, verification and coordination also take time.
    exposed = overlap_seconds(sampled, learned) - math.fsum(learned)
    return dict(arm=arm, host=measured['host'], visible=measured['visible'], pid=files['inputs.json']['pid'],
                worker_input_utc=files['inputs.json']['time'], worker_done_utc=done['time'], worker_s=worker_s,
                loader_and_train_s=loader_s, sgd_s=sgd_s, sample_verify_s_by_group=sampled,
                learner_s_by_group=learned, sample_verify_s_sum=math.fsum(sampled), learner_s_sum=math.fsum(learned),
                estimated_unhidden_sampling_s=exposed, peak_bytes=peak, update=sgd, recovery=recovery,
                warnings=warnings)


def verify_case(bundle, label, jobs, seed, common):
    data, text, sha, _ = bundle
    run = f'paired/{label}'
    root = f'{run}/cases/{SMALL}/{seed}'
    case, logs, checkpoints = data[root], data[root+'/logs'], data[root+'/checkpoints']
    reports = {arm: data[f'{run}/receipts/{seed}/{arm}'] for arm in ARMS}
    plan = [dict(index=0, semantic_id=SID, engineering_seed=seed+3*i) for i in range(8)]
    config = dict(model=SMALL, seed=seed, width=2, arms=list(ARMS), execution_sha256=canonical(common),
                  engineering_only=True, groups=8, updates=1, split='author_smoke')
    identity = canonical([config, plan])
    require(case['schedule.json'] == plan and case['run_manifest.json'] == config,
            'Changed paired manifest or group seeds')
    initial = checkpoints['initial.json']
    model = json.loads((CODE/'model_pins.json').read_bytes())[0]
    require(initial['sha256'] == model['hashes'] and initial['path'] == model['path']
            and case['checkpoint_manifest.json'] == {'shared0': initial}, 'Unpinned initial model')
    prompt = reports['A']['inputs.json']['prompt']
    require(digest(encode(prompt)+b'\n') == INPUTS['prompt_sha256'], 'Unpinned prompt tokens')
    batch, counts, details = verify_trajectories(logs, reports, seed, prompt)
    summary, event = case['engineering_summary.json'], logs['update_01.json']
    update_sha = logs['_hashes']['update_01.json']
    summary_sha = case['_hashes']['engineering_summary.json']
    checkpoint_sha = checkpoints['_hashes']['step_01.json']
    for name, obj, pin in (('update', event, update_sha), ('summary', summary, summary_sha),
                           ('checkpoint index', checkpoints['step_01.json'], checkpoint_sha)):
        require(digest(encode(obj)+b'\n') == pin, f'Changed {name} bytes')
    training_s = duration(event['elapsed_s'])
    require(set(event['arms']) == set(checkpoints['step_01.json']) == set(summary['arms']) == set(ARMS)
            and summary == dict(engineering_only=True, model=SMALL, seed=seed, split='author_smoke', steps=1,
                                groups=8, responses=64, q_sha256=batch['q_sha256'], mixed_groups=batch['mixed_groups'],
                                valid_tokens=sum(counts), correct=batch['correct'], training_s=training_s,
                                signal=True, update_sha256=update_sha, checkpoint_index_sha256=checkpoint_sha,
                                arms=summary['arms']), 'Inconsistent paired summary')
    directory = reports['A']['step_01_directory.json']
    require(re.fullmatch(r'step_01_[a-f0-9]{32}', directory) and 'step_01_directory.json' not in reports['B'],
            'Invalid paired checkpoint directory')
    arms = {}
    for node, arm in enumerate(ARMS):
        files = reports[arm]
        supervisor = data[f'{run}/node_{node}']
        started, finished = supervisor['started.json'], supervisor['summary.json']
        inputs, measured = files['inputs.json'], files['measurements.json']
        command = inputs['command']
        require(command[0] == started['command'][0] and command[1] == label
                and command[command.index('--child')+1] == str(seed)
                and ('--all-seeds' in command) == (len(jobs) == 3), 'Unexpected child command')
        require(inputs['pid'] == started['workers'][str(seed)] and inputs['pid'] > 0
                and inputs['seed'] == seed and inputs['arm'] == measured['arm'] == arm
                and inputs['host'] == measured['host'] == started['host'] == finished['host']
                and inputs['visible'] == measured['visible'] == jobs[str(seed)], 'Incorrect child or device')
        require(instant(started['time']) <= instant(inputs['time']) < instant(files['done.json']['time'])
                <= instant(finished['time']), 'Worker outside its own supervisor interval')
        require(inputs['question'] == SID and inputs['prompt'] == prompt and inputs['schedule'] == plan
                and files['deployment.json'] == inputs['common'] == common
                and files['engineering.json'] == dict(common=common, config=config)
                and files['fresh_case.json'] == str(seed), 'Inconsistent worker inputs')
        require(files['identity.json'] == dict(identity=identity, weights=INPUTS['weights_sha256'])
                and files['restore.json'] == dict(identity=identity, step=0, history=[], streak=0,
                                                  checkpoints=canonical({'shared0': initial}))
                and files['complete.json'] == dict(identity=identity, history=[update_sha],
                                                   manifest=case['_hashes']['checkpoint_manifest.json'])
                and files['journal_01.json'] == update_sha
                and files['engineering_complete.json'] == files['done.json']['summary_sha256'] == summary_sha,
                'Identity, journal or completion receipt changed')
        log_key = f'{run}/node_{node}/{seed}.log'
        result = verify_arm(files, arm, summary, logs, checkpoints, batch, counts, directory, text[log_key])
        notice_key = f'{run}/receipts/{seed}/{arm}/published.log'
        if label != BASE:
            result['notifications'] = verify_notices(text[notice_key], label, seed, arm)
        result['worker_log_sha256'] = sha[log_key]
        arms[arm] = result
    peaks = [max(values) for values in zip(arms['A']['peak_bytes'], arms['B']['peak_bytes'], strict=True)]
    require(event['peak_bytes'] == peaks, 'Paired HBM peaks differ')
    require(instant(arms['A']['worker_input_utc']) < instant(event['finished']) < instant(arms['A']['worker_done_utc']),
            'Update outside publisher clock interval')
    # Assume both arms start a group together. The residual includes all unmeasured work
    # and any error in that assumption. Neither term is a measured synchronization clock.
    sample = [max(a, b) for a, b in zip(arms['A']['sample_verify_s_by_group'],
                                      arms['B']['sample_verify_s_by_group'], strict=True)]
    learned = [max(a, b) for a, b in zip(arms['A']['learner_s_by_group'],
                                       arms['B']['learner_s_by_group'], strict=True)]
    nominal = overlap_seconds(sample, learned) + max(item['sgd_s'] for item in arms.values())
    return dict(batch=batch, **details, schedule=plan, identity=identity, initial_sha256=canonical(initial),
                input_sha256=canonical(INPUTS), training_s=training_s, learner_group_max_sum_s=math.fsum(learned),
                estimated_overlap_with_sgd_s=nominal, observed_minus_estimate_s=training_s-nominal,
                update_finished_utc=event['finished'], update_finished_beijing=beijing(event['finished']),
                update_sha256=update_sha, summary_sha256=summary_sha, checkpoint_index_sha256=checkpoint_sha,
                arms=arms)


def supervisor(bundle, label, jobs, node):
    data, text, _, _ = bundle
    root = f'paired/{label}'
    files = data[f'{root}/node_{node}']
    started, report = files['started.json'], files['summary.json']
    seeds = list(map(int, jobs))
    require(files['configuration.json'] == dict(label=label, jobs=jobs) and report['node'] == node
            and report['engineering_only'] is True and report['seeds'] == seeds
            and started['workers'].keys() == jobs.keys() and len(set(started['workers'].values())) == len(jobs)
            and started['command'][1] == label and ('--all-seeds' in started['command']) == (len(jobs) == 3),
            'Unexpected supervisor configuration')
    require(report['summaries'] == [data[f'{root}/cases/{SMALL}/{seed}']['engineering_summary.json']
                                    for seed in seeds], 'Supervisor lost a case summary')
    run_s = duration(report['started_to_finish_s'])
    dispatch_s = duration((instant(report['time'])-instant(started['time'])).total_seconds())
    require(dispatch_s <= run_s, 'Supervisor dispatch outside measured run')
    prefix = f'{REMOTE}/{label} {node} '
    start_line = f'STEP_STARTED {prefix}{dict(zip(seeds, jobs.values(), strict=True))}'
    end_line = f'STEP_FINISHED {prefix}{run_s}'
    paths = [path for path, log in text.items() if path.startswith(('jobs/', 'supervisor/'))
             and start_line in log.splitlines() and end_line in log.splitlines()]
    require(len(paths) == 1, f'Missing or ambiguous node {node} supervisor stdout')
    result = dict(host=started['host'], workers=started['workers'], supervisor_s=run_s,
                  dispatch_utc=started['time'], completed_utc=report['time'], dispatch_to_finish_s=dispatch_s,
                  supervisor_log=paths[0])
    if paths[0].startswith('jobs/'):
        job_path = paths[0].rsplit('/', 1)[0]
        job = data[job_path]['status.json']
        require(job['state'] == 'SUCCEEDED' and job['exit_code'] == 0 and job['host'] == report['host']
                and instant(job['submitted_at']) <= instant(job['started_at']) <= instant(started['time'])
                and instant(report['time']) <= instant(job['finished_at']), 'Bad job or incomplete job clock')
        job_s = (instant(job['finished_at'])-instant(job['started_at'])).total_seconds()
        result['job'] = dict(name=job_path, exit_code=job['exit_code'], state=job['state'], duration_s=job_s,
                             submitted_utc=job['submitted_at'], started_utc=job['started_at'],
                             finished_utc=job['finished_at'], started_beijing=beijing(job['started_at']),
                             finished_beijing=beijing(job['finished_at']))
    return result


def verify_run(bundle, label, release_bundle=None):
    data, _, sha, _ = bundle
    jobs = {str(seed): f'0,{n+1}' for n, seed in enumerate(SEEDS)} if label == TRIPLE else {str(SEEDS[0]): '2,3'}
    root = f'paired/{label}'
    require(not any(name.startswith(root+'/') and name.endswith(('/failure.json', '/stopped.json')) for name in sha),
            'Run contains failure or stop evidence')
    folders = {name for name in data if name.startswith(root+'/')}
    expected = {f'{root}/node_0', f'{root}/node_1'}
    for seed in jobs:
        expected.update(f'{root}/receipts/{seed}/{arm}' for arm in ARMS)
        expected.update(f'{root}/cases/{SMALL}/{seed}{suffix}' for suffix in ('', '/logs', '/checkpoints'))
    require(folders == expected, 'Unexpected case, seed or receipt folder')
    nodes = {arm: supervisor(bundle, label, jobs, n) for n, arm in enumerate(ARMS)}
    require(nodes['A']['host'] != nodes['B']['host'], 'Expected two hosts')
    common = data[f'{root}/receipts/{SEEDS[0]}/A']['deployment.json']
    command = data[root+'/node_0']['started.json']['command']
    require(command == data[root+'/node_1']['started.json']['command'], 'Different supervisor commands')
    release = verify_deployment(common, label, jobs, command, sha, release_bundle)
    cases = {seed: verify_case(bundle, label, jobs, int(seed), common) for seed in jobs}
    require(len({c['initial_sha256'] for c in cases.values()}) == 1, 'Seed-specific initial model change')
    require(len({g['engineering_seed'] for c in cases.values() for g in c['schedule']}) == 8*len(jobs),
            'Duplicate engineering seed')
    # All update journals use host A's local clock. Use that one clock for a
    # reconstructed training span, distinct from the end-to-end job clocks.
    finishes = {k: instant(c['update_finished_utc']) for k, c in cases.items()}
    starts = {k: finishes[k]-timedelta(seconds=c['training_s']) for k, c in cases.items()}
    span = (max(finishes.values())-min(starts.values())).total_seconds()
    overlap = max(0., (min(finishes.values())-max(starts.values())).total_seconds())
    return dict(archive=bundle[3]['archive'], release=release, nodes=nodes, cases=cases, files=common['files'],
                groups=8*len(cases), responses=64*len(cases), paired_sgd_steps=len(cases),
                valid_tokens=sum(c['batch']['valid_tokens'] for c in cases.values()),
                mixed_groups=sum(c['batch']['mixed_groups'] for c in cases.values()),
                correct=sum(c['batch']['correct'] for c in cases.values()),
                verified_arm_replays=sum(a['recovery']['verified_groups'] for c in cases.values()
                                         for a in c['arms'].values()),
                reconstructed_training_span_s=span, reconstructed_all_training_overlap_s=overlap,
                reconstructed_training_start_utc=min(starts.values()).isoformat(),
                training_finish_utc=max(finishes.values()).isoformat(),
                slowest_training_step_s=max(c['training_s'] for c in cases.values()),
                slowest_supervisor_s=max(n['supervisor_s'] for n in nodes.values()))


def compare(original, other):
    for key in ('batch', 'schedule', 'initial_sha256', 'input_sha256', 'rewards', 'advantages',
                'token_sha256', 'parts_sha256'):
        require(original[key] == other[key], f'Changed common seed {key}')
    result = dict(seed=original['batch']['seed'], q_sha256=original['batch']['q_sha256'],
                  behavior_exact=True, training_time_ratio=original['training_s']/other['training_s'], arms={})
    for arm in ARMS:
        left, right = original['arms'][arm], other['arms'][arm]
        scalar_differences = {}
        for name in ('norm', 'delta_l2', 'bf16_changes'):
            before, after = left['update'][name], right['update'][name]
            scalar_differences[name] = dict(baseline=before, candidate=after, difference=after-before,
                                            relative_difference=(after-before)/before)
        result['arms'][arm] = dict(
            bf16_exact=left['recovery']['bf16_sha256'] == right['recovery']['bf16_sha256'],
            master_exact=left['recovery']['master_sha256'] == right['recovery']['master_sha256'],
            sgd_scalars_exact=left['update'] == right['update'], scalars=scalar_differences)
    return result


def verify(candidate=None, pin=None):
    baseline = load(LOGS/'acceleration_c.tar.gz', PINS['c'])
    runs = {BASE: verify_run(baseline, BASE)}
    result = dict(engineering_only=True, scope='Qwen3-0.6B author_smoke, one paired SGD per seed',
                  question=dict(QUESTION, semantic_id=SID), inputs=INPUTS,
                  timing_model='Single-group lookahead, groupwise A/B maxima and max SGD. Residual is unassigned.',
                  comparison_basis='Archived state and q digests, scalar differences, independently regraded text',
                  archives=[baseline[3]], runs=runs, comparisons={})
    if candidate is not None:
        previous = load(LOGS/'acceleration_d.tar.gz', ARCHIVES['acceleration_d'])
        other = load(candidate, pin or PIN_E)
        result['archives'].extend([previous[3], other[3]])
        runs[NOTICE] = verify_run(other, NOTICE, previous)
        runs[TRIPLE] = verify_run(other, TRIPLE, other)
        for left, right in ((BASE, NOTICE), (BASE, TRIPLE), (NOTICE, TRIPLE)):
            key = str(SEEDS[0])
            comparison = compare(runs[left]['cases'][key], runs[right]['cases'][key])
            a, b = runs[left]['files'], runs[right]['files']
            comparison['changed_sources'] = sorted(name for name in a.keys() | b.keys() if a.get(name) != b.get(name))
            result['comparisons'][f'{left} to {right}'] = comparison
    return result


def write_result(result, path):
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+'\n'
    if path is None:
        print(payload, end='')
    else:
        with path.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(payload)
        print('PAIRED_STEP_EVIDENCE', len(result['runs']), path, digest(payload.encode()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--baseline-only', action='store_true')
    selection.add_argument('--candidate', type=Path, default=LOGS/'acceleration_e.tar.gz')
    parser.add_argument('--sha256', help='Expected SHA-256 of the candidate archive')
    parser.add_argument('--output', type=Path, help='A new JSON file. Defaults to stdout.')
    args = parser.parse_args()
    if args.sha256 and (args.baseline_only or not valid_hash(args.sha256)):
        parser.error('Provide a 64-digit lowercase candidate SHA-256 when using the second archive')
    result = verify(None if args.baseline_only else args.candidate, args.sha256)
    write_result(result, args.output)


if __name__ == '__main__':
    main()
