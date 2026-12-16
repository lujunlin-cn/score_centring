"""Read local six-card engineering receipts and list open formal training decisions.

    py -3.11 -B check_task17.py --evidence runs/20261216

Exit 0 means both engineering summaries checked, 2 indicates incomplete evidence,
and 1 indicates invalid evidence. The checklist never dispatches a training job.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tarfile

from launch import sources
from probe import NAME, RELEASE_SHA

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / 'task17_template.json'
RELEASE = HERE.parents[2] / 'EXP-002/v1.1/runs/RUN-002/release_6486504.tar.gz'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(test, reason):
    if not test:
        raise ValueError(reason)


def valid_hash(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)


def positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def inputs(plan):
    config = plan['engineering']
    require(config['source'] == 'author_smoke' and config['steps_per_seed'] == 1
            and config['steps_after_restore_tested_here'] == 1
            and config['restart_label'] == 'restart17a', 'Wrong engineering scope')
    require(plan['hardware'] == dict(hosts=1, npu='910B2', logical_pairs=['0,1', '2,3', '4,5'])
            and len(set(config['seeds'])) == 3, 'Wrong six-card engineering configuration')
    for field in ('update_label', 'gram_label'):
        require(re.fullmatch('[a-z][a-z0-9-]{1,39}', config[field]), 'Invalid evidence label')
    with tarfile.open(RELEASE) as archive:
        raw = archive.extractfile('release.json').read()
        pins = archive.extractfile('code/model_pins.json').read()
    require(sha(raw) == RELEASE_SHA == plan['engineering']['release_sha256'], 'Release digest changed')
    require(sha(pins) == json.loads(raw)['files']['code/model_pins.json'], 'Model pin list changed')
    pinned, = [row for row in json.loads(pins) if row['path'] == plan['weights']]
    require(Path(pinned['path']).name == plan['model'] == NAME, 'Wrong model')
    return pinned


def update(row, name):
    reload = row['restore']
    require(row['run'] == name == reload['run'] and reload['arms'] == 2
            and reload['groups'] == 8 and valid_hash(reload['seal']), 'Incomplete paired recovery')
    stats = row['stats']
    tokens = stats['valid_tokens']
    require(0 < stats['mixed_groups'] <= 8 and 64 <= tokens <= 64 * 1024, 'Invalid paired group')
    require(positive(row['seconds']) and math.isclose(tokens / row['seconds'], row['valid_tokens_per_s']),
            'Inconsistent throughput')
    for arm in 'AB':
        branch = row['updates'][arm]
        step = branch['update']
        require(branch['arm'] == arm and valid_hash(branch['grad_sha256'])
                and positive(row['peak_learner_bytes'][arm]), 'Missing gradient or peak memory')
        require(positive(step['norm']) and positive(step['delta_l2']) and step['valid_tokens'] == tokens,
                'Invalid SGD signal or normalization')
        for key in ('master_sha256', 'bf16_sha256', 'optimizer_sha256'):
            require(valid_hash(step['state'][key]), f'Missing {key}')
    return stats['q_sha256']


def gram(row, name):
    require(row['source'] == name and valid_hash(row['digest']), 'Wrong Gram source or digest')
    require(8 <= row['valid_tokens'] <= 8 * 1024 and 0 <= row['max_abs'] <= 2e-6, 'Gram probability check')
    for key in ('seconds', 'peak_bytes'):
        require(len(row[key]) == 2 and all(map(positive, row[key])), f'Invalid paired {key}')
    require(math.isclose(row['seconds'][0] / row['seconds'][1], row['ratio']), 'Gram timing mismatch')
    return row['q_sha256']


def inspect_stage(root, plan, entry):
    config = plan['engineering']
    training = entry == 'six17'
    label = config['update_label'] if training else config['gram_label']
    files = sources(entry)
    scripts = {}
    for filename, body in files.items():
        compile(body, filename, 'exec')
        scripts[filename] = sha(body.encode())
    folder = root / label
    report = dict(label=label, compiled=len(scripts), summary='missing', manifest='missing')
    pairs = plan['hardware']['logical_pairs']
    manifest = folder / 'run_manifest.json'
    if manifest.is_file():
        data = manifest.read_bytes()
        meta = json.loads(data)
        require(meta['scripts'] == scripts and meta['release'] == RELEASE_SHA, 'Code mismatch')
        require(meta['model'] == NAME and meta['source'] == config['source'] and meta['steps'] == 1
                and meta['pairs'] == pairs and meta['seeds'] == config['seeds']
                and len(set(meta['physical_ids'])) == 6, 'Run identity mismatch')
        if not training:
            require(meta['source_run'] == config['update_label'], 'Gram checkpoint source mismatch')
        report['manifest'] = sha(data)
    path = folder / 'result.json'
    if not path.is_file():
        return report
    data = path.read_bytes()
    result = json.loads(data)
    draws = set()
    for i, (row, seed, pair) in enumerate(zip(result['pairs'], config['seeds'], pairs, strict=True)):
        require(row['seed'] == seed and row['pair'] == pair, 'Seed or logical pair mismatch')
        name = f"{config['update_label']}-s{i}"
        draws.add(update(row, name) if training else gram(row, name))
    require(len(draws) == 3 and all(map(valid_hash, draws)), 'Invalid or repeated sampling receipt')
    if training:
        require(positive(result['update_wall_s']) and positive(result['restore_wall_s']), 'Missing wall time')
        total = sum(row['stats']['valid_tokens'] for row in result['pairs'])
        require(math.isclose(total / result['update_wall_s'], result['total_valid_tokens_per_s']),
                'Wrong aggregate throughput')
    else:
        require(positive(result['gram_wall_s']) and type(result['detailed']) is bool, 'Unknown Gram mode')
        if report['manifest'] != 'missing':
            require(meta['detailed'] == result['detailed'], 'Gram mode mismatch')
        report['detailed'] = result['detailed']
    report['summary'] = sha(data)
    return report


def check(root, plan):
    pinned = inputs(plan)
    stages = {key: inspect_stage(root, plan, key) for key in ('six17', 'gram_six17')}
    fields = json.loads(TEMPLATE.read_bytes())
    pending = {section: [key for key in fields[section] if not plan[section].get(key)]
               for section in ('researcher_decisions', 'formal_training')}
    checked = all(stage['summary'] != 'missing' and stage['manifest'] != 'missing'
                  for stage in stages.values())
    restart = root / plan['engineering']['restart_label']
    if checked and (restart / 'result.json').is_file():
        from check_restart17 import verify
        evidence = verify(restart)
        require(evidence['source'] == plan['engineering']['update_label'], 'Wrong anchor checkpoint')
        stages['restart_six17'] = dict(label=restart.name, summary=sha((restart / 'result.json').read_bytes()),
                                       manifest=sha((restart / 'run_manifest.json').read_bytes()),
                                       verified_tokens=sum(pair['valid_tokens'] for pair in evidence['verified_pairs']))
    else:
        checked = False
    return dict(task=plan['task'], pinned_model=pinned['path'], pinned_files=len(pinned['hashes']),
                engineering_summaries='verified' if checked else 'incomplete',
                stages=stages, pending=pending, formal_record='pending' if any(pending.values()) else 'review',
                scope='Local engineering summaries and source bindings where manifests are present')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path, default=HERE/'runs/20261216')
    parser.add_argument('--template', type=Path, default=TEMPLATE)
    args = parser.parse_args()
    try:
        receipt = check(args.evidence, json.loads(args.template.read_bytes()))
    except (OSError, KeyError, ValueError, TypeError, tarfile.TarError) as error:
        sys.exit(f'Invalid task evidence: {error}')
    print(json.dumps(receipt, indent=2))
    sys.exit(0 if receipt['engineering_summaries'] == 'verified' else 2)
