"""Recompute RUN-001 gate metrics offline from the two non-overlapping validation rounds."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys
import tarfile
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
V04 = ROOT.parents[1]
sys.path.insert(0, str(V04 / 'code'))
from build_data import CORPUS, MODELS, digest, encode, rows, sha
from countdown import score
from kv_summary import compare
from reward_gate import arms
from verify_archive import restore_data
from verify_inputs import verify_matrix


def read(file):
    return json.loads(file.read_bytes())


def unpack(archive, folder):
    with tarfile.open(archive) as source:
        names, files = set(), []
        for member in source:
            if member.name in names:
                raise ValueError(f'Unexpected archive member {member.name}')
            names.add(member.name)
            if (member.issym() and re.fullmatch('exp002-v04-2x4-run001-g02/node_[01]/data', member.name)
                    and member.linkname == (CORPUS/'data').as_posix()):
                continue
            if not (member.isfile() or member.isdir()):
                raise ValueError(f'Unexpected archive member {member.name}')
            files.append(member)
        source.extractall(folder, members=files, filter='data')


def gradients(folder, model, parity):
    summary = read(folder/'summary.json')
    checks = summary['models'][model]
    if summary['scalar_grad_error'] > 1e-12 or checks['batch'] != 1:
        raise ValueError('Unexpected scalar gradient check or microbatch')
    if [item['batch'] for item in checks['oom']] != [8, 4, 2]:
        raise ValueError('Incomplete memory evidence')
    expected = next(row for row in parity if row['model'] == model and row['batch'] == 1 and row['length'] == 1024)
    for arm in arms(model):
        full = read(folder/f'{model}_1_{arm}_long.json')
        result = checks['long'][arm]
        norm = math.hypot(*(v[0] for v in full['data'].values()))
        if (len(full['data']) != result['tensors'] or full['elements'] != result['elements']
                or result['q_sha256'] != expected['q_sha256'] or not math.isfinite(norm) or norm <= 0
                or not math.isclose(norm, result['norm'], rel_tol=1e-12)):
            raise ValueError(f'Invalid full gradient {model} {arm}')
        for suffix in ('short', 'short_8'):
            raw = read(folder/f'{model}_{arm}_{suffix}.json')
            for key in ('prefix', 'cached', 'whole_prefix'):
                values = raw[key]['data']
                if values.keys() != full['data'].keys():
                    raise ValueError('Incomplete gradient tensor set')
                if key == 'cached' and arm == 'A':
                    continue
                ratio = math.hypot(*(v[2] for v in values.values())) / math.hypot(*(v[1] for v in values.values()))
                if (not math.isclose(ratio, checks[suffix][arm][key], rel_tol=1e-12)
                        or (key != 'whole_prefix' and ratio > 0.015625)):
                    raise ValueError('Short gradient discrepancy')
    return checks


def group_files(folders):
    groups = {}
    for folder in folders:
        for path in folder.glob('pair_*/group_[0-9][0-9].json'):
            idx = int(path.stem[-2:])
            pair = 'pair_0_1' if idx < 16 else 'pair_2_3'
            if idx in groups or path.parent.name != pair:
                raise ValueError(f'Duplicate or misplaced group {path}')
            groups[idx] = path
    if set(groups) != set(range(32)):
        raise ValueError('Incomplete groups')
    return groups


def verify_group(group, question, index, model, prompt):
    sid = question['semantic_id']
    seeds = [int(digest(encode([2026121102, 'reward', sid, i]))[:16], 16) & ((1 << 63)-1) for i in range(8)]
    if (group['model'] != model or group['index'] != index or group['semantic_id'] != sid
            or group['prompt'] != prompt or group['batch'] != 1 or group['seeds'] != seeds
            or not 0 <= group['row_error'] <= 2e-6 or len(group['outcomes']) != 8):
        raise ValueError('Validation identity, shape, probability or seed mismatch')
    for key in ('reference', 'proof'):
        if score(question[key], question['numbers'], question['target']) != (1, 'correct'):
            raise ValueError('Reference answer rejected')
    for item in group['outcomes']:
        ids = item['tokens']
        if (not 1 <= len(ids) <= 1024 or 151645 in ids[:-1] or item['truncated'] != (ids[-1] != 151645)
                or (item['truncated'] and len(ids) != 1024) or digest(encode(ids)) != item['token_sha256']
                or not re.fullmatch(r'[0-9a-f]{64}', item['q_sha256'])):
            raise ValueError('Token boundary or hash mismatch')
        if score(item['text'], question['numbers'], question['target'], invalid_token=item['invalid_token']) != (
                item['reward'], item['reason']):
            raise ValueError('Exact verifier disagrees with raw outcome')
    hits = sum(item['reward'] == 1 for item in group['outcomes'])
    norms = group['gradients']
    if norms and (hits in (0, 8) or set(norms) != set(arms(model))
                  or not all(math.isfinite(g) and g > 0 for g in norms.values())):
        raise ValueError('Invalid mixed-group gradient')
    return hits


def summarize_round(phase, folder, node, data, questions, first_files):
    model = MODELS[node]
    tag = f'node_{node}'
    if phase == 'first':
        files = first_files
        prompts = rows(data/f'{model}_validation.jsonl')[:32]
    else:
        source = folder/'run001-g02-format'/tag
        files = group_files([source])
        prompts = read(source/'prompts.json')
        manifest = read(source/'run_manifest.json')
        if (len(prompts) != 32 or digest(encode(prompts)) != manifest['prompts_sha256']
                or digest(manifest['prompt'].encode()) != '57e0c8d20d090a1c8c68175c3d024b718df89b36f7ed92fa414c8607c639e787'
                or manifest['original_groups'] != {str(i):sha(f) for i,f in first_files.items()}
                or manifest['script'] != sha(ROOT/'reward_continue.py') or manifest['training_updates'] != 0):
            raise ValueError('Changed retry scope')
    verification = [v for v in read(folder/'verification.json') if v['model'] == model]
    hashes = {v['group']: v['sha256'] for v in verification if 'group' in v}
    if len(verification) != 33 or hashes != {i:sha(f) for i,f in files.items()}:
        raise ValueError('Mismatch with remote replay evidence')
    classes = Counter()
    checks = Counter()
    details = []
    for index, file in sorted(files.items()):
        group = read(file)
        hits = verify_group(group, questions[index], index, model, prompts[index])
        outcomes = group['outcomes']
        classes.update(item['reason'] for item in outcomes)
        checks.update(group['gradients'].keys())
        details.append(dict(phase=phase, model=model, group=index, semantic_id=group['semantic_id'],
                            correct=hits, mixed=int(0 < hits < 8), truncated=sum(o['truncated'] for o in outcomes),
                            tokens=sum(len(o['tokens']) for o in outcomes), equals=sum('=' in o['text'] for o in outcomes),
                            row_error=group['row_error'], grad_A=group['gradients'].get('A'),
                            grad_B=group['gradients'].get('B'), elapsed_s=group['elapsed_s'],
                            path=file.relative_to(folder).as_posix(), sha256=hashes[index]))
    positive = classes['correct']
    mixed = sum(row['mixed'] for row in details)
    passed = positive >= 13 and mixed >= 7 and set(checks) == set(arms(model))
    summary = dict(model=model, correct=positive, total=256, positive_rate=positive/256, mixed=mixed,
                   mixed_rate=mixed/32, reasons=classes, gradient_checks=checks, passed=passed)
    if summary != verification[-1]['summary']:
        raise ValueError('Disagreement with on-device validation summary')
    summary.update(phase=phase, max_row_error=max(r['row_error'] for r in details),
                   **{k:sum(r[k] for r in details) for k in ('tokens', 'truncated', 'equals')})
    return summary, details


def rebuild(temp, phases):
    restore_data(V04, temp)
    data = temp/'data'
    questions = rows(data/'validation.jsonl')[:32]
    for phase in phases:
        unpack(ROOT/f'run001-g02-{phase}.tar.gz', temp/phase)
    gate = temp/'first/exp002-v04-2x4-run001-g02'
    parity = verify_matrix(gate/'parity/merged', data)
    gradients_by_model, summaries, groups = {}, [], []
    for node, model in enumerate(MODELS):
        original = gate/f'node_{node}'
        gradients_by_model[model] = gradients(original/'gradient/pair_0_1', model, parity)
        first = group_files([original/'reward', temp/'first/run001-g02-complete'/original.name])
        for phase in phases:
            summary, details = summarize_round(phase, temp/phase, node, data, questions, first)
            summaries.append(summary)
            groups.extend(details)
            print(json.dumps(summary, sort_keys=True))
    return parity, gradients_by_model, summaries, groups


def write_csv(path, records):
    with path.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def metrics(parity, checks, summaries):
    records = []

    def add(model, stage, case, metric, value, criterion='', passed=None):
        status = 'OBSERVED' if passed is None else ('PASS' if passed else 'FAIL')
        records.append(dict(model=model, stage=stage, case=case, metric=metric,
                            value=value, criterion=criterion, status=status))

    for row in parity:
        for key in ('max_abs', 'max_row_error', 'max_tv', 'max_kl'):
            case = f"batch{row['batch']}_tokens{row['length']}"
            limit = key in ('max_abs', 'max_row_error')
            add(row['model'], 'parity', case, key, row[key], '<=2e-6' if limit else '',
                row[key] <= 2e-6 if limit else None)
    for model, check in checks.items():
        for arm, full in check['long'].items():
            for name, length in [('short', 3), ('short_8', 8)]:
                for reference, value in check[name][arm].items():
                    if value is None:
                        continue
                    gated = reference != 'whole_prefix'
                    add(model, 'gradient', f'{arm}_{length}', reference+'_relative_l2', value,
                        '<=0.015625' if gated else '', value <= 0.015625 if gated else None)
            add(model, 'gradient', arm+'_1024', 'norm', full['norm'], 'finite and >0',
                math.isfinite(full['norm']) and full['norm'] > 0)
            for key in ('tensors', 'elements', 'learner_peak_bytes', 'sampler_peak_bytes', 'elapsed_s'):
                add(model, 'gradient', arm+'_1024', key, full[key])
    for summary in summaries:
        model, phase = summary['model'], summary['phase']
        for key, limit in [('correct', 13), ('mixed', 7)]:
            add(model, 'reward', phase, key, summary[key], f'>={limit}', summary[key] >= limit)
        for arm in arms(model):
            count = summary['gradient_checks'].get(arm, 0)
            add(model, 'reward', phase, 'valid_gradient_groups_'+arm, count, '>=1', count >= 1)
        add(model, 'reward', phase, 'max_row_error', summary['max_row_error'], '<=2e-6',
            summary['max_row_error'] <= 2e-6)
        for key in ('positive_rate', 'mixed_rate', 'equals', 'truncated', 'tokens'):
            add(model, 'reward', phase, key, summary[key])
        for reason, count in sorted(summary['reasons'].items()):
            add(model, 'reward', phase, 'reason_'+reason, count)
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--first-only', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result = rebuild(Path(tmp), ['first'] if args.first_only else ['first', 'format'])
    parity, checks, summaries, groups = result
    probes = list(compare())
    print('Verified', len(parity), 'probability checks,', len(probes), 'KV pairs and', len(groups)*8, 'responses')
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        write_csv(args.output/'metrics.csv', metrics(parity, checks, summaries))
        write_csv(args.output/'groups.csv', groups)
        with (args.output/'reward_summary.json').open('x', encoding='utf-8', newline='\n') as stream:
            json.dump(summaries, stream, indent=2, allow_nan=False)
            stream.write('\n')
