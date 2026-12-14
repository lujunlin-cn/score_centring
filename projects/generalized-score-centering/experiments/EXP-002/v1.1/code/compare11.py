"""Compare paired author_smoke checkpoints on CPU. Both roots are read-only.

    python -B compare11.py CONTINUOUS_ROOT RESTARTED_ROOT [--output parity.json]

Use smoke11.py --help for the three phases. Exit 0 requires exact agreement for
both steps of all three seeds. Exit 1 indicates a difference or damaged input.
Exit 2 means the shared fields agree but an older run lacks complete evidence.
Without --output the full JSON report goes to stdout. An output file must be new.
"""
import argparse
import json
from pathlib import Path
import re
import sys

import torch

from runtime11 import MODEL, SEEDS, digest, read


# A deployment has one flat code directory. In the checkout use the same v0.6
# checkpoint and grading functions as train11 and its fault-injection tests.
BASE = Path(__file__).resolve().parents[2] / 'v0.6'
if (BASE / 'code').is_dir():
    sys.path.extend([str(BASE / 'code'), str(BASE / 'engineering')])
import train11 as tr


def _checkpoint(case, identity, seed, entry, arm):
    """Recompute both representations from the file authenticated by _history."""
    path = tr._weights(case, entry, arm)
    saved = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if saved['metadata'] != tr._metadata(identity, seed, entry, arm):
        raise ValueError(f'Checkpoint identity mismatch in {path}')
    master = saved['master']
    optimizer = saved['optimizer']
    group, = optimizer['param_groups']
    if (not master or any(value.dtype != torch.float32 for value in master.values())
            or optimizer['state'] or group['params'] != list(range(len(master)))
            or group['lr'] != 0.01 or group['momentum'] or group['weight_decay']
            or group['nesterov'] or group['maximize']):
        raise ValueError(f'Unexpected FP32 or SGD state in {path}')
    state = dict(master_sha256=tr.tensor_digest(master), optimizer_sha256=digest(optimizer),
                 bf16_sha256=tr.tensor_digest({name: value.bfloat16() for name, value in master.items()}))
    if state != entry['arms'][arm]['state']:
        raise ValueError(f'Master, projected BF16 or optimizer digest mismatch in {path}')
    return dict(state, layout_sha256=digest([(name, list(value.shape)) for name, value in master.items()]),
                parameters=sum(value.numel() for value in master.values()))


def _check_trace(trace, seed, position, smoke):
    sid = trace['semantic_id']
    keys = [tr.seed_for('v1.0', seed, 'train', sid, offset) for offset in range(0, 8, 2)]
    outcomes = trace['outcomes']
    lengths = [len(item['tokens']) for item in outcomes]
    if (trace['step'] != position // 8 + 1 or trace['position'] != position or trace['seeds'] != keys
            or trace['width'] != 2 or len(outcomes) != 8 or len(trace['normalization']) != 4
            or not 0 <= trace['row_error'] <= 2e-6 or trace['valid_tokens'] != sum(lengths)
            or trace['rewards'] != [item['reward'] for item in outcomes]
            or trace['advantages'] != tr.advantages(trace['rewards'])
            or trace['q_sha256'] != digest([item['q_sha256'] for item in outcomes])):
        raise ValueError(f'Invalid group at position {position}')
    for item in outcomes:
        if (item['token_sha256'] != digest(item['tokens']) or not 1 <= len(item['tokens']) <= 1024
                or not re.fullmatch('[0-9a-f]{64}', item['q_sha256'])):
            raise ValueError(f'Invalid token or q receipt at position {position}')
    if smoke and sid != digest([smoke['semantic_id'], 'smoke', position]):
        raise ValueError(f'Unexpected author_smoke ID at position {position}')
    rng = trace.get('rng')
    if smoke and (not rng or rng['torch'] != smoke['torch']):
        raise ValueError(f'Missing RNG or changed torch version at position {position}')
    if rng is not None and len(rng['streams']) != 4:
        raise ValueError(f'Incomplete RNG streams at position {position}')
    for i, part in enumerate(trace['normalization']):
        rows = max(part['lengths'])
        if (part['lengths'] != lengths[2*i:2*i+2] or not re.fullmatch('[0-9a-f]{64}', part['effective_sha256'])
                or len(part['normalization_error']) != rows or len(part['rounding_error']) != rows):
            raise ValueError(f'Invalid normalized rows at position {position}, pair {i}')
        for errors in (part['normalization_error'], part['rounding_error']):
            if any(len(pair) != 2 or any(not abs(x) <= 2e-6 for x in pair) for pair in errors):
                raise ValueError(f'Invalid normalization error at position {position}, pair {i}')
        if smoke or 'raw_sha256' in part:
            if part['shape'] != [rows, 2, 151936] or not re.fullmatch('[0-9a-f]{64}', part['raw_sha256']):
                raise ValueError(f'Invalid raw rows at position {position}, pair {i}')
        if rng is not None:
            stream = rng['streams'][i]
            if (stream['seed'] != keys[i] or stream['draws'] != 16*((rows+15)//16) or not stream['device']
                    or not bytes.fromhex(stream['start']) or not bytes.fromhex(stream['end'])):
                raise ValueError(f'Invalid RNG at position {position}, pair {i}')


def _step(case, identity, seed, entry):
    step = entry['step']
    update = entry['update']
    smoke = identity.get('smoke')
    if (update['model'] != MODEL or update['prompt_groups'] != 8 or update['responses'] != 64
            or not update['mixed_groups'] or (smoke and 'save_end' not in entry)):
        raise ValueError(f'Invalid engineering step {step}')
    directory = case / 'checkpoints' / entry['directory']
    traces = [read(directory / f'group_{i}.json') for i in range(8)]
    for i, trace in enumerate(traces):
        _check_trace(trace, seed, (step-1)*8+i, smoke)
    outcomes = [item for trace in traces for item in trace['outcomes']]
    parts = [part for trace in traces for part in trace['normalization']]
    # Preserve order in each digest. The effective hashes include both lanes up
    # to the longer response. The per-response q hashes cover valid rows only.
    fields = dict(schedule=digest([(t['semantic_id'], t['prompt']) for t in traces]),
                  seeds=digest([t['seeds'] for t in traces]),
                  trajectory=digest([item['tokens'] for item in outcomes]),
                  grading=digest([{k: v for k, v in item.items() if k not in ('tokens', 'q_sha256')}
                                  for item in outcomes]),
                  advantages=digest([t['advantages'] for t in traces]),
                  valid_q=update['q_sha256'],
                  effective_q=digest([p['effective_sha256'] for p in parts]),
                  normalization=digest([[t['row_error'] for t in traces],
                                        [(p['lengths'], p['normalization_error'], p['rounding_error'])
                                         for p in parts]]))
    if all('rng' in t for t in traces):
        fields['rng'] = digest([t['rng'] for t in traces])
    if all('raw_sha256' in p for p in parts):
        fields['raw_rows'] = digest([(p['shape'], p['raw_sha256']) for p in parts])
    if smoke:
        fields['complete_traces'] = digest(update['groups_sha256'])
    # Compute and I/O clocks, process IDs, memory peaks and attempt directories
    # vary between runs. Authenticate them locally through the sealed index.
    variable = {'compute_s', 'compute_start', 'compute_end', 'sgd_s', 'timings', 'peak_bytes',
                'arms', 'groups_sha256'}
    fields['batch'] = digest({k: v for k, v in update.items() if k not in variable})
    for arm in tr.ARMS:
        info = update['arms'][arm]
        if info['valid_tokens'] != update['valid_tokens'] or info['norm'] <= 0 or info['delta_l2'] <= 0:
            raise ValueError(f'Invalid SGD at step {step}, arm {arm}')
        for key, value in _checkpoint(case, identity, seed, entry, arm).items():
            fields[f'{arm}.{key}'] = value
        for key in ('valid_tokens', 'norm', 'delta_l2', 'bf16_changes', 'clipped', 'post_clip_norm'):
            if smoke or key in info:
                fields[f'{arm}.sgd.{key}'] = info[key]
    return fields


def _case(root, seed, restarted):
    case = root / str(seed)
    record = read(case / 'training_identity.json')
    identity = record['identity']
    if (record['engineering'] is not True or identity['engineering'] is not True
            or identity['seed'] != seed or record['seed'] != seed or identity['model'] != MODEL
            or identity['pins']['source'] != 'author_smoke' or identity['sources'] != read(root / 'sources.json')
            or (case / 'stopped.json').exists()):
        raise ValueError(f'Unexpected engineering identity or stop in {case}')
    history = tr._history(case, identity, seed, verify_files=True)
    if len(history) != 2 or (case / 'result_1.json').exists() != restarted:
        raise ValueError(f'Expected two steps and the requested process boundary in {case}')
    indexes = [digest(entry) for entry in history]
    processes = []
    for steps in ((1, 2) if restarted else (2,)):
        result = read(case / f'result_{steps}.json')
        resumed = int(restarted and steps == 2)
        if (result['seed'] != seed or result['steps'] != steps or result['resumed_from'] != resumed
                or result['last_index_sha256'] != indexes[steps-1] or len(result['updates']) != steps):
            raise ValueError(f'Invalid result_{steps} in {case}')
        for row, entry in zip(result['updates'], history[:steps], strict=True):
            if digest({k: row[k] for k in entry['update']}) != entry['update_sha256']:
                raise ValueError(f'Changed result_{steps} update in {case}')
        if 'smoke' in identity:
            expected = indexes[0] if resumed else None
            if (result['resumed_index_sha256'] != expected or result['process'] in processes
                    or not re.fullmatch(r'[0-9]+-[a-f0-9]{32}', result['process'])):
                raise ValueError(f'Invalid restart process or parent index in {case}')
            processes.append(result['process'])
    return dict(identity_sha256=digest(identity), sources_sha256=digest(identity['sources']),
                pins_sha256=digest(identity['pins']), smoke=identity.get('smoke'), processes=processes,
                indexes=indexes, steps=[_step(case, identity, seed, entry) for entry in history],
                timings=[dict(compute_s=e['update']['compute_s'], sgd_s=e['update']['sgd_s'], save_s=e['save_s'])
                         for e in history])


def compare(continuous, restarted):
    report = dict(continuous=str(continuous), restarted=str(restarted), seeds=[])
    schedule = None
    runtime = None
    for seed in SEEDS:
        row = dict(seed=seed, differences=[], unavailable=[], errors=[])
        report['seeds'].append(row)
        for name, root in [('continuous', continuous), ('restarted', restarted)]:
            try:
                data = _case(Path(root), seed, name == 'restarted')
                row[name] = data
                inputs = (data['pins_sha256'], [step['schedule'] for step in data['steps']])
                if schedule is None:
                    schedule = inputs
                if inputs != schedule:
                    row['errors'].append(f'{name} has a different smoke input or schedule')
                if not data['smoke']:
                    row['unavailable'].append(f'{name}.process_and_runtime_identity')
                elif runtime is None:
                    runtime = data['smoke']
                elif data['smoke'] != runtime:
                    row['errors'].append(f'{name} has inconsistent runtime or source question')
            except Exception as exc:
                row['errors'].append(f'{name} {exc!r}')
        if 'continuous' not in row or 'restarted' not in row:
            continue
        first, second = row['continuous'], row['restarted']
        if first['smoke'] and second['smoke']:
            if first['identity_sha256'] != second['identity_sha256']:
                row['differences'].append('training_identity')
            if set(first['processes']) & set(second['processes']):
                row['errors'].append('Continuous and restarted runs share a process')
        for step, (left, right) in enumerate(zip(first['steps'], second['steps'], strict=True), 1):
            for field in sorted(left.keys() | right.keys() | {'raw_rows', 'rng', 'complete_traces'}):
                key = f'step_{step}.{field}'
                if field not in left or field not in right:
                    row['unavailable'].append(key)
                elif digest(left[field]) != digest(right[field]):
                    row['differences'].append(key)
    report['exact'] = False
    if any(row['differences'] or row['errors'] for row in report['seeds']):
        report['status'] = 'FAILED'
    elif any(row['unavailable'] for row in report['seeds']):
        report['status'] = 'PARTIAL'
    else:
        report.update(status='COMPLETE', exact=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('continuous', type=Path)
    parser.add_argument('restarted', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    report = compare(args.continuous, args.restarted)
    text = json.dumps(report, allow_nan=False, sort_keys=True, indent=2)
    if args.output:
        with args.output.open('x', encoding='utf-8', newline='\n') as stream:
            stream.write(text + '\n')
        print(json.dumps(dict(status=report['status'], exact=report['exact'], output=str(args.output))))
    else:
        print(text)
    return {'COMPLETE': 0, 'FAILED': 1, 'PARTIAL': 2}[report['status']]


if __name__ == '__main__':
    sys.exit(main())
