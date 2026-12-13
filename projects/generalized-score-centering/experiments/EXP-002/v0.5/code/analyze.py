"""Validate all paired cells and estimate main effects by prompt-group resampling."""
import argparse
from collections import Counter
import csv
import json
import re
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from interfaces import (MODELS, ROOT, SEED, SOURCES, advantages, decode, digest, draw_seed,
                        encode, grade, record, sha)
from screen import CELLS, DATASET, STORE, inputs, read, render


def check_group(group, row, index, name, cell, stage, tok=None, valid=None):
    if (group['question'] != row or group['model'] != name or group['stage'] != stage or group['cell'] != cell
            or group['index'] != index or group['batch'] != 8 or not 0 <= group['row_error'] <= 2e-6
            or group['seed'] != draw_seed(stage, row['semantic_id']) or len(group['outcomes']) != 8):
        raise ValueError('Group provenance mismatch')
    hashes, rewards = [], []
    for item in group['outcomes']:
        ids = item['tokens']
        if (not 1 <= len(ids) <= 1024 or any(type(i) is not int or not 0 <= i < 151936 for i in ids)
                or 151645 in ids[:-1] or item['truncated'] != (ids[-1] != 151645)
                or (item['truncated'] and len(ids) != 1024) or item['token_sha256'] != digest(encode(ids))
                or not re.fullmatch('[0-9a-f]{64}', item['q_sha256'])):
            raise ValueError('Invalid response or hash')
        if tok is not None and dict(decode(tok, valid, ids, row), q_sha256=item['q_sha256']) != item:
            raise ValueError('Tokenizer replay mismatch')
        result = grade(item['text'], row, item['invalid_token'])
        if result != (item['reward'], item['reason'], item['detail']):
            raise ValueError('Incorrect grading')
        rewards.append(result[0])
        hashes.append(item['q_sha256'])
    if (group['rewards'] != rewards or group['advantages'] != advantages(rewards)
            or group['q_sha256'] != digest(encode(hashes))):
        raise ValueError('Invalid rewards, advantages or q hashes')
    correct = sum(rewards)
    tokens = [x['token_sha256'] for x in group['outcomes']]
    counts = Counter(x['reason'] for x in group['outcomes'])
    return dict(model=name, cell=cell, index=index, semantic_id=row['semantic_id'], seed=group['seed'],
                correct=correct, accuracy=correct/8, mixed=int(0 < correct < 8), collapse=int(len(set(tokens)) == 1),
                all_wrong=int(correct == 0), all_correct=int(correct == 8),
                truncated=sum(x['truncated'] for x in group['outcomes']),
                tokens=sum(len(x['tokens']) for x in group['outcomes']),
                **{key: counts[key] for key in ('format', 'expression', 'numbers', 'math')})


def verify(folder, stage, dataset, on_device):
    freeze = read(ROOT / f'{stage}_freeze.json')
    results = {}
    for node, name in enumerate(MODELS):
        host = folder / f'node_{node}'
        env = read(host / 'environment.json')
        if (env['model'] != name or env['updates'] or env['stage'] != stage or env['git'] != freeze['commit']
                or env['release_sha256'] != freeze['release_sha256'] or (folder / f'failed_{node}.json').exists()
                or read(host / 'done.json')['cells'] != CELLS[stage]):
            raise ValueError('Incomplete or unrecognized stage')
        tok = valid = None
        if on_device:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(STORE / 'models' / name, local_files_only=True)
            valid = set(tok.get_vocab().values())
        for cell in CELLS[stage]:
            directory = host / cell
            done = read(directory / 'done.json')
            files = sorted(directory.glob('group_*.json'))
            questions, batch = inputs(dataset, cell, stage)
            if (done['groups'] != 32 or len(files) != 32 or done['updates'] or done['git'] != env['git']
                    or done['groups_sha256'] != [sha(p) for p in files]
                    or done['messages_sha256'] != digest(encode(batch))):
                raise ValueError('Missing groups, altered prompts or hash mismatch')
            groups = [read(p) for p in files]
            prompts = [g['prompt'] for g in groups]
            if done['prompts_sha256'] != digest(encode(prompts)) or (on_device and prompts != render(tok, batch)):
                raise ValueError('Tokenized prompt mismatch')
            results[name, cell] = [check_group(g, q, i, name, cell, stage, tok, valid)
                                   for i, (g, q) in enumerate(zip(groups, questions, strict=True))]
    return results


def contrasts(a, b, c, d):
    return ((c-a+d-b)/2, (b-a+d-c)/2, (d-c)-(b-a))


def summary(name, cell, groups):
    if len(groups) != 32:
        raise ValueError('Incomplete cell')
    total = {k: sum(g[k] for g in groups) for k in ('correct', 'mixed', 'collapse', 'all_wrong', 'all_correct',
                                                     'format', 'expression', 'numbers', 'math', 'truncated', 'tokens')}
    return dict(model=name, cell=cell, groups=32, responses=256, **total, accuracy=total['correct']/256,
                mean_reward=total['correct']/256, mixed_rate=total['mixed']/32, collapse_rate=total['collapse']/32,
                mean_tokens=total['tokens']/256, eligible=total['correct'] >= 13 and total['mixed'] >= 7)


def bootstrap(data, cells):
    rng = np.random.Generator(np.random.PCG64(SEED))
    indices = {source: rng.integers(32, size=(1000, 32)) for source in ('rg', 'author')}
    results = []
    for name in MODELS:
        for key in ('accuracy', 'mixed', 'collapse'):
            values, draws = [], []
            for cell in cells:
                points = np.array([x[key] for x in data[name, cell]], dtype=np.float64)
                values.append(points.mean())
                draws.append(points[indices[SOURCES[cell]]].mean(1))
            labels = ['dataset', 'prompt', 'interaction'] if cells[0] == 'A' else ['think', 'tags', 'interaction']
            for label, point, samples in zip(cells + labels, values + list(contrasts(*values)),
                                             draws + list(contrasts(*draws)), strict=True):
                lo, hi = np.quantile(samples, [.025, .975])
                results.append(dict(model=name, metric=key, term=label, estimate=float(point),
                                    sd=float(samples.std(ddof=1)), low=float(lo), high=float(hi), draws=len(samples)))
    return results


def decision(table, effects):
    if {(r['model'], r['cell']) for r in table} != {(m, c) for m in MODELS for c in 'ABCD'} or len(table) != 8:
        raise ValueError('Missing screening cell')
    zero = [[r['model'], r['cell']] for r in table if r['correct'] == 0]
    benefit = any(r['metric'] == 'accuracy' and r['term'] == 'prompt'
                  and (r['estimate'] >= .05 or r['low'] > 0) for r in effects)
    candidates = [c for c in 'DBCA' if all(r['eligible'] for r in table if r['cell'] == c)]
    return dict(zero_cells=zero, benefit=benefit, ablate=benefit and not zero,
                candidates=candidates, selected=candidates[0] if candidates and not zero else None,
                stop='zero_reward' if zero else None if candidates or benefit else 'no_common_candidate')


def write_csv(path, items):
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(items)


def analyze(folder, stage, dataset, out, on_device):
    data = verify(folder, stage, dataset, on_device)
    table = [summary(m, c, groups) for (m, c), groups in data.items()]
    effects = bootstrap(data, CELLS[stage])
    out.mkdir(parents=True)
    write_csv(out / 'groups.csv', [r for groups in data.values() for r in groups])
    write_csv(out / 'cells.csv', table)
    write_csv(out / 'bootstrap.csv', effects)
    if stage == 'screen':
        result = decision(table, effects)
    else:
        result = dict(stop='zero_reward' if any(x['correct'] == 0 for x in table) else None)
    record(out / 'decision.json', result)
    print(json.dumps(result))
    if result['stop']:
        raise SystemExit(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['screen', 'ablate'])
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--on-device', action='store_true')
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        src = args.source
        if src.is_file():
            with tarfile.open(src) as archive:
                archive.extractall(tmp, filter='data')
            src = Path(tmp) / args.stage
        analyze(src, args.stage, args.dataset, args.output, args.on_device)
