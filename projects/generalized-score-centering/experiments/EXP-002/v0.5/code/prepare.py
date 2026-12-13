"""Build the development splits from immutable Git and v0.4 inputs."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
from itertools import product
import json
import operator
from pathlib import Path
import random
from statistics import median
import subprocess
import tarfile

from interfaces import (AUTHOR, SYSTEM, INTERFACES, ROOT, SOURCES, digest, encode, messages,
                        record, score, sha, templates)

COMMIT = 'fdca22b19793babdf08e33e5ba51537e82cbed2f'
SOURCE = '520c6fc0202b194bafe4fcc0b16fdb4c0cd02c30d5f007d02fb4d2229e4fe901'
RG = '54345def575a7859f0a634acf38707abcc65e9f494d81f5df743c799dd04b893'
OPS = {'+': operator.add, '-': operator.sub, '*': operator.mul, '/': operator.truediv}


def generate(rng):
    for _ in range(200):
        numbers = [rng.randint(1, 100) for _ in range(4)]
        work = [(Fraction(n), str(n)) for n in numbers]
        while len(work) > 1:
            i, j = rng.sample(range(len(work)), 2)
            x, a = work[i]
            y, b = work[j]
            op = rng.choice(tuple(OPS))
            if op == '/' and y == 0:
                op = '+'
            for index in sorted([i, j], reverse=True):
                work.pop(index)
            work.append((OPS[op](x, y), f'({a} {op} {b})'))
        value, expr = work[0]
        if value.denominator == 1 and 1 <= value <= 1000:
            return dict(numbers=numbers, target=int(value), solution=expr[1:-1])
    raise RuntimeError('Countdown generator exhausted 200 attempts')


def reference(repo):
    source = subprocess.check_output(['git', '-C', repo, 'show', f'{COMMIT}:envs/countdown.py'])
    if digest(source) != SOURCE:
        raise ValueError('Wrong upstream Git blob')
    # Run only the pinned generator and prompt functions, without the dataset service.
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if (
        isinstance(node, ast.FunctionDef) and node.name in ('generate', '_build_random_expr', 'instruction')
        or isinstance(node, ast.Assign) and node.targets[0].id in ('OPERATIONS', 'SYSTEM_PROMPT'))]
    scope = {'Fraction': Fraction}
    exec(compile(tree, 'envs/countdown.py', 'exec'), scope)
    if scope['SYSTEM_PROMPT'] != SYSTEM or scope['instruction']('{numbers}', '{target}') != ' ' + AUTHOR:
        raise ValueError('Prompt mismatch')
    return scope


def semantic(row):
    return digest(encode([sorted(row['numbers']), row['target']]))


def author_data(ref):
    clone, upstream = random.Random(0), random.Random(0)
    result = []
    for i in range(20000):
        item = generate(clone)
        if item != ref['generate'](upstream) or clone.getstate() != upstream.getstate():
            raise ValueError(f'Generator mismatch at {i}')
        row = dict(source_index=i, numbers=item['numbers'], target=item['target'], semantic_id=semantic(item),
                   proof=item['solution'], reference=item['solution'])
        if ' ' + messages('D', row)[1]['content'] != ref['instruction'](row['numbers'], row['target']):
            raise ValueError(f'Prompt mismatch at {i}')
        result.append(row)
    return result


def stats(items):
    values = [r['target'] for r in items]
    unique = Counter(r['semantic_id'] for r in items)
    for row in items:
        if semantic(row) != row['semantic_id'] or any(
                score(row[field], row['numbers'], row['target'])[0] != 1 for field in ('proof', 'reference')):
            raise ValueError(f'Invalid input {row}')
    simple = sum(any(sum(signed) == r['target'] for signed in product(*[(x, -x) for x in r['numbers']]))
                 for r in items)
    return dict(count=len(items), semantic_ids=len(unique), duplicates=len(items)-len(unique),
                repeated_ids={key: n for key, n in unique.items() if n > 1},
                ordered_duplicates=len(items)-len({(tuple(r['numbers']), r['target']) for r in items}),
                operands=Counter(len(r['numbers']) for r in items), targets=[min(values), median(values), max(values)],
                target_below_100=sum(t < 100 for t in values), add_sub_only=simple, solved=len(items),
                sha256=digest(b''.join(encode(r)+b'\n' for r in items)))


def write_split(path, items):
    with path.open('xb') as stream:
        for r in items:
            stream.write(encode(r) + b'\n')
    return dict(count=len(items), sha256=sha(path), ids_sha256=digest(encode([r['semantic_id'] for r in items])))


def build(repo, out):
    archive = ROOT.parent / 'v0.4' / 'verified_posttrained.tar.gz'
    if sha(archive) != RG:
        raise ValueError('Wrong Reasoning Gym archive')
    with tarfile.open(archive) as source:
        train, valid, test = [[json.loads(line) for line in source.extractfile(f'data/{split}.jsonl')]
                              for split in ('train', 'validation', 'test')]
    rg = train + valid + test
    ref = reference(repo)
    author = author_data(ref)
    manifest = dict(generator=dict(commit=COMMIT, source_sha256=SOURCE, seed=0, max_tries=200,
                                   exact_matches=len(author), compared=['numbers', 'target', 'solution', 'rng_state']),
                    rg_archive_sha256=RG, rg=stats(rg), author=stats(author), splits={})
    known = {r['semantic_id'] for r in rg}
    if len(known) != 22000:
        raise ValueError('Unexpected RG duplicates')
    by_id = {}
    for row in author:
        by_id.setdefault(row['semantic_id'], row)
    manifest['overlap'] = sorted(known.intersection(by_id))
    remaining = sorted(set(by_id)-known, key=lambda sid: digest(f'2026121101:split:{sid}'.encode()))
    ordered = [by_id[sid] for sid in remaining]
    parts = dict(rg_train=train, rg_test=test, rg_screen=valid[32:64], rg_ablate=valid[64:96],
                 rg_reward=valid[96:128], rg_smoke=valid[128:129], author_screen=ordered[:32],
                 author_ablate=ordered[32:64], author_reward=ordered[64:96], author_smoke=ordered[96:97],
                 author_test=ordered[97:1097], author_train=ordered[1097:])
    out.mkdir(parents=True)
    write_split(out / 'author_original.jsonl', author)
    used = {r['semantic_id'] for r in valid[:32]}
    for split, items in parts.items():
        ids = {r['semantic_id'] for r in items}
        if len(ids) != len(items) or used.intersection(ids):
            raise ValueError(f'Question leakage in {split}')
        used.update(ids)
        manifest['splits'][split] = write_split(out / f'{split}.jsonl', items)
    manifest['split_intersection_count'] = 0
    prompt = dict(enable_thinking=False, add_generation_prompt=True, eos=151645, upstream_extra_leading_spaces=1,
                  upstream_user_sha256=digest((' '+AUTHOR).encode()), actual_user_sha256=digest(AUTHOR.encode()),
                  system_sha256=digest(SYSTEM.encode()), cells={})
    for cell, source in SOURCES.items():
        stage = 'ablate' if cell.startswith('P') else 'screen'
        batch = [messages(cell, row) for row in parts[f'{source}_{stage}']]
        prompt['cells'][cell] = dict(source=source, interface=INTERFACES[cell], templates=templates(cell),
                                     messages_sha256=digest(encode(batch)))
    record(out / 'data_manifest.json', manifest)
    record(out / 'prompt_manifest.json', prompt)
    print(json.dumps({key: manifest[key] for key in ('generator', 'rg', 'author', 'overlap')}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('upstream', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    build(args.upstream, args.out)
