"""Recover the pinned candidate stream, solve every question, and verify model inputs."""
import ast
from collections import Counter
import hashlib
import json
from multiprocessing import Pool
from pathlib import Path
import platform

from countdown import PROMPT, score, witness

BASE = Path('/root/work/filestorage')
SOURCE = BASE / 'hajimi2026/assets/datasets/exp002-countdown-v0.2'
PIN = '7344da33d489d747fe17a4cbdd4309854388279517f446e73b2778a0cfd2ca1a'
SPLITS = {'train': (0, 20000), 'validation': (20000, 21000), 'test': (21000, 22000),
          'vcpo_size_matched': (0, 9000)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def record(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def write(path, items):
    with path.open('xb') as stream:
        for item in items:
            stream.write(encode(item) + b'\n')
    return sha(path)


def candidates():
    manifest = SOURCE / 'dataset_manifest.json'
    if sha(manifest) != PIN:
        raise ValueError('Candidate cache version mismatch')
    meta = json.loads(manifest.read_text())
    prefix = []
    for name, info in meta['splits'].items():
        path = SOURCE / f'{name}.jsonl'
        if sha(path) != info['sha256']:
            raise ValueError(f'Candidate cache modified in {name}')
        prefix.extend(rows(path))
    if len({row['source_index'] for row in prefix}) != 22000:
        raise ValueError('Source index collision')
    return meta, sorted(prefix, key=lambda row: row['source_index'])


def extra_candidates(meta):
    import sympy
    from reasoning_gym.games.countdown import CountdownConfig, CountdownDataset

    if sympy.__version__ != meta['sympy']:
        raise ValueError('SymPy mismatch')
    config = dict(meta['config'], size=1000000)
    data = CountdownDataset(CountdownConfig(**config))
    for idx in range(meta['last_source_index'] + 1, config['size']):
        try:
            item = data[idx]
        except ValueError as error:
            if 'Failed to generate valid expression' not in str(error):
                raise
            continue
        yield dict(source_index=idx, numbers=item['metadata']['numbers'],
                   target=item['metadata']['target'], reference=item['answer'])


def prove(row):
    numbers, target = row['numbers'], row['target']
    if not (4 <= len(numbers) <= 6 and all(type(n) is int and 1 <= n <= 100 for n in numbers)
            and type(target) is int and 100 <= target <= 999):
        raise ValueError('Out-of-domain candidate')
    sid = digest(encode([sorted(numbers), target]))
    if row.get('semantic_id', sid) != sid:
        raise ValueError('Corrupt semantic ID')
    proof = witness(numbers, target)
    if proof is not None and score(proof, numbers, target) != (1, 'correct'):
        raise ValueError(f'Unverified proof at {sid}')
    status = score(row['reference'], numbers, target)[1]
    if proof is None and status == 'correct':
        raise ValueError(f'DP false negative at {sid}')
    unary = False
    if status == 'correct':
        unary = any(isinstance(n, ast.UnaryOp) for n in ast.walk(ast.parse(row['reference'], mode='eval')))
    return dict(row, semantic_id=sid, proof=proof, upstream_v03=status, upstream_unary=unary)


def build(out):
    meta, prefix = candidates()
    accepted = {}
    rejects = []
    with Pool(24) as workers:
        for i, row in enumerate(workers.imap(prove, prefix, chunksize=8), 1):
            if row['proof'] is None:
                rejects.append(row['source_index'])
            else:
                accepted[row['semantic_id']] = row
            if i % 1000 == 0:
                print('DP', i, 'verified', len(accepted), flush=True)
    if len(accepted) < 22000:
        for candidate in extra_candidates(meta):
            row = prove(candidate)
            if row['proof'] is None:
                rejects.append(row['source_index'])
            else:
                accepted.setdefault(row['semantic_id'], row)
            if len(accepted) == 22000:
                break
    if len(accepted) != 22000:
        raise ValueError('Insufficient verified dataset')
    dataset = sorted(accepted.values(), key=lambda r: digest(f"2026121101:split:{r['semantic_id']}".encode()))
    files = {}
    ids = {}
    for name, (start, end) in SPLITS.items():
        path = out / f'{name}.jsonl'
        checksum = write(path, dataset[start:end])
        saved = rows(path)
        ids[name] = {r['semantic_id'] for r in saved}
        if len(ids[name]) != end - start or saved != dataset[start:end]:
            raise ValueError(f'Broken split {name}')
        files[name] = dict(count=end - start, sha256=checksum)
    overlap = {f'{a}_{b}': len(ids[a] & ids[b]) for a, b in
               [('train', 'test'), ('train', 'validation'), ('validation', 'test')]}
    if any(overlap.values()) or not ids['vcpo_size_matched'] <= ids['train']:
        raise ValueError('Invalid split overlap')
    audit = Counter((r.get('reference_status', 'new'), r['upstream_v03'], r['upstream_unary']) for r in dataset)
    result = dict(source_manifest_sha256=PIN, source=meta, python=platform.python_version(),
                  proofs=len(dataset), last_index=max(r['source_index'] for r in dataset),
                  unsolved_indices=rejects, overlap=overlap, splits=files,
                  reference_audit=[dict(old=k[0], current=k[1], unary=k[2], count=v) for k, v in audit.items()])
    record(out / 'data_manifest.json', result)
    print('DATA', result['proofs'], result['overlap'], result['reference_audit'], flush=True)


def model_check(out, expected):
    from transformers import AutoTokenizer
    checks = {}
    for item in expected:
        path = Path(item['path'])
        files = {name: sha(path / name) for name in item['hashes']}
        if files != item['hashes'] or list(path.glob('*.safetensors')) != [path / 'model.safetensors']:
            raise ValueError(f'Unexpected model files {path}')
        config = json.loads((path / 'config.json').read_text())
        if config['model_type'] != 'qwen3' or config['vocab_size'] != 151936:
            raise ValueError('Model configuration mismatch')
        checks[path.name] = dict(path=str(path), sha256=files, config=config)
        print('WEIGHTS', path.name, files['model.safetensors'], flush=True)
    if set(checks) != {'Qwen3-0.6B-Base', 'Qwen3-1.7B-Base'}:
        raise ValueError('Missing model')
    record(out / 'weights.json', checks)
    for name, info in checks.items():
        tok = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
        result = dict(template_sha256=digest(tok.chat_template.encode()), eos=tok.eos_token_id,
                      im_end=tok.convert_tokens_to_ids('<|im_end|>'), prompt=PROMPT, splits={})
        for split in ('train', 'validation', 'test'):
            questions = rows(out / f'{split}.jsonl')
            messages = [[dict(role='user', content=PROMPT.format(numbers=', '.join(map(str, r['numbers'])),
                                                                  target=r['target']))] for r in questions]
            tokens = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             enable_thinking=False, return_dict=False)
            lengths = list(map(len, tokens))
            if max(lengths) > 512 or min(lengths) <= 0 or len(tokens) != len(questions):
                raise ValueError('Prompt rendering failed')
            checksum = write(out / f'{name}_{split}.jsonl', tokens)
            result['splits'][split] = dict(sha256=checksum, min=min(lengths), max=max(lengths), count=len(tokens))
            if split == 'validation':
                result['example'] = tok.decode(tokens[0])
        record(out / f'{name}.json', result)
        print('PROMPT', name, result, flush=True)


if __name__ == '__main__':
    output = Path('data')
    output.mkdir()
    build(output)
    model_check(output, json.loads(Path('model_pins.json').read_text()))
