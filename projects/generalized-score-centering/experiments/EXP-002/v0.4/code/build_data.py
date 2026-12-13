"""Reuse the pinned Countdown questions and render both post-trained tokenizers offline."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

from countdown import PROMPT, score

MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
STORAGE = Path('/root/work/filestorage')
CORPUS = STORAGE / 'datasets/exp002-countdown-v0.4'
SOURCE_HASH = 'ad9da90b384746212ce8d86b3309e1b7a4d0253fa33174dc9d079d49ffc47c9c'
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
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def rows(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def check_questions(data):
    meta = json.loads((data / 'data_manifest.json').read_text())
    ids, indices, order = set(), set(), []
    for split, (start, end) in SPLITS.items():
        path = data / f'{split}.jsonl'
        items = rows(path)
        if sha(path) != meta['splits'][split]['sha256'] or len(items) != end - start:
            raise ValueError(f'Invalid split {split}')
        if split == 'train':
            vcpo = items[:9000]
        if split == 'vcpo_size_matched':
            if items != vcpo:
                raise ValueError('Invalid VCPO subset')
            continue
        for item in items:
            numbers, target = item['numbers'], item['target']
            sid = digest(encode([sorted(numbers), target]))
            if sid != item['semantic_id'] or sid in ids or item['source_index'] in indices:
                raise ValueError('Invalid semantic or source ID')
            ids.add(sid)
            indices.add(item['source_index'])
            order.append(digest(f'2026121101:split:{sid}'.encode()))
            for key in ('proof', 'reference'):
                if score(item[key], numbers, target) != (1, 'correct'):
                    raise ValueError((sid, key))
    if order != sorted(order) or len(ids) != 22000:
        raise ValueError('Invalid split order')
    print('Verified 22000 questions, 44000 witnesses, split order and VCPO', flush=True)


def validate_model(pin):
    path = Path(pin['path'])
    if path.name not in MODELS or path != STORAGE / 'models' / path.name:
        raise ValueError(f'Unexpected model {path}')
    files = pin['hashes']
    if any(sha(path / name) != value for name, value in files.items()):
        raise ValueError(f'Changed model input {path}')
    shards = {name for name in files if name.endswith('.safetensors')}
    if not shards or shards != {file.name for file in path.glob('*.safetensors')}:
        raise ValueError('Invalid model shard set')
    index = path / 'model.safetensors.index.json'
    if index.exists() or shards != {'model.safetensors'}:
        if index.name not in files or set(json.loads(index.read_text())['weight_map'].values()) != shards:
            raise ValueError('Incomplete shard index')
    config = json.loads((path / 'config.json').read_text())
    if config['model_type'] != 'qwen3' or config['vocab_size'] != 151936 or config['eos_token_id'] != 151645:
        raise ValueError('Unexpected configuration')
    return dict(path=str(path), sha256=files, config=config)


def render(data, name, info):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    if tok.eos_token_id != 151645 or tok.eos_token_id != tok.convert_tokens_to_ids('<|im_end|>'):
        raise ValueError('Unexpected post-trained EOS')
    meta = dict(template_sha256=digest(tok.chat_template.encode()), eos=tok.eos_token_id,
                im_end=tok.convert_tokens_to_ids('<|im_end|>'), prompt=PROMPT, splits={})
    for split in ('train', 'validation', 'test'):
        questions = rows(data / f'{split}.jsonl')
        messages = [[dict(role='user', content=PROMPT.format(numbers=', '.join(map(str, r['numbers'])),
                                                              target=r['target']))] for r in questions]
        tokens = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                         enable_thinking=False, return_dict=False)
        lengths = list(map(len, tokens))
        if max(lengths) > 512 or min(lengths) <= 0 or len(tokens) != len(questions):
            raise ValueError('Prompt rendering failed')
        path = data / f'{name}_{split}.jsonl'
        with path.open('xb') as stream:
            for item in tokens:
                stream.write(encode(item) + b'\n')
        meta['splits'][split] = dict(sha256=sha(path), min=min(lengths), max=max(lengths), count=len(tokens))
        if split == 'validation':
            meta['example'] = tok.decode(tokens[0])
        print(name, split, len(tokens), min(lengths), max(lengths), flush=True)
    record(data / f'{name}.json', meta)


def build(source, output):
    if sha(source) != SOURCE_HASH:
        raise ValueError('Source archive mismatch')
    data = output / 'data'
    data.mkdir(parents=True)
    with tarfile.open(source) as archive:
        for name in ['data_manifest.json', *(f'{split}.jsonl' for split in SPLITS)]:
            archive.extract(f'data/{name}', output, filter='data')
    check_questions(data)
    pins = json.loads(Path(__file__).with_name('model_pins.json').read_text())
    if tuple(Path(pin['path']).name for pin in pins) != MODELS:
        raise ValueError('Expected both post-trained models in protocol order')
    weights = {name: validate_model(pin) for name, pin in zip(MODELS, pins, strict=True)}
    record(data / 'weights.json', weights)
    for name, info in weights.items():
        render(data, name, info)
    manifests = {p.name: sha(p) for p in sorted(data.glob('*.json'))}
    snapshot = output / 'verified_posttrained.tar.gz'
    with tarfile.open(snapshot, 'x:gz') as archive:
        archive.add(data, arcname='data')
    record(output / 'input_pins.json', dict(archive=sha(snapshot), manifests=manifests))
    print('Verified', snapshot, sha(snapshot))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=CORPUS)
    args = parser.parse_args()
    build(args.source, args.output)
