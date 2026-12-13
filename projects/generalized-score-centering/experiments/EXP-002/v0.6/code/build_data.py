"""Reuse the pinned Countdown questions and render both post-trained tokenizers offline."""
import hashlib
import json
from pathlib import Path

from countdown import score

MODELS = ('Qwen3-0.6B', 'Qwen3-1.7B')
STORAGE = Path('/root/work/filestorage')
CORPUS = STORAGE / 'datasets/exp002-countdown-v0.6'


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


ROOT = Path(__file__).resolve().parents[1]
SOURCE = STORAGE / 'datasets/exp002-countdown-v0.5'
SPLITS = {'smoke': 'author_smoke', 'validation': 'author_reward',
          'train': 'author_train', 'test': 'author_test'}


def frozen(filename):
    path = ROOT / filename
    if sha(path) not in (ROOT / 'protocol_freeze.md').read_text(encoding='utf8'):
        raise ValueError(f'Changed protocol input {filename}')
    return json.loads(path.read_text(encoding='utf8'))


def prepare_questions(source, data):
    from interfaces import templates
    pins = frozen('data_manifest.json')['splits']
    cell = frozen('prompt_manifest.json')['cells']['D']
    if templates('D') != cell['templates'] or cell['interface'] != 'tags':
        raise ValueError('D prompt mismatch')
    meta = dict(cell='D', templates=cell['templates'], splits={})
    seen = set()
    for split in ('author_screen', 'author_ablate', *SPLITS.values()):
        path = source / f'{split}.jsonl'
        items = rows(path)
        ids = [item['semantic_id'] for item in items]
        if pins[split] != dict(count=len(ids), sha256=sha(path), ids_sha256=digest(encode(ids))):
            raise ValueError(f'Question pin mismatch {split}')
        if seen.intersection(ids) or len(ids) != len(set(ids)):
            raise ValueError('Duplicate semantic IDs')
        seen.update(ids)
        if split not in SPLITS.values():
            continue
        dest = next(k for k, v in SPLITS.items() if v == split)
        output = data / f'{dest}.jsonl'
        with output.open('xb') as stream:
            for row in items:
                numbers, target = row['numbers'], row['target']
                if digest(encode([sorted(numbers), target])) != row['semantic_id']:
                    raise ValueError('Incorrect semantic ID')
                for witness in ('proof', 'reference'):
                    if score(row[witness], numbers, target) != (1, 'correct'):
                        raise ValueError(f'Invalid {witness} in {split}')
                stream.write(encode(dict(row, interface='tags')) + b'\n')
        meta['splits'][dest] = dict(count=len(ids), sha256=sha(output), source=split, pin=pins[split])
        print('VERIFIED', split, len(ids), flush=True)
    record(data / 'data_manifest.json', meta)


def render(data, name, info):
    from transformers import AutoTokenizer
    from interfaces import messages
    tok = AutoTokenizer.from_pretrained(info['path'], local_files_only=True)
    if tok.eos_token_id != 151645 or tok.convert_tokens_to_ids('<|im_end|>') != tok.eos_token_id:
        raise ValueError('Invalid EOS')
    meta = dict(template_sha256=digest(tok.chat_template.encode()), eos=tok.eos_token_id, splits={})
    for split in SPLITS:
        questions = rows(data / f'{split}.jsonl')
        path = data / f'{name}_{split}.jsonl'
        sizes = []
        with path.open('xb') as stream:
            for start in range(0, len(questions), 512):
                batch = [messages('D', q) for q in questions[start:start+512]]
                tokens = tok.apply_chat_template(batch, tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, return_dict=False)
                if len(tokens) != len(batch):
                    raise ValueError('Incomplete rendering')
                for ids in tokens:
                    if not 0 < len(ids) <= 512:
                        raise ValueError('Invalid prompt length')
                    sizes.append(len(ids))
                    stream.write(encode(ids) + b'\n')
                if split == 'smoke':
                    meta['example'] = tok.decode(tokens[0])
        meta['splits'][split] = dict(sha256=sha(path), count=len(sizes), min=min(sizes), max=max(sizes))
        print('RENDER', name, split, len(sizes), min(sizes), max(sizes), flush=True)
    record(data / f'{name}.json', meta)


def build():
    import tempfile
    if CORPUS.exists():
        raise FileExistsError(CORPUS)
    stage = Path(tempfile.mkdtemp(dir=CORPUS.parent, prefix='exp002-v06-render-'))
    data = stage / 'data'
    data.mkdir()
    prepare_questions(SOURCE, data)
    pins = json.loads(Path(__file__).with_name('model_pins.json').read_text())
    weights = {Path(pin['path']).name: validate_model(pin) for pin in pins}
    if tuple(weights) != MODELS:
        raise ValueError('Missing model pins')
    record(data / 'weights.json', weights)
    for name in MODELS:
        render(data, name, weights[name])
    manifests = {path.name: sha(path) for path in sorted(data.glob('*.json'))}
    record(stage / 'input_pins.json', dict(manifests=manifests))
    stage.rename(CORPUS)
    print('INPUT_PINS', json.dumps(manifests), flush=True)


if __name__ == '__main__':
    build()
