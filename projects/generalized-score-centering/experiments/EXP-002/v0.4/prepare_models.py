"""Organize the uploaded project models and capture the two post-trained checkpoints."""
import hashlib
import json
import os
from pathlib import Path

from safetensors import safe_open

ROOT = Path('/root/work/filestorage')
SOURCE = ROOT / 'hajimi2026'
MODELS = ROOT / 'models'
EXPERIMENT = {'Qwen3-0.6B': 1024, 'Qwen3-1.7B': 2048}
UPLOADED = (*EXPERIMENT, 'Qwen3-0.6B-Base', 'Qwen3-1.7B-Base', 'Qwen3-4B',
            'Qwen3-8B', 'Qwen3-14B', 'Qwen3.8-27B')


def organize():
    for path in (SOURCE, MODELS, ROOT / 'ckpt'):
        if path.is_symlink():
            raise ValueError(path)
        path.mkdir(exist_ok=True)
    for name in UPLOADED:
        old, new = SOURCE / name, MODELS / name
        if old.is_symlink() and old.resolve(strict=True) != new:
            raise ValueError(old)
        if new.is_symlink() or (old.is_dir() and not old.is_symlink() and os.path.lexists(new)):
            raise FileExistsError(new)
        if not (old.is_dir() or new.is_dir()):
            raise FileNotFoundError(name)
    for name in UPLOADED:
        old, new = SOURCE / name, MODELS / name
        if not new.exists():
            old.rename(new)
        if not old.is_symlink():
            old.symlink_to(Path('..') / 'models' / name, target_is_directory=True)
        if not old.samefile(new):
            raise RuntimeError(name)
        print('MODEL', name, new, flush=True)


def capture(path, hidden):
    config = json.loads((path / 'config.json').read_text())
    if (config['model_type'], config['hidden_size'], config['vocab_size'], config['eos_token_id']) != (
            'qwen3', hidden, 151936, 151645):
        raise ValueError(f'Unexpected model configuration {path}')
    files = ['config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json',
             'merges.txt', 'vocab.json']
    index = path / 'model.safetensors.index.json'
    weight_map = None
    if index.is_file():
        files.append(index.name)
        weight_map = json.loads(index.read_text())['weight_map']
    expected = set(weight_map.values()) if weight_map else {'model.safetensors'}
    if {file.name for file in path.glob('*.safetensors')} != expected:
        raise ValueError(f'Unexpected shard set in {path}')
    for shard in sorted(expected):
        files.append(shard)
        with safe_open(path / shard, framework='np') as weights:
            keys = set(weights.keys())
            if not keys or weight_map and keys != {k for k, file in weight_map.items() if file == shard}:
                raise ValueError(f'Invalid shard index {shard}')
            print(path.name, shard, len(keys), 'tensors', flush=True)
    hashes = {}
    for name in files:
        with (path / name).open('rb') as stream:
            hashes[name] = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(path=str(path), hashes=hashes)


if __name__ == '__main__':
    organize()
    pins = [capture(MODELS / name, width) for name, width in EXPERIMENT.items()]
    with Path('model_pins.json').open('x', encoding='utf-8') as stream:
        json.dump(pins, stream, indent=2)
        stream.write('\n')
    print('verified', [pin['path'] for pin in pins])
